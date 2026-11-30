#!/usr/bin/env python
"""【Entry Point】衍生特徵檢查與快速初篩（不訓練模型，幾分鐘內完成）。

對 configs/features.yaml 中選定的衍生特徵：
  1. 基本統計：缺值比例、分位數、與 target 的關聯
  2. 快速初篩：與「現有模型 OOF 殘差」的關聯。殘差 = 模型目前還解釋不了的部分；
     若新特徵和殘差有關，加進模型才可能改善。以 η²（特徵分 10 個分位數 + 缺值一組，
     各組殘差平均的差異佔總變異的比例）衡量，可抓非線性關係；並以「模型已使用的原始特徵」
     的 η² 當參考線（模型已用過的特徵，殘差中通常幾乎不剩訊號）
  3. 網格檢查（讀前幾天的全台網格）：
     * 一致性：測站所在 pixel 的網格衍生值 vs 測站資料的衍生值（同一實作，應幾乎完全吻合）
     * 外插範圍：網格值落在測站資料 1–99 百分位以外的比例（太高 = 地圖上模型在外插）

用法：
    python scripts/build_features.py --months 06-08 --residuals outputs/batch_<ts>/summer_drop/loso outputs/batch_<ts>/summer_drop/cv
    python scripts/build_features.py --months 03-05 --features calendar,met_derived --grid-days 0

輸出：outputs/features/<時間>_<月份>/（report.html、feature_stats.csv、residual_screen.csv、grid_check.csv、summary.json）
"""

from __future__ import annotations

import argparse
import html
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.preprocessing import HOUR_COL, load_dataset, months_tag, parse_months  # noqa: E402
from src.features.derived import load_registry, registry_path  # noqa: E402
from src.utils import ensure_dir, save_json, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="衍生特徵檢查與快速初篩")
    ap.add_argument("--months", default="06-08", help="月份範圍，例如 03-05、06-08")
    ap.add_argument("--features", help="群組或特徵名稱，逗號分隔（預設 = 登記表全部群組）")
    ap.add_argument("--residuals", nargs="*", default=[],
                    help="實驗資料夾（cv/ 或 loso/，讀 reports/test_predictions.csv 的 OOF 預測）或 csv 路徑，可多個")
    ap.add_argument("--grid-days", type=int, default=3, help="讀幾天全台網格做一致性與外插檢查（0 = 不做）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--output-dir")
    return ap.parse_args()


# -----------------------------------------------------------------------------
def eta2(x: pd.Series, y: pd.Series, bins: int = 10) -> float:
    """特徵分 bins 個分位數組（缺值另成一組）後，y 的組間變異 / 總變異（偏差校正後，ε²）。"""
    ok = y.notna()
    x, y = x[ok], y[ok].astype(float)
    if len(y) < 50 or y.var() == 0:
        return float("nan")
    g = pd.Series("nan", index=x.index, dtype=object)
    nn = x.notna()
    if nn.sum() > 0:
        if x[nn].nunique() <= bins:   # 離散特徵（0/1、星期幾）：每個值一組，不可把同值硬拆成多組
            g[nn] = x[nn].astype(str)
        else:                         # 連續特徵：依「值」切分位數，同值一定落在同一組
            g[nn] = pd.qcut(x[nn], bins, labels=False, duplicates="drop").astype(str)
    m = y.groupby(g).agg(["mean", "size"])
    e2 = float(((m["mean"] - y.mean()) ** 2 * m["size"]).sum() / ((y - y.mean()) ** 2).sum())
    n, k = len(y), len(m)
    # 偏差校正（ε²）：只因分組數 k 就會得到約 (k−1)/(n−1) 的 η²；樣本少時（例如 LOSO 只有幾個站）尤其明顯
    return max(0.0, 1 - (1 - e2) * (n - 1) / (n - k)) if n > k else float("nan")


def spearman(x: pd.Series, y: pd.Series) -> float:
    ok = x.notna() & y.notna()
    if ok.sum() < 50:
        return float("nan")
    return float(x[ok].rank().corr(y[ok].rank()))


def read_residuals(src: str, cfg: dict) -> tuple[str, pd.DataFrame]:
    p = Path(src)
    f = p / "reports" / "test_predictions.csv" if p.is_dir() else p
    r = pd.read_csv(f)
    d = cfg["data"]
    pred = "pred_oof" if "pred_oof" in r.columns else "NO2_pred"
    r = r.rename(columns={pred: "_pred"})
    r["_resid"] = r["_pred"] - r[d["target"]]
    # 站內殘差：扣掉每站的平均偏差 → 只剩「同一站隨時間變化」的誤差。
    # LOSO 只有幾個留出站，原始殘差主要是站與站之間的偏差，任何「站間不同」的特徵（例如土地利用）都會像測站代號一樣
    # 拿到很高的 η²；評估隨時間變化的特徵（星期、氣象、衛星）時應看站內殘差。
    r["_resid_w"] = r["_resid"] - r.groupby(d["station_col"])["_resid"].transform("mean")
    r["_dkey"] = r[d["date_col"]].astype(str).str[:10]
    label = f"{p.parent.name}/{p.name}" if p.is_dir() else p.stem
    return label, r[[d["station_col"], "_dkey", d["hour_col"], "_resid", "_resid_w"]]


# -----------------------------------------------------------------------------
def grid_check(cfg: dict, spec: Any, df: pd.DataFrame, months: list[int], n_days: int, log: Any) -> pd.DataFrame | None:
    from src.data.grid import PIX_COL, GridReader

    d = cfg["data"]
    try:
        reader = GridReader(cfg, spec)
        hours = sorted(int(h) for h in df[HOUR_COL].dropna().unique())
        chunks = []
        for i, ch in enumerate(reader.iter_chunks(months[:1], hours, df)):
            chunks.append(ch.df)
            if i + 1 >= n_days:
                break
    except Exception as e:  # noqa: BLE001
        log.warning("網格檢查略過：%s: %s", type(e).__name__, e)
        return None
    if not chunks:
        log.warning("網格檢查略過：沒有讀到任何網格資料")
        return None
    g = pd.concat(chunks, ignore_index=True)
    geo = reader.geometry
    # 測站 → 最近 pixel
    st = df.drop_duplicates(d["station_col"])[[d["station_col"], d["lon_col"], d["lat_col"]]]
    dist = (st[d["lon_col"]].to_numpy()[:, None] - geo.lon[None, :]) ** 2 + (st[d["lat_col"]].to_numpy()[:, None] - geo.lat[None, :]) ** 2
    spacing = max(float(np.median(np.diff(np.unique(np.round(geo.lon, 6))))), float(np.median(np.diff(np.unique(np.round(geo.lat, 6))))))
    st = st.assign(_pix=dist.argmin(axis=1), _dist=np.sqrt(dist.min(axis=1)))
    far = st[st["_dist"] > 0.75 * spacing]
    if len(far):
        log.info("網格檢查：%d 站不在裁切後的陸地網格內（最近 pixel 距離 > 0.75 格），不列入一致性比對：%s",
                 len(far), far[d["station_col"]].tolist())
    grid_check.excluded = [int(x) for x in far[d["station_col"]]]  # type: ignore[attr-defined]
    st = st[st["_dist"] <= 0.75 * spacing]
    g["_dkey"] = pd.to_datetime(g[spec.date_col]).dt.strftime("%Y-%m-%d")
    s = df.assign(_dkey=pd.to_datetime(df[spec.date_col]).dt.strftime("%Y-%m-%d")).merge(st[[d["station_col"], "_pix"]], on=d["station_col"])
    m = s.merge(g, left_on=["_pix", "_dkey", HOUR_COL], right_on=[PIX_COL, "_dkey", HOUR_COL], suffixes=("", "_grid"))
    rows = []
    for f in spec.derived:
        a, b = m[f].to_numpy(float), m[f + "_grid"].to_numpy(float) if f + "_grid" in m else np.full(len(m), np.nan)
        both = np.isfinite(a) & np.isfinite(b)
        same_nan = (~np.isfinite(a)) & (~np.isfinite(b))
        match = (np.isclose(a, b, rtol=1e-3, atol=1e-6) & both) | same_nan
        lo, hi = np.nanpercentile(df[f], [1, 99]) if df[f].notna().any() else (np.nan, np.nan)
        gv = g[f].to_numpy(float)
        fin = np.isfinite(gv)
        rows.append({"feature": f, "n_station_pixel_pairs": int(len(m)), "match_rate": float(match.mean()) if len(m) else np.nan,
                     "grid_nan_pct": float((~fin).mean() * 100),
                     "grid_outside_station_p1_p99_pct": float(((gv[fin] < lo) | (gv[fin] > hi)).mean() * 100) if fin.any() else np.nan,
                     "grid_p50": float(np.nanmedian(gv)) if fin.any() else np.nan})
    log.info("網格檢查：%d 天、%d 個 pixel、%d 組測站-pixel 配對", len(chunks), len(geo.lon), len(m))
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
CSS = """
:root{--ink:#1f2328;--muted:#6b7280;--line:#e6e8eb}*{box-sizing:border-box}
body{margin:0;font-family:"Inter","Segoe UI","Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif;color:var(--ink);background:#f7f8fa}
main{max-width:1180px;margin:0 auto;padding:30px 22px 60px}h1{font-size:26px;margin:0 0 6px}.sub{color:var(--muted);margin:0 0 18px;line-height:1.6}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.08em;color:#374151;margin:30px 0 12px;display:flex;align-items:center;gap:10px}
h2::before{content:"";width:10px;height:10px;border-radius:3px;background:#4C6EF5}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 18px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th{font-size:11px;letter-spacing:.05em;color:var(--muted);text-align:right;padding:8px 10px;border-bottom:1px solid var(--line);background:#f8f9fb;white-space:nowrap}
td{padding:7px 10px;text-align:right;border-top:1px solid #f1f2f4;font-family:"JetBrains Mono","Consolas",monospace;white-space:nowrap}
td.l,th.l{text-align:left;font-family:inherit;white-space:normal}td.desc{color:var(--muted);font-size:12px;max-width:360px}
.bar{display:inline-block;height:9px;border-radius:3px;background:#4C6EF5;vertical-align:middle;margin-right:6px}
.ref{background:#adb5bd}.grp{display:inline-block;padding:1px 8px;border-radius:9px;font-size:11px;font-weight:600;background:#eef2ff;color:#364fc7}
.good{color:#2f9e44;font-weight:700}.warn{color:#e8590c;font-weight:700}p,li{line-height:1.7}.note{font-size:13px;color:#4b5563}
"""


def lu_html(s: dict) -> str:
    rows = s.get("landuse_check") or []
    if not rows:
        return ""
    body = "".join(f"<tr><td class='l'>{html.escape(r['column'])}</td><td>{r['layer']}</td><td>{r['n_compared']}/{r['n_stations']}</td>"
                   f"<td class='{'good' if r['match_rate'] >= .95 else 'warn'}'>{r['match_rate'] * 100:.1f}%</td></tr>" for r in rows)
    ok = all(r["match_rate"] >= .95 for r in rows)
    msg = ("第 12–15 層與測站資料完全對得上 → 圖層順序與名稱表一致（至少這 4 層），土地利用特徵取值方式正確。" if ok else
           "第 12–15 層與測站資料對不上 → 圖層順序或取值方式有問題，請先確認再使用土地利用特徵。")
    return f"""<h2>土地利用圖層檢查</h2>
<div class="card"><table><thead><tr><th class='l'>測站資料欄位</th><th>TaiwanLU 層號</th><th>比對站數</th><th>一致率</th></tr></thead><tbody>{body}</tbody></table>
<p class="note">{msg}</p></div>"""


def build_html(s: dict, stats: pd.DataFrame, screen: pd.DataFrame | None, grid: pd.DataFrame | None, reg: dict) -> str:
    groups = reg.get("groups") or {}
    gsec = "".join(f"<li><span class='grp'>{html.escape(k)}</span> <b>{html.escape(v.get('label', ''))}</b>：{html.escape(v.get('why', ''))}</li>"
                   for k, v in groups.items() if any(f in s["features"] for f in v.get("features", [])))
    st_rows = "".join(
        f"<tr><td class='l'><b>{html.escape(r.feature)}</b></td><td class='l'><span class='grp'>{html.escape(r.group)}</span></td>"
        f"<td class='l desc'>{html.escape(r.desc)}</td><td>{r.missing_pct:.1f}%</td><td>{r.p1:.4g}</td><td>{r.p50:.4g}</td><td>{r.p99:.4g}</td>"
        f"<td>{r.rho_target:+.3f}</td><td>{r.eta2_target:.3f}</td></tr>" for r in stats.itertuples())
    scr = ""
    if screen is not None and len(screen):
        srcs = [c[5:] for c in screen.columns if c.startswith("eta2_")]
        mx = max(float(np.nanmax(screen[[f"eta2{t}_{x}" for x in srcs for t in ("", "w")]].to_numpy())), 1e-9)
        head = "".join(f"<th>η² 原始殘差<br>{html.escape(x)}</th><th>ρ</th><th>η² 站內殘差<br>{html.escape(x)}</th><th>ρ</th>" for x in srcs)

        def cell(e: float, rho: float, ref: float) -> str:
            cls = "good" if np.isfinite(e) and np.isfinite(ref) and e > 2 * max(ref, 1e-4) else ""
            w = (e if np.isfinite(e) else 0) / mx * 80
            return f"<td><span class='bar' style='width:{w:.0f}px'></span><span class='{cls}'>{e:.4f}</span></td><td>{rho:+.3f}</td>"

        body = ""
        for rd in screen.to_dict(orient="records"):
            cells = "".join(cell(rd[f"eta2_{x}"], rd[f"rho_{x}"], s["reference"][x]["eta2_max"])
                            + cell(rd[f"eta2w_{x}"], rd[f"rhow_{x}"], s["reference"][x]["eta2w_max"]) for x in srcs)
            body += f"<tr><td class='l'><b>{html.escape(rd['feature'])}</b></td><td class='l'><span class='grp'>{html.escape(rd['group'])}</span></td>{cells}</tr>"
        refc = "".join(f"<td><span class='bar ref' style='width:{v['eta2_max'] / mx * 80:.0f}px'></span>{v['eta2_max']:.4f}<br><small>{html.escape(v['feature'])}</small></td><td></td>"
                       f"<td><span class='bar ref' style='width:{v['eta2w_max'] / mx * 80:.0f}px'></span>{v['eta2w_max']:.4f}<br><small>{html.escape(v['featurew'])}</small></td><td></td>"
                       for v in (s["reference"][x] for x in srcs))
        refs = f"<tr><td class='l' colspan='2'>參考線：模型已用的原始特徵中最大值</td>{refc}</tr>"
        nst = "、".join(f"{html.escape(x)}：{s['reference'][x]['n_stations']} 站、{s['reference'][x]['n_pairs']:,} 列" for x in srcs)
        scr = f"""<h2>快速初篩：和現有模型殘差的關聯</h2>
<div class="card"><table><thead><tr><th class='l'>特徵</th><th class='l'>群組</th>{head}</tr></thead><tbody>{body}{refs}</tbody></table>
<p class="note">殘差來源：{nst}。殘差 = OOF 預測 − 觀測；<b>站內殘差</b> = 再扣掉每站自己的平均偏差，只剩同一站隨時間變化的誤差。
站數少時（LOSO），原始殘差主要反映站與站之間的偏差，「站間不同」的特徵會像測站代號一樣得到高 η²，參考線也因此偏高；
星期、氣象、衛星這類隨時間變化的特徵請以<b>站內殘差</b>判斷。η² = 把特徵分成 10 個分位數組（缺值另成一組）後，各組殘差平均的差異佔殘差總變異的比例，已扣除「只因分組就會出現」的部分（ε² 校正，純雜訊時約為 0）；
<b class="good">綠色</b> = 超過參考線（模型已使用的原始特徵中最大值）的 2 倍，代表殘差裡有這個特徵能解釋、而模型還沒學到的訊號，值得進入正式評估。
ρ 為 Spearman 相關（正值 = 特徵越大越高估）。這只是初篩：η² 低不代表一定沒用（可能要和其他特徵交互才有效），η² 高也要經過正式評估確認。</p></div>"""
    gr = ""
    if grid is not None and len(grid):
        g_rows = "".join(
            f"<tr><td class='l'><b>{html.escape(r.feature)}</b></td><td>{r.n_station_pixel_pairs:,}</td>"
            f"<td class='{'good' if r.match_rate >= .99 else 'warn'}'>{r.match_rate * 100:.1f}%</td><td>{r.grid_nan_pct:.1f}%</td>"
            f"<td class='{'warn' if r.grid_outside_station_p1_p99_pct > 10 else ''}'>{r.grid_outside_station_p1_p99_pct:.1f}%</td></tr>"
            for r in grid.itertuples())
        gr = f"""<h2>網格檢查（前 {s['grid_days']} 天）</h2>
<div class="card"><table><thead><tr><th class='l'>特徵</th><th>測站-pixel 配對數</th><th>一致率</th><th>網格缺值</th><th>網格超出測站 1–99 百分位</th></tr></thead><tbody>{g_rows}</tbody></table>
<p class="note">{('不在裁切後陸地網格內、未列入比對的測站：' + '、'.join(map(str, s['grid_excluded_stations'])) + '。') if s.get('grid_excluded_stations') else ''}
第一天沒有「前一天」，所以只讀幾天時 no2_prev1d 的網格缺值會偏高（3 天 ≈ 33%），整季時接近 0。<b>一致率</b>：測站所在 pixel 的網格衍生值與測站資料的衍生值相同（相對誤差 &lt; 0.1%）的比例；兩邊用同一個實作，應接近 100%，
偏低代表測站資料與網格的原始特徵本身不一致。<b>超出範圍</b>：網格上落在測站資料 1–99 百分位以外的比例；
測站多在平地與都市，山區、海邊的值常超出範圍，超過 10%（橘色）時地圖在那些地方等於外插，正式評估時要特別看地圖。</p></div>"""
    return f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>衍生特徵檢查 · {html.escape(s['months_tag'])}</title>
<style>{CSS}</style></head><body><main>
<h1>衍生特徵檢查與快速初篩</h1>
<p class="sub">月份 {html.escape(str(s['months']))} · 測站資料 {s['n_rows']:,} 列 · 登記表 <code>{html.escape(s['registry'])}</code>（版本 {s['registry_version']}）· 產生時間 {s['created']}</p>
<div class="card note"><ul>{gsec}</ul>
<p>所有衍生特徵只在 <code>src/features/derived.py</code> 實作一次，測站資料與全台網格呼叫同一個函式；缺值稽核只看原始特徵，
因此加入任何衍生特徵都不會改變訓練與評估的資料列。</p></div>
{lu_html(s)}
{scr}
<h2>基本統計（測站資料）</h2>
<div class="card"><table><thead><tr><th class='l'>特徵</th><th class='l'>群組</th><th class='l'>說明</th><th>缺值</th><th>P1</th><th>P50</th><th>P99</th><th>ρ target</th><th>η² target</th></tr></thead>
<tbody>{st_rows}</tbody></table></div>
{gr}
<h2>下一步</h2>
<div class="card note"><p>把通過初篩的群組放進正式評估（固定超參數、以測站分組的 K 折 CV、多個 seed 成對比較）；
或直接用在實驗：<code>python run_all_experiments.py --extra "--set data.derived_features=[calendar]"</code>。耗時 {s['elapsed_seconds']:.0f} 秒。</p></div>
</main></body></html>"""


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    reg, ver = load_registry()
    feats_arg = args.features or ",".join((reg.get("groups") or {}).keys())
    sets = [f"data.derived_features=[{feats_arg}]", *args.set]
    cfg = load_config(str(ROOT / "configs" / "exp_cv.yaml"), str(ROOT / "configs" / "base.yaml"), sets)
    months = parse_months(args.months)
    out = Path(args.output_dir).resolve() if args.output_dir else ROOT / "outputs" / "features" / f"{datetime.now():%Y%m%d_%H%M%S}_{months_tag(months)}"
    ensure_dir(out)
    log = setup_logging(out / "build_features.log")
    t0 = time.time()

    df, spec = load_dataset(cfg, months)
    d = cfg["data"]
    target = d["target"]
    feats_reg = reg.get("features") or {}
    log.info("衍生特徵 %d 個：%s", len(spec.derived), spec.derived)

    # 1. 基本統計
    rows = []
    for f in spec.derived:
        v = df[f]
        q = np.nanpercentile(v, [1, 50, 99]) if v.notna().any() else [np.nan] * 3
        rows.append({"feature": f, "group": feats_reg[f].get("group", ""), "desc": feats_reg[f].get("desc", ""),
                     "unit": feats_reg[f].get("unit", ""), "missing_pct": float(v.isna().mean() * 100),
                     "p1": q[0], "p50": q[1], "p99": q[2], "rho_target": spearman(v, df[target]), "eta2_target": eta2(v, df[target])})
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "feature_stats.csv", index=False, encoding="utf-8-sig")

    # 1b. 土地利用圖層順序檢查：第 12–15 層應等於測站資料中已有的 Residential / Business / Industry / Road
    lu_check = []
    prm = spec.derived_params or {}
    if any(f.startswith("lu_") for f in spec.derived) and prm.get("landuse_check"):
        from src.features.derived import sample_static

        st = df.drop_duplicates(d["station_col"])
        for col, layer in prm["landuse_check"].items():
            if col not in st.columns:
                continue
            a = sample_static(prm, int(layer), st[d["lon_col"]].to_numpy(), st[d["lat_col"]].to_numpy())
            b = st[col].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            lu_check.append({"column": col, "layer": int(layer), "n_stations": int(len(st)), "n_compared": int(ok.sum()),
                             "match_rate": float(np.isclose(a[ok], b[ok], rtol=1e-3, atol=1e-7).mean()) if ok.any() else float("nan")})
        log.info("土地利用圖層順序檢查：%s", lu_check)

    # 2. 殘差初篩
    screen, reference = None, {}
    if args.residuals:
        key = df.assign(_dkey=pd.to_datetime(df[d["date_col"]]).dt.strftime("%Y-%m-%d"))
        base_feats = [c for c in spec.feature_cols if c not in spec.derived]
        sc_rows = {f: {"feature": f, "group": feats_reg[f].get("group", "")} for f in spec.derived}
        for src in args.residuals:
            label, r = read_residuals(src, cfg)
            m = key.merge(r, on=[d["station_col"], "_dkey", d["hour_col"]], how="inner")
            log.info("殘差來源 %s：配對 %d 列", label, len(m))
            for f in spec.derived:
                sc_rows[f][f"eta2_{label}"] = eta2(m[f], m["_resid"])
                sc_rows[f][f"rho_{label}"] = spearman(m[f], m["_resid"])
                sc_rows[f][f"eta2w_{label}"] = eta2(m[f], m["_resid_w"])
                sc_rows[f][f"rhow_{label}"] = spearman(m[f], m["_resid_w"])
            reference[label] = {"n_pairs": int(len(m)), "n_stations": int(m[d["station_col"]].nunique())}
            for tag, col in (("", "_resid"), ("w", "_resid_w")):
                ref = {f: eta2(m[f], m[col]) for f in base_feats}
                fmax = max(ref, key=lambda k: -1 if not np.isfinite(ref[k]) else ref[k])
                reference[label][f"feature{tag}"] = fmax
                reference[label][f"eta2{tag}_max"] = float(ref[fmax])
        screen = pd.DataFrame(sc_rows.values())
        first = [c for c in screen.columns if c.startswith("eta2w_")][0]
        screen = screen.sort_values(first, ascending=False)
        screen.to_csv(out / "residual_screen.csv", index=False, encoding="utf-8-sig")

    # 3. 網格檢查
    grid = grid_check(cfg, spec, df, months, args.grid_days, log) if args.grid_days > 0 else None
    if grid is not None:
        grid.to_csv(out / "grid_check.csv", index=False, encoding="utf-8-sig")

    summary = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "months": months, "months_tag": months_tag(months),
               "features": spec.derived, "registry": str(registry_path(cfg)), "registry_version": ver, "n_rows": int(len(df)),
               "residual_sources": args.residuals, "reference": reference, "grid_days": args.grid_days if grid is not None else 0,
               "grid_excluded_stations": getattr(grid_check, "excluded", []), "landuse_check": lu_check,
               "elapsed_seconds": round(time.time() - t0, 1)}
    save_json(summary, out / "summary.json")
    (out / "report.html").write_text(build_html(summary, stats, screen, grid, reg), encoding="utf-8")
    log.info("完成（%.0f 秒）：%s", summary["elapsed_seconds"], out / "report.html")
    print(f"REPORT={out / 'report.html'}")


if __name__ == "__main__":
    main()
