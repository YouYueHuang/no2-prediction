#!/usr/bin/env python
"""【Entry Point】兩個 batch 逐項比較：設定差異、效能（成對）、各站、全台地圖差異。

用途：例如「原設定」vs「加入 SHAP 選定的特徵」，判斷新設定是否值得採用。

比較方式（同一組、同一方法，兩個 batch 都有的資料才比較）：
  * 設定差異：config_used.yaml 逐鍵比對、模型特徵清單差異、最佳超參數
  * 效能：兩邊的 OOF 預測以 (測站, 日期, 小時) 對齊後成對比較
      - ΔRMSE = B − A（負值 = B 較好）
      - 日 block 配對 bootstrap：有放回重抽「日期」，每次用同一批日子算兩邊 RMSE 差 → 95% CI
      - 各站：每站 RMSE 差、改善站數
      - LOSO：4 個留出站逐站列出（這些站從沒參與特徵篩選，是最公正的考驗）
      - CV：temporal 5-fold 的 OOF（評估時間上的泛化）
  * 地圖：兩邊期間平均地圖並排 + 差異圖（B − A，每個 pixel）
  * 判定：CI 不含 0 且多數站方向一致 → 「B 較好 / 較差」；否則「差異不明確」
    注意：兩個 batch 各自跑 Optuna，調參本身的隨機性也包含在差異中。

用法：
    python scripts/compare_batches.py outputs/batch_20261126_084355 outputs/batch_<新> --labels 原設定,新特徵
輸出：<B>/compare_vs_<A>/（report.html、summary.csv、station_deltas.csv、summary.json、diff_*.png）
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_features import CSS  # noqa: E402
from compare_loso import paired_bootstrap  # noqa: E402
from src.config import read_yaml  # noqa: E402
from src.utils import ensure_dir, load_json, save_json  # noqa: E402
from src.visualization.metrics import compute_metrics  # noqa: E402

SEASONS = {"spring": "Spring（03–05）", "summer": "Summer（06–08）"}
MISSING = {"drop": "Without Missing", "keep": "With Missing"}
METHOD_DIRS = {"cv": ("cv", "Temporal 5-Fold CV"), "temporal": ("temporal", "80/20 Temporal"), "loso": ("loso", "LOSO")}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="兩個 batch 逐項比較")
    ap.add_argument("batch_a", help="基準 batch（A）")
    ap.add_argument("batch_b", help="新設定 batch（B）")
    ap.add_argument("--labels", default="A,B", help="兩邊的名稱，逗號分隔，例如 原設定,新特徵")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("-o", "--output-dir", help="預設 <B>/compare_vs_<A 名稱>")
    return ap.parse_args()


# -----------------------------------------------------------------------------
def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


IGNORE = ("paths.", "_meta", "losocv.model_dir", "losocv.params_path")


def config_diff(a: dict, b: dict) -> list[tuple[str, Any, Any]]:
    fa, fb = flatten(a), flatten(b)
    rows = []
    for k in sorted(set(fa) | set(fb)):
        if any(k.startswith(p) for p in IGNORE):
            continue
        va, vb = fa.get(k, "（無）"), fb.get(k, "（無）")
        if str(va) != str(vb):
            rows.append((k, va, vb))
    return rows


def read_pred(edir: Path, method: str, cfg: dict) -> pd.DataFrame | None:
    p = edir / "reports" / "test_predictions.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p)
    d = cfg["data"]
    col = "pred_oof" if method == "loso" and "pred_oof" in r.columns else "NO2_pred"
    if col not in r.columns:
        return None
    r["_dkey"] = r[d["date_col"]].astype(str).str[:10]
    return r[[d["station_col"], "_dkey", d["hour_col"], d["target"], col]].rename(columns={col: "_p"})


def station_names(df: pd.DataFrame, cfg: dict) -> dict:
    return {}


def _png(fig: Any) -> str:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def diff_map(ma: Path, mb: Path, cfg: dict, title: str, labels: tuple[str, str]) -> tuple[str | None, dict]:
    """期間平均地圖 B − A（每個 pixel）。"""
    pa, pb = ma / "period_mean_by_pixel.csv", mb / "period_mean_by_pixel.csv"
    if not (pa.exists() and pb.exists()):
        return None, {}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.visualization import plots

    d = cfg["data"]
    lon, lat = d.get("lon_col", "Lon"), d.get("lat_col", "Lat")
    a, b = pd.read_csv(pa), pd.read_csv(pb)
    for x in (a, b):
        x["_k"] = x[lon].round(4).astype(str) + "_" + x[lat].round(4).astype(str)
    m = a.merge(b, on="_k", suffixes=("_a", "_b"))
    if m.empty:
        return None, {}
    m["diff"] = m["NO2_pred_b"] - m["NO2_pred_a"]
    lim = max(float(np.nanpercentile(np.abs(m["diff"]), 99)), 0.05)  # 兩邊幾乎相同時避免色階縮到 1e-15
    plt.rcParams.update({"font.sans-serif": ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(5.2, 6.4))
    sc = ax.scatter(m[f"{lon}_a"], m[f"{lat}_a"], c=m["diff"], cmap="RdBu_r", vmin=-lim, vmax=lim, s=7, marker="s", linewidths=0)
    shp = (cfg.get("paths") or {}).get("county_shapefile")
    try:
        sp = Path(shp) if shp and Path(shp).is_absolute() else ROOT / str(shp)
        for ring in plots.read_shapefile_rings(sp):
            ax.plot(ring[:, 0], ring[:, 1], color="#333", lw=0.4)
    except Exception:  # noqa: BLE001
        pass
    ax.set_xlim(m[f"{lon}_a"].min() - 0.05, m[f"{lon}_a"].max() + 0.05)
    ax.set_ylim(m[f"{lat}_a"].min() - 0.05, m[f"{lat}_a"].max() + 0.05)
    ax.set_aspect("equal")
    ax.set_title(f"{title}\n{labels[1]} − {labels[0]}（期間平均，ppb）", fontsize=10)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, extend="both")
    cb.set_label("ΔNO₂ (ppb)：紅 = B 較高，藍 = B 較低")
    stats = {"n_pixels": int(len(m)), "mean_diff": float(m["diff"].mean()), "p1": float(m["diff"].quantile(.01)),
             "p99": float(m["diff"].quantile(.99)), "abs_p95": float(m["diff"].abs().quantile(.95)),
             "mean_a": float(m["NO2_pred_a"].mean()), "mean_b": float(m["NO2_pred_b"].mean())}
    return _png(fig), stats


def compare_method(ea: Path, eb: Path, method: str, cfg: dict, n_boot: int) -> dict | None:
    d = cfg["data"]
    sc, tgt = d["station_col"], d["target"]
    pa, pb = read_pred(ea, method, cfg), read_pred(eb, method, cfg)
    if pa is None or pb is None:
        return None
    keys = [sc, "_dkey", d["hour_col"]]
    m = pa.merge(pb[keys + ["_p"]], on=keys, suffixes=("_a", "_b"))
    m = m[m[tgt].notna() & m["_p_a"].notna() & m["_p_b"].notna()]
    if m.empty:
        return None
    y, a, b = m[tgt].to_numpy(float), m["_p_a"].to_numpy(float), m["_p_b"].to_numpy(float)
    ma, mb = compute_metrics(y, a), compute_metrics(y, b)
    boot = paired_bootstrap(y, a, b, m["_dkey"].to_numpy(), n_boot, 0)
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    st = []
    names = {}
    raw = pd.read_csv(ea / "reports" / "test_predictions.csv", usecols=lambda c: c in (sc, "sitename"))
    if "sitename" in raw.columns:
        names = dict(zip(raw[sc], raw["sitename"]))
    for s, g in m.groupby(sc):
        ra = float(np.sqrt(np.mean((g["_p_a"] - g[tgt]) ** 2)))
        rb = float(np.sqrt(np.mean((g["_p_b"] - g[tgt]) ** 2)))
        row = {"station": s, "name": names.get(s, ""), "n": int(len(g)), "rmse_a": ra, "rmse_b": rb, "delta": rb - ra,
               "md_a": float((g["_p_a"] - g[tgt]).mean()), "md_b": float((g["_p_b"] - g[tgt]).mean())}
        if method == "loso" and len(m[sc].unique()) <= 10:
            bs = paired_bootstrap(g[tgt].to_numpy(float), g["_p_a"].to_numpy(float), g["_p_b"].to_numpy(float),
                                  g["_dkey"].to_numpy(), n_boot, int(s) if str(s).isdigit() else 1)
            row["ci_lo"], row["ci_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        st.append(row)
    st = pd.DataFrame(st)
    n_imp = int((st["delta"] < 0).sum())
    dlt = mb["RMSE"] - ma["RMSE"]
    ci_ex0 = ci[0] > 0 or ci[1] < 0
    frac = n_imp / len(st) if len(st) else 0
    if ci_ex0 and dlt < 0 and frac >= 0.6:
        verdict, color = "B 較好", "#2f9e44"
    elif ci_ex0 and dlt > 0 and frac <= 0.4:
        verdict, color = "B 較差", "#c92a2a"
    elif ci_ex0:
        verdict, color = ("B 整體較好，但各站不一致" if dlt < 0 else "B 整體較差，但各站不一致"), "#f59f00"
    else:
        verdict, color = "差異不明確（CI 含 0）", "#868e96"
    return {"metrics_a": ma, "metrics_b": mb, "delta_rmse": float(dlt), "ci": ci, "n_rows": int(len(m)),
            "n_days": int(m["_dkey"].nunique()), "stations": st, "n_improved": n_imp, "n_stations": int(len(st)),
            "verdict": verdict, "color": color}


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    A, B = Path(args.batch_a).resolve(), Path(args.batch_b).resolve()
    la, lb = (args.labels.split(",") + ["A", "B"])[:2]
    out = Path(args.output_dir).resolve() if args.output_dir else B / f"compare_vs_{A.name}"
    ensure_dir(out)
    rows, details, cfg_diffs = [], [], {}
    for season in SEASONS:
        for miss in MISSING:
            g = f"{season}_{miss}"
            if not ((A / g).exists() and (B / g).exists()):
                continue
            for mkey, (mdir, mlabel) in METHOD_DIRS.items():
                ea, eb = A / g / mdir, B / g / mdir
                if not (ea.exists() and eb.exists()):
                    continue
                cfg_a, cfg_b = read_yaml(ea / "config_used.yaml"), read_yaml(eb / "config_used.yaml")
                cfg_diffs.setdefault(mkey, config_diff(cfg_a, cfg_b))
                r = compare_method(ea, eb, mkey, cfg_b, args.bootstrap)
                if r is None:
                    continue
                fa = (load_json(ea / "model" / "model_meta.json") if (ea / "model" / "model_meta.json").exists() else {}).get("feature_cols", [])
                fb = (load_json(eb / "model" / "model_meta.json") if (eb / "model" / "model_meta.json").exists() else {}).get("feature_cols", [])
                pa = (load_json(ea / "best_params.json") if (ea / "best_params.json").exists() else {}).get("params", {})
                pb = (load_json(eb / "best_params.json") if (eb / "best_params.json").exists() else {}).get("params", {})
                na = (load_json(A / g / f"map_{mdir}" / "map_summary.json") if (A / g / f"map_{mdir}" / "map_summary.json").exists() else {}).get("n_models")
                nbm = (load_json(B / g / f"map_{mdir}" / "map_summary.json") if (B / g / f"map_{mdir}" / "map_summary.json").exists() else {}).get("n_models")
                map_png, map_stats = diff_map(A / g / f"map_{mdir}", B / g / f"map_{mdir}", cfg_b,
                                              f"{SEASONS[season]} · {MISSING[miss]} · {mlabel}", (la, lb))
                if map_png:
                    (out / f"diff_{g}_{mkey}.png").write_bytes(base64.b64decode(map_png.split(",", 1)[1]))
                r.update({"group": g, "season": season, "missing": miss, "method": mkey, "method_label": mlabel,
                          "feats_added": [c for c in fb if c not in fa], "feats_removed": [c for c in fa if c not in fb],
                          "n_feats_a": len(fa), "n_feats_b": len(fb), "params_a": pa, "params_b": pb,
                          "map_png": map_png, "map_stats": map_stats, "map_models": (na, nbm),
                          "maps": [str(A / g / f"map_{mdir}" / "map_period_mean.png"), str(B / g / f"map_{mdir}" / "map_period_mean.png")]})
                details.append(r)
                rows.append({"group": g, "method": mkey, "rmse_a": r["metrics_a"]["RMSE"], "rmse_b": r["metrics_b"]["RMSE"],
                             "delta_rmse": r["delta_rmse"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1],
                             "r_a": r["metrics_a"]["r"], "r_b": r["metrics_b"]["r"], "md_a": r["metrics_a"]["MD"], "md_b": r["metrics_b"]["MD"],
                             "n_improved": r["n_improved"], "n_stations": r["n_stations"], "verdict": r["verdict"]})
    if not details:
        sys.exit("兩個 batch 沒有可比較的組別 / 方法（需要相同的 <season>_<missing>/<cv|loso>/reports/test_predictions.csv）")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pd.concat([r["stations"].assign(group=r["group"], method=r["method"]) for r in details]).to_csv(
        out / "station_deltas.csv", index=False, encoding="utf-8-sig")
    save_json({"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "batch_a": str(A), "batch_b": str(B), "labels": [la, lb],
               "summary": rows, "config_diff": {k: [list(map(str, x)) for x in v] for k, v in cfg_diffs.items()}}, out / "summary.json")
    (out / "report.html").write_text(build_html(A, B, la, lb, details, cfg_diffs), encoding="utf-8")
    print(f"REPORT={out / 'report.html'}")


# -----------------------------------------------------------------------------
def _img(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "<div class='note'>（無地圖）</div>"
    return f"<img style='width:100%;border-radius:8px' src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'>"


def build_html(A: Path, B: Path, la: str, lb: str, details: list[dict], cfg_diffs: dict) -> str:
    ea, eb = html.escape(la), html.escape(lb)
    # 總表
    trs = ""
    for r in details:
        trs += (f"<tr><td class='l'>{SEASONS[r['season']]}<br><small>{MISSING[r['missing']]}</small></td><td class='l'>{html.escape(r['method_label'])}</td>"
                f"<td>{r['metrics_a']['RMSE']:.3f}</td><td>{r['metrics_b']['RMSE']:.3f}</td>"
                f"<td class='{'good' if r['delta_rmse'] < 0 else 'warn'}'>{r['delta_rmse']:+.3f}</td>"
                f"<td>{r['ci'][0]:+.3f} ~ {r['ci'][1]:+.3f}</td><td>{r['metrics_a']['r']:.3f} → {r['metrics_b']['r']:.3f}</td>"
                f"<td>{r['metrics_a']['MD']:+.2f} → {r['metrics_b']['MD']:+.2f}</td><td>{r['n_improved']}/{r['n_stations']}</td>"
                f"<td class='l'><span class='grp' style='background:{r['color']};color:#fff'>{html.escape(r['verdict'])}</span></td></tr>")
    nb = sum(r["verdict"] == "B 較好" for r in details)
    nw = sum(r["verdict"] == "B 較差" for r in details)
    loso = [r for r in details if r["method"] == "loso"]
    lo_imp = sum(int((r["stations"]["delta"] < 0).sum()) for r in loso)
    lo_n = sum(len(r["stations"]) for r in loso)
    concl = (f"{len(details)} 個比較中，{lb} 明確較好 {nb} 個、明確較差 {nw} 個、其餘差異不明確或各站不一致。"
             + (f" LOSO 留出站（從沒參與特徵篩選）逐站計：{lo_imp}/{lo_n} 站-組合 {lb} 的 RMSE 較低。" if lo_n else ""))
    # 設定差異
    cd = ""
    for mkey, rows in cfg_diffs.items():
        body = "".join(f"<tr><td class='l'><code>{html.escape(k)}</code></td><td class='l'>{html.escape(str(va))}</td><td class='l'>{html.escape(str(vb))}</td></tr>"
                       for k, va, vb in rows) or "<tr><td colspan=3>設定相同</td></tr>"
        cd += f"<h3 style='font-size:14px;margin:14px 0 6px'>{html.escape(METHOD_DIRS[mkey][1])}</h3><table><thead><tr><th class='l'>設定</th><th class='l'>{ea}</th><th class='l'>{eb}</th></tr></thead><tbody>{body}</tbody></table>"
    f0 = details[0]
    feat = (f"<p class='note'>模型特徵 {f0['n_feats_a']} → {f0['n_feats_b']} 個。新增：{html.escape('、'.join(f0['feats_added']) or '無')}；"
            f"移除：{html.escape('、'.join(f0['feats_removed']) or '無')}。</p>")
    # 各組細節
    sec = ""
    for r in details:
        st = r["stations"].sort_values("delta")
        if r["method"] == "loso":
            srow = "".join(f"<tr><td class='l'>{s.station} {html.escape(str(s.name))}</td><td>{s.n}</td><td>{s.rmse_a:.3f}</td><td>{s.rmse_b:.3f}</td>"
                           f"<td class='{'good' if s.delta < 0 else 'warn'}'>{s.delta:+.3f}</td>"
                           f"<td>{getattr(s, 'ci_lo', float('nan')):+.3f} ~ {getattr(s, 'ci_hi', float('nan')):+.3f}</td>"
                           f"<td>{s.md_a:+.2f} → {s.md_b:+.2f}</td></tr>" for s in st.itertuples())
            stab = (f"<table><thead><tr><th class='l'>留出站</th><th>N</th><th>RMSE {ea}</th><th>RMSE {eb}</th><th>Δ</th><th>95% CI（日 bootstrap）</th>"
                    f"<th>MD</th></tr></thead><tbody>{srow}</tbody></table>")
        else:
            q = st["delta"].quantile([.1, .5, .9])
            stab = (f"<p class='note'>{r['n_stations']} 站中 {r['n_improved']} 站 RMSE 下降；各站 Δ 的 10 / 50 / 90 百分位："
                    f"{q.iloc[0]:+.3f} / {q.iloc[1]:+.3f} / {q.iloc[2]:+.3f} ppb。改善最多：{html.escape('、'.join(map(str, st.station.head(3))))}；"
                    f"變差最多：{html.escape('、'.join(map(str, st.station.tail(3))))}（詳見 station_deltas.csv）。</p>")
        ms = r["map_stats"]
        mtxt = (f"全台 {ms['n_pixels']:,} 個 pixel：平均 {ms['mean_a']:.2f} → {ms['mean_b']:.2f} ppb；差異 1–99 百分位 {ms['p1']:+.2f} ~ {ms['p99']:+.2f}，"
                f"|Δ| 的 95 百分位 {ms['abs_p95']:.2f} ppb。差異圖若出現格子狀、沿縣界或土地利用邊界的紋理，代表新特徵在地圖上造成假結構。") if ms else "（缺地圖資料）"
        nm = r.get("map_models") or (None, None)
        if nm[0] and nm[1] and nm[0] != nm[1]:
            mtxt += f" 注意：{ea} 的地圖是 {nm[0]} 個模型平均、{eb} 是 {nm[1]} 個模型，差異也包含地圖產生方式的不同。"
        pdiff = [k for k in sorted(set(r["params_a"]) | set(r["params_b"])) if str(r["params_a"].get(k)) != str(r["params_b"].get(k))
                 and k not in ("early_stopping_rounds",)]
        ptab = "".join(f"<tr><td class='l'>{html.escape(k)}</td><td>{html.escape(str(r['params_a'].get(k)))[:10]}</td><td>{html.escape(str(r['params_b'].get(k)))[:10]}</td></tr>" for k in pdiff)
        sec += f"""<h2>{SEASONS[r['season']]} · {MISSING[r['missing']]} · {html.escape(r['method_label'])}
<span class='grp' style='background:{r['color']};color:#fff;margin-left:8px'>{html.escape(r['verdict'])}</span></h2>
<div class="card"><p class="note" style="margin-top:0">成對比較 {r['n_rows']:,} 筆（{r['n_days']} 天）：RMSE {r['metrics_a']['RMSE']:.3f} → {r['metrics_b']['RMSE']:.3f}（{r['delta_rmse']:+.3f}，95% CI {r['ci'][0]:+.3f} ~ {r['ci'][1]:+.3f}）；
r {r['metrics_a']['r']:.3f} → {r['metrics_b']['r']:.3f}；R² {r['metrics_a']['R2']:.3f} → {r['metrics_b']['R2']:.3f}；MD {r['metrics_a']['MD']:+.2f} → {r['metrics_b']['MD']:+.2f}。</p>
{stab}
<div style="display:grid;grid-template-columns:1fr 1fr 0.9fr;gap:12px;margin-top:12px">
<div><div class="note"><b>{ea}</b></div>{_img(r['maps'][0])}</div><div><div class="note"><b>{eb}</b></div>{_img(r['maps'][1])}</div>
<div><div class="note"><b>差異</b></div>{f"<img style='width:100%' src='{r['map_png']}'>" if r['map_png'] else ''}</div></div>
<p class="note">{mtxt}</p>
<details><summary class="note">最佳超參數差異（{len(pdiff)} 項）</summary><table><thead><tr><th class='l'>參數</th><th>{ea}</th><th>{eb}</th></tr></thead><tbody>{ptab}</tbody></table></details></div>"""
    return f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>Batch 比較 · {ea} vs {eb}</title>
<style>{CSS}</style></head><body><main>
<h1>Batch 比較：{ea} vs {eb}</h1>
<p class="sub">A（{ea}）<code>{html.escape(str(A))}</code><br>B（{eb}）<code>{html.escape(str(B))}</code> · 產生時間 {datetime.now():%Y-%m-%d %H:%M}</p>
<div class="card note"><p><b>結論：</b>{concl}</p>
<p>判定：日 block 配對 bootstrap 的 95% CI 不含 0，且至少 60% 的站同方向 → 明確較好 / 較差。兩個 batch 各自跑 Optuna，
調參本身的隨機性也算在差異裡，所以差異需要明顯才可信。LOSO 的 4 個留出站從沒參與特徵篩選，是採用與否最重要的依據。</p></div>

<h2>總表（OOF RMSE，ppb）</h2>
<div class="card"><table><thead><tr><th class='l'>組別</th><th class='l'>方法</th><th>{ea}</th><th>{eb}</th><th>Δ（B − A）</th><th>95% CI</th><th>r</th><th>MD</th><th>改善站數</th><th class='l'>判定</th></tr></thead>
<tbody>{trs}</tbody></table></div>

<h2>設定差異</h2>
<div class="card">{feat}{cd}</div>
{sec}
</main></body></html>"""


if __name__ == "__main__":
    main()
