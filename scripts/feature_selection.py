#!/usr/bin/env python
"""【Entry Point】全部候選特徵一起訓練 → 以 SHAP 決定保留 / 剃除 → 驗證剃除後效能沒有變差。

評估設計（依「特徵篩選」的做法，不重跑 8 組實驗）：
  * 資料：batch 內某組 LOSO 實驗的設定（月份、缺值處理），**排除 4 個 LOSO 留出站**（保留作最終確認用）
  * 切分：其餘測站「以測站分組」的 K 折 CV（每折留出一組測站 → 評估跨站泛化），重複 R 次不同分組 / seed
  * 超參數：固定為同組 LOSO 的 Optuna 結果（篩特徵時不調參，避免分不清改善來自特徵還是調參）
  * 三個比較臂（同一組分組與 seed，成對比較）：
      baseline = 原本 21 個特徵；full = 原本 + 全部候選；reduced = 依 SHAP 規則保留的特徵
  * SHAP：full 模型對「沒看過的那組測站」計算 TreeSHAP，取 mean|SHAP| 佔總和的比例（share）

保留 / 剃除規則（SHAP 排序 + 逐級 CV 驗證，兩季一起判斷）：
  1. sin / cos 成對視為一個單位；單位的 share = 兩者相加
  2. 冗餘：依 SHAP 由高到低，和「已保留」單位直接 |Spearman ρ| ≥ --corr 者（不經由第三者連鎖）
  3. 逐級剃除低貢獻：share < 0.25% → < 0.5% → < 1%（--levels），每級重跑同樣的 CV，取最深一個被接受的層級
  4. 冗餘特徵依 SHAP 由低到高逐一試剃，每一步都驗證
  接受條件：每一季相對 full 的成對 RMSE 差平均 ≤ 容許波動（只換分組 / seed 時的 sd）
  被剃除的原始特徵以 data.exclude_features 排除（仍會讀入、可當衍生特徵的輸入）

用法：
    python scripts/feature_selection.py outputs/batch_20261126_084355
    python scripts/feature_selection.py outputs/batch_... --groups summer_drop --seeds 2 --features calendar,landuse

輸出：outputs/feature_selection/<時間>_<batch>/（report.html、shap_share.csv、decisions.csv、levels.csv、runs.csv、summary.json）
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_features import CSS  # noqa: E402
from src.config import read_yaml  # noqa: E402
from src.data.preprocessing import audit_and_filter_training, load_dataset, parse_months  # noqa: E402
from src.data.splits import parse_stations, station_group_kfold  # noqa: E402
from src.features.derived import load_registry  # noqa: E402
from src.models.predictor import make_dmatrix, predict_booster  # noqa: E402
from src.models.trainer import train_xgb  # noqa: E402
from src.utils import environment_info, ensure_dir, load_json, log_environment, save_json, setup_logging  # noqa: E402
from src.visualization.metrics import compute_metrics  # noqa: E402

GROUP_COLORS = {"原始": "#868e96", "calendar": "#4C6EF5", "met_derived": "#12B886", "sat_gap": "#F59F00", "landuse": "#AE3EC9"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="全部候選特徵訓練 + SHAP 篩選 + 驗證")
    ap.add_argument("batch", help="batch 資料夾（讀各組 loso/config_used.yaml 與 best_params.json）")
    ap.add_argument("--groups", default="spring_drop,summer_drop", help="batch 內的組別，逗號分隔（預設兩季 Without Missing）")
    ap.add_argument("--features", default="calendar,met_derived,sat_gap,landuse", help="候選衍生特徵（群組或名稱）")
    ap.add_argument("--folds", type=int, default=5, help="以測站分組的折數（預設 5）")
    ap.add_argument("--seeds", type=int, default=3, help="重複次數：每次換一組測站分組與 XGBoost seed（預設 3）")
    ap.add_argument("--shap-samples", type=int, default=3000, help="每折計算 SHAP 的樣本數（預設 3000）")
    ap.add_argument("--levels", default="0.0025,0.005,0.01",
                    help="逐級剃除的 SHAP share 門檻（逗號分隔，預設 0.25%%、0.5%%、1%%）；每級都以 CV 驗證")
    ap.add_argument("--share", type=float, default=0.01, help="穩定度統計用的門檻（預設 0.01）")
    ap.add_argument("--tol", default="auto", help="可接受的 RMSE 變差（相對 full）；auto = 只換分組 / seed 時的 sd")
    ap.add_argument("--corr", type=float, default=0.9, help="視為冗餘的 |Spearman ρ| 門檻（預設 0.9）")
    ap.add_argument("--output-dir")
    return ap.parse_args()


# -----------------------------------------------------------------------------
def corr_clusters(X: pd.DataFrame, thr: float) -> tuple[list[list[str]], pd.DataFrame]:
    """|Spearman ρ| 矩陣（決策只用 ρ；分群結果僅供參考）。"""
    rho = X.rank().corr().abs()
    cols = list(X.columns)
    parent = {c: c for c in cols}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = rho.loc[a, b]
            if np.isfinite(r) and r >= thr:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for c in cols:
        groups.setdefault(find(c), []).append(c)
    return [g for g in groups.values()], rho


def run_group(group: str, batch: Path, args: argparse.Namespace, log: Any) -> dict:
    ldir = batch / group / "loso"
    cfg = read_yaml(ldir / "config_used.yaml")
    cfg["data"]["derived_features"] = [x.strip() for x in args.features.split(",") if x.strip()]
    cfg["data"]["exclude_features"] = []
    months = parse_months(cfg["data"]["months"])
    d = cfg["data"]
    sc, target = d["station_col"], d["target"]
    seed0 = int(cfg["project"]["seed"])
    mape_min = float((cfg.get("metrics") or {}).get("mape_min_true", 0.0))
    lockbox = parse_stations((cfg.get("losocv") or {}).get("stations"))
    bp = ldir / "best_params.json"
    params = dict(cfg["model"])
    psrc = "configs/base.yaml:model"
    if bp.exists():
        params.update(load_json(bp)["params"])
        psrc = str(bp)
    params["early_stopping_rounds"] = 0

    df, spec = load_dataset(cfg, months)
    kept, _ = audit_and_filter_training(df, spec.feature_cols, cfg, None, tag="selection", verbose=False)
    data = kept[~kept[sc].isin(lockbox)].reset_index(drop=True)
    full = list(spec.feature_cols)
    base = [c for c in full if c not in spec.derived]
    log.info("[%s] 月份 %s｜排除留出站 %s 後 %d 站、%d 列｜特徵 baseline %d / full %d｜超參數 %s",
             group, months, lockbox, data[sc].nunique(), len(data), len(base), len(full), psrc)

    y = data[target].to_numpy(float)
    splits = []
    for r in range(args.seeds):
        groups = station_group_kfold(data[sc].unique(), args.folds, seed0 + 100 * r)
        splits.append((seed0 + r, [data[sc].isin(g).to_numpy() for g in groups]))

    def cv(cols: list[str], with_shap: bool = False) -> tuple[list[float], np.ndarray | None, list[np.ndarray]]:
        rmses, shap_sum, shap_n, per = [], np.zeros(len(cols)), 0, []
        for seed, masks in splits:
            oof = np.full(len(data), np.nan)
            for k, te in enumerate(masks):
                tr = ~te
                res = train_xgb(params, data.loc[tr, cols], y[tr], None, None, 0, seed, verbose_every=0)
                oof[te] = predict_booster(res.booster, data.loc[te, cols], res.best_iteration)
                if with_shap:
                    idx = np.flatnonzero(te)
                    if len(idx) > args.shap_samples:
                        idx = np.random.default_rng(seed * 31 + k).choice(idx, args.shap_samples, replace=False)
                    contrib = res.booster.predict(make_dmatrix(data.loc[idx, cols]), pred_contribs=True,
                                                  iteration_range=(0, res.best_iteration + 1))[:, :-1]
                    a = np.abs(contrib).mean(axis=0)
                    per.append(a / a.sum() if a.sum() > 0 else a)
                    shap_sum += np.abs(contrib).sum(axis=0)
                    shap_n += len(idx)
            rmses.append(compute_metrics(y, oof, mape_min)["RMSE"])
        return rmses, (shap_sum / max(shap_n, 1) if with_shap else None), per

    t0 = time.time()
    r_base, _, _ = cv(base)
    log.info("[%s] baseline OOF RMSE %s（%.0f 秒）", group, np.round(r_base, 4).tolist(), time.time() - t0)
    r_full, shap_abs, per = cv(full, with_shap=True)
    log.info("[%s] full     OOF RMSE %s", group, np.round(r_full, 4).tolist())
    share = shap_abs / shap_abs.sum()
    per_arr = np.vstack(per)
    sample = data[full].sample(min(len(data), 20000), random_state=seed0)
    clusters, rho = corr_clusters(sample, args.corr)
    return {"group": group, "months": months, "lockbox": lockbox, "n_stations": int(data[sc].nunique()), "n_rows": len(data),
            "params_source": psrc, "params": params, "base": base, "full": full, "derived": spec.derived,
            "share": dict(zip(full, share.tolist())), "stability": dict(zip(full, (per_arr >= args.share).mean(axis=0).tolist())),
            "rmse": {"baseline": r_base, "full": r_full}, "clusters": clusters, "rho": rho, "cv": cv, "cfg": cfg}


PAIRS = (("Hr_sin", "Hr_cos"), ("DOY_sin", "DOY_cos"), ("dow_sin", "dow_cos"))


def units_of(full: list[str]) -> list[tuple[str, ...]]:
    """sin/cos 成對視為一個單位（一起留或一起剃）。"""
    paired = {c for p in PAIRS for c in p if all(x in full for x in p)}
    units = [p for p in PAIRS if all(x in full for x in p)]
    return units + [(c,) for c in full if c not in paired]


def decide(results: list[dict], args: argparse.Namespace, reg: dict) -> tuple[pd.DataFrame, list[dict]]:
    """回傳每個特徵的 SHAP / 冗餘資訊，以及每個單位（sin/cos 成對）的摘要。"""
    full = results[0]["full"]
    groups = [r["group"] for r in results]
    sh = pd.DataFrame({r["group"]: pd.Series(r["share"]) for r in results}).reindex(full)
    feats_reg = reg.get("features") or {}
    units = units_of(full)
    ush = pd.DataFrame([{g: float(sh.loc[list(u), g].sum()) for g in groups} for u in units], index=[" + ".join(u) for u in units])
    umax, umean = ush.max(axis=1), ush.mean(axis=1)

    def rho(a: tuple[str, ...], b: tuple[str, ...]) -> float:
        return max(float(r["rho"].loc[x, y]) for r in results for x in a for y in b)

    # 貪婪去冗餘：依 SHAP 由高到低，和「已保留」的單位直接 |ρ| ≥ 門檻才算冗餘（不經由第三者連鎖）
    order = sorted(range(len(units)), key=lambda i: -umean.iloc[i])
    kept_u: list[int] = []
    red_of: dict[int, tuple[int, float]] = {}
    for i in order:
        hit = [(j, rho(units[i], units[j])) for j in kept_u]
        hit = [h for h in hit if np.isfinite(h[1]) and h[1] >= args.corr]
        if hit:
            red_of[i] = max(hit, key=lambda h: h[1])
        else:
            kept_u.append(i)
    rows = []
    for i, u in enumerate(units):
        for c in u:
            row = {"feature": c, "unit": " + ".join(u), "group": feats_reg.get(c, {}).get("group", "原始"),
                   "unit_max_share": float(umax.iloc[i]), "unit_mean_share": float(umean.iloc[i]),
                   "redundant_of": " + ".join(units[red_of[i][0]]) if i in red_of else "",
                   "redundant_rho": red_of[i][1] if i in red_of else np.nan,
                   **{f"share_{g}": float(sh.loc[c, g]) for g in groups},
                   **{f"stability_{g}": float(r["stability"][c]) for g, r in zip(groups, results)}}
            rows.append(row)
    dec = pd.DataFrame(rows).sort_values("unit_mean_share", ascending=False).reset_index(drop=True)
    info = [{"members": set(u), "name": " + ".join(u), "max_share": float(umax.iloc[i]), "mean_share": float(umean.iloc[i]),
             "redundant": i in red_of} for i, u in enumerate(units)]
    return dec, info


# -----------------------------------------------------------------------------
def build_html(s: dict, dec: pd.DataFrame, results: list[dict], reg: dict, levels: list[dict]) -> str:
    groups = [r["group"] for r in results]
    chosen = s["chosen_level"]
    # 效能表
    rt = ""
    for r in results:
        b, f, rd = (np.array(r["rmse"][k]) for k in ("baseline", "full", "reduced"))

        def cellv(v: np.ndarray, ref: np.ndarray | None = None) -> str:
            t = f"{v.mean():.4f}"
            if ref is not None:
                dd = v - ref
                cls = "good" if (dd < 0).all() else ("warn" if (dd > 0).all() else "")
                t += f" <span class='{cls}'>（{dd.mean():+.4f}，{int((dd < 0).sum())}/{len(dd)} 次較好）</span>"
            return f"<td>{t}</td>"
        rt += (f"<tr><td class='l'><b>{html.escape(r['group'])}</b><br><small>{r['n_stations']} 站、{r['n_rows']:,} 列</small></td>"
               f"{cellv(b)}{cellv(f, b)}{cellv(rd, b)}{cellv(rd, f)}<td>{s['tolerance'][r['group']]:.4f}</td></tr>")
    nk = len(s["keep"])
    # 逐級表
    lrow = ""
    for lv in levels:
        mark = "★ 最終" if lv["level"] == chosen else ("✓ 接受" if lv["accepted"] else "✗ 變差，不採用")
        cls = "good" if lv["level"] == chosen else ("" if lv["accepted"] else "warn")
        cells = "".join(f"<td>{np.mean(lv['rmse'][g]):.4f}<br><small>vs full {lv['delta_vs_full'][g]:+.4f} · vs baseline {lv['delta_vs_base'][g]:+.4f}</small></td>"
                        for g in groups)
        lrow += f"<tr><td class='l'><b>{lv['level']}</b> {html.escape(lv['name'])}</td><td>{lv['n_features']}</td>{cells}<td class='{cls}'>{mark}</td></tr>"
    lhead = "".join(f"<th>{html.escape(g)}<br>OOF RMSE</th>" for g in groups)
    # SHAP / 決策表
    mx = max(float(dec[[f"share_{g}" for g in groups]].to_numpy().max()), 1e-9)
    chip = {"保留": "#2f9e44", "保留（剃除會變差）": "#1c7ed6", "剃除（冗餘）": "#e8590c", "剃除（低貢獻）": "#868e96"}
    srows = ""
    for r in dec.to_dict(orient="records"):
        col = GROUP_COLORS.get(r["group"], "#868e96")
        bars = "".join(f"<td><span class='bar' style='width:{r[f'share_{g}'] / mx * 140:.0f}px;background:{col}'></span>{r[f'share_{g}'] * 100:.2f}%"
                       f"<br><small>穩定度 {r[f'stability_{g}'] * 100:.0f}%</small></td>" for g in groups)
        desc = (reg.get("features") or {}).get(r["feature"], {}).get("desc", "")
        srows += (f"<tr><td class='l'><b>{html.escape(r['feature'])}</b>" + (f" <small>（與 {html.escape(r['unit'])} 成對）</small>" if "+" in r["unit"] else "")
                  + (f"<br><small style='color:#6b7280'>{html.escape(desc)}</small>" if desc else "")
                  + f"</td><td class='l'><span class='grp' style='background:{col}22;color:{col}'>{html.escape(r['group'])}</span></td>{bars}"
                  f"<td class='l'><span class='grp' style='background:{chip[r['status']]};color:#fff'>{r['status']}</span></td>"
                  f"<td class='l desc'>{html.escape(r['reason'])}</td></tr>")
    head = "".join(f"<th>SHAP share<br>{html.escape(g)}</th>" for g in groups)
    red = dec[dec.redundant_of != ""]
    crow = "".join(f"<tr><td class='l'><b>{html.escape(r.feature)}</b></td><td class='l'>{html.escape(r.redundant_of)}</td><td>{r.redundant_rho:.2f}</td>"
                   f"<td class='l'>{html.escape(r.status)}</td></tr>" for r in red.itertuples())
    leg = "".join(f"<span class='grp' style='background:{c}22;color:{c};margin-right:6px'>{html.escape(k)}</span>" for k, c in GROUP_COLORS.items())
    return f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>特徵篩選 · {html.escape(s['batch_name'])}</title>
<style>{CSS}</style></head><body><main>
<h1>特徵篩選：全部候選一起訓練 → SHAP 排序 → 逐級剃除並驗證</h1>
<p class="sub">batch <code>{html.escape(s['batch'])}</code> · 組別 {html.escape(', '.join(groups))} · 候選 {html.escape(s['features'])} · 產生時間 {s['created']}<br>
以測站分組 {s['folds']} 折 CV × {s['seeds']} 次（每次換分組與 seed），排除 LOSO 留出站 {html.escape(str(results[0]['lockbox']))}；超參數固定為各組 LOSO 的 Optuna 結果。</p>

<div class="card note"><p><b>結論：</b>{s['conclusion']}</p></div>

<h2>效能（以測站分組 CV 的 OOF RMSE）</h2>
<div class="card"><table><thead><tr><th class='l'>組別</th><th>baseline（{len(results[0]['base'])} 個）</th><th>full（{len(results[0]['full'])} 個）vs baseline</th>
<th>選定組（{nk} 個）vs baseline</th><th>選定組 vs full</th><th>容許波動</th></tr></thead><tbody>{rt}</tbody></table>
<p class="note">括號內為成對差的平均（同一組分組與 seed），負值 = 較好；綠色 = 每次都較好，橘色 = 每次都較差。
「容許波動」= 只換分組與 seed 時 RMSE 的標準差；剃除特徵後相對 full 變差不超過它才接受。</p></div>

<h2>逐步剃除與驗證</h2>
<div class="card"><table><thead><tr><th class='l'>步驟</th><th>特徵數</th>{lhead}<th>判定</th></tr></thead><tbody>{lrow}</tbody></table>
<p class="note">① 依 SHAP share 門檻逐級剃除低貢獻特徵（sin / cos 成對一起處理），取最深一個被接受的層級；
② 再把和更重要特徵高度相關（|ρ| ≥ {s['corr']}）的冗餘特徵依 SHAP 由低到高<b>逐一</b>試剃。每一步都重跑同樣的 CV，
相對 full 變差不超過容許波動才採用。高度相關不代表資訊相同（例如 PBLH 與 ventilation），所以冗餘特徵不整批剃除。
這些分數用同一份資料選出，略偏樂觀，最終請用 4 個 LOSO 留出站確認。</p></div>

<h2>SHAP 與去留</h2>
<div class="card"><p class="note" style="margin-top:0">{leg}</p>
<table><thead><tr><th class='l'>特徵</th><th class='l'>群組</th>{head}<th class='l'>結果</th><th class='l'>理由</th></tr></thead><tbody>{srows}</tbody></table>
<p class="note"><b>SHAP share</b> = full 模型對「沒看過的測站」計算的 mean|SHAP| 佔所有特徵總和的比例；<b>穩定度</b> = 在所有折 × 重複中 share ≥ {s['share'] * 100:.1f}% 的比例。
SHAP 是「模型用了多少」，不是「拿掉後會變差多少」：高度相關的特徵會分攤 SHAP，所以去留以逐級剃除的 RMSE 驗證為準。</p></div>

<h2>冗餘特徵</h2>
<div class="card"><table><thead><tr><th class='l'>特徵</th><th class='l'>與之高度相關、SHAP 較高的特徵</th><th>|ρ|</th><th class='l'>結果</th></tr></thead>
<tbody>{crow or "<tr><td colspan=4>沒有 |ρ| ≥ 門檻的冗餘特徵</td></tr>"}</tbody></table></div>

<h2>套用到實驗</h2>
<div class="card note"><p>把下列設定放進 <code>configs/base.yaml</code> 的 <code>data</code>：</p>
<pre style="background:#f3f4f6;padding:12px;border-radius:8px;overflow-x:auto">derived_features: {html.escape(str(s['keep_derived']))}
exclude_features: {html.escape(str(s['exclude']))}</pre>
<p>最終確認（含 4 個 LOSO 留出站與 temporal CV，各自重新調參）：</p>
<pre style="background:#f3f4f6;padding:12px;border-radius:8px;overflow-x:auto">python run_all_experiments.py --extra "--set data.derived_features={html.escape(s['keep_derived_flat'])} --set data.exclude_features={html.escape(s['exclude_flat'])}"</pre>
<p>耗時 {s['elapsed_seconds'] / 60:.1f} 分鐘。</p></div>
</main></body></html>"""


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    batch = Path(args.batch).resolve()
    out = Path(args.output_dir).resolve() if args.output_dir else ROOT / "outputs" / "feature_selection" / f"{datetime.now():%Y%m%d_%H%M%S}_{batch.name}"
    ensure_dir(out)
    log = setup_logging(out / "feature_selection.log")
    t0 = time.time()
    reg, ver = load_registry()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in groups:
        if not (batch / g / "loso" / "config_used.yaml").exists():
            sys.exit(f"找不到 {batch / g / 'loso' / 'config_used.yaml'}")

    results = [run_group(g, batch, args, log) for g in groups]
    env = environment_info(results[0]["cfg"])
    log_environment(env, log)
    dec, info = decide(results, args, reg)
    full = results[0]["full"]
    tol = {}
    for r in results:
        sds = [np.std(r["rmse"][k], ddof=1) for k in ("baseline", "full") if len(r["rmse"][k]) > 1]
        tol[r["group"]] = float(args.tol) if args.tol != "auto" else (float(max(sds)) if sds else 0.0)
    lv_rows: list[dict] = []

    def evaluate(name: str, drop: set[str], kind: str) -> dict:
        cols = [c for c in full if c not in drop]
        rm = {r["group"]: (r["rmse"]["full"] if not drop else r["cv"](cols)[0]) for r in results}
        lv = {"level": len(lv_rows), "name": name, "kind": kind, "n_features": len(cols), "drop": sorted(drop), "rmse": rm,
              "delta_vs_full": {r["group"]: float(np.mean(np.array(rm[r["group"]]) - np.array(r["rmse"]["full"]))) for r in results},
              "delta_vs_base": {r["group"]: float(np.mean(np.array(rm[r["group"]]) - np.array(r["rmse"]["baseline"]))) for r in results}}
        lv["accepted"] = all(lv["delta_vs_full"][g] <= tol[g] for g in tol)
        lv_rows.append(lv)
        log.info("步驟 %d「%s」%d 個特徵：Δ vs full %s → %s", lv["level"], name, len(cols),
                 {g: round(v, 4) for g, v in lv["delta_vs_full"].items()}, "接受" if lv["accepted"] else "變差，不採用")
        return lv

    # 1) 逐級剃除低貢獻（不含冗餘判斷）：選最深一級被接受者
    evaluate("full（全部）", set(), "full")
    dropped: set[str] = set()
    low_by: dict[str, str] = {}
    for t in sorted(float(x) for x in args.levels.split(",")):
        cand = {c for u in info if u["max_share"] < t for c in u["members"]}
        if not cand or cand == dropped:
            continue
        lv = evaluate(f"剃除 share < {t * 100:g}%", cand, "low")
        if lv["accepted"]:
            for c in cand - dropped:
                low_by[c] = f"share 最高 < {t * 100:g}%，剃除後 RMSE 未超過容許波動"
            dropped = set(cand)
        else:
            for c in cand - dropped:
                low_by.setdefault(c, "")
            break
    rejected = {c for c, v in low_by.items() if not v}
    # 2) 冗餘特徵逐一嘗試（SHAP 由低到高）：剃除後仍在容許範圍內才採用
    red_dropped, red_rejected = set(), set()
    for u in sorted((u for u in info if u["redundant"] and not (u["members"] & dropped)), key=lambda u: u["mean_share"]):
        lv = evaluate(f"再剃除冗餘：{u['name']}", dropped | u["members"], "redundant")
        if lv["accepted"]:
            dropped |= u["members"]
            red_dropped |= u["members"]
        else:
            red_rejected |= u["members"]
    chosen = max((lv for lv in lv_rows if lv["accepted"] and set(lv["drop"]) == dropped), key=lambda lv: lv["level"])
    later = rejected | red_rejected

    def status(row: pd.Series) -> tuple[str, str]:
        c = row["feature"]
        if c in red_dropped:
            return "剃除（冗餘）", f"與 {row['redundant_of']} 高度相關（|ρ| {row['redundant_rho']:.2f}），單獨剃除後 RMSE 未超過容許波動"
        if c in dropped:
            return "剃除（低貢獻）", low_by.get(c) or f"share 最高 {row['unit_max_share'] * 100:.2f}%"
        if c in red_rejected:
            return "保留（剃除會變差）", f"與 {row['redundant_of']} 高度相關（|ρ| {row['redundant_rho']:.2f}），但剃除後 RMSE 變差超過容許波動"
        if c in later:
            return "保留（剃除會變差）", f"share 最高 {row['unit_max_share'] * 100:.2f}%；所在層級剃除後 RMSE 變差超過容許波動"
        return "保留", f"share 最高 {row['unit_max_share'] * 100:.2f}%"
    st = dec.apply(status, axis=1, result_type="expand")
    dec["status"], dec["reason"] = st[0], st[1]
    keep = [c for c in full if c not in dropped]
    for r in results:
        r["rmse"]["reduced"] = chosen["rmse"][r["group"]]
    derived_all = results[0]["derived"]
    keep_derived = [c for c in derived_all if c in keep]
    exclude = [c for c in results[0]["base"] if c not in keep]
    parts = []
    for r in results:
        b, f, rd = (np.array(r["rmse"][k]) for k in ("baseline", "full", "reduced"))
        parts.append(f"{r['group']}：full 比 baseline {np.mean(f - b):+.4f}、選定組比 baseline {np.mean(rd - b):+.4f}、"
                     f"選定組比 full {np.mean(rd - f):+.4f} ppb（容許波動 {tol[r['group']]:.4f}）")
    conclusion = (f"候選 {len(derived_all)} 個衍生特徵加上原本 {len(results[0]['base'])} 個，共 {len(full)} 個。依 SHAP 逐步剃除並以 CV 驗證後，"
                  f"保留 {len(keep)} 個（衍生 {len(keep_derived)} 個），剃除 {len(dropped)} 個（低貢獻 {len(dropped - red_dropped)}、冗餘 {len(red_dropped)}）。"
                  + "；".join(parts) + "。")
    worse = [r["group"] for r in results if np.mean(np.array(r["rmse"]["reduced"]) - np.array(r["rmse"]["baseline"])) > tol[r["group"]]]
    better = [r["group"] for r in results if np.mean(np.array(r["rmse"]["reduced"]) - np.array(r["rmse"]["baseline"])) < -tol[r["group"]]]
    if worse:
        conclusion += (f"<br><b>注意：</b>{'、'.join(worse)} 的選定組仍比原本 21 個特徵差超過容許波動 → 這批候選特徵在該季整體沒有幫助，"
                       "建議維持原設定，或只採用 SHAP 表中排名高、且兩季都穩定的少數特徵再驗證一次。")
    elif better:
        conclusion += f"<br>選定組在 {'、'.join(better)} 比原本 21 個特徵好超過容許波動，值得用完整實驗（含 4 個 LOSO 留出站）確認。"
    else:
        conclusion += "<br>選定組和原本 21 個特徵的差異都在容許波動內：新增特徵沒有明顯幫助，也沒有變差。"
    rows = [{"group": r["group"], "arm": arm, "repeat": i, "RMSE": v} for r in results for arm in ("baseline", "full", "reduced")
            for i, v in enumerate(r["rmse"][arm])]
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    dec.to_csv(out / "decisions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({r["group"]: pd.Series(r["share"]) for r in results}).to_csv(out / "shap_share.csv", encoding="utf-8-sig")
    pd.DataFrame([{"level": lv["level"], "name": lv["name"], "n_features": lv["n_features"], "accepted": lv["accepted"],
                   **{f"rmse_{g}": float(np.mean(v)) for g, v in lv["rmse"].items()},
                   **{f"delta_vs_full_{g}": v for g, v in lv["delta_vs_full"].items()}, "drop": "|".join(lv["drop"])}
                  for lv in lv_rows]).to_csv(out / "levels.csv", index=False, encoding="utf-8-sig")
    summary = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "batch": str(batch), "batch_name": batch.name, "groups": groups,
               "features": args.features, "folds": args.folds, "seeds": args.seeds, "share": args.share, "corr": args.corr,
               "registry_version": ver, "keep": keep, "keep_derived": keep_derived, "exclude": exclude,
               "keep_derived_flat": "[" + ",".join(keep_derived) + "]",
               "exclude_flat": "[" + ",".join(f"'{c}'" if " " in c else c for c in exclude) + "]",
               "rmse": {r["group"]: r["rmse"] for r in results}, "params_source": {r["group"]: r["params_source"] for r in results},
               "levels": lv_rows, "chosen_level": chosen["level"], "tolerance": tol,
               "conclusion": conclusion, "environment": env, "elapsed_seconds": round(time.time() - t0, 1)}
    save_json(summary, out / "summary.json")
    (out / "report.html").write_text(build_html(summary, dec, results, reg, lv_rows), encoding="utf-8")
    log.info("完成（%.1f 分鐘）：%s", summary["elapsed_seconds"] / 60, out / "report.html")
    print(f"REPORT={out / 'report.html'}")


if __name__ == "__main__":
    main()
