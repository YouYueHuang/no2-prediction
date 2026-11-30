#!/usr/bin/env python
"""【Entry Point】LOSO 設定 A/B 比較：在相同資料與相同 seed 下比較兩種（以上）設定，並與雜訊底線對照。

預設比較（以 batch 內某組的 LOSO 實驗為參考，例如 summer_drop = LOSO · Without Missing · Summer）：
  A. 參考實驗的超參數（run_summary.json）→ 與 batch 原 LOSO 完全相同（seed 42 應可重現原結果）
     舊 batch = 沿用 temporal Optuna；新 batch = LOSO 自己的 Optuna
  B. 不沿用：configs/base.yaml 的 model 預設值

資料、測站、缺值處理、early stopping 完全沿用參考 LOSO 實驗的 config_used.yaml；每個設定用相同的
seed 清單（原 seed + N 個新 seed）各跑一次完整 LOSO（每站一折），以 seed 配對比較：

  1. 可重現性：A 臂的原 seed 結果應與 batch 原 LOSO 完全一致
  2. 雜訊底線：各臂內只換 seed 的 OOF RMSE 波動（A/A P95、2 sd）
  3. 差異：B − A 的 ΔRMSE（seed 配對）、各測站 Δ 與方向一致性、日 block 配對 bootstrap 的 95% CI
  4. 判定：|ΔRMSE| 是否大於雜訊門檻、CI 是否排除 0、各測站方向是否一致

主指標為 OOF RMSE（每站只用沒看過它的模型預測，嚴格 out-of-station）；不做 ensemble。

用法：
    python scripts/compare_loso.py outputs/batch_20261124_123043                    # 預設 summer_drop、A/B 如上
    python scripts/compare_loso.py outputs/batch_20261124_123043 --seeds 20
    python scripts/compare_loso.py --ref outputs/batch_.../summer_drop/loso
    # 自訂比較臂（第一個為基準）；來源 = run（參考實驗的超參數）/ base（base.yaml）/ 超參數檔路徑，
    # 可用 + 接覆寫值，例如：
    python scripts/compare_loso.py outputs/batch_... --arm "沿用 Optuna=run" --arm "Optuna 但 300 棵=run+n_estimators=300"

輸出：outputs/compare/<時間>_<batch>_<組別>_loso/（runs.csv、station_runs.csv、bootstrap.csv、summary.json、report.html）
"""

from __future__ import annotations

import argparse
import html
import itertools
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
import yaml  # noqa: E402

from noise_floor import CSS, _png  # noqa: E402
from src.config import read_yaml  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    audit_and_filter_training, filter_test_like_training, load_dataset, load_station_names, parse_months,
)
from src.data.splits import losocv_folds, parse_stations, temporal_val_split  # noqa: E402
from src.models.predictor import predict_booster  # noqa: E402
from src.models.trainer import load_params_file, train_xgb  # noqa: E402
from src.utils import environment_info, ensure_dir, load_json, log_environment, save_json, setup_logging  # noqa: E402
from src.visualization.metrics import compute_metrics  # noqa: E402

KEYS = ("r", "R2", "RMSE", "MD", "MAPE", "N")
ARM_COLORS = ["#4C6EF5", "#E8590C", "#2F9E44", "#AE3EC9", "#F59F00"]
DEFAULT_ARMS = ["參考實驗的超參數=run", "base.yaml 預設=base"]
SHOW_PARAMS = ("n_estimators", "learning_rate", "max_depth", "colsample_bytree", "subsample",
               "reg_alpha", "reg_lambda", "min_child_weight")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LOSO 設定 A/B 比較（含雜訊底線）")
    ap.add_argument("batch", nargs="?", help="batch 資料夾（搭配 --group 找到參考 LOSO 實驗）")
    ap.add_argument("--group", default="summer_drop", help="batch 內的組別資料夾，預設 summer_drop（Summer · Without Missing）")
    ap.add_argument("--ref", help="直接指定參考的 LOSO 實驗資料夾（含 config_used.yaml、run_summary.json）")
    ap.add_argument("--arm", action="append", metavar="名稱=來源[+k=v,...]",
                    help="比較臂，可重複；第一個為基準。來源：run / base / 超參數檔路徑。預設：" + "；".join(DEFAULT_ARMS))
    ap.add_argument("--seeds", type=int, default=10, help="原 seed 之外，每臂再換幾個 seed（預設 10）")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap 次數（預設 2000）")
    ap.add_argument("--output-dir", help="輸出資料夾（預設 outputs/compare/<時間>_<參考>_loso）")
    return ap.parse_args()


# -----------------------------------------------------------------------------
# 比較臂
# -----------------------------------------------------------------------------
def parse_arm(spec: str, cfg: dict, ref_params: dict, es: int) -> dict:
    if "=" not in spec:
        raise SystemExit(f"--arm 格式應為 名稱=來源，收到：{spec}")
    name, src = spec.split("=", 1)
    src, _, over = src.partition("+")
    src = src.strip()
    params = dict(cfg["model"])
    if src == "run":
        params.update(ref_params)
        label = "參考 LOSO 實驗的超參數（run_summary.json）"
    elif src == "base":
        label = "configs/base.yaml:model（config_used.yaml 內）"
    else:
        p, path = load_params_file(src, cfg)
        params.update(p)
        label = str(path)
    overrides = {}
    for kv in filter(None, (x.strip() for x in over.split(","))):
        k, v = kv.split("=", 1)
        overrides[k.strip()] = yaml.safe_load(v)
    params.update(overrides)
    params["early_stopping_rounds"] = es
    return {"name": name.strip(), "source": src, "source_label": label, "overrides": overrides, "params": params}


# -----------------------------------------------------------------------------
# 資料：每折只準備一次
# -----------------------------------------------------------------------------
def build_folds(cfg: dict, log: Any) -> dict:
    d = cfg["data"]
    target, sc = d["target"], d["station_col"]
    df, spec = load_dataset(cfg, parse_months(d["months"]))
    feats = spec.feature_cols
    stations = parse_stations(cfg["losocv"]["stations"])
    es = int(cfg["training"]["early_stopping_rounds"])
    folds = []
    for fold in losocv_folds(df, sc, stations):
        tr, _ = audit_and_filter_training(fold.train, feats, cfg, None, tag=f"fold_{fold.station}", verbose=False)
        fit, val = (temporal_val_split(tr, float(cfg["training"]["val_fraction"])) if es > 0 else (tr, None))
        # 新版設定（config_used.yaml 有 evaluation.filter_test_like_training）才過濾 test；舊 batch 維持原樣以便重現
        test = (filter_test_like_training(fold.test, feats, cfg)[0]
                if "filter_test_like_training" in (cfg.get("evaluation") or {}) else fold.test)
        folds.append({"station": fold.station, "fit": fit, "val": val, "test": test.reset_index(drop=True)})
        log.info("Fold 站 %s：fit %d / val %d / test %d", fold.station, len(fit), 0 if val is None else len(val), len(fold.test))
    if not folds:
        raise SystemExit("沒有任何 fold（指定測站在此期間皆無資料）")
    test = pd.concat([f["test"] for f in folds], ignore_index=True)
    return {"feats": feats, "target": target, "sc": sc, "es": es, "folds": folds, "test": test}


def run_loso(data: dict, params: dict, seed: int, mape_min: float) -> dict:
    """一次完整 LOSO：回傳 OOF 預測與指標、各站 OOF 指標、每折樹數。"""
    f, t = data["feats"], data["target"]
    oof_parts, n_trees = [], []
    for fd in data["folds"]:
        val = fd["val"]
        res = train_xgb(params, fd["fit"][f], fd["fit"][t].to_numpy(), None if val is None else val[f],
                        None if val is None else val[t].to_numpy(), data["es"], seed, verbose_every=0)
        oof_parts.append(predict_booster(res.booster, fd["test"][f], res.best_iteration))
        n_trees.append(int(res.best_iteration) + 1)
    y = data["test"][t].to_numpy(float)
    oof = np.concatenate(oof_parts)
    st = data["test"][data["sc"]].to_numpy()
    per_station = {s: compute_metrics(y[st == s], oof[st == s], mape_min) for s in pd.unique(st)}
    return {"oof": oof, "m_oof": compute_metrics(y, oof, mape_min), "per_station": per_station, "n_trees": n_trees}


# -----------------------------------------------------------------------------
# 配對 bootstrap（同一組重抽樣本計算兩臂 RMSE 差）
# -----------------------------------------------------------------------------
def paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, groups: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
    y, pa, pb, groups = y[ok], pa[ok], pb[ok], groups[ok]
    uniq, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, weights=(pa - y) ** 2, minlength=len(uniq))
    sb = np.bincount(inv, weights=(pb - y) ** 2, minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    n = cnt[idx].sum(axis=1)
    return np.sqrt(sb[idx].sum(axis=1) / n) - np.sqrt(sa[idx].sum(axis=1) / n)


def t_ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    try:
        from scipy.stats import t as tdist
        q = float(tdist.ppf(0.975, len(x) - 1))
    except Exception:  # noqa: BLE001
        q = 1.96
    h = q * np.std(x, ddof=1) / np.sqrt(len(x))
    return float(np.mean(x) - h), float(np.mean(x) + h)


# -----------------------------------------------------------------------------
# 圖
# -----------------------------------------------------------------------------
def make_figures(runs: pd.DataFrame, st_runs: pd.DataFrame, arms: list[dict], ref_rmse: float,
                 boot: dict[str, np.ndarray], thr: float, names: dict) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    figs: dict[str, str] = {}
    an = [a["name"] for a in arms]

    # 1. 每個 seed 的 OOF RMSE，同 seed 以線相連
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.9 * len(arms)))
    piv = runs.pivot(index="seed", columns="arm", values="RMSE_oof")[an]
    for seed, row in piv.iterrows():
        ax.plot(row.values, range(len(an)), color="#cbd5e1", lw=1, zorder=1)
    for i, (a, c) in enumerate(zip(an, ARM_COLORS)):
        r = runs[runs.arm == a]
        ax.scatter(r.RMSE_oof, [i] * len(r), s=54, color=c, edgecolor="white", linewidth=1, zorder=3)
        ax.scatter([r.RMSE_oof.mean()], [i], marker="|", s=900, color="#111", lw=2.2, zorder=4)
    ax.axvline(ref_rmse, color="#6b7280", lw=1.2, ls="--", label=f"batch 原 LOSO（seed 42）= {ref_rmse:.3f}")
    ax.set_yticks(range(len(an)))
    ax.set_yticklabels(an)
    ax.set_ylim(-0.6, len(an) - 0.4)
    ax.invert_yaxis()
    ax.set_xlabel("OOF RMSE (ppb)，黑色短線 = 平均")
    ax.grid(axis="x", color="#e5e7eb")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False, fontsize=9)
    ax.set_title("每個 seed 的 OOF RMSE（灰線連接同一 seed）")
    figs["runs"] = _png(fig)

    # 2. 各測站 OOF RMSE（平均 ± seed sd）
    g = st_runs.groupby(["station", "arm"])["RMSE"].agg(["mean", "std"]).reset_index()
    stations = list(pd.unique(st_runs.station))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(an)
    for i, (a, c) in enumerate(zip(an, ARM_COLORS)):
        gg = g[g.arm == a].set_index("station").reindex(stations)
        x = np.arange(len(stations)) + (i - (len(an) - 1) / 2) * w
        ax.bar(x, gg["mean"], w * 0.92, yerr=gg["std"], color=c, label=a, capsize=3, error_kw={"lw": 1, "ecolor": "#374151"})
        for xi, v in zip(x, gg["mean"]):
            ax.text(xi, v + 0.04 * g["mean"].max(), f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#374151")
    ax.set_xticks(range(len(stations)))
    ax.set_xticklabels([f"{names.get(s, '')} {s}".strip() for s in stations])
    ax.set_ylabel("OOF RMSE (ppb)")
    ax.grid(axis="y", color="#e5e7eb")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(an))
    ax.set_title("各留出測站的 OOF RMSE（誤差棒 = seed 間 sd）")
    figs["stations"] = _png(fig)

    # 3. 配對 bootstrap ΔRMSE
    if boot:
        fig, ax = plt.subplots(figsize=(8, 3.0))
        for k, ((name, arr), c) in enumerate(zip(boot.items(), ARM_COLORS[1:])):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ax.hist(arr, bins=60, alpha=.6, color=c, label=f"{name}：95% CI {lo:+.3f} ~ {hi:+.3f}")
        ax.axvline(0, color="#111", lw=1.2)
        for s in (-thr, thr):
            ax.axvline(s, color="#6b7280", lw=1.2, ls="--")
        ax.axvspan(-thr, thr, color="#9ca3af", alpha=.12, label=f"雜訊門檻 ±{thr:.3f}")
        ax.set_xlabel("ΔRMSE = 比較臂 − 基準臂 (ppb)；< 0 代表比較臂較好")
        ax.set_title("日 block 配對 bootstrap 的 ΔOOF RMSE")
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
        ax.grid(axis="y", color="#e5e7eb")
        figs["boot"] = _png(fig)
    return figs


# -----------------------------------------------------------------------------
# 判定
# -----------------------------------------------------------------------------
def verdict(d_mean: float, ci: tuple[float, float], thr: float, n_same: int, n_st: int) -> tuple[str, str]:
    better = d_mean < 0
    word = "較好" if better else "較差"
    ci_ex0 = ci[0] > 0 or ci[1] < 0
    if abs(d_mean) <= thr:
        return "#6b7280", f"差異 {d_mean:+.4f} ppb 在雜訊門檻 ±{thr:.4f} 內 → <b>與換 seed 無法區分</b>，兩種設定視為相同。"
    if ci_ex0 and n_same == n_st:
        return ("#2F9E44" if better else "#C92A2A"), (f"比較臂<b>{word}</b>：ΔRMSE {d_mean:+.4f} ppb 超過雜訊門檻，日 block 95% CI "
                                                    f"{ci[0]:+.4f} ~ {ci[1]:+.4f} 不含 0，且 {n_st} 個測站方向一致。")
    if ci_ex0:
        return "#F59F00", (f"比較臂整體{word}（ΔRMSE {d_mean:+.4f}，CI {ci[0]:+.4f} ~ {ci[1]:+.4f} 不含 0），"
                           f"但只有 {n_same}/{n_st} 個測站方向一致 → 效果因站而異，需要更多留出測站確認。")
    return "#F59F00", (f"ΔRMSE {d_mean:+.4f} 超過 seed 雜訊，但日 block 95% CI {ci[0]:+.4f} ~ {ci[1]:+.4f} 含 0"
                       f"（{n_same}/{n_st} 站方向一致）→ 方向傾向{word}，但換一段時間可能翻轉，尚不能下結論。")


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------
EXTRA_CSS = """
.arm{display:inline-flex;align-items:center;gap:7px;font-weight:600}.arm i{width:10px;height:10px;border-radius:3px;display:inline-block}
td.pos{color:#C92A2A}td.neg{color:#2F9E44}
"""


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return html.escape(str(v))


def build_html(s: dict, runs: pd.DataFrame, figs: dict[str, str]) -> str:
    arms = s["arms"]
    sw = {a["name"]: f'<span class="arm"><i style="background:{c}"></i>{html.escape(a["name"])}</span>' for a, c in zip(arms, ARM_COLORS)}
    rep = s["reproducibility"]
    rc = "#2F9E44" if rep["identical"] else "#E8590C"
    rep_txt = ("✅ 基準臂用原 seed 重跑，OOF RMSE 與 batch 原 LOSO <b>完全一致</b>。" if rep["identical"]
               else f"⚠ 基準臂原 seed 與 batch 原 LOSO 差 {rep['delta_rmse']:+.5f} ppb（OOF）。若基準臂不是 run（沿用原超參數），這是預期的；"
                    "否則請比對 environment。")

    # KPI：各臂
    kpis = ""
    for a in arms:
        st = s["arm_stats"][a["name"]]
        kpis += (f'<div class="kpi"><div class="l">{sw[a["name"]]}</div><div class="v">{st["mean"]:.4f}</div>'
                 f'<div class="d">OOF RMSE 平均（{st["n"]} seeds）· sd {st["sd"]:.4f}<br>各折樹數 {st["n_trees"]}</div></div>')
    kpis += (f'<div class="kpi"><div class="l">雜訊門檻</div><div class="v">{s["threshold"]["recommended"]:.4f}</div>'
             f'<div class="d">max(A/A P95 {s["threshold"]["aa_p95"]:.4f}, 2 sd {s["threshold"]["two_sd"]:.4f})</div></div>')

    # 比較結果
    comp = ""
    for c in s["comparisons"]:
        comp += (f'<div class="verdict" style="--vc:{c["color"]}"><b>{sw[c["arm"]]} vs {sw[c["baseline"]]}：</b>{c["text"]}'
                 f'<div class="note" style="margin-top:6px">seed 配對 Δ 平均 {c["d_mean"]:+.4f}（95% CI {c["seed_ci"][0]:+.4f} ~ {c["seed_ci"][1]:+.4f}，'
                 f'{c["n_seed_better"]}/{c["n_seeds"]} 個 seed 比較臂較好）· 日 block 配對 bootstrap 95% CI {c["day_ci"][0]:+.4f} ~ {c["day_ci"][1]:+.4f}'
                 '</div></div>')

    # 各站表
    st_rows = ""
    for r in s["stations"]:
        cells = "".join(f"<td>{r['rmse'][a['name']]:.3f} <span class='note'>±{r['sd'][a['name']]:.3f}</span></td>" for a in arms)
        ds = "".join(f'<td class="{"neg" if r["delta"][a["name"]] < 0 else "pos"}">{r["delta"][a["name"]]:+.3f}</td>' for a in arms[1:])
        st_rows += f"<tr><td>{html.escape(r['label'])}</td><td>{r['N']}</td>{cells}{ds}</tr>"
    st_head = "".join(f"<th>{sw[a['name']]}</th>" for a in arms) + "".join(f"<th>Δ {html.escape(a['name'])}</th>" for a in arms[1:])

    # 超參數差異表
    p_rows = ""
    for k in SHOW_PARAMS:
        vals = [a["params"].get(k) for a in arms]
        diff = len({str(v) for v in vals}) > 1
        p_rows += (f'<tr style="{"background:#fff7ed" if diff else ""}"><td>{k}{" ●" if diff else ""}</td>'
                   + "".join(f"<td>{_fmt(v)}</td>" for v in vals) + "</tr>")
    p_rows += "<tr><td>early_stopping_rounds</td>" + "".join(f"<td>{a['params'].get('early_stopping_rounds')}</td>" for a in arms) + "</tr>"
    p_rows += "<tr><td>來源</td>" + "".join(
        f"<td style='font-family:inherit;font-size:12px'>{html.escape(a['source_label'])}"
        + (f"<br>覆寫 {html.escape(str(a['overrides']))}" if a["overrides"] else "") + "</td>" for a in arms) + "</tr>"

    # 明細
    run_rows = "".join(
        f"<tr><td>{sw[r.arm]}</td><td>{r.seed}{' （原）' if r.seed == s['base_seed'] else ''}</td><td>{r.RMSE_oof:.4f}</td><td>{r.r_oof:.4f}</td>"
        f"<td>{r.R2_oof:.4f}</td><td>{r.MD_oof:+.4f}</td><td>{r.MAPE_oof:.2f}</td><td>{html.escape(r.n_trees)}</td></tr>"
        for r in runs.itertuples())

    return f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>LOSO 比較 · {html.escape(s['reference_dir_name'])}</title>
<style>{CSS}{EXTRA_CSS}</style></head><body><main>
<h1>LOSO 設定比較：{' vs '.join(html.escape(a['name']) for a in arms)}</h1>
<p class="sub">參考實驗：<code>{html.escape(s['reference_dir'])}</code><br>{html.escape(s['reference_label'])} · 留出測站 {html.escape(', '.join(s['station_labels']))} · 產生時間 {s['created']}</p>

<div class="kpis">{kpis}</div>
{comp}
<div class="verdict" style="--vc:{rc}"><b>可重現性：</b>{rep_txt}</div>

<h2>每個 seed</h2>
<div class="card"><img src="{figs['runs']}"></div>

<h2>各留出測站</h2>
<div class="card"><img src="{figs['stations']}"></div>
<div class="card" style="margin-top:14px;overflow-x:auto"><table>
<thead><tr><th>測站</th><th>N</th>{st_head}</tr></thead><tbody>{st_rows}</tbody></table>
<p class="note">各欄為 OOF RMSE 的 seed 平均 ± sd；Δ = 比較臂 − 基準臂，綠色 = 比較臂較好。只有 {len(s['stations'])} 個留出測站，
測站層級的推論力很弱——「方向一致」是必要條件，不是充分證據。</p></div>

<h2>時間抽樣不確定性（配對）</h2>
{f'<div class="card"><img src="{figs["boot"]}"></div>' if 'boot' in figs else ''}
<div class="card note" style="margin-top:14px">把每臂各 seed 的 OOF 預測取平均（去除大部分訓練隨機性）後，以「日」為單位有放回重抽 {s['n_bootstrap']} 次，
每次<b>用同一批日子</b>計算兩臂的 RMSE 差。CI 不含 0 才代表差異不是「剛好測到這幾天」造成的。</div>

<h2>超參數差異</h2>
<div class="card" style="overflow-x:auto"><table>
<thead><tr><th>參數</th>{''.join(f'<th>{sw[a["name"]]}</th>' for a in arms)}</tr></thead><tbody>{p_rows}</tbody></table>
<p class="note">● = 兩臂不同。ES = 0（LOSO 不切 validation），因此 <code>n_estimators</code> 就是實際樹數、沒有早停。</p></div>

<h2>明細</h2>
<div class="card" style="overflow-x:auto"><table>
<thead><tr><th>設定</th><th>seed</th><th>OOF RMSE</th><th>r</th><th>R²</th><th>MD</th><th>MAPE</th><th>各折樹數</th></tr></thead>
<tbody>{run_rows}</tbody></table></div>

<h2>怎麼讀</h2>
<div class="card note"><ul>
<li><b>主指標 OOF RMSE</b>：每個留出測站只用「沒看過它」的那個 fold 模型預測，是嚴格的跨站泛化指標（不做 ensemble）。</li>
<li><b>雜訊門檻</b>：各臂內只換 seed 時，任兩次 OOF RMSE 差的 95 百分位與 2 × sd 取大者（兩臂合併計算）。|ΔRMSE| 小於它 = 和換 seed 沒有分別。</li>
<li><b>seed 配對</b>：兩臂用同一組 seed，Δ 逐 seed 相減再平均，比各自平均後相減更穩定。</li>
<li>資料、測站、缺值處理、early stopping 完全沿用參考實驗的 <code>config_used.yaml</code>；只有超參數不同。環境：{s['environment']['threads_used']} threads、
xgboost {s['environment']['packages'].get('xgboost')}、{html.escape(str(s['environment']['hostname']))}。耗時 {s['elapsed_seconds'] / 60:.1f} 分鐘。</li>
</ul></div>
</main></body></html>"""


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    if args.ref:
        ref_dir = Path(args.ref).resolve()
    elif args.batch:
        ref_dir = (Path(args.batch) / args.group / "loso").resolve()
    else:
        sys.exit("請指定 batch 資料夾或 --ref")
    if not (ref_dir / "config_used.yaml").exists():
        sys.exit(f"找不到參考 LOSO 實驗：{ref_dir}")
    tag = f"{ref_dir.parent.parent.name}_{ref_dir.parent.name}"
    out = Path(args.output_dir).resolve() if args.output_dir else ROOT / "outputs" / "compare" / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}_loso"
    ensure_dir(out)
    log = setup_logging(out / "compare_loso.log")
    t0 = time.time()

    cfg = read_yaml(ref_dir / "config_used.yaml")
    env = environment_info(cfg)
    log_environment(env, log)
    ref_summary = load_json(ref_dir / "run_summary.json")
    ref_oof = ref_summary["overall_metrics"]["oof"]
    ref_params = {k: v for k, v in ref_summary["params"].items() if k != "early_stopping_rounds"}
    base_seed = int(cfg["project"]["seed"])
    mape_min = float((cfg.get("metrics") or {}).get("mape_min_true", 0.0))
    months = str(cfg["data"]["months"])
    season = "Summer" if "06" in months else "Spring" if "03" in months else months
    keep = (cfg.get("training") or {}).get("keep_missing_features", False)
    label = f"LOSO · {'With' if keep else 'Without'} Missing · {season}（{months}）"
    names = load_station_names(cfg, "sitename")

    data = build_folds(cfg, log)
    arms = [parse_arm(a, cfg, ref_params, data["es"]) for a in (args.arm or DEFAULT_ARMS)]
    if len(arms) < 2:
        sys.exit("至少需要兩個比較臂")
    for a in arms:
        log.info("比較臂「%s」：%s %s", a["name"], a["source_label"], a["overrides"] or "")
    log.info("參考 LOSO：%s｜%s｜原 OOF RMSE = %.4f", ref_dir, label, ref_oof["RMSE"])

    seeds = [base_seed] + [base_seed + 1000 + i for i in range(args.seeds)]
    rows, st_rows, preds = [], [], {a["name"]: [] for a in arms}
    for seed in seeds:
        for a in arms:
            r = run_loso(data, a["params"], seed, mape_min)
            preds[a["name"]].append(r["oof"])
            rows.append({"arm": a["name"], "seed": seed, **{f"{k}_oof": r["m_oof"][k] for k in KEYS},
                         "n_trees": "/".join(map(str, r["n_trees"]))})
            st_rows += [{"arm": a["name"], "seed": seed, "station": s, **m} for s, m in r["per_station"].items()]
            log.info("seed %-5d %-24s OOF RMSE %.4f", seed, a["name"], r["m_oof"]["RMSE"])
    runs, st_runs = pd.DataFrame(rows), pd.DataFrame(st_rows)
    runs.to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    st_runs.to_csv(out / "station_runs.csv", index=False, encoding="utf-8-sig")

    # 雜訊門檻：各臂內兩兩差（合併）
    arm_stats, pair_abs = {}, []
    for a in arms:
        v = runs[runs.arm == a["name"]]["RMSE_oof"].to_numpy()
        pair_abs += [abs(x - y) for x, y in itertools.combinations(v, 2)]
        arm_stats[a["name"]] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                                "min": float(v.min()), "max": float(v.max()),
                                "n_trees": runs[runs.arm == a["name"]]["n_trees"].iloc[0]}
    pooled_sd = float(np.sqrt(np.nanmean([s["sd"] ** 2 for s in arm_stats.values()])))
    aa = float(np.percentile(pair_abs, 95)) if pair_abs else float("nan")
    thr = float(np.nanmax([aa, 2 * pooled_sd]))

    # 可重現性
    b0 = runs[(runs.arm == arms[0]["name"]) & (runs.seed == base_seed)]["RMSE_oof"].iloc[0]
    rep_delta = float(b0 - ref_oof["RMSE"])
    log.info("可重現性：基準臂 seed %d OOF RMSE %.6f（原 %.6f，差 %+.6f）", base_seed, b0, ref_oof["RMSE"], rep_delta)

    # 比較（以第一臂為基準）
    test = data["test"]
    y = test[data["target"]].to_numpy(float)
    days = test[cfg["data"]["date_col"]].astype(str).to_numpy()
    mean_oof = {k: np.mean(v, axis=0) for k, v in preds.items()}
    base = arms[0]["name"]
    pb = runs[runs.arm == base].set_index("seed")
    station_list = list(pd.unique(test[data["sc"]]))
    st_mean = st_runs.groupby(["station", "arm"])["RMSE"].agg(["mean", "std"])
    comparisons, boot = [], {}
    for i, a in enumerate(arms[1:], 1):
        pa = runs[runs.arm == a["name"]].set_index("seed")
        d = (pa["RMSE_oof"] - pb["RMSE_oof"]).to_numpy()
        bt = paired_bootstrap(y, mean_oof[base], mean_oof[a["name"]], days, args.bootstrap, i)
        boot[f"{a['name']} − {base}"] = bt
        day_ci = (float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5)))
        st_d = [st_mean.loc[(s, a["name"]), "mean"] - st_mean.loc[(s, base), "mean"] for s in station_list]
        sign = np.sign(d.mean())
        n_same = int(sum(np.sign(x) == sign for x in st_d))
        color, text = verdict(float(d.mean()), day_ci, thr, n_same, len(station_list))
        comparisons.append({"arm": a["name"], "baseline": base, "d_mean": float(d.mean()), "d_sd": float(np.std(d, ddof=1)) if len(d) > 1 else float("nan"),
                            "seed_ci": t_ci(d), "n_seed_better": int((d < 0).sum()), "n_seeds": int(len(d)),
                            "day_ci": day_ci, "n_station_same_sign": n_same, "color": color, "text": text,
                            "station_delta": {str(s): float(x) for s, x in zip(station_list, st_d)}})
        log.info("%s vs %s：ΔOOF RMSE %+.4f（門檻 %.4f；日 block CI %+.4f ~ %+.4f；%d/%d 站同向）",
                 a["name"], base, d.mean(), thr, *day_ci, n_same, len(station_list))
    pd.DataFrame(boot).to_csv(out / "bootstrap.csv", index=False, encoding="utf-8-sig")

    stations = []
    for s in station_list:
        stations.append({"station": str(s), "label": f"{names.get(s, '')} {s}".strip(),
                         "N": int(np.isfinite(y[test[data["sc"]].to_numpy() == s]).sum()),
                         "rmse": {a["name"]: float(st_mean.loc[(s, a["name"]), "mean"]) for a in arms},
                         "sd": {a["name"]: float(np.nan_to_num(st_mean.loc[(s, a["name"]), "std"])) for a in arms},
                         "delta": {a["name"]: float(st_mean.loc[(s, a["name"]), "mean"] - st_mean.loc[(s, base), "mean"]) for a in arms}})

    summary: dict[str, Any] = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "reference_dir": str(ref_dir), "reference_dir_name": tag,
        "reference_label": label, "reference_oof": {k: ref_oof[k] for k in KEYS}, "base_seed": base_seed, "seeds": seeds,
        "station_labels": [st["label"] for st in stations], "early_stopping": data["es"],
        "arms": [{k: a[k] for k in ("name", "source", "source_label", "overrides", "params")} for a in arms],
        "arm_stats": arm_stats, "reproducibility": {"delta_rmse": rep_delta, "identical": abs(rep_delta) < 1e-9},
        "threshold": {"aa_p95": aa, "pooled_sd": pooled_sd, "two_sd": 2 * pooled_sd, "recommended": thr},
        "comparisons": comparisons, "stations": stations, "n_bootstrap": args.bootstrap, "environment": env,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    save_json(summary, out / "summary.json")
    figs = make_figures(runs, st_runs, arms, ref_oof["RMSE"], boot, thr, names)
    (out / "report.html").write_text(build_html(summary, runs, figs), encoding="utf-8")
    log.info("完成（%.1f 分鐘）：%s", summary["elapsed_seconds"] / 60, out / "report.html")
    print(f"REPORT={out / 'report.html'}")


if __name__ == "__main__":
    main()
