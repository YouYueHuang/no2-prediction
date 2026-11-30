#!/usr/bin/env python
"""【Entry Point】量測基準模型 RMSE 本身的波動（雜訊底線），不重跑 8 組實驗。

以一組既有的 temporal 實驗為「參考」（預設 80/20 Temporal · Without Missing · Summer），
完全沿用它的資料、切分、缺值處理與 early stopping 設定，只改變隨機性：

  1. 可重現性檢查：用原本的 seed 重跑一次，應與原結果完全一致
  2. 訓練隨機性：固定超參數，只換 XGBoost seed 重跑 N 次 → RMSE 分佈、A/A 雜訊門檻
  3. Test 抽樣不確定性：對原 test 預測做「測站 cluster bootstrap」與「日 block bootstrap」→ RMSE 的 95% CI
  4. （選用）超參數選擇的隨機性：換 Optuna seed 重新搜尋 --optuna 次

用法：
    python scripts/noise_floor.py outputs/batch_20261124_023905
    python scripts/noise_floor.py outputs/batch_20261124_023905 --seeds 20
    python scripts/noise_floor.py outputs/batch_20261124_023905 --optuna 3
    python scripts/noise_floor.py --ref outputs/batch_.../summer_drop/temporal     # 直接指定參考實驗資料夾

輸出：outputs/noise_floor/<時間>_<參考實驗>/（runs.csv、bootstrap.csv、summary.json、report.html）
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import read_yaml  # noqa: E402
from src.data.preprocessing import TIME_COL, audit_and_filter_training, load_dataset, parse_months  # noqa: E402
from src.data.splits import temporal_split, temporal_val_split  # noqa: E402
from src.models.predictor import predict_booster  # noqa: E402
from src.models.trainer import train_xgb, tune_with_optuna  # noqa: E402
from src.utils import environment_info, ensure_dir, load_json, log_environment, save_json, setup_logging  # noqa: E402
from src.visualization.metrics import compute_metrics  # noqa: E402

KEYS = ("r", "R2", "RMSE", "MD", "MAPE", "N")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="量測基準模型 RMSE 的波動（雜訊底線）")
    ap.add_argument("batch", nargs="?", help="batch 資料夾（搭配 --group 找到參考實驗）")
    ap.add_argument("--group", default="summer_drop", help="batch 內的組別資料夾，預設 summer_drop（Summer · Without Missing）")
    ap.add_argument("--ref", help="直接指定參考的 temporal 實驗資料夾（含 config_used.yaml、best_params.json）")
    ap.add_argument("--seeds", type=int, default=10, help="換 XGBoost seed 重跑的次數（預設 10）")
    ap.add_argument("--optuna", type=int, default=0, help="換 Optuna seed 重新搜尋超參數的次數（預設 0 = 不做，較慢）")
    ap.add_argument("--optuna-trials", type=int, help="每次 Optuna 的 trial 數（預設沿用參考實驗）")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap 次數（預設 2000）")
    ap.add_argument("--output-dir", help="輸出資料夾（預設 outputs/noise_floor/<時間>_<參考>）")
    return ap.parse_args()


# -----------------------------------------------------------------------------
# 重建參考實驗的資料
# -----------------------------------------------------------------------------
def rebuild(cfg: dict, log: Any) -> dict:
    d = cfg["data"]
    target = d["target"]
    df, spec = load_dataset(cfg, parse_months(d["months"]))
    feats = spec.feature_cols
    train_all, test, split = temporal_split(df, float(cfg["split"]["train_fraction"]))
    train, audit = audit_and_filter_training(train_all, feats, cfg, None, tag="train", verbose=False)
    es = int(cfg["training"]["early_stopping_rounds"])
    if es > 0:
        fit, val = temporal_val_split(train, float(cfg["training"]["val_fraction"]))
    else:
        fit, val = train, None
    log.info("重建參考資料：train %d（過濾後 %d：fit %d / val %d）、test %d、ES=%d",
             len(train_all), len(train), len(fit), 0 if val is None else len(val), len(test), es)
    return {"feats": feats, "target": target, "train": train, "fit": fit, "val": val, "test": test, "es": es, "split": split}


def fit_and_score(data: dict, params: dict, seed: int, mape_min: float) -> tuple[dict, np.ndarray, int]:
    f, t = data["feats"], data["target"]
    val = data["val"]
    res = train_xgb(params, data["fit"][f], data["fit"][t].to_numpy(), None if val is None else val[f],
                    None if val is None else val[t].to_numpy(), data["es"], seed, verbose_every=0)
    pred = predict_booster(res.booster, data["test"][f], res.best_iteration)
    return compute_metrics(data["test"][t].to_numpy(), pred, mape_min), pred, res.best_iteration


# -----------------------------------------------------------------------------
# Bootstrap（以測站、以日為單位；同一站 / 同一天的逐時資料不獨立）
# -----------------------------------------------------------------------------
def cluster_bootstrap(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    ok = np.isfinite(y) & np.isfinite(p)
    y, p, groups = y[ok], p[ok], groups[ok]
    uniq, inv = np.unique(groups, return_inverse=True)
    sse = np.bincount(inv, weights=(p - y) ** 2, minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    return np.sqrt(sse[idx].sum(axis=1) / cnt[idx].sum(axis=1))


# -----------------------------------------------------------------------------
# 圖
# -----------------------------------------------------------------------------
def _png(fig: Any) -> str:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_figures(runs: pd.DataFrame, ref_rmse: float, boot: dict[str, np.ndarray], pair_abs: np.ndarray) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"], "axes.unicode_minus": False})
    figs = {}

    # 1. 各次 RMSE
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for kind, color, y0 in (("seed", "#4C6EF5", 1.0), ("optuna", "#AE3EC9", 0.0)):
        r = runs[runs.kind == kind]
        if len(r):
            jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(r))
            ax.scatter(r.RMSE, y0 + jit, s=46, color=color, alpha=.85, edgecolor="white", linewidth=.8, zorder=3,
                       label="換 XGBoost seed（固定超參數）" if kind == "seed" else "換 Optuna seed（重新搜尋超參數）")
    rr = runs[runs.kind == "repro"]
    if len(rr):
        ax.scatter(rr.RMSE, [1.0] * len(rr), marker="D", s=70, color="#111", zorder=4, label="重跑原 seed")
    ax.axvline(ref_rmse, color="#E8590C", lw=2, ls="--", label=f"原實驗 RMSE = {ref_rmse:.3f}")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Optuna", "Seed"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Test RMSE (ppb)")
    ax.grid(axis="x", color="#e5e7eb")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=9)
    ax.set_title("每次重跑的 Test RMSE")
    figs["runs"] = _png(fig)

    # 2. 兩兩差異（A/A）
    if len(pair_abs):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.hist(pair_abs, bins=min(30, max(5, len(pair_abs) // 2)), color="#4C6EF5", alpha=.85, edgecolor="white")
        p95 = np.percentile(pair_abs, 95)
        ax.axvline(p95, color="#E8590C", lw=2, ls="--", label=f"95 百分位 = {p95:.4f}")
        ax.set_xlabel("|RMSE_i − RMSE_j| (ppb)")
        ax.set_ylabel("配對數")
        ax.set_title("A/A：什麼都沒改，兩次重跑的 RMSE 差")
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#e5e7eb")
        figs["pairs"] = _png(fig)

    # 3. Bootstrap 分佈
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for (name, arr), color in zip(boot.items(), ("#2F9E44", "#F59F00")):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        ax.hist(arr, bins=60, alpha=.55, color=color, label=f"{name}：95% CI {lo:.3f} ~ {hi:.3f}")
    ax.axvline(ref_rmse, color="#E8590C", lw=2, ls="--", label=f"原實驗 {ref_rmse:.3f}")
    ax.set_xlabel("Test RMSE (ppb)")
    ax.set_title("Test 抽樣不確定性（bootstrap）")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color="#e5e7eb")
    figs["boot"] = _png(fig)
    return figs


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------
CSS = """
:root{--ink:#1f2328;--muted:#6b7280;--line:#e6e8eb}
*{box-sizing:border-box}body{margin:0;font-family:"Inter","Segoe UI","Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif;color:var(--ink);background:#f7f8fa}
main{max-width:1100px;margin:0 auto;padding:30px 22px 60px}
h1{font-size:26px;margin:0 0 6px}.sub{color:var(--muted);margin:0 0 18px}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.08em;color:#374151;margin:32px 0 12px;display:flex;align-items:center;gap:10px}
h2::before{content:"";width:10px;height:10px;border-radius:3px;background:#4C6EF5}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.kpi .l{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600}
.kpi .v{font:700 24px "JetBrains Mono","Consolas",monospace;margin-top:4px}
.kpi .d{font-size:12px;color:var(--muted);margin-top:2px}
.verdict{border-left:4px solid var(--vc);background:color-mix(in srgb,var(--vc) 8%,#fff);padding:14px 18px;border-radius:10px;margin:14px 0;line-height:1.7}
table{border-collapse:collapse;width:100%;font-size:13px}
th{font-size:11px;letter-spacing:.06em;color:var(--muted);text-align:right;padding:8px 10px;border-bottom:1px solid var(--line);background:#f8f9fb}
td{padding:7px 10px;text-align:right;border-top:1px solid #f1f2f4;font-family:"JetBrains Mono","Consolas",monospace}
td:first-child,th:first-child{text-align:left}
tr.repro td{background:#f3f4f6;font-weight:700}
img{width:100%;border-radius:8px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
code{background:#f3f4f6;padding:1px 6px;border-radius:5px;font-size:12.5px}
p,li{line-height:1.7}
.note{font-size:13px;color:#4b5563}
"""


def build_html(s: dict, runs: pd.DataFrame, figs: dict[str, str]) -> str:
    ref, sd = s["reference"], s["seed_runs"]
    rep = s["reproducibility"]
    rc = "#2F9E44" if rep.get("identical") else "#E8590C"
    rep_txt = ("✅ 重跑原 seed 的結果與原實驗<b>完全一致</b>，實驗可重現。" if rep.get("identical")
               else f"⚠ 重跑原 seed 與原實驗差 {rep.get('delta_rmse', float('nan')):+.5f} ppb：可能是執行緒數、套件版本或資料不同，"
                    "請比對 environment；在解決前，seed 波動的結論仍成立，但不同時間跑的實驗不能直接比較。") if rep else "（未執行）"
    thr = s["thresholds"]
    rows = "".join(
        f'<tr class="{r.kind}"><td>{ {"repro": "重跑原 seed", "seed": "換 seed", "optuna": "換 Optuna seed"}[r.kind]}</td><td>{r.seed}</td>'
        f"<td>{r.RMSE:.4f}</td><td>{r.RMSE - ref['RMSE']:+.4f}</td><td>{r.r:.4f}</td><td>{r.R2:.4f}</td><td>{r.MD:+.4f}</td>"
        f"<td>{r.MAPE:.2f}</td><td>{int(r.best_iteration) + 1}</td></tr>" for r in runs.itertuples())
    bt = "".join(f"<tr><td>{k}</td><td>{v['mean']:.4f}</td><td>{v['sd']:.4f}</td><td>{v['ci_lo']:.4f} ~ {v['ci_hi']:.4f}</td>"
                 f"<td>{v['ci_hi'] - v['ci_lo']:.4f}</td><td>{v['n_units']}</td></tr>" for k, v in s["bootstrap"].items())
    opt = s.get("optuna_runs")
    opt_kpi = (f'<div class="kpi"><div class="l">Optuna 波動 sd</div><div class="v">{opt["sd"]:.4f}</div>'
               f'<div class="d">{opt["n"]} 次重新搜尋，範圍 {opt["min"]:.3f} ~ {opt["max"]:.3f}</div></div>') if opt else ""
    return f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>雜訊底線 · {html.escape(s['reference_dir_name'])}</title>
<style>{CSS}</style></head><body><main>
<h1>基準模型 RMSE 的雜訊底線</h1>
<p class="sub">參考實驗：<code>{html.escape(s['reference_dir'])}</code><br>{html.escape(s['reference_label'])} · 產生時間 {s['created']}</p>

<div class="kpis">
  <div class="kpi"><div class="l">原實驗 RMSE</div><div class="v">{ref['RMSE']:.4f}</div><div class="d">r {ref['r']:.3f} · R² {ref['R2']:.3f} · N {ref['N']:,} · 排名 {s['reference_rank']['rank']}/{s['reference_rank']['of']}</div></div>
  <div class="kpi"><div class="l">Seed 波動 sd</div><div class="v">{sd['sd']:.4f}</div><div class="d">{sd['n']} 次，範圍 {sd['min']:.3f} ~ {sd['max']:.3f}</div></div>
  <div class="kpi"><div class="l">A/A 門檻（P95）</div><div class="v">{thr['aa_p95']:.4f}</div><div class="d">兩次重跑的 RMSE 差，95% 落在此內</div></div>
  <div class="kpi"><div class="l">測站 bootstrap 95% CI 寬</div><div class="v">{s['bootstrap']['測站 cluster']['ci_hi'] - s['bootstrap']['測站 cluster']['ci_lo']:.3f}</div><div class="d">換一批測站時 RMSE 的不確定性</div></div>
  {opt_kpi}
</div>

<div class="verdict" style="--vc:{rc}"><b>可重現性：</b>{rep_txt}</div>
<div class="verdict" style="--vc:#4C6EF5"><b>結論：</b>{s['conclusion']}</div>

<h2>每次重跑</h2>
<div class="card"><img src="{figs['runs']}"></div>
<div class="grid2" style="margin-top:14px">
  <div class="card">{'<img src="' + figs['pairs'] + '">' if 'pairs' in figs else '重跑次數不足，無法計算 A/A'}</div>
  <div class="card note"><b>怎麼讀</b><ul>
    <li><b>Seed 波動 sd</b>：固定資料與超參數、只換 XGBoost 的隨機種子（subsample / colsample 抽樣）時 RMSE 的標準差。</li>
    <li><b>A/A 門檻</b>：任兩次重跑之間 RMSE 差的 95 百分位。之後改特徵或設定，若 |ΔRMSE| 小於這個值，和換 seed 沒有分別。</li>
    <li><b>建議門檻</b> = max(A/A P95, 2 × sd) = <b>{thr['recommended']:.4f} ppb</b>（{thr['recommended_pct']:.2f}% of RMSE）。</li>
  </ul></div>
</div>
<div class="card" style="margin-top:14px;overflow-x:auto"><table>
<thead><tr><th>類型</th><th>seed</th><th>RMSE</th><th>Δ vs 原實驗</th><th>r</th><th>R²</th><th>MD</th><th>MAPE</th><th>n_trees</th></tr></thead>
<tbody>{rows}</tbody></table></div>

<h2>Test 抽樣不確定性</h2>
<div class="card"><img src="{figs['boot']}"></div>
<div class="card" style="margin-top:14px"><table>
<thead><tr><th>Bootstrap 單位</th><th>平均</th><th>sd</th><th>95% CI</th><th>CI 寬</th><th>單位數</th></tr></thead><tbody>{bt}</tbody></table>
<p class="note">以原實驗的 test 預測做 {s['n_bootstrap']} 次 bootstrap。<b>測站 cluster</b>：有放回地重抽測站（同一站的逐時資料一起抽），
代表「換一批測站」時的不確定性；<b>日 block</b>：有放回地重抽日期，代表「換一段時間」時的不確定性。同一站、同一天的逐時資料彼此相關，不能逐筆重抽。
這兩個 CI 用來判斷<b>單一模型的 RMSE 有多可靠</b>；比較兩個模型時，請用相同重抽樣本的「成對差」（之後的 feature_eval 會做），會比各自 CI 是否重疊靈敏得多。</p></div>

<h2>設定</h2>
<div class="card note">資料、切分、缺值處理、early stopping 完全沿用參考實驗的 <code>config_used.yaml</code>；超參數來自 <code>best_params.json</code>
（n_estimators 為上限，ES = {s['early_stopping']}）。環境：seed 參考值 {s['environment']['seed']}、{s['environment']['threads_used']} threads、
xgboost {s['environment']['packages'].get('xgboost')}、{html.escape(str(s['environment']['hostname']))}。耗時 {s['elapsed_seconds'] / 60:.1f} 分鐘。</div>
</main></body></html>"""


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    if args.ref:
        ref_dir = Path(args.ref).resolve()
    elif args.batch:
        ref_dir = (Path(args.batch) / args.group / "temporal").resolve()
    else:
        sys.exit("請指定 batch 資料夾或 --ref")
    if not (ref_dir / "config_used.yaml").exists():
        sys.exit(f"找不到參考實驗：{ref_dir}")
    tag = f"{ref_dir.parent.parent.name}_{ref_dir.parent.name}"
    out = Path(args.output_dir).resolve() if args.output_dir else ROOT / "outputs" / "noise_floor" / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"
    ensure_dir(out)
    log = setup_logging(out / "noise_floor.log")
    t0 = time.time()

    cfg = read_yaml(ref_dir / "config_used.yaml")
    env = environment_info(cfg)
    log_environment(env, log)
    ref_summary = load_json(ref_dir / "run_summary.json")
    ref_m = ref_summary["metrics"]["test"]
    params = dict(load_json(ref_dir / "best_params.json")["params"])
    base_seed = int(cfg["project"]["seed"])
    mape_min = float((cfg.get("metrics") or {}).get("mape_min_true", 0.0))
    season = "Summer" if "06" in str(cfg["data"]["months"]) else "Spring" if "03" in str(cfg["data"]["months"]) else str(cfg["data"]["months"])
    keep = (cfg.get("training") or {}).get("keep_missing_features", False)
    label = f"80/20 Temporal · {'With' if keep else 'Without'} Missing · {season}（{cfg['data']['months']}）"
    log.info("參考實驗：%s｜%s｜原 test RMSE = %.4f", ref_dir, label, ref_m["RMSE"])

    data = rebuild(cfg, log)
    rows = []

    # 1. 可重現性：原 seed
    m, _, it = fit_and_score(data, params, base_seed, mape_min)
    rows.append({"kind": "repro", "seed": base_seed, **{k: m[k] for k in KEYS}, "best_iteration": it})
    log.info("重跑原 seed %d：RMSE %.6f（原 %.6f，差 %+.6f）", base_seed, m["RMSE"], ref_m["RMSE"], m["RMSE"] - ref_m["RMSE"])

    # 2. 換 seed
    for i in range(args.seeds):
        seed = base_seed + 1000 + i
        m, _, it = fit_and_score(data, params, seed, mape_min)
        rows.append({"kind": "seed", "seed": seed, **{k: m[k] for k in KEYS}, "best_iteration": it})
        log.info("  seed %d：RMSE %.4f", seed, m["RMSE"])

    # 4. （選用）換 Optuna seed
    if args.optuna:
        ocfg = dict(cfg["optuna"])
        n_trials = int(args.optuna_trials or ocfg.get("n_trials", 50))
        tfit, tval = temporal_val_split(data["train"], float(ocfg.get("tuning_val_fraction", 0.2)))
        f, t = data["feats"], data["target"]
        for i in range(args.optuna):
            seed = base_seed + 5000 + i
            best, _ = tune_with_optuna(dict(cfg["model"]), tfit[f], tfit[t].to_numpy(), tval[f], tval[t].to_numpy(),
                                       ocfg, n_trials, seed, mape_min)
            m, _, it = fit_and_score(data, best, seed, mape_min)
            rows.append({"kind": "optuna", "seed": seed, **{k: m[k] for k in KEYS}, "best_iteration": it})
            log.info("  Optuna seed %d（%d trials）：RMSE %.4f", seed, n_trials, m["RMSE"])

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)

    # 3. Bootstrap（原實驗的 test 預測）
    tp = pd.read_csv(ref_dir / "reports" / "test_predictions.csv")
    tgt = cfg["data"]["target"]
    y, p = tp[tgt].to_numpy(float), tp["NO2_pred"].to_numpy(float)
    boot = {"測站 cluster": cluster_bootstrap(y, p, tp[cfg["data"]["station_col"]].to_numpy(), args.bootstrap, 0),
            "日 block": cluster_bootstrap(y, p, tp[cfg["data"]["date_col"]].astype(str).to_numpy(), args.bootstrap, 1)}
    pd.DataFrame(boot).to_csv(out / "bootstrap.csv", index=False)

    seed_r = runs[runs.kind.isin(["seed", "repro"])]["RMSE"].to_numpy()
    pair_abs = np.array([abs(a - b) for a, b in itertools.combinations(seed_r, 2)])
    sd = float(np.std(seed_r, ddof=1)) if len(seed_r) > 1 else float("nan")
    aa = float(np.percentile(pair_abs, 95)) if len(pair_abs) else float("nan")
    rec = float(np.nanmax([aa, 2 * sd]))
    rep_delta = float(runs[runs.kind == "repro"]["RMSE"].iloc[0] - ref_m["RMSE"])
    summary: dict[str, Any] = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "reference_dir": str(ref_dir), "reference_dir_name": tag,
        "reference_label": label, "reference": {k: ref_m[k] for k in KEYS}, "early_stopping": data["es"],
        "reproducibility": {"delta_rmse": rep_delta, "identical": abs(rep_delta) < 1e-9},
        "seed_runs": {"n": int(len(seed_r)), "mean": float(np.mean(seed_r)), "sd": sd, "min": float(seed_r.min()), "max": float(seed_r.max())},
        "thresholds": {"aa_p95": aa, "two_sd": 2 * sd, "recommended": rec, "recommended_pct": rec / ref_m["RMSE"] * 100},
        "bootstrap": {k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "ci_lo": float(np.percentile(v, 2.5)),
                          "ci_hi": float(np.percentile(v, 97.5)),
                          "n_units": int(tp[cfg["data"]["station_col" if k.startswith("測站") else "date_col"]].nunique())}
                      for k, v in boot.items()},
        "n_bootstrap": args.bootstrap, "environment": env,
    }
    o = runs[runs.kind == "optuna"]["RMSE"].to_numpy()
    if len(o):
        summary["optuna_runs"] = {"n": int(len(o)), "mean": float(o.mean()), "sd": float(np.std(o, ddof=1)) if len(o) > 1 else float("nan"),
                                  "min": float(o.min()), "max": float(o.max())}
    bci = summary["bootstrap"]["測站 cluster"]
    summary["conclusion"] = (
        f"只換 seed 時，RMSE 的標準差約 {sd:.4f} ppb，兩次重跑最多差約 {aa:.4f} ppb（P95）。"
        f"之後改特徵或設定，<b>ΔRMSE 至少要超過 {rec:.4f} ppb（約 {rec / ref_m['RMSE'] * 100:.2f}%）</b>才能排除訓練隨機性。"
        f"另一方面，換一批測站時 RMSE 的 95% CI 為 {bci['ci_lo']:.3f} ~ {bci['ci_hi']:.3f}（寬 {bci['ci_hi'] - bci['ci_lo']:.3f} ppb），"
        + (f"約是 seed 波動 sd 的 {(bci['ci_hi'] - bci['ci_lo']) / sd:.0f} 倍——單看一次 test RMSE 的高低，主要的不確定性來自「測到哪些站」，"
           "比較模型時必須用相同測站的成對差。" if sd > 0 and (bci['ci_hi'] - bci['ci_lo']) > 4 * sd
           else "與 seed 波動同一量級。")
        + (f"換 Optuna seed 重新搜尋超參數時，RMSE 的標準差為 {summary['optuna_runs']['sd']:.4f} ppb。" if len(o) > 1 else ""))
    rank = int((seed_r < ref_m["RMSE"] - 1e-12).sum()) + 1
    summary["reference_rank"] = {"rank": rank, "of": int(len(seed_r)), "mean_minus_ref": float(np.mean(seed_r) - ref_m["RMSE"])}
    summary["conclusion"] += (f"原實驗（seed {base_seed}）的 RMSE 在 {len(seed_r)} 次重跑中排第 {rank}（1 = 最好）；"
                              f"各 seed 的平均 RMSE 為 {np.mean(seed_r):.4f}，比原實驗{'高' if np.mean(seed_r) > ref_m['RMSE'] else '低'} "
                              f"{abs(np.mean(seed_r) - ref_m['RMSE']):.4f} ppb"
                              + ("——原實驗剛好偏幸運，報告時用多個 seed 的平均較具代表性。" if rank <= max(1, len(seed_r) // 5) else "。"))
    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    save_json(summary, out / "summary.json")

    figs = make_figures(runs, ref_m["RMSE"], boot, pair_abs)
    (out / "report.html").write_text(build_html(summary, runs, figs), encoding="utf-8")
    log.info("完成（%.1f 分鐘）：%s", summary["elapsed_seconds"] / 60, out / "report.html")
    print(f"REPORT={out / 'report.html'}")


if __name__ == "__main__":
    main()
