#!/usr/bin/env python
"""【Entry Point】實驗一：Temporal Blocked 5-Fold CV + Optuna（不用 ensemble、無 validation set）。

流程：
  1. 載入資料 → 依「日期」均分成 5 段連續區間（切分在缺值處理之前，各折時段固定）
  2. 缺值稽核：依 training.keep_missing_features 判定每一列可否使用；train 與 test 用同一條規則
     （evaluation.filter_test_like_training = true 時，Without Missing 組的 test 也剔除特徵缺值的列）
  3. 超參數：config → --params → Optuna（目標 = 同一組 5 折的 pooled OOF RMSE，樹數一起搜尋）
  4. 以最佳超參數重跑 5 折 → OOF 預測 = 主要評估（每折模型只預測自己沒看過的那段時間）
  5. 以全部可用資料 + 最佳超參數重新訓練「單一最終模型」→ 存檔、SHAP、全台地圖（不做 ensemble）

範例：
    python scripts/train_cv.py --months 06-08 --optuna-trials 50 --skip-maps
    python scripts/train_cv.py --months 03-05 --params path/to/best_params.json
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import dump_config, get, load_config, resolve_path  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    HOUR_COL, TIME_COL, audit_and_filter_training, blocking_features, load_dataset, months_tag, parse_months,
)
from src.data.splits import temporal_kfold  # noqa: E402
from src.models.predictor import (  # noqa: E402
    PRED_COL, LoadedModel, make_dmatrix, map_hours, predict_booster, save_model, spatial_means,
)
from src.models.trainer import (  # noqa: E402
    learning_curves, load_params_file, save_hyperparams, train_xgb, tune_with_cv, write_optuna_report,
)
from src.utils import environment_info, ensure_dir, log_environment, save_json, setup_logging, timestamp  # noqa: E402
from src.visualization import plots  # noqa: E402
from src.visualization.metrics import METRIC_NAMES, compute_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="實驗一：Temporal Blocked K-Fold CV XGBoost（NO2_gnd）")
    ap.add_argument("--config", default=str(ROOT / "configs" / "exp_cv.yaml"), help="實驗 YAML")
    ap.add_argument("--base", default=str(ROOT / "configs" / "base.yaml"), help="共用 YAML")
    ap.add_argument("--months", help="月份範圍，例如 03-05、06-08")
    ap.add_argument("--n-folds", type=int, help="折數（預設 cv.n_folds = 5）")
    ap.add_argument("--optuna-trials", type=int, help="Optuna trial 數；0 = 不調參")
    ap.add_argument("--params", help="指定超參數檔（.json / hyperparameters.csv）；有 Optuna 時以 Optuna 結果為準")
    ap.add_argument("--output-dir", help="輸出目錄（預設 outputs/cv/<時間>_<月份>）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="覆寫任意設定，可重複")
    ap.add_argument("--skip-shap", action="store_true")
    ap.add_argument("--skip-maps", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.base, args.set)
    if args.months:
        cfg["data"]["months"] = args.months
    if args.optuna_trials is not None:
        cfg["optuna"]["n_trials"] = args.optuna_trials
    if args.n_folds:
        cfg["cv"]["n_folds"] = args.n_folds
    cfg["training"]["early_stopping_rounds"] = 0  # CV 沒有 validation set

    months = parse_months(cfg["data"]["months"])
    k_folds = int(cfg["cv"]["n_folds"])
    run_dir = (Path(args.output_dir).resolve() if args.output_dir
               else resolve_path(cfg["paths"]["output_root"]) / "cv" / f"{timestamp()}_{months_tag(months)}")
    fig_dir, map_dir = ensure_dir(run_dir / "figures"), ensure_dir(run_dir / "figures" / "maps")
    rep_dir, audit_dir = ensure_dir(run_dir / "reports"), ensure_dir(run_dir / "data_audit")
    log = setup_logging(run_dir / "train_cv.log")
    plots.setup_style(cfg)

    d = cfg["data"]
    target, sc, unit = d["target"], d["station_col"], d.get("target_unit", "ppb")
    seed = int(cfg["project"]["seed"])
    mape_min = float(get(cfg, "metrics.mape_min_true", 0.0))
    filter_test = bool(get(cfg, "evaluation.filter_test_like_training", True))
    policy = get(cfg, "training.keep_missing_features", False)
    t0 = time.time()
    log.info("實驗一 Temporal %d-Fold CV｜月份 %s｜輸出 %s", k_folds, months, run_dir)
    env = environment_info(cfg)
    log_environment(env, log)

    # ---------------------------------------------------------------- 1. 資料 + 折（在缺值處理之前，各折時段固定）
    df, spec = load_dataset(cfg, months)
    feats = spec.feature_cols
    log.info("Temporal blocked %d-fold（以日為單位、依時間順序切成連續區間）：", k_folds)
    folds = temporal_kfold(df, k_folds)

    # ---------------------------------------------------------------- 2. 缺值稽核（全部資料一次判定；train / test 同一條規則）
    kept, audit = audit_and_filter_training(df, feats, cfg, audit_dir, tag="all")
    usable = df.index.isin(kept.index)                       # 可訓練：特徵規則 + target 非缺值
    blocking = blocking_features(feats, cfg)
    feat_ok = ~df[blocking].isna().any(axis=1).to_numpy() if blocking else np.ones(len(df), bool)
    eval_ok = feat_ok if filter_test else np.ones(len(df), bool)  # test：只依特徵規則（target 缺值者算分時自動排除）
    log.info("Test 缺值處理：%s", "比照訓練集規則過濾（evaluation.filter_test_like_training=true）" if filter_test
             else "不過濾，含 NaN 特徵的列照樣預測")

    fold_sets = []
    for f in folds:
        te_m = f["test_mask"]
        tr = df[~te_m & usable]
        te = df[te_m & eval_ok].copy()
        te["fold"] = f["fold"]
        n_te_all = int(te_m.sum())
        fold_sets.append((f, tr, te, {
            "fold": f["fold"], "start": f["start"], "end": f["end"], "n_days": f["n_days"],
            "n_train_raw": int((~te_m).sum()), "n_train": len(tr),
            "n_test_raw": n_te_all, "n_test_dropped_feature_nan": int((te_m & ~eval_ok).sum()), "n_test": len(te),
            "n_test_nan_features": int(te[feats].isna().any(axis=1).sum()),
            "n_eval": int(te[target].notna().sum()),
        }))
        log.info("Fold %d：train %d 列（原 %d）｜test %d 列（原 %d，剔除特徵缺值 %d）｜評估 %d",
                 f["fold"], len(tr), int((~te_m).sum()), len(te), n_te_all, int((te_m & ~eval_ok).sum()),
                 fold_sets[-1][3]["n_eval"])

    # ---------------------------------------------------------------- 3. 超參數
    params = dict(cfg["model"])
    params_source = "configs/base.yaml:model"
    if args.params:
        p, ppath = load_params_file(args.params, cfg)
        params.update(p)
        params_source = str(ppath)
        log.info("載入超參數 %s：%s", ppath, p)
    n_trials = int(cfg["optuna"].get("n_trials", 0))
    best_cv_rmse, tuning_info = None, None
    if n_trials > 0:
        cv_data = [(tr[feats], tr[target].to_numpy(), te.loc[te[target].notna(), feats], te.loc[te[target].notna(), target].to_numpy())
                   for _, tr, te, _ in fold_sets]
        params, study = tune_with_cv(params, cv_data, cfg["optuna"], n_trials, seed, mape_min, label="temporal-cv")
        best_cv_rmse = float(study.best_value)
        params_source = f"optuna ({n_trials} trials, temporal {k_folds}-fold CV)"
        tuning_info = {"n_trials": n_trials, "n_folds": k_folds, "objective": "pooled OOF RMSE（同一組折）",
                       "best_cv_rmse": best_cv_rmse}
        rp = write_optuna_report(study, cfg["optuna"], rep_dir, {
            "months": months,
            "objective_text": f"* **目標函數**：最小化 temporal blocked {k_folds}-fold CV 的 pooled OOF RMSE（ppb）。"
                              "每個 trial 依序訓練 5 個模型，各自預測沒看過的那段時間；與最後報告的 CV 用同一組折，分數略偏樂觀。",
            "n_estimators_text": "* **n_estimators**：沒有 validation set、不使用 early stopping，因此樹數直接列入搜尋空間。",
            "pruner_text": f"* **Pruner**：`{type(study.pruner).__name__}`。每做完一折回報累計 OOF RMSE，與已完成 trial 在同一折數的中位數比較，"
                           f"落後就提前終止（前 {cfg['optuna'].get('n_startup_trials', 10)} 個 trial 不剪枝）。",
            "data_text": "* 調參資料：各折 train " + "、".join(f"{len(tr):,}" for _, tr, _, _ in fold_sets) + f" 列；月份 {months}。",
        })
        log.info("Optuna 報告：%s", rp)
    params["early_stopping_rounds"] = 0

    params_payload = {"params": params, "source": params_source, "optuna_best_val_rmse": best_cv_rmse,
                      "optuna_objective": "temporal_cv_oof_rmse" if n_trials > 0 else None, "months": months,
                      "created": datetime.now().isoformat(timespec="seconds"), "run_dir": str(run_dir)}
    best_params_path = save_json(params_payload, run_dir / "best_params.json")

    # ---------------------------------------------------------------- 4. 5 折 OOF（主要評估）
    oof_parts, fold_rows = [], []
    every = int(cfg["training"]["curve_eval_every"])
    for f, tr, te, info in fold_sets:
        log.info("─" * 78)
        log.info("Fold %d/%d：test %s ~ %s", f["fold"], k_folds, f["start"], f["end"])
        res = train_xgb(params, tr[feats], tr[target].to_numpy(), None, None, 0, seed)
        te[PRED_COL] = predict_booster(res.booster, te[feats], res.best_iteration)
        oof_parts.append(te)
        mm = compute_metrics(te[target], te[PRED_COL], mape_min)
        fold_rows.append({**info, **{k: mm[k] for k in METRIC_NAMES}, "n_trees": res.n_rounds_trained})
        log.info("Fold %d | %s", f["fold"], "  ".join(f"{n}={mm[n]:.4f}" for n in METRIC_NAMES) + f"  N={mm['N']}")
        curves = learning_curves(res.booster, {"train": (tr[feats], tr[target].to_numpy()),
                                               "test": (te[feats], te[target].to_numpy())}, every, mape_min)
        curves.to_csv(rep_dir / f"learning_curves_fold_{f['fold']}.csv", index=False)
        plots.plot_learning_curves(curves, fig_dir / "training_curves" / f"training_curves_fold_{f['fold']}.png", cfg,
                                   f"Temporal CV fold {f['fold']} – test {f['start']:%m-%d} ~ {f['end']:%m-%d}", None)
    oof = pd.concat(oof_parts, ignore_index=True)
    m = {"cv_oof": compute_metrics(oof[target], oof[PRED_COL], mape_min)}
    log.info("CV OOF（%d 折合併）| %s", k_folds, "  ".join(f"{n}={m['cv_oof'][n]:.4f}" for n in METRIC_NAMES) + f"  N={m['cv_oof']['N']}")
    rm = np.array([r["RMSE"] for r in fold_rows])
    log.info("各折 RMSE：%s（平均 %.4f、sd %.4f）", np.round(rm, 4).tolist(), rm.mean(), rm.std(ddof=1) if len(rm) > 1 else 0)
    pd.DataFrame(fold_rows).to_csv(rep_dir / "folds.csv", index=False)

    out_cols = [c for c in (sc, d.get("station_name_col"), d["date_col"], d["hour_col"], TIME_COL) if c in oof.columns]
    pred_out = oof[out_cols + ["fold", target, PRED_COL]].copy()
    pred_out["n_missing_features"] = oof[feats].isna().sum(axis=1).to_numpy()
    pred_out.to_csv(rep_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 5. 最終模型（全部可用資料，單一模型）
    log.info("─" * 78)
    log.info("最終模型：以全部可用資料 %d 列 + 最佳超參數重新訓練（不做 ensemble），供 SHAP 與全台地圖使用", int(usable.sum()))
    full = df[usable].copy()
    res = train_xgb(params, full[feats], full[target].to_numpy(), None, None, 0, seed)
    meta = {"name": "cv_final", "feature_spec": spec.to_dict(), "feature_cols": feats, "target": target,
            "best_iteration": res.best_iteration, "n_rounds_trained": res.n_rounds_trained,
            "keep_missing_features": policy, "params": params, "months": months,
            "trained_on": "all usable rows (no hold-out)", "trained_at": datetime.now().isoformat(timespec="seconds")}
    model_path = save_model(res.booster, run_dir / "model", meta)
    log.info("模型已儲存：%s", model_path)
    full[PRED_COL] = predict_booster(res.booster, full[feats], res.best_iteration)

    # ---------------------------------------------------------------- 6. 圖：最終模型 in-sample vs CV OOF、逐時、Hourly Mean
    tt = plots.plot_train_test_scatters(full[target], full[PRED_COL], oof[target], oof[PRED_COL], fig_dir, cfg, unit, mape_min,
                                        labels=("Final model, all training data", f"{k_folds}-fold CV, out-of-fold"))
    m["train_all"] = tt["train"]
    full[out_cols + [target, PRED_COL]].to_csv(rep_dir / "train_predictions.csv.gz", index=False, compression="gzip")
    plots.plot_hourly_scatters(oof, HOUR_COL, target, PRED_COL, fig_dir / "hourly_scatter", cfg, unit, mape_min,
                               title_label=f"{k_folds}-fold CV OOF")
    metrics_by_hour = {int(h): compute_metrics(g[target], g[PRED_COL], mape_min) for h, g in oof.groupby(HOUR_COL)}
    by_station = bool(get(cfg, "evaluation.hourly_mean_by_station", True))
    keys = [sc, HOUR_COL] if by_station else [HOUR_COL]
    hourly_mean = (oof.dropna(subset=[target]).groupby(keys, observed=True)
                   .agg(gt=(target, "mean"), pred=(PRED_COL, "mean"), n_days=(target, "size")).reset_index())
    hourly_mean.to_csv(rep_dir / "test_hourly_mean.csv", index=False)
    m["cv_hourly_mean"] = compute_metrics(hourly_mean["gt"], hourly_mean["pred"], mape_min)
    plots.plot_density_scatter(hourly_mean["gt"], hourly_mean["pred"], m["cv_hourly_mean"],
                               fig_dir / "density_scatter_test_hourly_mean_over_period.png", cfg,
                               "GROUND TRUTH vs Model\n(CV OOF, Hourly Mean)", unit)
    for k, v in m.items():
        log.info("%-15s | %s", k, "  ".join(f"{n}={v[n]:.4f}" for n in METRIC_NAMES) + f"  N={v['N']}")

    # ---------------------------------------------------------------- 7. SHAP（最終模型）
    if not args.skip_shap:
        n_s = min(len(full), int(get(cfg, "shap.max_samples", 5000)))
        sample = full.sample(n_s, random_state=seed)
        contrib = res.booster.predict(make_dmatrix(sample[feats]), pred_contribs=True, iteration_range=(0, res.best_iteration + 1))
        shap_vals = contrib[:, :-1]
        _, _, imp = plots.plot_shap(shap_vals, sample[feats], fig_dir, cfg, int(get(cfg, "shap.max_display", 20)))
        imp.to_csv(rep_dir / "shap_feature_importance.csv", index=False)
        log.info("SHAP：%d 筆樣本（最終模型），前 5 重要特徵 %s", n_s, list(imp["feature"].head(5)))

    # ---------------------------------------------------------------- 8. 全台地圖（選用；批次執行改由 predict_map.py 產生）
    map_mode = None
    if not args.skip_maps:
        lm = LoadedModel(res.booster, meta, model_path)
        sr = spatial_means(cfg, [lm], months, df)
        map_mode = sr.mode
        hours = map_hours(sr.hourly, cfg)
        agg = sr.hourly[sr.hourly[HOUR_COL].isin(hours)].copy()
        sr.period.to_csv(rep_dir / "map_period_mean.csv", index=False)
        agg.to_csv(rep_dir / "map_hourly_mean.csv", index=False)
        pal = plots.load_palette(cfg, agg[PRED_COL].to_numpy())
        agg["_label"] = agg[HOUR_COL].map(lambda h: f"{int(h):02d} LT")
        plots.plot_map_panels(agg, "_label", [f"{h:02d} LT" for h in hours], d["lon_col"], d["lat_col"], PRED_COL,
                              map_dir / "maps_overview.png", cfg, f"Mean predicted NO2 by hour ({run_dir.name})", map_mode, palette=pal)

    # ---------------------------------------------------------------- 9. 輸出
    hp_csv, _ = save_hyperparams(params, 0, rep_dir)
    summary = {
        "experiment": "cv", "months": months, "n_folds": k_folds, "run_dir": str(run_dir), "model_path": str(model_path),
        "best_params_path": str(best_params_path), "params_source": params_source, "params": params,
        "missing_value_audit": {k: audit[k] for k in ("n_total", "n_dropped", "n_kept", "dropped_pct")},
        "data_flow": {
            "loaded": {"n_rows": len(df), "n_stations": int(df[sc].nunique()), "start": df[TIME_COL].min(), "end": df[TIME_COL].max()},
            "filter": {"n_total": audit["n_total"], "n_dropped_feature_nan": audit["n_dropped_feature_nan"],
                       "n_dropped_target_nan": audit["n_dropped_target_nan_only"], "n_kept": audit["n_kept"],
                       "n_kept_with_missing": audit.get("n_kept_with_missing_features", 0), "policy": policy,
                       "filter_test": filter_test},
            "folds": fold_rows, "optuna": tuning_info,
            "final": {"n_fit": int(usable.sum()), "n_val": 0, "es": 0},
        },
        "folds": fold_rows,
        "metrics": m, "metrics_by_fold_rmse": {"mean": float(rm.mean()), "sd": float(rm.std(ddof=1)) if len(rm) > 1 else 0.0},
        "metrics_test_by_hour": metrics_by_hour, "map_mode": map_mode, "hyperparameters_csv": str(hp_csv),
        "elapsed_seconds": round(time.time() - t0, 1), "environment": env,
    }
    save_json(summary, run_dir / "run_summary.json")
    pd.DataFrame(m).T.to_csv(rep_dir / "metrics_summary.csv")
    dump_config(cfg, run_dir / "config_used.yaml")

    # MLflow：batch 跑完後由 scripts/mlflow_log.py 統一記錄（run_all_experiments.py --mlflow）

    log.info("完成，耗時 %.1f 秒", time.time() - t0)
    print(f"RUN_DIR={run_dir}")
    print(f"MODEL_PATH={model_path}")
    print(f"PARAMS_PATH={best_params_path}")


if __name__ == "__main__":
    main()
