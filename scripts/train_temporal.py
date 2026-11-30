#!/usr/bin/env python
"""【Entry Point】實驗一：80/20 Temporal Split 訓練 + Optuna + SHAP + 逐時地圖（Hr 8–15 共 8 張）+ 兩種 Density Scatter。

範例：
    python scripts/train_temporal.py --months 03-05 --optuna-trials 50 --early-stopping-rounds 50
    python scripts/train_temporal.py --months 03-05 --params latest --early-stopping-rounds 0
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
    HOUR_COL, TIME_COL, audit_and_filter_training, load_dataset, months_tag, parse_months,
)
from src.data.splits import temporal_split, temporal_val_split  # noqa: E402
from src.models.predictor import (  # noqa: E402
    PRED_COL, LoadedModel, make_dmatrix, map_hours, predict_booster, save_model, spatial_means,
)
from src.models.trainer import (  # noqa: E402
    latest_params_path, learning_curves, load_params_file, save_hyperparams, train_xgb, tune_with_optuna,
    write_optuna_report,
)
from src.utils import environment_info, log_environment, ensure_dir, mlflow_run, save_json, setup_logging, timestamp  # noqa: E402
from src.visualization import plots  # noqa: E402
from src.visualization.metrics import METRIC_NAMES, compute_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="實驗一：80/20 Temporal Split XGBoost（NO2_gnd）")
    ap.add_argument("--config", default=str(ROOT / "configs" / "exp_temporal.yaml"), help="實驗 YAML")
    ap.add_argument("--base", default=str(ROOT / "configs" / "base.yaml"), help="共用 YAML")
    ap.add_argument("--months", help="月份範圍，例如 03-05、11-02、3,4,7")
    ap.add_argument("--optuna-trials", type=int, help="Optuna trial 數；0 = 不調參")
    ap.add_argument("--params", help="latest = 讀取上次 Optuna 最佳參數；或指定 .json/.csv 路徑")
    ap.add_argument("--early-stopping-rounds", type=int, help="0 = 不切 validation set")
    ap.add_argument("--output-dir", help="輸出目錄（預設 outputs/temporal/<時間>_<月份>）")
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
    if args.early_stopping_rounds is not None:
        cfg["training"]["early_stopping_rounds"] = args.early_stopping_rounds

    months = parse_months(cfg["data"]["months"])
    run_dir = (Path(args.output_dir).resolve() if args.output_dir
               else resolve_path(cfg["paths"]["output_root"]) / "temporal" / f"{timestamp()}_{months_tag(months)}")
    fig_dir, map_dir = ensure_dir(run_dir / "figures"), ensure_dir(run_dir / "figures" / "maps")
    rep_dir, audit_dir = ensure_dir(run_dir / "reports"), ensure_dir(run_dir / "data_audit")
    log = setup_logging(run_dir / "train_temporal.log")
    plots.setup_style(cfg)

    d = cfg["data"]
    target, sc, unit = d["target"], d["station_col"], d.get("target_unit", "ppb")
    seed = int(cfg["project"]["seed"])
    es = int(cfg["training"]["early_stopping_rounds"])
    mape_min = float(get(cfg, "metrics.mape_min_true", 0.0))
    t0 = time.time()
    log.info("實驗一 Temporal Split｜月份 %s｜輸出 %s", months, run_dir)
    env = environment_info(cfg)
    log_environment(env, log)

    # ---------------------------------------------------------------- 1. 資料
    df, spec = load_dataset(cfg, months)
    feats = spec.feature_cols

    # ---------------------------------------------------------------- 2. 80/20 切分（在過濾 NaN 之前，確保 test 時段固定）
    train_all, test, split_info = temporal_split(df, float(cfg["split"]["train_fraction"]))

    # ---------------------------------------------------------------- 3. 訓練集 missing value 稽核與過濾
    train, audit = audit_and_filter_training(train_all, feats, cfg, audit_dir, tag="train")
    n_test_nan_feat = int(test[feats].isna().any(axis=1).sum())
    n_test_nan_tgt = int(test[target].isna().sum())
    log.info("Test set 不過濾：%d 列中 %d 列含 NaN feature（仍送入 XGBoost 預測）；%d 列 target 為 NaN（僅算分時排除）",
             len(test), n_test_nan_feat, n_test_nan_tgt)

    # ---------------------------------------------------------------- 4. Validation（ES>0 才切）
    tuning_info: dict | None = None
    if es > 0:
        fit, val = temporal_val_split(train, float(cfg["training"]["val_fraction"]))
    else:
        fit, val = train, None
        log.info("early_stopping_rounds=0 → 不使用 validation set，以完整 80% 訓練集訓練滿 n_estimators")

    # ---------------------------------------------------------------- 5. 超參數：config → --params → Optuna（後者優先）
    params = dict(cfg["model"])
    params_source = "configs/base.yaml:model"
    if args.params:
        p, ppath = load_params_file(args.params, cfg)
        params.update(p)
        params_source = str(ppath)
        log.info("載入超參數 %s：%s", ppath, p)

    n_trials = int(cfg["optuna"].get("n_trials", 0))
    best_val_rmse = None
    if n_trials > 0:
        tv_frac = float(cfg["optuna"].get("tuning_val_fraction", 0.2))
        tfit, tval = temporal_val_split(train, tv_frac)
        tuning_info = {"n_trials": n_trials, "val_fraction": tv_frac, "n_fit": len(tfit), "n_val": len(tval),
                       "val_start": tval[TIME_COL].min()}
        params, study = tune_with_optuna(params, tfit[feats], tfit[target].to_numpy(), tval[feats], tval[target].to_numpy(),
                                         cfg["optuna"], n_trials, seed, mape_min)
        best_val_rmse = float(study.best_value)
        params_source = f"optuna ({n_trials} trials)"
        rp = write_optuna_report(study, cfg["optuna"], rep_dir, {
            "tuning_val_fraction": tv_frac, "n_fit": len(tfit), "n_val": len(tval), "months": months})
        log.info("Optuna 報告：%s", rp)
    params["early_stopping_rounds"] = es

    params_payload = {
        "params": params, "source": params_source, "optuna_best_val_rmse": best_val_rmse, "months": months,
        "created": datetime.now().isoformat(timespec="seconds"), "run_dir": str(run_dir),
    }
    best_params_path = save_json(params_payload, run_dir / "best_params.json")
    if n_trials > 0:  # 只有真的跑過 Optuna 才更新 latest（供 --params latest / 實驗二使用）
        save_json(params_payload, latest_params_path(cfg))
        log.info("已更新 %s", latest_params_path(cfg))

    # ---------------------------------------------------------------- 6. 訓練最終模型
    res = train_xgb(params, fit[feats], fit[target].to_numpy(),
                    None if val is None else val[feats], None if val is None else val[target].to_numpy(), es, seed)
    meta = {
        "name": "temporal", "feature_spec": spec.to_dict(), "feature_cols": feats, "target": target,
        "best_iteration": res.best_iteration, "n_rounds_trained": res.n_rounds_trained,
        "keep_missing_features": get(cfg, "training.keep_missing_features", False), "params": params,
        "months": months, "split": split_info, "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    model_path = save_model(res.booster, run_dir / "model", meta)
    log.info("模型已儲存：%s", model_path)

    # ---------------------------------------------------------------- 7. 逐輪指標 → 訓練收斂趨勢圖
    sets = {"train": (fit[feats], fit[target].to_numpy())}
    if val is not None:
        sets["val"] = (val[feats], val[target].to_numpy())
    sets["test"] = (test[feats], test[target].to_numpy())
    curves = learning_curves(res.booster, sets, int(cfg["training"]["curve_eval_every"]), mape_min)
    curves.to_csv(rep_dir / "learning_curves.csv", index=False)
    plots.plot_learning_curves(curves, fig_dir / "training_curves.png", cfg,
                               f"Temporal split – metrics vs. boosting round ({months_tag(months)})",
                               res.best_iteration if res.used_early_stopping else None)

    # ---------------------------------------------------------------- 8. 預測（test 不過濾 NaN）
    for part in (fit, test) + ((val,) if val is not None else ()):
        part[PRED_COL] = predict_booster(res.booster, part[feats], res.best_iteration)
    m = {"train": compute_metrics(fit[target], fit[PRED_COL], mape_min),
         "test": compute_metrics(test[target], test[PRED_COL], mape_min)}
    if val is not None:
        m["val"] = compute_metrics(val[target], val[PRED_COL], mape_min)
    for k, v in m.items():
        log.info("%-5s | %s", k, "  ".join(f"{n}={v[n]:.4f}" for n in METRIC_NAMES) + f"  N={v['N']}")

    out_cols = [c for c in (sc, d.get("station_name_col"), d["date_col"], d["hour_col"], TIME_COL) if c in test.columns]
    pred_out = test[out_cols + [target, PRED_COL]].copy()
    pred_out["n_missing_features"] = test[feats].isna().sum(axis=1).to_numpy()
    pred_out.to_csv(rep_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 9. 兩種 Density Scatter Plot（Over Period）
    period = f"{test[TIME_COL].min():%Y-%m-%d} ~ {test[TIME_COL].max():%Y-%m-%d}"
    # (a) 原始樣本點級別：test set 每一筆有效（target 非 NaN）的小時資料各為一點
    # 最終模型對「全部訓練集」（缺值處理後的 fit + validation）與 test set 各畫一張，共用同一座標範圍
    train[PRED_COL] = predict_booster(res.booster, train[feats], res.best_iteration)
    tt = plots.plot_train_test_scatters(train[target], train[PRED_COL], test[target], test[PRED_COL], fig_dir, cfg, unit, mape_min)
    m["train_all"] = tt["train"]
    train_out = train[out_cols + [target, PRED_COL]].copy()
    train_out.to_csv(rep_dir / "train_predictions.csv.gz", index=False, compression="gzip")
    # (b) Hourly Mean 級別（「每一天同一個小時」的平均）：
    #     1) 先剔除 target 為 NaN 的列 → GT 與 Pred 的平均建立在「同一組小時」上
    #     2) 對每個小時 h（資料中為 8–15 時），把 test 期間內「每一天 h 時」的濃度取平均
    #        evaluation.hourly_mean_by_station = true（預設）：分測站計算 → 每點 = (測站, 小時)，最多 測站數 × 8 點
    #        false：所有測站合併 → 每點 = 一個小時，共 8 點
    by_station = bool(get(cfg, "evaluation.hourly_mean_by_station", True))
    keys = [sc, HOUR_COL] if by_station else [HOUR_COL]
    valid = test.dropna(subset=[target])
    hourly_mean = (valid.groupby(keys, observed=True)
                   .agg(gt=(target, "mean"), pred=(PRED_COL, "mean"), n_days=(target, "size")).reset_index())
    hourly_mean.to_csv(rep_dir / "test_hourly_mean.csv", index=False)
    m_hm = compute_metrics(hourly_mean["gt"], hourly_mean["pred"], mape_min)
    m["test_hourly_mean"] = m_hm
    hm_desc = "same hour averaged over days, per station" if by_station else "same hour averaged over days, all stations"
    # (c) 逐時 scatter：test set 每個小時（8–15 時）各一張，共用同一座標範圍
    plots.plot_hourly_scatters(test, HOUR_COL, target, PRED_COL, fig_dir / "hourly_scatter", cfg, unit, mape_min)
    metrics_by_hour = {int(h): compute_metrics(g[target], g[PRED_COL], mape_min) for h, g in test.groupby(HOUR_COL)}
    plots.plot_density_scatter(hourly_mean["gt"], hourly_mean["pred"], m_hm,
                               fig_dir / "density_scatter_test_hourly_mean_over_period.png", cfg,
                               "GROUND TRUTH vs Model\n(Test, Hourly Mean)", unit)

    # ---------------------------------------------------------------- 10. SHAP（XGBoost 原生 TreeSHAP，pred_contribs）
    if not args.skip_shap:
        n_s = min(len(test), int(get(cfg, "shap.max_samples", 5000)))
        sample = test.sample(n_s, random_state=seed)
        contrib = res.booster.predict(make_dmatrix(sample[feats]), pred_contribs=True,
                                      iteration_range=(0, res.best_iteration + 1))
        shap_vals = contrib[:, :-1]  # 最後一欄是 bias（expected value）
        _, _, imp = plots.plot_shap(shap_vals, sample[feats], fig_dir, cfg, int(get(cfg, "shap.max_display", 20)))
        imp.to_csv(rep_dir / "shap_feature_importance.csv", index=False)
        pd.DataFrame(shap_vals, columns=feats, index=sample.index).assign(expected_value=contrib[:, -1]).to_csv(
            rep_dir / "shap_values_test_sample.csv.gz", index=False, compression="gzip")
        log.info("SHAP：%d 筆 test 樣本，前 5 重要特徵 %s", n_s, list(imp["feature"].head(5)))

    # ---------------------------------------------------------------- 11. 全台 NO2 逐時平均濃度空間分佈圖（Hr 8–15 → 8 張）
    map_mode = None
    if not args.skip_maps:
        lm = LoadedModel(res.booster, meta, model_path)
        # 聚合邏輯（spatial_means 內「邊預測邊累加」）：對全部選定月份的逐小時預測，依 (小時, pixel) 取平均
        #   → 第 h 張圖 = 每個 pixel 在整段期間「每一天 h 時」預測值的平均（hourly mean）
        #   小時清單 = 訓練資料中實際存在的小時（8–15 時 → 8 張），可用 plots.map.hours 指定
        sr = spatial_means(cfg, [lm], months, df)
        map_mode = sr.mode
        lon, lat = d["lon_col"], d["lat_col"]
        hours = map_hours(sr.hourly, cfg)
        agg = sr.hourly[sr.hourly[HOUR_COL].isin(hours)].copy()
        sr.period.to_csv(rep_dir / "map_period_mean.csv", index=False)
        agg.to_csv(rep_dir / "map_hourly_mean.csv", index=False)
        pal = plots.load_palette(cfg, agg[PRED_COL].to_numpy())  # 8 張圖共用同一色階
        log.info("地圖色階上限 vmax=%.2f ppb（%s）", pal.vmax, "連續色階" if pal.continuous else "color_palette.py")
        full_period = f"{sr.start:%Y-%m-%d %H:%M} ~ {sr.end:%Y-%m-%d %H:%M}" if sr.start is not None else ""
        mname = run_dir.name
        tag = "" if map_mode == "grid" else "  [station mode]"
        labels = []
        for i, h in enumerate(hours, 1):
            lab = f"{h:02d} LT"
            labels.append(lab)
            plots.plot_spatial_map(agg[agg[HOUR_COL] == h], lon, lat, PRED_COL, map_dir / f"map_{i:02d}_{h:02d}LT.png",
                                   cfg, f"Mean predicted NO2 at {lab} ({mname}){tag}\n{full_period}  "
                                   f"({sr.n_times // max(len(hours), 1)} days, {sr.n_pixels} pixels)", map_mode, palette=pal)
        agg["_label"] = agg[HOUR_COL].map(lambda h: f"{int(h):02d} LT")
        plots.plot_map_panels(agg, "_label", labels, lon, lat, PRED_COL, map_dir / "maps_overview.png", cfg,
                              f"Mean predicted NO2 by hour ({mname}){tag}\n{full_period}  ({sr.n_pixels} pixels)", map_mode, palette=pal)
        log.info("已輸出 %d 張逐時空間分佈圖（%s 時，mode=%s）→ %s", len(hours), hours, map_mode, map_dir)

    # ---------------------------------------------------------------- 12. 超參數 CSV + 說明
    hp_csv, hp_doc = save_hyperparams(params, es, rep_dir)

    # ---------------------------------------------------------------- 13. 摘要
    summary = {
        "experiment": "temporal", "months": months, "run_dir": str(run_dir), "model_path": str(model_path),
        "best_params_path": str(best_params_path), "params_source": params_source, "split": split_info,
        "missing_value_audit": {k: audit[k] for k in ("n_total", "n_dropped", "n_kept", "dropped_pct")},
        "data_flow": {
            "loaded": {"n_rows": len(df), "n_stations": int(df[sc].nunique()),
                       "start": df[TIME_COL].min(), "end": df[TIME_COL].max()},
            "split": split_info,
            "train_filter": {"n_total": audit["n_total"], "n_dropped_feature_nan": audit["n_dropped_feature_nan"],
                             "n_dropped_target_nan": audit["n_dropped_target_nan_only"], "n_kept": audit["n_kept"],
                             "n_kept_with_missing": audit.get("n_kept_with_missing_features", 0),
                             "policy": get(cfg, "training.keep_missing_features", False)},
            "optuna": tuning_info,
            "final": {"n_fit": len(fit), "n_val": 0 if val is None else len(val), "es": es,
                      "val_fraction": float(cfg["training"]["val_fraction"]) if val is not None else 0,
                      "val_start": None if val is None else val[TIME_COL].min()},
            "test": {"n_rows": len(test), "n_nan_features": n_test_nan_feat, "n_target_nan": n_test_nan_tgt,
                     "n_eval": m["test"]["N"]},
        },
        "metrics": m, "metrics_test_by_hour": metrics_by_hour, "map_mode": map_mode, "hyperparameters_csv": str(hp_csv),
        "elapsed_seconds": round(time.time() - t0, 1), "environment": env,
    }
    save_json(summary, run_dir / "run_summary.json")
    pd.DataFrame(m).T.to_csv(rep_dir / "metrics_summary.csv")
    dump_config(cfg, run_dir / "config_used.yaml")

    with mlflow_run(cfg, f"temporal_{months_tag(months)}", log) as ml:
        if ml is not None:
            ml.log_params({k: v for k, v in params.items() if v is not None})
            ml.log_metrics({f"{s}_{k}": float(v) for s, mm in m.items() for k, v in mm.items() if np.isfinite(v)})
            ml.log_artifacts(str(run_dir))

    log.info("完成，耗時 %.1f 秒", time.time() - t0)
    print(f"RUN_DIR={run_dir}")
    print(f"MODEL_PATH={model_path}")
    print(f"PARAMS_PATH={best_params_path}")


if __name__ == "__main__":
    main()
