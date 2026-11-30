#!/usr/bin/env python
"""【Entry Point】實驗二：Leave-One-Station-Out CV + 測站時間序列圖（不做 ensemble）。

評估：每個留出測站只用「沒看過它」的 fold 模型預測（OOF）。
地圖：以全部測站的可用資料 + LOSO 超參數重新訓練「單一最終模型」（<output>/model/model.json）。

超參數（不使用 temporal 實驗的結果）：
  * --optuna-trials N > 0：LOSO 自己調參。調參資料 = 排除全部留出測站後的其餘測站；
    目標 = 以測站分組的 K 折 CV（losocv.tuning.n_folds）pooled OOF RMSE；所有 fold 共用這組參數
  * 0：使用 base.yaml:model；--params-path 只有手動指定時才使用
缺值：evaluation.filter_test_like_training = true 時，留出測站的 test 比照訓練集規則過濾。

範例：
    python scripts/train_losocv.py --months 03-05 --stations 15,31,42,53 --optuna-trials 50 \
        --model-dir outputs/losocv/models --early-stopping-rounds 0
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
    TIME_COL, audit_and_filter_training, filter_test_like_training, load_dataset, load_station_names, months_tag, parse_months,
)
from src.data.splits import losocv_folds, parse_stations, station_group_kfold, temporal_val_split  # noqa: E402
from src.models.predictor import PRED_COL, LoadedModel, predict_booster, save_model  # noqa: E402
from src.models.trainer import learning_curves, load_params_file, train_xgb, tune_with_cv, write_optuna_report  # noqa: E402
from src.utils import environment_info, log_environment, ensure_dir, save_json, setup_logging, timestamp  # noqa: E402
from src.visualization import plots  # noqa: E402
from src.visualization.metrics import METRIC_NAMES, compute_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="實驗二：LOSOCV（NO2_gnd，OOF 評估 + 單一最終模型）")
    ap.add_argument("--config", default=str(ROOT / "configs" / "exp_losocv.yaml"))
    ap.add_argument("--base", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--params-path", help="手動指定超參數檔（.json / hyperparameters.csv）；批次執行不使用")
    ap.add_argument("--optuna-trials", type=int, help="LOSO 自己的 Optuna trial 數（分站 CV）；0 = 用 base.yaml:model")
    ap.add_argument("--model-dir", help="各 fold 模型輸出目錄（預設 <output-dir>/models）")
    ap.add_argument("--stations", help="留出測試的測站 siteid，逗號分隔，例如 15,31,42,53")
    ap.add_argument("--months", help="月份範圍，例如 03-05")
    ap.add_argument("--early-stopping-rounds", type=int, help="0 = 不切 validation set")
    ap.add_argument("--output-dir", help="輸出目錄（預設 outputs/losocv/<時間>_<月份>）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.base, args.set)
    lc = cfg["losocv"]
    if args.months:
        cfg["data"]["months"] = args.months
    if args.stations:
        lc["stations"] = parse_stations(args.stations)
    if args.params_path:
        lc["params_path"] = args.params_path
    if args.optuna_trials is not None:
        cfg.setdefault("optuna", {})["n_trials"] = args.optuna_trials
    if args.model_dir:
        lc["model_dir"] = args.model_dir
    if args.early_stopping_rounds is not None:
        cfg["training"]["early_stopping_rounds"] = args.early_stopping_rounds

    months = parse_months(cfg["data"]["months"])
    stations = parse_stations(lc["stations"])
    run_dir = (Path(args.output_dir).resolve() if args.output_dir
               else resolve_path(cfg["paths"]["output_root"]) / "losocv" / f"{timestamp()}_{months_tag(months)}")
    model_dir = Path(lc["model_dir"]).resolve() if lc.get("model_dir") else run_dir / "models"
    fig_dir, rep_dir = ensure_dir(run_dir / "figures"), ensure_dir(run_dir / "reports")
    ts_dir = ensure_dir(fig_dir / "timeseries")
    log = setup_logging(run_dir / "train_losocv.log")
    plots.setup_style(cfg)

    d = cfg["data"]
    target, sc, unit = d["target"], d["station_col"], d.get("target_unit", "ppb")
    seed = int(cfg["project"]["seed"])
    es = int(cfg["training"]["early_stopping_rounds"])
    mape_min = float(get(cfg, "metrics.mape_min_true", 0.0))
    names = load_station_names(cfg)
    names_ts = load_station_names(cfg, get(cfg, "plots.timeseries.station_name_column", "sitename"))  # 時間序列標題用中文站名
    t0 = time.time()
    log.info("實驗二 LOSOCV｜月份 %s｜測站 %s｜ES=%d｜模型目錄 %s", months, stations, es, model_dir)
    env = environment_info(cfg)
    log_environment(env, log)
    if not stations:
        raise SystemExit("請以 --stations 或 losocv.stations 指定至少一個測站")

    df, spec = load_dataset(cfg, months)
    feats = spec.feature_cols
    filter_test = bool(get(cfg, "evaluation.filter_test_like_training", True))

    # ---------------------------------------------------------------- 超參數（LOSO 自己決定；不使用 temporal 實驗的結果）
    params = dict(cfg["model"])
    params_source = "configs/base.yaml:model"
    if lc.get("params_path"):
        p, ppath = load_params_file(lc["params_path"], cfg)
        params.update(p)
        params_source = str(ppath)
        log.info("手動指定超參數 %s：%s", ppath, p)
    n_trials = int(get(cfg, "optuna.n_trials", 0) or 0)
    tuning_info = None
    if n_trials > 0:
        k_in = int(get(cfg, "losocv.tuning.n_folds", 5))
        pool = df[~df[sc].isin(stations)]
        pool, _ = audit_and_filter_training(pool, feats, cfg, rep_dir / "data_audit", tag="tuning")
        groups = station_group_kfold(pool[sc].unique(), k_in, seed)
        cv_data = []
        for g in groups:
            te_m = pool[sc].isin(g)
            cv_data.append((pool.loc[~te_m, feats], pool.loc[~te_m, target].to_numpy(),
                            pool.loc[te_m, feats], pool.loc[te_m, target].to_numpy()))
        log.info("LOSO 調參：排除留出測站 %s 後剩 %d 站、%d 列；分站 %d 折，每折留出 %s 站",
                 stations, pool[sc].nunique(), len(pool), k_in, [len(g) for g in groups])
        params, study = tune_with_cv(params, cv_data, cfg["optuna"], n_trials, seed, mape_min, label="loso-station-cv")
        params_source = f"optuna ({n_trials} trials, station-grouped {k_in}-fold CV, held-out stations excluded)"
        tuning_info = {"n_trials": n_trials, "n_folds": k_in, "n_stations": int(pool[sc].nunique()), "n_rows": len(pool),
                       "groups": [[int(x) for x in g] for g in groups], "best_cv_rmse": float(study.best_value),
                       "excluded_stations": stations}
        write_optuna_report(study, cfg["optuna"], rep_dir, {
            "months": months,
            "objective_text": f"* **目標函數**：最小化「以測站分組」的 {k_in} 折 CV pooled OOF RMSE（ppb）—— 每折留出一組測站，"
                              "直接針對跨站泛化選參數。調參資料已排除全部 LOSO 留出測站，因此留出測站從未參與調參。",
            "n_estimators_text": "* **n_estimators**：LOSO 不切 validation、沒有 early stopping，樹數直接列入搜尋空間。",
            "pruner_text": f"* **Pruner**：`{type(study.pruner).__name__}`。每做完一折回報累計 OOF RMSE，落後中位數就提前終止。",
            "data_text": f"* 調參資料：{pool[sc].nunique()} 站、{len(pool):,} 列（已排除留出測站 {stations}）；月份 {months}。",
        })
        save_json({"params": params, "source": params_source, "optuna_best_val_rmse": float(study.best_value),
                   "optuna_objective": "station_grouped_cv_oof_rmse", "months": months,
                   "created": datetime.now().isoformat(timespec="seconds"), "run_dir": str(run_dir)}, run_dir / "best_params.json")
    params["early_stopping_rounds"] = es
    log.info("LOSO 超參數來源：%s｜%s", params_source, {k: params.get(k) for k in ("n_estimators", "learning_rate", "max_depth")})

    # ---------------------------------------------------------------- 每折訓練
    models: list[LoadedModel] = []
    test_parts: list[pd.DataFrame] = []
    fold_rows = []
    for k, fold in enumerate(losocv_folds(df, sc, stations), 1):
        s = fold.station
        log.info("─" * 78)
        log.info("Fold %d：留出測站 %s (%s)｜train %d 列（%d 站）／test %d 列",
                 k, s, names.get(s, ""), len(fold.train), fold.train[sc].nunique(), len(fold.test))
        tr, audit = audit_and_filter_training(fold.train, feats, cfg, rep_dir / "data_audit", tag=f"fold_{s}")
        n_test_raw = len(fold.test)
        fold.test, tinfo = filter_test_like_training(fold.test, feats, cfg)
        n_nan = int(fold.test[feats].isna().any(axis=1).sum())
        if filter_test:
            log.info("測站 %s test 比照訓練集規則：%d 列中剔除特徵缺值 %d 列，剩 %d 列", s, n_test_raw,
                     tinfo["n_dropped_feature_nan"], len(fold.test))
        else:
            log.info("測站 %s test 不過濾：%d 列含 NaN feature 仍會預測", s, n_nan)
        if es > 0:
            fit, val = temporal_val_split(tr, float(cfg["training"]["val_fraction"]))
        else:
            fit, val = tr, None
        res = train_xgb(params, fit[feats], fit[target].to_numpy(),
                        None if val is None else val[feats], None if val is None else val[target].to_numpy(), es, seed)
        meta = {
            "name": f"fold_{s}", "held_out_station": s, "feature_spec": spec.to_dict(), "feature_cols": feats,
            "target": target, "best_iteration": res.best_iteration, "n_rounds_trained": res.n_rounds_trained,
        "keep_missing_features": get(cfg, "training.keep_missing_features", False),
            "params": params, "months": months, "trained_at": datetime.now().isoformat(timespec="seconds"),
        }
        mpath = save_model(res.booster, model_dir / f"fold_{s}", meta)
        models.append(LoadedModel(res.booster, meta, mpath))

        # 逐輪指標 → 收斂趨勢圖（train / val / 留出測站）
        sets = {"train": (fit[feats], fit[target].to_numpy())}
        if val is not None:
            sets["val"] = (val[feats], val[target].to_numpy())
        sets["test"] = (fold.test[feats], fold.test[target].to_numpy())
        curves = learning_curves(res.booster, sets, int(cfg["training"]["curve_eval_every"]), mape_min)
        curves.to_csv(rep_dir / f"learning_curves_fold_{s}.csv", index=False)
        plots.plot_learning_curves(curves, fig_dir / "training_curves" / f"training_curves_fold_{s}.png", cfg,
                                   f"LOSOCV fold {k} – held-out station {s} {names.get(s, '')}",
                                   res.best_iteration if res.used_early_stopping else None)

        # OOF：只用沒看過此站的模型
        t = fold.test.copy()
        t["pred_oof"] = predict_booster(res.booster, t[feats], res.best_iteration)
        test_parts.append(t)
        fold_rows.append({"fold": k, "station": s, "name": names_ts.get(s, names.get(s, "")),
                          "n_train_stations": int(fold.train[sc].nunique()),
                          "n_dropped_feature_nan": audit["n_dropped_feature_nan"],
                          "n_dropped_target_nan": audit["n_dropped_target_nan_only"],
                          "n_kept_with_missing": audit.get("n_kept_with_missing_features", 0),
                          "n_fit": len(fit), "n_val": 0 if val is None else len(val),
                          "n_test_raw": n_test_raw, "n_test_dropped_feature_nan": tinfo["n_dropped_feature_nan"],
                          "n_test": len(fold.test), "n_test_nan_features": n_nan,
                          "n_eval": int(fold.test[target].notna().sum()),
                          "n_train_raw": audit["n_total"], "n_train_kept": audit["n_kept"],
                          "n_dropped": audit["n_dropped"], "best_iteration": res.best_iteration, "model_path": str(mpath)})

    if not models:
        raise SystemExit("沒有任何 fold 可訓練（指定測站在此期間皆無資料）")

    # ---------------------------------------------------------------- OOF 預測（不做 ensemble）
    test_all = pd.concat(test_parts, ignore_index=True)
    test_all[PRED_COL] = test_all["pred_oof"]

    # ---------------------------------------------------------------- 每站時間序列 + 指標
    rows = []
    for s, g in test_all.groupby(sc, sort=False):
        mm = compute_metrics(g[target], g["pred_oof"], mape_min)
        rows.append({"station": s, "name": names.get(s, ""), "method": "oof", **mm})
        ts_period = f"{g[TIME_COL].min():%Y-%m-%d %H:%M} ~ {g[TIME_COL].max():%Y-%m-%d %H:%M}"
        plots.plot_station_timeseries(g[TIME_COL], g[target].to_numpy(), g["pred_oof"].to_numpy(), mm,
                                      ts_dir / "oof" / f"timeseries_station_{s}.png", cfg,
                                      f"Leave-one-station-out: {names_ts.get(s, names.get(s, ''))} ({s})".replace(":  (", ": ("),
                                      unit, subtitle=f"Hourly, {ts_period}", pred_label="Predicted (station left out)")
        log.info("測站 %-4s oof: r=%.3f RMSE=%.2f MD=%+.2f N=%d", s, mm["r"], mm["RMSE"], mm["MD"], mm["N"])
    mm = compute_metrics(test_all[target], test_all["pred_oof"], mape_min)
    rows.append({"station": "ALL", "name": "all held-out stations", "method": "oof", **mm})
    plots.plot_density_scatter(test_all[target], test_all["pred_oof"], mm, fig_dir / "density_scatter_all_stations_oof.png", cfg,
                               "GROUND TRUTH vs Model\n(LOSOCV held-out stations, station left out)", unit)
    station_metrics = pd.DataFrame(rows)
    station_metrics.to_csv(rep_dir / "station_metrics.csv", index=False, encoding="utf-8-sig")
    log.info("各測站指標：\n%s", station_metrics[["station", "method", *METRIC_NAMES, "N"]].to_string(index=False))

    # ---------------------------------------------------------------- 最終模型（全部測站，單一模型；供全台地圖）
    log.info("─" * 78)
    full, _ = audit_and_filter_training(df, feats, cfg, None, tag="final", verbose=False)
    log.info("最終模型：以全部 %d 站的可用資料 %d 列 + LOSO 超參數重新訓練（不做 ensemble），供全台地圖使用",
             full[sc].nunique(), len(full))
    fres = train_xgb(params, full[feats], full[target].to_numpy(), None, None, 0, seed)
    fmeta = {"name": "loso_final", "feature_spec": spec.to_dict(), "feature_cols": feats, "target": target,
             "best_iteration": fres.best_iteration, "n_rounds_trained": fres.n_rounds_trained,
             "keep_missing_features": get(cfg, "training.keep_missing_features", False), "params": params, "months": months,
             "trained_on": "all stations, all usable rows", "trained_at": datetime.now().isoformat(timespec="seconds")}
    final_path = save_model(fres.booster, run_dir / "model", fmeta)
    log.info("最終模型已儲存：%s", final_path)

    keep = [c for c in (sc, d.get("station_name_col"), d["date_col"], d["hour_col"], TIME_COL) if c in test_all.columns]
    test_all[keep + [target, "pred_oof"]].to_csv(rep_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(rep_dir / "folds.csv", index=False)

    overall = {r["method"]: {k: r[k] for k in (*METRIC_NAMES, "N")} for r in rows if r["station"] == "ALL"}
    save_json({"experiment": "losocv", "months": months, "stations": stations, "run_dir": str(run_dir),
               "model_dir": str(model_dir), "params_source": params_source, "params": params,
               "model_path": str(final_path), "overall_metrics": overall, "folds": fold_rows,
               "data_flow": {"loaded": {"n_rows": len(df), "n_stations": int(df[sc].nunique()),
                                        "start": df[TIME_COL].min(), "end": df[TIME_COL].max()},
                             "es": es, "val_fraction": float(cfg["training"]["val_fraction"]) if es > 0 else 0,
                             "policy": get(cfg, "training.keep_missing_features", False), "filter_test": filter_test,
                             "tuning": tuning_info, "folds": fold_rows,
                             "final": {"n_fit": len(full), "n_stations": int(full[sc].nunique())}},
               "tuning": tuning_info,
               "elapsed_seconds": round(time.time() - t0, 1), "environment": env}, run_dir / "run_summary.json")
    dump_config(cfg, run_dir / "config_used.yaml")

    # MLflow：batch 跑完後由 scripts/mlflow_log.py 統一記錄（run_all_experiments.py --mlflow）

    log.info("完成，耗時 %.1f 秒", time.time() - t0)
    print(f"RUN_DIR={run_dir}")
    print(f"MODEL_DIR={model_dir}")
    print(f"MODEL_PATH={final_path}")


if __name__ == "__main__":
    main()
