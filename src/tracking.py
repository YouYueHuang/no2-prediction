"""MLflow 追蹤：把 batch 的實驗結果（設定、指標、圖、模型）寫進 MLflow，方便跨實驗比較。

設計：
  * 訓練程式不直接連 MLflow；batch 跑完後由 ``scripts/mlflow_log.py`` 讀取每組的輸出檔一次寫入
    （也能補記已經跑完的舊 batch；訓練中斷或 server 沒開都不影響實驗本身）
  * 一個 batch = 一個 parent run（tags.run_type = batch）；每組實驗（季節 × 缺值 × 方法）= 一個 child run
  * 用 tags 標記 batch / season / missing / method / feature_set，在 MLflow UI 可直接篩選、並排比較
  * 同一組（batch, group, method）已記錄過就略過（--force 才重記），可重複執行
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping

log = logging.getLogger("no2")

KEYS = ("r", "R2", "RMSE", "MD", "MAPE", "N")
SEASON_NAMES = {"spring": "Spring (03-05)", "summer": "Summer (06-08)"}
MISSING_NAMES = {"drop": "Without Missing", "keep": "With Missing"}
METHOD_NAMES = {"cv": "Temporal 5-Fold CV", "loso": "LOSO", "temporal": "80/20 Temporal"}
HP_KEYS = ("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree",
           "reg_alpha", "reg_lambda", "objective", "tree_method")


# -----------------------------------------------------------------------------
def resolve_uri(cfg: Mapping[str, Any] | None = None, override: str | None = None) -> str:
    """優先順序：參數 > 環境變數 MLFLOW_TRACKING_URI > configs/base.yaml tracking.tracking_uri。"""
    from .config import PROJECT_ROOT

    uri = override or os.environ.get("MLFLOW_TRACKING_URI") or str(((cfg or {}).get("tracking") or {}).get("tracking_uri", "http://127.0.0.1:5000"))
    if uri.startswith("sqlite:///") and not Path(uri[len("sqlite:///"):]).is_absolute():
        uri = "sqlite:///" + (PROJECT_ROOT / uri[len("sqlite:///"):]).as_posix()
    return uri


def connect(uri: str, experiment: str) -> Any:
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return mlflow


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _read_yaml(p: Path) -> dict:
    try:
        import yaml

        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}


def _num(v: Any) -> float | None:
    try:
        f = float(v)
        return f if f == f and abs(f) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _short(v: Any, n: int = 5000) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


# -----------------------------------------------------------------------------
def collect(edir: Path, mdir: Path | None, batch: str, group: str, method: str,
            with_predictions: bool = False, with_fold_models: bool = False) -> dict[str, Any] | None:
    """讀一組實驗的輸出 → {params, metrics, tags, artifacts(list of (path, artifact_subdir))}。"""
    run = _read_json(edir / "run_summary.json")
    if not run:
        return None
    cfg = _read_yaml(edir / "config_used.yaml")
    d = cfg.get("data") or {}
    season, _, missing = group.partition("_")
    meta = _read_json(edir / "model" / "model_meta.json")
    if not meta:  # 舊版 LOSO 只有 fold 模型
        fm = sorted((edir / "models").glob("*/model_meta.json")) if (edir / "models").exists() else []
        meta = _read_json(fm[0]) if fm else {}
    feats = list(meta.get("feature_cols") or [])
    spec = meta.get("feature_spec") or {}
    derived = list(spec.get("derived") or d.get("derived_features") or [])
    fset = hashlib.sha1(",".join(sorted(feats)).encode()).hexdigest()[:8] if feats else ""
    bp = _read_json(edir / "best_params.json")
    hp = dict(run.get("params") or bp.get("params") or {})
    env = run.get("environment") or {}

    params: dict[str, Any] = {
        "season": season, "months": d.get("months"), "missing_policy": (cfg.get("training") or {}).get("keep_missing_features"),
        "method": method, "n_features": len(feats), "features": ",".join(feats),
        "derived_features": ",".join(derived) or "(none)",
        "exclude_features": ",".join(map(str, d.get("exclude_features") or [])) or "(none)",
        "filter_test_like_training": (cfg.get("evaluation") or {}).get("filter_test_like_training"),
        "seed": (cfg.get("project") or {}).get("seed"),
        "optuna_trials": (cfg.get("optuna") or {}).get("n_trials"),
        "params_source": run.get("params_source", ""),
    }
    if method == "cv":
        params["cv_folds"] = run.get("n_folds") or (cfg.get("cv") or {}).get("n_folds")
    if method == "loso":
        params["loso_stations"] = ",".join(map(str, run.get("stations") or (cfg.get("losocv") or {}).get("stations") or []))
        params["early_stopping_rounds"] = (cfg.get("training") or {}).get("early_stopping_rounds")
    for k in HP_KEYS:
        if k in hp:
            params[f"hp.{k}"] = hp[k]

    metrics: dict[str, float] = {}

    def put(prefix: str, m: Mapping[str, Any] | None) -> None:
        for k in KEYS:
            v = _num((m or {}).get(k))
            if v is not None:
                metrics[f"{prefix}_{k}"] = v

    m = run.get("metrics") or {}
    if method == "cv":
        put("cv_oof", m.get("cv_oof"))
        put("cv_hourly_mean", m.get("cv_hourly_mean"))
        put("train_in_sample", m.get("train_all"))
        fr = run.get("metrics_by_fold_rmse") or {}
        if _num(fr.get("mean")) is not None:
            metrics["cv_fold_RMSE_mean"], metrics["cv_fold_RMSE_sd"] = float(fr["mean"]), float(fr.get("sd") or 0)
        for i, f in enumerate(run.get("folds") or [], 1):
            if _num(f.get("RMSE")) is not None:
                metrics[f"cv_fold{i}_RMSE"] = float(f["RMSE"])
        tu = (run.get("data_flow") or {}).get("optuna") or {}
        if _num(tu.get("best_cv_rmse")) is not None:
            metrics["optuna_best_cv_RMSE"] = float(tu["best_cv_rmse"])
    elif method == "loso":
        put("oof", (run.get("overall_metrics") or {}).get("oof"))
        sm = edir / "reports" / "station_metrics.csv"
        if sm.exists():
            import csv

            with open(sm, encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    if r.get("method") == "oof" and r.get("station") != "ALL":
                        for k in ("RMSE", "r", "MD"):
                            v = _num(r.get(k))
                            if v is not None:
                                metrics[f"st{r['station']}_{k}"] = v
        tu = run.get("tuning") or {}
        if _num(tu.get("best_cv_rmse")) is not None:
            metrics["optuna_best_station_cv_RMSE"] = float(tu["best_cv_rmse"])
    else:
        put("test", m.get("test"))
    for h, mh in (run.get("metrics_test_by_hour") or {}).items():
        v = _num((mh or {}).get("RMSE"))
        if v is not None:
            metrics[f"{'cv_oof' if method == 'cv' else 'test'}_RMSE_h{int(h):02d}"] = v
    ms = _read_json(mdir / "map_summary.json") if mdir else {}
    put("map_at_stations", ms.get("metrics_at_stations"))
    if _num(run.get("elapsed_seconds")) is not None:
        metrics["elapsed_seconds"] = float(run["elapsed_seconds"])

    tags = {
        "batch": batch, "group": group, "season": season, "missing": missing, "method": method,
        "run_type": "experiment", "feature_set": fset, "n_features": str(len(feats)),
        "n_derived": str(len(derived)), "feature_registry_version": str(spec.get("derived_version") or ""),
        "git_commit": str(env.get("git_commit") or ""), "hostname": str(env.get("hostname") or ""),
        "xgboost_version": str((env.get("packages") or {}).get("xgboost") or ""),
        "output_dir": str(edir),
        "mlflow.note.content": (f"{SEASON_NAMES.get(season, season)} · {MISSING_NAMES.get(missing, missing)} · "
                                f"{METHOD_NAMES.get(method, method)}\n\n特徵 {len(feats)} 個（衍生 {len(derived)}）；"
                                f"batch {batch}"),
    }

    arts: list[tuple[Path, str]] = []

    def add(p: Path, sub: str) -> None:
        if p.exists() and p.is_file():
            arts.append((p, sub))

    for name in ("config_used.yaml", "run_summary.json", "best_params.json"):
        add(edir / name, "")
    for p in sorted((edir / "model").glob("*")):
        add(p, "model")
    if with_fold_models and (edir / "models").exists():
        for p in sorted((edir / "models").rglob("*")):
            add(p, "fold_models/" + p.parent.name)
    rep = edir / "reports"
    for name in ("folds.csv", "station_metrics.csv", "metrics_summary.csv", "hyperparameters.csv", "optuna_report.md",
                 "optuna_trials.csv", "shap_feature_importance.csv"):
        add(rep / name, "reports")
    if with_predictions:
        add(rep / "test_predictions.csv", "reports")
    fig = edir / "figures"
    for p in sorted(fig.glob("*.png")):
        add(p, "figures")
    for p in sorted((fig / "hourly_scatter").glob("*.png")):
        add(p, "figures/hourly_scatter")
    for p in sorted((fig / "timeseries" / "oof").glob("*.png")):
        add(p, "figures/timeseries")
    if mdir and mdir.exists():
        for name in ("map_period_mean.png", "maps_overview.png", "map_summary.json"):
            add(mdir / name, "maps")
    return {"params": {k: _short(v, 6000) if not isinstance(v, (int, float)) else v for k, v in params.items() if v is not None},
            "metrics": metrics, "tags": tags, "artifacts": arts, "run_name": f"{group}/{method}"}


# -----------------------------------------------------------------------------
def _find(mlflow: Any, experiment: str, filt: str) -> list[str]:
    try:
        df = mlflow.search_runs(experiment_names=[experiment], filter_string=filt, max_results=50)
        return list(df["run_id"]) if len(df) else []
    except Exception as e:  # noqa: BLE001
        log.warning("search_runs 失敗（%s）：%s", filt, e)
        return []


def log_batch(batch_dir: Path, mlflow: Any, experiment: str, force: bool = False, note: str | None = None,
              with_predictions: bool = False, with_fold_models: bool = False) -> dict[str, Any]:
    """把一個 batch 寫進 MLflow。回傳 {parent_run_id, logged: [...], skipped: [...]}。"""
    batch = batch_dir.name
    children = []
    for gdir in sorted(p for p in batch_dir.iterdir() if p.is_dir() and "_" in p.name):
        for method in ("cv", "loso", "temporal"):
            edir = gdir / method
            if (edir / "run_summary.json").exists():
                children.append((gdir.name, method, edir, gdir / f"map_{method}"))
    if not children:
        raise SystemExit(f"{batch_dir} 沒有任何已完成的實驗（找不到 <組>/<cv|loso>/run_summary.json）")

    # parent run（每個 batch 一個）
    pids = _find(mlflow, experiment, f"tags.batch = '{batch}' and tags.run_type = 'batch'")
    first = collect(children[0][2], children[0][3], batch, children[0][0], children[0][1]) or {}
    ptags = {"batch": batch, "run_type": "batch", "output_dir": str(batch_dir),
             "feature_set": first.get("tags", {}).get("feature_set", ""), "n_features": first.get("tags", {}).get("n_features", "")}
    if note:
        ptags["mlflow.note.content"] = note
    if pids:
        pid = pids[0]
        with mlflow.start_run(run_id=pid):
            mlflow.set_tags(ptags)
    else:
        with mlflow.start_run(run_name=batch, tags=ptags) as pr:
            pid = pr.info.run_id
            pparams = {k: v for k, v in (first.get("params") or {}).items()
                       if k in ("derived_features", "exclude_features", "n_features", "features", "seed", "optuna_trials",
                                "filter_test_like_training")}
            if pparams:
                mlflow.log_params(pparams)
            for name in ("batch_summary.csv", "report.pdf", "run_all.log"):
                if (batch_dir / name).exists():
                    mlflow.log_artifact(str(batch_dir / name))
        log.info("建立 batch parent run：%s（%s）", batch, pid)

    logged, skipped = [], []
    batch_metrics: dict[str, float] = {}
    for group, method, edir, mdir in children:
        info = collect(edir, mdir, batch, group, method, with_predictions, with_fold_models)
        if info is None:
            continue
        for k in ("cv_oof_RMSE", "cv_oof_R2", "oof_RMSE", "oof_R2", "test_RMSE"):
            if k in info["metrics"]:
                batch_metrics[f"{group}.{method}.{k}"] = info["metrics"][k]
        exist = _find(mlflow, experiment, f"tags.batch = '{batch}' and tags.group = '{group}' and tags.method = '{method}' "
                                         f"and tags.run_type = 'experiment'")
        if exist and not force:
            skipped.append(f"{group}/{method}")
            continue
        tags = dict(info["tags"])
        tags["mlflow.parentRunId"] = pid
        with mlflow.start_run(run_name=info["run_name"], tags=tags):
            items = list(info["params"].items())
            for i in range(0, len(items), 90):
                mlflow.log_params(dict(items[i:i + 90]))
            if info["metrics"]:
                mlflow.log_metrics(info["metrics"])
            for p, sub in info["artifacts"]:
                mlflow.log_artifact(str(p), artifact_path=sub or None)
        logged.append(f"{group}/{method}")
        log.info("  ✔ %s/%s：%d params、%d metrics、%d 個檔案", group, method, len(info["params"]), len(info["metrics"]),
                 len(info["artifacts"]))
    # batch 層級的彙總指標（parent run 上可一眼比較各組）
    if batch_metrics:
        with mlflow.start_run(run_id=pid):
            mlflow.log_metrics(batch_metrics)
    return {"parent_run_id": pid, "logged": logged, "skipped": skipped}
