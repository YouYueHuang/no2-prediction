"""XGBoost 訓練封裝、逐輪指標紀錄、Optuna 調參、超參數輸出與報告。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import xgboost as xgb

from ..visualization.metrics import METRIC_NAMES, compute_metrics
from .predictor import make_dmatrix, predict_booster

log = logging.getLogger("no2")

#: 超參數 CSV 的欄位（規格書指定順序）
HYPERPARAM_COLUMNS: list[str] = [
    "objective", "n_estimators", "early_stopping_rounds", "learning_rate", "max_depth",
    "colsample_bytree", "subsample", "reg_alpha", "reg_lambda",
]
_NON_XGB_KEYS = {"n_estimators", "early_stopping_rounds", "n_jobs"}


def to_xgb_params(params: Mapping[str, Any], seed: int) -> tuple[dict[str, Any], int]:
    """sklearn 風格超參數 → ``xgb.train`` 參數與 num_boost_round。"""
    p = {k: v for k, v in params.items() if k not in _NON_XGB_KEYS and v is not None}
    n_jobs = params.get("n_jobs")
    if n_jobs is not None and int(n_jobs) > 0:
        p["nthread"] = int(n_jobs)
    if "max_depth" in p:
        p["max_depth"] = int(p["max_depth"])
    p.setdefault("eval_metric", "rmse")
    p["seed"] = int(seed)
    return p, int(params.get("n_estimators", 1000))


@dataclass
class TrainResult:
    booster: xgb.Booster
    best_iteration: int
    n_rounds_trained: int
    evals_result: dict[str, Any] = field(default_factory=dict)
    used_early_stopping: bool = False


def train_xgb(
    params: Mapping[str, Any],
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_val: pd.DataFrame | None = None,
    y_val: np.ndarray | None = None,
    early_stopping_rounds: int = 0,
    seed: int = 42,
    verbose_every: int = 100,
) -> TrainResult:
    """訓練一個 XGBoost 模型。

    * ``early_stopping_rounds == 0``：不使用 validation，直接訓練滿 ``n_estimators`` 輪。
    * ``early_stopping_rounds > 0``：需提供 ``X_val``，以 val RMSE 做 early stopping；
      之後預測只使用到 ``best_iteration`` 的樹。
    """
    xp, n_rounds = to_xgb_params(params, seed)
    dfit = make_dmatrix(X_fit, y_fit)
    evals = [(dfit, "train")]
    callbacks: list[xgb.callback.TrainingCallback] = []
    use_es = early_stopping_rounds > 0
    if use_es:
        if X_val is None or y_val is None or len(X_val) == 0:
            raise ValueError("early_stopping_rounds > 0 需要 validation set")
        evals.append((make_dmatrix(X_val, y_val), "val"))
        callbacks.append(xgb.callback.EarlyStopping(rounds=int(early_stopping_rounds), data_name="val",
                                                    metric_name="rmse", save_best=False))
    evals_result: dict[str, Any] = {}
    log.info("開始訓練 XGBoost：%d 列 × %d 特徵、最多 %d 輪、early stopping=%s",
             len(X_fit), X_fit.shape[1], n_rounds, early_stopping_rounds if use_es else "off（無 val set）")
    bst = xgb.train(xp, dfit, num_boost_round=n_rounds, evals=evals, evals_result=evals_result,
                    callbacks=callbacks, verbose_eval=verbose_every if verbose_every else False)
    trained = bst.num_boosted_rounds()
    best = int(getattr(bst, "best_iteration", trained - 1)) if use_es else trained - 1
    log.info("訓練完成：共 %d 輪，best_iteration=%d", trained, best)
    return TrainResult(bst, best, trained, evals_result, use_es)


def learning_curves(
    booster: xgb.Booster,
    datasets: Mapping[str, tuple[pd.DataFrame, np.ndarray]],
    every: int = 10,
    mape_min_true: float = 0.0,
) -> pd.DataFrame:
    """每 ``every`` 輪，用前 k 棵樹預測各資料集並計算 r/R²/RMSE/MD/MAPE。

    Returns:
        long-format DataFrame：iteration, dataset, r, R2, RMSE, MD, MAPE, N
    """
    total = booster.num_boosted_rounds()
    steps = sorted({1, *range(every, total + 1, max(1, every)), total})
    rows = []
    for name, (X, y) in datasets.items():
        if X is None or len(X) == 0:
            continue
        dm = make_dmatrix(X)
        y = np.asarray(y, dtype=float)
        for k in steps:
            m = compute_metrics(y, booster.predict(dm, iteration_range=(0, k)), mape_min_true)
            rows.append({"iteration": k, "dataset": name, **{n: m[n] for n in (*METRIC_NAMES, "N")}})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Optuna
# -----------------------------------------------------------------------------
class _OptunaPruningCallback(xgb.callback.TrainingCallback):
    """每輪把 val RMSE 回報給 Optuna；MedianPruner 判定落後就提前終止此 trial。"""

    def __init__(self, trial: Any) -> None:
        self.trial = trial

    def after_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool:
        import optuna

        self.trial.report(float(evals_log["val"]["rmse"][-1]), step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"pruned at round {epoch}")
        return False


def _suggest(trial: Any, name: str, sp: Mapping[str, Any]) -> Any:
    t = sp.get("type", "float")
    if t == "float":
        return trial.suggest_float(name, float(sp["low"]), float(sp["high"]), log=bool(sp.get("log", False)))
    if t == "int":
        return trial.suggest_int(name, int(sp["low"]), int(sp["high"]), log=bool(sp.get("log", False)))
    if t == "categorical":
        return trial.suggest_categorical(name, list(sp["choices"]))
    raise ValueError(f"未知的搜尋型別 {t}（{name}）")


def tune_with_optuna(
    base_params: Mapping[str, Any],
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    ocfg: Mapping[str, Any],
    n_trials: int,
    seed: int = 42,
    mape_min_true: float = 0.0,
) -> tuple[dict[str, Any], Any]:
    """以 tuning-val 的 RMSE 為目標搜尋超參數；``n_estimators`` 由 trial 內 early stopping 決定。"""
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise ImportError("--optuna-trials > 0 需要安裝 optuna：pip install optuna") from e

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_startup = int(ocfg.get("n_startup_trials", 10))
    if ocfg.get("sampler", "tpe") == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
    if ocfg.get("pruner", "median") == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=n_startup, n_warmup_steps=int(ocfg.get("n_warmup_steps", 50)))
    else:
        pruner = optuna.pruners.NopPruner()
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner, study_name="xgb_no2")

    dfit, dval = make_dmatrix(X_fit, y_fit), make_dmatrix(X_val, y_val)
    max_rounds = int(ocfg.get("max_boost_rounds", 3000))
    es = int(ocfg.get("early_stopping_rounds", 50))
    space: Mapping[str, Any] = ocfg.get("search_space", {})

    def objective(trial: Any) -> float:
        p = dict(base_params)
        for name, sp in space.items():
            p[name] = _suggest(trial, name, sp)
        xp, _ = to_xgb_params(p, seed)
        bst = xgb.train(
            xp, dfit, num_boost_round=max_rounds, evals=[(dval, "val")], verbose_eval=False,
            callbacks=[xgb.callback.EarlyStopping(rounds=es, data_name="val", metric_name="rmse", save_best=False),
                       _OptunaPruningCallback(trial)],
        )
        best_it = int(getattr(bst, "best_iteration", bst.num_boosted_rounds() - 1))
        m = compute_metrics(y_val, predict_booster(bst, dval, best_it), mape_min_true)
        trial.set_user_attr("n_estimators", best_it + 1)
        for k in METRIC_NAMES:
            trial.set_user_attr(f"val_{k}", m[k])
        return m["RMSE"]

    def _log_trial(study_: Any, trial: Any) -> None:
        state = trial.state.name
        val = f"{trial.value:.4f}" if trial.value is not None else "-"
        best = f"{study_.best_value:.4f}" if any(t.value is not None for t in study_.trials) else "-"
        log.info("  Optuna trial %3d/%d [%s] val RMSE=%s | best=%s | n_est=%s",
                 trial.number + 1, n_trials, state, val, best, trial.user_attrs.get("n_estimators", "-"))

    log.info("Optuna 開始：%d trials、sampler=%s、pruner=%s、tuning fit %d / val %d",
             n_trials, type(sampler).__name__, type(pruner).__name__, len(X_fit), len(X_val))
    study.optimize(objective, n_trials=n_trials, timeout=ocfg.get("timeout_seconds"), callbacks=[_log_trial],
                   gc_after_trial=True)
    best = dict(base_params)
    best.update(study.best_params)
    best["n_estimators"] = int(study.best_trial.user_attrs["n_estimators"])
    log.info("Optuna 完成：best val RMSE=%.4f，參數=%s", study.best_value, best)
    return best, study


def tune_with_cv(
    base_params: Mapping[str, Any],
    folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]],
    ocfg: Mapping[str, Any],
    n_trials: int,
    seed: int = 42,
    mape_min_true: float = 0.0,
    label: str = "CV",
) -> tuple[dict[str, Any], Any]:
    """以 K-fold CV 的 pooled OOF RMSE 為目標搜尋超參數（無 validation set、無 early stopping）。

    * ``folds``：[(X_train, y_train, X_test, y_test), ...]；每個 trial 依序訓練 K 個模型
    * ``n_estimators`` 必須放在 ``search_space`` 裡一起搜尋（沒有 early stopping 可決定樹數）
    * 剪枝：每做完一折回報「累計 OOF RMSE」，MedianPruner 在同一折數比較（``n_warmup_steps`` 以折為單位）
    """
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise ImportError("--optuna-trials > 0 需要安裝 optuna：pip install optuna") from e

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_startup = int(ocfg.get("n_startup_trials", 10))
    sampler = (optuna.samplers.RandomSampler(seed=seed) if ocfg.get("sampler", "tpe") == "random"
               else optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup))
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=n_startup, n_warmup_steps=int(ocfg.get("n_warmup_steps", 1)))
              if ocfg.get("pruner", "median") == "median" else optuna.pruners.NopPruner())
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner, study_name=f"xgb_no2_{label}")
    space: Mapping[str, Any] = ocfg.get("search_space", {})
    if "n_estimators" not in space:
        log.warning("search_space 沒有 n_estimators：CV 調參沒有 early stopping，樹數將固定為 %s", base_params.get("n_estimators"))
    dms = [(make_dmatrix(Xa, ya), make_dmatrix(Xb), np.asarray(yb, float)) for Xa, ya, Xb, yb in folds]
    y_all = np.concatenate([d[2] for d in dms])

    def objective(trial: Any) -> float:
        p = dict(base_params)
        for name, sp in space.items():
            p[name] = _suggest(trial, name, sp)
        xp, n_rounds = to_xgb_params(p, seed)
        ys, ps = [], []
        for k, (dtr, dte, yte) in enumerate(dms):
            bst = xgb.train(xp, dtr, num_boost_round=n_rounds, verbose_eval=False)
            ys.append(yte)
            ps.append(bst.predict(dte))
            part = compute_metrics(np.concatenate(ys), np.concatenate(ps), mape_min_true)["RMSE"]
            trial.report(float(part), step=k)
            if k < len(dms) - 1 and trial.should_prune():
                raise optuna.TrialPruned(f"pruned after fold {k + 1}")
        m = compute_metrics(y_all, np.concatenate(ps), mape_min_true)
        trial.set_user_attr("n_estimators", int(n_rounds))
        for k in METRIC_NAMES:
            trial.set_user_attr(f"val_{k}", m[k])
        return m["RMSE"]

    def _log_trial(study_: Any, trial: Any) -> None:
        val = f"{trial.value:.4f}" if trial.value is not None else "-"
        best = f"{study_.best_value:.4f}" if any(t.value is not None for t in study_.trials) else "-"
        log.info("  Optuna[%s] trial %3d/%d [%s] CV RMSE=%s | best=%s | n_est=%s", label,
                 trial.number + 1, n_trials, trial.state.name, val, best, trial.params.get("n_estimators", "-"))

    log.info("Optuna[%s] 開始：%d trials、%d 折、sampler=%s、pruner=%s、每折 train %s 列",
             label, n_trials, len(dms), type(sampler).__name__, type(pruner).__name__, [len(f[1]) for f in folds])
    study.optimize(objective, n_trials=n_trials, timeout=ocfg.get("timeout_seconds"), callbacks=[_log_trial],
                   gc_after_trial=True)
    best = dict(base_params)
    best.update(study.best_params)
    if "n_estimators" in best:
        best["n_estimators"] = int(best["n_estimators"])
    log.info("Optuna[%s] 完成：best CV RMSE=%.4f，參數=%s", label, study.best_value, best)
    return best, study


# -----------------------------------------------------------------------------
# 輸出：超參數 CSV、說明文件、Optuna 報告
# -----------------------------------------------------------------------------
HYPERPARAM_DOC: dict[str, str] = {
    "objective": "損失函數。reg:squarederror 以平方誤差擬合 NO2 的條件平均；高濃度事件誤差被平方放大，"
                 "因此模型會特別努力壓低污染高值的誤差，但也較易受離群觀測影響。",
    "n_estimators": "Boosting 樹的數量（輪數）。每棵樹修正前面所有樹的殘差；太多會開始記住特定測站/時段的雜訊。"
                    "使用 early stopping 或 Optuna 時，這是 validation 誤差最低時的輪數。",
    "early_stopping_rounds": "連續多少輪 validation RMSE 沒有改善就停止。0 = 不切 validation、訓練滿 n_estimators。"
                             "能自動找出偏差與變異之間的平衡點。",
    "learning_rate": "每棵樹貢獻的縮放比例（shrinkage）。小值需要更多樹，但對氣象場等雜訊較大的輸入更穩健、泛化較好。",
    "max_depth": "單棵樹最大深度＝允許的特徵交互作用階數。例如『低 PBLH × 低風速 × 夜間 × 高道路密度』這類"
                 "累積污染情境需要較深的樹才能表示；過深則易過擬合到個別測站。",
    "colsample_bytree": "每棵樹隨機抽用的特徵比例。降低後可減少對單一強特徵（如衛星 no2 柱濃度）的依賴，"
                        "讓氣象與土地利用特徵也被利用，並降低共線性特徵間的不穩定。",
    "subsample": "每棵樹隨機抽用的樣本比例（stochastic gradient boosting）。可降低時間自相關造成的過擬合、增加穩健性。",
    "reg_alpha": "葉節點權重的 L1 正則化。傾向讓不重要的葉值歸零，產生較稀疏、保守的修正。",
    "reg_lambda": "葉節點權重的 L2 正則化。平滑各葉的預測值，抑制樣本少的極端情境（如少數高濃度時段）產生過大修正。",
}


def save_hyperparams(params: Mapping[str, Any], early_stopping_rounds: int, out_dir: str | Path) -> tuple[Path, Path]:
    """輸出 ``hyperparameters.csv``（1 列、規格書指定欄位）與 ``hyperparameters_explained.md``。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    row = {k: params.get(k) for k in HYPERPARAM_COLUMNS}
    row["early_stopping_rounds"] = int(early_stopping_rounds)
    csv_path = out / "hyperparameters.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    lines = ["# 超參數說明（XGBoost × 地表 NO₂ 預測）", "",
             f"對應檔案：`{csv_path.name}`", "",
             "| 欄位 | 值 | 物理／統計意義 |", "|---|---|---|"]
    for k in HYPERPARAM_COLUMNS:
        v = row[k]
        v = f"{v:.6g}" if isinstance(v, float) else v
        lines.append(f"| `{k}` | {v} | {HYPERPARAM_DOC[k]} |")
    extra = {k: v for k, v in params.items() if k not in HYPERPARAM_COLUMNS}
    if extra:
        lines += ["", "其他實際使用但不在 CSV 欄位中的參數：", "", "```", *[f"{k}: {v}" for k, v in extra.items()], "```"]
    doc_path = out / "hyperparameters_explained.md"
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, doc_path


def write_optuna_report(study: Any, ocfg: Mapping[str, Any], out_dir: str | Path, info: Mapping[str, Any]) -> Path:
    """輸出 ``optuna_report.md``、``optuna_trials.csv``、``optuna_history.png``。"""
    import optuna

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials = study.trials
    states = pd.Series([t.state.name for t in trials]).value_counts().to_dict()
    df = study.trials_dataframe()
    df.to_csv(out / "optuna_trials.csv", index=False)

    vals = [t.value if t.value is not None else np.nan for t in trials]
    best_so_far = pd.Series(vals).cummin().to_numpy()

    from ..visualization.plots import plot_optuna_history

    plot_optuna_history(np.array(vals), best_so_far, out / "optuna_history.png")

    try:
        imp = optuna.importance.get_param_importances(study)
    except Exception as e:  # 試驗數太少等情況
        imp = {"(無法計算)": str(e)}

    n_startup = ocfg.get("n_startup_trials", 10)
    sp_lines = ["| 參數 | 型別 | 範圍 | log 尺度 |", "|---|---|---|---|"]
    for k, sp in ocfg.get("search_space", {}).items():
        rng = sp.get("choices") if sp.get("type") == "categorical" else f"[{sp.get('low')}, {sp.get('high')}]"
        sp_lines.append(f"| `{k}` | {sp.get('type', 'float')} | {rng} | {bool(sp.get('log', False))} |")

    complete = [t for t in trials if t.value is not None]
    top = sorted(complete, key=lambda t: t.value)[:10]
    top_lines = ["| trial | val RMSE | val r | n_estimators | " + " | ".join(study.best_params) + " |",
                 "|---|---|---|---|" + "---|" * len(study.best_params)]
    for t in top:
        top_lines.append(
            f"| {t.number} | {t.value:.4f} | {t.user_attrs.get('val_r', float('nan')):.3f} | {t.user_attrs.get('n_estimators')} | "
            + " | ".join(f"{t.params.get(k):.4g}" if isinstance(t.params.get(k), float) else str(t.params.get(k)) for k in study.best_params)
            + " |"
        )

    checkpoints = sorted({max(1, int(len(trials) * f)) for f in (0.1, 0.25, 0.5, 0.75, 1.0)})
    conv_lines = ["| 已完成 trials | 當下最佳 val RMSE |", "|---|---|"]
    for c in checkpoints:
        v = best_so_far[c - 1]
        conv_lines.append(f"| {c} | {'-' if np.isnan(v) else f'{v:.4f}'} |")

    bt = study.best_trial
    lines = [
        "# Optuna 超參數搜尋報告", "",
        "## 1. 搜尋策略", "",
        f"* **Sampler**：`{type(study.sampler).__name__}`。TPE（Tree-structured Parzen Estimator）把已完成的 trial 依目標值分成"
        "「好」「差」兩群，分別估計參數分佈 l(x)、g(x)，下一組參數取 l(x)/g(x) 最大者 —— 也就是往過去表現好的區域集中探索。"
        f"前 {n_startup} 個 trial 為隨機探索，用來建立初始分佈。",
        info.get("pruner_text") or (f"* **Pruner**：`{type(study.pruner).__name__}`。每個 boosting round 回報 tuning-val RMSE；若某 trial 在同一輪的成績比"
        f"已完成 trial 的中位數差，就提前終止（前 {ocfg.get('n_warmup_steps', 50)} 輪與前 {n_startup} 個 trial 不剪枝）。"),
        info.get("objective_text") or (f"* **目標函數**：最小化 tuning-validation RMSE（ppb）。tuning-val 為訓練集時間尾端 "
        f"{info.get('tuning_val_fraction', 0.2):.0%}；**test set 完全不參與調參**。"),
        info.get("n_estimators_text") or (f"* **n_estimators**：不直接搜尋；每個 trial 最多 {ocfg.get('max_boost_rounds')} 輪，以 early stopping "
        f"（{ocfg.get('early_stopping_rounds')} 輪）決定最佳輪數並記錄為該 trial 的 n_estimators。"),
        info.get("data_text") or f"* Tuning 資料：fit {info.get('n_fit', '?'):,} 列、val {info.get('n_val', '?'):,} 列；月份 {info.get('months')}。", "",
        "## 2. 搜尋空間", "", *sp_lines, "",
        "## 3. 搜尋過程", "",
        f"* Trial 狀態統計：{states}",
        "* 收斂過程（best-so-far）：", "", *conv_lines, "",
        "![optimization history](optuna_history.png)", "",
        "## 4. 最佳結果", "",
        f"* Best trial：#{bt.number}，val RMSE = **{bt.value:.4f} ppb**，val r = {bt.user_attrs.get('val_r', float('nan')):.3f}，"
        f"val MD = {bt.user_attrs.get('val_MD', float('nan')):+.3f}，n_estimators = {bt.user_attrs.get('n_estimators')}",
        "", "```", *[f"{k}: {v}" for k, v in bt.params.items()], "```", "",
        "### 前 10 名 trial", "", *top_lines, "",
        "### 參數重要度（fANOVA）", "",
        *[f"* `{k}`: {v:.3f}" if isinstance(v, float) else f"* {k}: {v}" for k, v in imp.items()], "",
        "完整 trial 紀錄見 `optuna_trials.csv`。",
    ]
    path = out / "optuna_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# -----------------------------------------------------------------------------
# 超參數檔案讀寫（實驗一 → 實驗二 的交接）
# -----------------------------------------------------------------------------
LATEST_PARAMS_NAME = "best_params_latest.json"


def latest_params_path(cfg: Mapping[str, Any]) -> Path:
    """``<output_root>/temporal/best_params_latest.json``：實驗一每次跑 Optuna 後都會更新。"""
    from ..config import resolve_path

    return resolve_path(cfg["paths"]["output_root"]) / "temporal" / LATEST_PARAMS_NAME


def load_params_file(arg: str | Path, cfg: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    """讀取超參數：``latest`` / ``.json``（dict 或 {"params": {...}}）/ ``hyperparameters.csv``。"""
    from ..config import resolve_path

    path = latest_params_path(cfg) if str(arg).lower() == "latest" else resolve_path(arg)
    if path is None or not path.exists():
        hint = "（請先執行 train_temporal.py --optuna-trials N）" if str(arg).lower() == "latest" else ""
        raise FileNotFoundError(f"找不到超參數檔：{path}{hint}")
    if path.suffix.lower() == ".csv":
        row = pd.read_csv(path).iloc[0].to_dict()
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items() if pd.notna(v)}
    else:
        from ..utils import load_json

        obj = load_json(path)
        params = dict(obj.get("params", obj))
    for k in ("n_estimators", "max_depth", "early_stopping_rounds"):
        if k in params and params[k] is not None:
            params[k] = int(params[k])
    return params, path
