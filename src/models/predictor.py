"""模型載入、單一模型預測、LOSOCV 多模型 Ensemble 預測。

**預測時不過濾 NaN**：特徵矩陣以 ``missing=np.nan`` 建立 DMatrix，
XGBoost 會依訓練時每個 split 學到的 default direction 處理缺值。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

from ..data.preprocessing import FeatureSpec, add_cyclic_features
from ..utils import load_json

log = logging.getLogger("no2")

MODEL_FILE = "model.json"
META_FILE = "model_meta.json"


def make_dmatrix(X: pd.DataFrame, y: Any = None) -> xgb.DMatrix:
    """建立 DMatrix；NaN 原樣保留（missing=np.nan）。"""
    return xgb.DMatrix(X.astype(float), label=None if y is None else np.asarray(y, dtype=float),
                       missing=np.nan, feature_names=list(X.columns))


def predict_booster(booster: xgb.Booster, X: pd.DataFrame | xgb.DMatrix, best_iteration: int | None = None) -> np.ndarray:
    """以 ``[0, best_iteration]`` 的樹預測（early stopping 後不使用多訓練的那幾輪）。"""
    dm = X if isinstance(X, xgb.DMatrix) else make_dmatrix(X)
    if best_iteration is None:
        return booster.predict(dm)
    return booster.predict(dm, iteration_range=(0, int(best_iteration) + 1))


@dataclass
class LoadedModel:
    booster: xgb.Booster
    meta: dict[str, Any]
    path: Path
    spec: FeatureSpec = field(init=False)

    def __post_init__(self) -> None:
        self.spec = FeatureSpec.from_dict(self.meta["feature_spec"])

    @property
    def name(self) -> str:
        return str(self.meta.get("name", self.path.parent.name))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """對任意 DataFrame 預測（自動補 sin/cos 特徵；含 NaN 的列照樣預測）。"""
        cols = self.spec.feature_cols
        if not all(c in df.columns for c in cols):
            df = add_cyclic_features(df.copy(), self.spec)
            if self.spec.derived and not all(c in df.columns for c in self.spec.derived):
                self.spec.add_derived(df)
        return predict_booster(self.booster, df[cols], self.meta.get("best_iteration"))


def save_model(booster: xgb.Booster, out_dir: str | Path, meta: dict[str, Any]) -> Path:
    """存 ``model.json``（XGBoost 原生格式）+ ``model_meta.json``（特徵規格、超參數等）。"""
    from ..utils import save_json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(out / MODEL_FILE)
    save_json(meta, out / META_FILE)
    return out / MODEL_FILE


def _load_one(model_file: Path) -> LoadedModel:
    meta_file = model_file.with_name(META_FILE)
    if not meta_file.exists():
        raise FileNotFoundError(f"找不到 {meta_file}（需與 {model_file.name} 放在同一資料夾）")
    bst = xgb.Booster()
    bst.load_model(model_file)
    return LoadedModel(bst, load_json(meta_file), model_file)


def load_models(path: str | Path) -> list[LoadedModel]:
    """載入單一模型檔，或資料夾中所有 ``**/model.json``（LOSOCV 多模型 → Ensemble）。"""
    p = Path(path)
    if p.is_file():
        return [_load_one(p)]
    if p.is_dir():
        files = [p / MODEL_FILE] if (p / MODEL_FILE).exists() else sorted(p.rglob(MODEL_FILE))
        if not files:
            raise FileNotFoundError(f"{p} 中找不到任何 {MODEL_FILE}")
        models = [_load_one(f) for f in files]
        log.info("載入 %d 個模型：%s", len(models), [m.name for m in models])
        return models
    raise FileNotFoundError(f"模型路徑不存在：{p}")


def predict_ensemble(models: Sequence[LoadedModel], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (各模型預測的平均, shape=(n_models, n_rows) 的個別預測)。"""
    preds = np.vstack([m.predict(df) for m in models])
    return preds.mean(axis=0), preds


# -----------------------------------------------------------------------------
# 全台空間推論（實驗一逐時地圖與 predict_map.py 共用）
# -----------------------------------------------------------------------------
PRED_COL = "NO2_pred"


@dataclass
class SpatialResult:
    """``period``：每個 pixel 的期間平均；``hourly``：每個 pixel × 小時的平均（每一天同一小時的平均）。"""

    period: pd.DataFrame       # 欄位：lon, lat, NO2_pred, n_hours
    hourly: pd.DataFrame       # 欄位：_hour, lon, lat, NO2_pred, n_days
    mode: str                  # grid | station
    lon_col: str
    lat_col: str
    n_times: int = 0           # 預測的時間點數（日 × 小時）
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None

    @property
    def n_pixels(self) -> int:
        return len(self.period)


def spatial_means(
    cfg: dict[str, Any], models: Sequence[LoadedModel], months: Sequence[int], station_df: pd.DataFrame,
) -> SpatialResult:
    """全台逐小時預測，並「邊預測邊累加」成 pixel 期間平均與逐時平均（不保留所有逐時預測，記憶體固定）。

    * 有網格 nc（``paths.grid_nc_dir``）→ ``mode="grid"``，逐日讀取、只預測訓練資料出現的小時（例如 8–15 時）。
    * 沒有 → ``mode="station"``，以測站資料（相同特徵）預測，地圖畫成測站點位並在 log 警告。
    兩種情況都 **不過濾 NaN**。
    """
    from ..data.grid import PIX_COL, GridReader
    from ..data.preprocessing import HOUR_COL

    dc = cfg["data"]
    lon, lat = dc["lon_col"], dc["lat_col"]
    reader = GridReader(cfg, models[0].spec)
    if not reader.available(months):
        log.warning("找不到網格 nc（paths.grid_nc_dir=%s，月份 %s）→ 退回「測站模式」：以各測站點位的預測平均繪製地圖。",
                    cfg["paths"].get("grid_nc_dir"), list(months))
        st = station_df.copy()
        st[PRED_COL] = predict_ensemble(models, st)[0]
        period = st.groupby([lon, lat])[PRED_COL].agg(["mean", "size"]).reset_index().rename(
            columns={"mean": PRED_COL, "size": "n_hours"})
        hourly = st.groupby([HOUR_COL, lon, lat])[PRED_COL].agg(["mean", "size"]).reset_index().rename(
            columns={"mean": PRED_COL, "size": "n_days"})
        from ..data.preprocessing import TIME_COL

        t = st[TIME_COL]
        return SpatialResult(period, hourly, "station", lon, lat, int(t.nunique()), t.min(), t.max())

    hours_cfg = cfg.get("grid", {}).get("hours", "auto")
    hours = sorted(int(h) for h in station_df[HOUR_COL].dropna().unique()) if hours_cfg == "auto" else [int(h) for h in hours_cfg]
    log.info("網格推論：月份 %s、小時 %s、%d 個模型%s", list(months), hours, len(models), "（Ensemble 平均）" if len(models) > 1 else "")
    sums: dict[int, np.ndarray] = {}
    cnts: dict[int, np.ndarray] = {}
    n_rows = 0
    n_times = 0
    t_min = t_max = None
    for chunk in reader.iter_chunks(months, hours, station_df):
        df = chunk.df
        hs = sorted(df[HOUR_COL].unique())
        n_times += len(hs)
        t0, t1 = chunk.date + pd.Timedelta(hours=int(hs[0])), chunk.date + pd.Timedelta(hours=int(hs[-1]))
        t_min = t0 if t_min is None or t0 < t_min else t_min
        t_max = t1 if t_max is None or t1 > t_max else t_max
        pred = predict_ensemble(models, df)[0]
        P = len(reader.geometry.flat_index)  # type: ignore[union-attr]
        for h, g in df.groupby(HOUR_COL).groups.items():
            idx = df[PIX_COL].to_numpy()[g]
            sums.setdefault(int(h), np.zeros(P))
            cnts.setdefault(int(h), np.zeros(P))
            sums[int(h)] += np.bincount(idx, weights=pred[g], minlength=P)
            cnts[int(h)] += np.bincount(idx, minlength=P)
        n_rows += len(df)
    geo = reader.geometry
    if geo is None or not sums:
        raise RuntimeError("網格 nc 中沒有任何可預測的資料（檢查月份與小時設定）")
    log.info("網格推論完成：共預測 %s 筆（pixel × 小時）", f"{n_rows:,}")

    frames = []
    for h in sorted(sums):
        c = cnts[h]
        m = c > 0
        frames.append(pd.DataFrame({HOUR_COL: h, lon: geo.lon[m], lat: geo.lat[m],
                                    PRED_COL: sums[h][m] / c[m], "n_days": c[m].astype(int)}))
    hourly = pd.concat(frames, ignore_index=True)
    tot_s, tot_c = sum(sums.values()), sum(cnts.values())
    m = tot_c > 0
    period = pd.DataFrame({lon: geo.lon[m], lat: geo.lat[m], PRED_COL: tot_s[m] / tot_c[m], "n_hours": tot_c[m].astype(int)})
    return SpatialResult(period, hourly, "grid", lon, lat, n_times, t_min, t_max)


def map_hours(df: pd.DataFrame, cfg: dict[str, Any], hour_col: str = "_hour") -> list[int]:
    """逐時地圖要畫哪些小時：``plots.map.hours`` 為 list 則照用；``auto`` = 資料中實際出現的小時（例如 8–15）。"""
    spec = cfg.get("plots", {}).get("map", {}).get("hours", "auto")
    present = sorted(int(h) for h in df[hour_col].dropna().unique())
    if isinstance(spec, (list, tuple)):
        hours = [int(h) for h in spec if int(h) in set(present)]
        missing = sorted(set(int(h) for h in spec) - set(present))
        if missing:
            log.warning("plots.map.hours 中的 %s 時在資料中不存在，略過", missing)
        return hours
    return present
