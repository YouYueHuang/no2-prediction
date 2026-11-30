"""衍生特徵：唯一的實作。

測站資料（``load_dataset``）與全台網格（``GridReader.iter_chunks``）都呼叫 :func:`add_derived_features`，
因此同一個特徵在兩邊的算法必定相同。定義與參數在 ``configs/features.yaml``。

* key 欄：測站資料 = 測站 id；網格 = pixel 編號（``_pix``）
* 「當天」類特徵以 (key, 日期) 分組；「前幾天」類特徵查前幾天的日平均
* 網格是一天一塊逐日送進來的，前幾天的日平均放在 ``state`` 帶到下一天（測站資料一次給整季，不需要 state）
"""

from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("no2")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "configs" / "features.yaml"


# -----------------------------------------------------------------------------
# 登記表
# -----------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _load(path: str) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return yaml.safe_load(raw) or {}, hashlib.sha1(raw).hexdigest()[:10]


def registry_path(cfg: Mapping[str, Any] | None = None) -> Path:
    p = ((cfg or {}).get("paths") or {}).get("feature_registry")
    if not p:
        return DEFAULT_REGISTRY
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_registry(cfg: Mapping[str, Any] | None = None) -> tuple[dict, str]:
    """回傳 (登記表 dict, version_hash)。檔案不存在時回傳空登記表。"""
    p = registry_path(cfg)
    if not p.exists():
        return {"features": {}, "groups": {}, "params": {}}, ""
    return _load(str(p))


def registry_names(cfg: Mapping[str, Any] | None = None) -> set[str]:
    """登記表中所有衍生特徵的名稱（缺值稽核會排除這些欄位）。"""
    return set((load_registry(cfg)[0].get("features") or {}).keys())


def resolve(spec: Sequence[str] | str | None, cfg: Mapping[str, Any] | None = None) -> list[str]:
    """把 ``[calendar, wind_speed, ...]``（群組或特徵名稱混用）展開成特徵清單（保留順序、去重）。"""
    if not spec:
        return []
    if isinstance(spec, str):
        spec = [s.strip() for s in spec.split(",") if s.strip()]
    reg, _ = load_registry(cfg)
    feats, groups = reg.get("features") or {}, reg.get("groups") or {}
    out: list[str] = []
    for item in spec:
        names = groups[item]["features"] if item in groups else [item]
        for n in names:
            if n not in feats:
                raise ValueError(f"未知的衍生特徵或群組 '{item}'（可用群組 {list(groups)}，特徵見 configs/features.yaml）")
            if n not in IMPL:
                raise ValueError(f"衍生特徵 '{n}' 在登記表中，但 src/features/derived.py 沒有實作")
            if n not in out:
                out.append(n)
    return out


# -----------------------------------------------------------------------------
# 實作
# -----------------------------------------------------------------------------
class _Ctx:
    """一次 add_derived_features 呼叫中共用的中間量（避免重算）。"""

    def __init__(self, df: pd.DataFrame, key: str, date_col: str, hour_col: str, params: Mapping[str, Any],
                 state: dict | None) -> None:
        self.df, self.key, self.params, self.state = df, key, params, state
        self.date = pd.to_datetime(df[date_col]).dt.normalize()
        self.hour = pd.to_numeric(df[hour_col], errors="coerce")
        self._cache: dict[str, Any] = {}

    def col(self, name: str) -> pd.Series:
        return pd.to_numeric(self.df[name], errors="coerce").astype(float)

    def memo(self, name: str, fn: Callable[[], Any]) -> Any:
        if name not in self._cache:
            self._cache[name] = fn()
        return self._cache[name]

    # ---- 共用量
    def ws(self) -> pd.Series:
        return self.memo("ws", lambda: np.hypot(self.col("U"), self.col("V")))

    def pblh_c(self) -> pd.Series:
        return self.memo("pblh_c", lambda: self.col("PBLH").clip(lower=float(self.params.get("pblh_floor", 50.0))))

    def runmean(self, s: pd.Series) -> np.ndarray:
        """(key, 日期) 內依小時排序的累積平均（忽略缺值）：08 時到當下。"""
        g = pd.DataFrame({"k": self.df[self.key].to_numpy(), "d": self.date.to_numpy(), "h": self.hour.to_numpy(),
                          "v": s.to_numpy(), "n": s.notna().to_numpy(float)})
        g["v0"] = g["v"].fillna(0.0)
        order = g.sort_values(["k", "d", "h"], kind="mergesort").index
        gs = g.loc[order]
        cs = gs.groupby(["k", "d"], sort=False)[["v0", "n"]].cumsum()
        out = pd.Series(np.where(cs["n"] > 0, cs["v0"] / cs["n"].where(cs["n"] > 0), np.nan), index=order)
        return out.reindex(g.index).to_numpy()

    def daily(self, col: str) -> pd.Series:
        """當天 (key, 日期) 的平均（Series，MultiIndex = (key, date)）。"""
        return self.memo(f"daily_{col}", lambda: self.col(col).groupby([self.df[self.key].to_numpy(), self.date.to_numpy()]).mean())

    def day_table(self, col: str) -> pd.Series:
        """當天 + state 中前幾天的日平均表。"""
        cur = self.daily(col)
        prev = (self.state or {}).get(f"daily_{col}")
        if prev is not None and len(prev):
            cur = pd.concat([prev[~prev.index.isin(cur.index)], cur])
        return cur

    def lookup(self, col: str, shift_days: int) -> np.ndarray:
        tbl = self.day_table(col)
        idx = pd.MultiIndex.from_arrays([self.df[self.key].to_numpy(), (self.date - pd.Timedelta(days=shift_days)).to_numpy()])
        return tbl.reindex(idx).to_numpy(dtype=float)

    def save_state(self, keep_days: int = 2) -> None:
        """網格逐日處理：保留最近 keep_days 天的日平均給下一天用。"""
        if self.state is None:
            return
        for k, v in list(self._cache.items()):
            if k.startswith("daily_"):
                tbl = self.day_table(k[6:])
                dates = tbl.index.get_level_values(1)
                self.state[k] = tbl[dates > dates.max() - pd.Timedelta(days=keep_days)]


# -----------------------------------------------------------------------------
# 靜態圖層（土地利用）：經緯度 → 最近格點
# -----------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _static_layer(path: str, var: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """讀取 (lon, lat, data[k, y, x])。netCDF3 用 scipy，netCDF4/HDF5 用 xarray。"""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"找不到靜態圖層 {p}（configs/features.yaml params.landuse_nc）")
    try:
        from scipy.io import netcdf_file

        with netcdf_file(str(p), "r", mmap=False) as f:
            lon = np.array(f.variables["lon"].data, float)
            lat = np.array(f.variables["lat"].data, float)
            data = np.array(f.variables[var].data, float)
    except (TypeError, ValueError, OSError):
        import xarray as xr

        with xr.open_dataset(p) as ds:
            lon, lat, data = ds["lon"].values.astype(float), ds["lat"].values.astype(float), ds[var].values.astype(float)
    if data.ndim == 2:
        data = data[None]
    return lon, lat, data


def sample_static(params: Mapping[str, Any], layer: int, lon: Any, lat: Any) -> np.ndarray:
    """在靜態圖層第 layer 層取「最近格點」的值；超出圖層範圍或座標缺值 → NaN。"""
    glon, glat, data = _static_layer(str(params["landuse_nc"]), str(params.get("landuse_var", "Var")))
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    ix = np.abs(lon[:, None] - glon[None, :]).argmin(axis=1) if lon.size else np.array([], int)
    iy = np.abs(lat[:, None] - glat[None, :]).argmin(axis=1) if lat.size else np.array([], int)
    dx, dy = np.median(np.abs(np.diff(glon))), np.median(np.abs(np.diff(glat)))
    ok = np.isfinite(lon) & np.isfinite(lat) & (np.abs(glon[ix] - lon) <= 0.51 * dx) & (np.abs(glat[iy] - lat) <= 0.51 * dy)
    out = np.full(lon.shape, np.nan)
    out[ok] = data[layer, iy[ok], ix[ok]]
    return out


def _static(name: str) -> Callable[[_Ctx], np.ndarray]:
    def f(c: _Ctx) -> np.ndarray:
        p = c.params
        lon, lat = c.col(p.get("lon_col", "Lon")).to_numpy(), c.col(p.get("lat_col", "Lat")).to_numpy()
        # 同一座標只查一次（測站資料每站重複幾千列、網格每格重複 8 小時）
        key = pd.DataFrame({"x": lon, "y": lat})
        uniq, inv = np.unique(key.to_numpy(), axis=0, return_inverse=True)
        vals = sample_static(p, int(p["landuse_index"][name]), uniq[:, 0], uniq[:, 1])
        return vals[np.asarray(inv).ravel()]
    return f


def _dow(c: _Ctx) -> np.ndarray:
    return c.date.dt.dayofweek.to_numpy(float)


def _offday(c: _Ctx) -> np.ndarray:
    hol = pd.to_datetime(pd.Series(c.params.get("holidays") or [], dtype=object))
    mk = pd.to_datetime(pd.Series(c.params.get("makeup_workdays") or [], dtype=object))
    off = (c.date.dt.dayofweek >= 5) | c.date.isin(hol)
    return (off & ~c.date.isin(mk)).to_numpy(float)


def _mean3d(c: _Ctx) -> np.ndarray:
    a = np.vstack([c.lookup("no2", k) for k in (0, 1, 2)])
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=0) if a.size else a


IMPL: dict[str, Callable[[_Ctx], Any]] = {
    "dow_sin": lambda c: np.sin(2 * np.pi * _dow(c) / 7),
    "dow_cos": lambda c: np.cos(2 * np.pi * _dow(c) / 7),
    "is_offday": _offday,
    "wind_speed": lambda c: c.ws().to_numpy(),
    "ventilation": lambda c: (c.col("PBLH") * c.ws()).to_numpy(),
    "inv_pblh": lambda c: (1.0 / c.pblh_c()).to_numpy(),
    "no2_per_pblh": lambda c: (c.col("no2") / c.pblh_c()).to_numpy(),
    "pblh_runmean": lambda c: c.runmean(c.col("PBLH")),
    "ws_runmean": lambda c: c.runmean(c.ws()),
    "no2_missing": lambda c: c.col("no2").isna().to_numpy(float),
    "no2_daymean": lambda c: c.lookup("no2", 0),
    "no2_prev1d": lambda c: c.lookup("no2", 1),
    "no2_mean3d": _mean3d,
    **{n: _static(n) for n in ("lu_forest", "lu_builtup", "lu_water", "lu_agri", "lu_mixed", "lu_grass", "lu_forest_edge")},
    "no2_filled": lambda c: c.col("no2").fillna(pd.Series(c.lookup("no2", 0), index=c.df.index))
                                         .fillna(pd.Series(c.lookup("no2", 1), index=c.df.index)).to_numpy(),
}


def add_derived_features(
    df: pd.DataFrame, names: Sequence[str], params: Mapping[str, Any], key_col: str, date_col: str, hour_col: str,
    state: dict | None = None,
) -> pd.DataFrame:
    """就地新增衍生特徵欄位並回傳 df。

    Args:
        names: 已展開的特徵名稱（:func:`resolve`）
        key_col: 測站 id 欄（測站資料）或 ``_pix``（網格）
        state: 網格逐日處理時傳入同一個 dict，跨日保留前幾天的日平均；整季資料一次處理時給 None
    """
    if not names:
        return df
    missing_in = [c for c in ("U", "V", "PBLH", "no2") if c not in df.columns]
    c = _Ctx(df, key_col, date_col, hour_col, params, state)
    for n in names:
        try:
            df[n] = np.asarray(IMPL[n](c), dtype=float)
        except KeyError as e:
            if str(e).strip("'") in missing_in:
                raise KeyError(f"衍生特徵 {n} 需要的欄位 {e} 不在資料中") from e
            raise
    c.save_state()
    return df
