"""所有圖表：

1. 台灣空間分佈圖（色階嚴格取自專案根目錄 ``color_palette.py``）
2. Density Scatter Plot（原始樣本點，over period）
3. Hourly Mean Density Scatter Plot（over period）
4. 測站時間序列圖（GT 黑、Model 紅）
5. 訓練收斂趨勢圖（r / R² / RMSE / MD / MAPE vs. boosting round）
6. SHAP（mean|SHAP| 長條圖 + beeswarm）
"""

from __future__ import annotations

import importlib
import logging
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from ..config import PROJECT_ROOT, get, resolve_path  # noqa: E402
from .metrics import format_metrics  # noqa: E402

log = logging.getLogger("no2")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# 固定順序的資料集顏色（訓練曲線用）
DATASET_COLORS = {"train": "#2a6fdb", "val": "#e08a1e", "test": "#c4314b"}
GT_COLOR, MODEL_COLOR = "black", "red"


def setup_style(cfg: Mapping[str, Any]) -> None:
    fonts = list(get(cfg, "plots.font_family", [])) + ["DejaVu Sans"]
    plt.rcParams.update({
        "font.sans-serif": fonts, "font.family": "sans-serif", "axes.unicode_minus": False,
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": True,
        "grid.color": "#d0d0d0", "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.bbox": "tight",
    })


def _save(fig: plt.Figure, path: str | Path, cfg: Mapping[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=int(get(cfg, "plots.dpi", 200)))
    plt.close(fig)
    return p


def draw_metrics_box(ax: plt.Axes, metrics: Mapping[str, float], fontsize: float = 10) -> None:
    """左上角圓角白底灰框：r、R²、RMSE、MD、MAPE、N。"""
    ax.text(0.03, 0.97, format_metrics(metrics), transform=ax.transAxes, ha="left", va="top",
            fontsize=fontsize, zorder=10, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="#888888", linewidth=1.5))


# -----------------------------------------------------------------------------
# 色階
# -----------------------------------------------------------------------------
@dataclass
class Palette:
    cmap: ListedColormap
    norm: BoundaryNorm
    boundaries: list[float]
    extend: str
    vmax: float
    continuous: bool = False


def _nice_ceil(x: float, step: float) -> float:
    return float(np.ceil(x / step) * step) if step > 0 else float(x)


def load_palette(cfg: Mapping[str, Any], values: Any = None) -> Palette:
    """``import color_palette`` 並把 ``hex_colors`` / ``boundaries`` 轉成 ppb 色階。

    你的 ``color_palette.py`` 的 boundaries 是 **0~1 正規化**（數值已除以 10^exponent）。
    繪製 ppb 地圖時：``實際邊界 = boundaries × vmax``。

    * ``color_palette.vmax: <數字>``：固定上限（ppb），所有圖色階一致、可跨實驗比較。
    * ``color_palette.vmax: auto``：由 ``values``（同一組地圖的所有值）的
      ``vmax_percentile`` 百分位向上取整到 ``vmax_round`` ppb。呼叫端對同一組圖（例如 8 張逐時圖）
      只算一次並共用同一個 Palette，確保同組圖顏色可互相比較。
    * 若 boundaries 本身最大值 > 1（已是 ppb），則不縮放。
    """
    pc = cfg.get("color_palette", {})
    colors: list[str] = []
    raw: list[float] = [0.0, 1.0]
    if pc.get("mode", "continuous") != "continuous":
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        mod = importlib.import_module(pc.get("module", "color_palette"))
        colors = list(getattr(mod, pc.get("colors_attr", "hex_colors")))
        raw = [float(b) for b in getattr(mod, pc.get("boundaries_attr", "boundaries"))]

    vmax_cfg = pc.get("vmax", "auto")

    def _auto_vmax(step: float) -> float:
        arr = np.asarray(values if values is not None else [], dtype=float)
        arr = arr[np.isfinite(arr)]
        if not arr.size:
            return float(pc.get("vmax_fallback", 40))
        v = float(np.percentile(arr, float(pc.get("vmax_percentile", 99))))
        return max(_nice_ceil(v, step) if step > 0 else v, 1e-6)

    if pc.get("mode", "continuous") == "continuous":  # 連續色階（例如 Spectral_r）
        vmax = float(vmax_cfg) if isinstance(vmax_cfg, (int, float)) else _auto_vmax(float(pc.get("vmax_round", 0)))
        cmap = plt.get_cmap(pc.get("cmap", "Spectral_r")).copy()
        cmap.set_over(cmap(1.0))
        cmap.set_under(cmap(0.0))
        vmin = float(pc.get("vmin", 0.0))
        from matplotlib.colors import Normalize
        from matplotlib.ticker import MaxNLocator

        step = pc.get("tick_step")
        if step:
            ticks = list(np.arange(vmin, vmax + 1e-9, float(step)))
        else:
            ticks = [t for t in MaxNLocator(nbins=6).tick_values(vmin, vmax) if vmin <= t <= vmax]
        return Palette(cmap, Normalize(vmin=vmin, vmax=vmax), ticks, "max", vmax, continuous=True)

    # 分段色階：color_palette.py（boundaries 0~1 正規化 → × vmax）
    if max(raw) <= 1.0 + 1e-9:
        vmax = float(vmax_cfg) if isinstance(vmax_cfg, (int, float)) else max(_auto_vmax(float(pc.get("vmax_round", 5))), float(pc.get("vmax_round", 5)))
        bounds = [b / raw[-1] * vmax for b in raw]
    else:
        vmax, bounds = raw[-1], raw

    nbins = len(bounds) - 1
    extend = pc.get("extend", "max")
    if len(colors) == nbins:
        cmap = ListedColormap(colors, name="no2")
        cmap.set_over(colors[-1])
        cmap.set_under(colors[0])
    elif len(colors) == nbins + 1:  # 最後一色 = 超過最大邊界
        cmap = ListedColormap(colors[:-1], name="no2")
        cmap.set_over(colors[-1])
        cmap.set_under(colors[0])
        extend = "max"
    else:
        raise ValueError(f"color_palette.py：{len(colors)} 色與 {len(bounds)} 個邊界不相容（需 n_colors = n_bounds-1 或 n_bounds）")
    norm = BoundaryNorm(bounds, ncolors=nbins)
    return Palette(cmap, norm, bounds, extend, vmax)


def _colorbar(fig: plt.Figure, mappable: Any, pal: Palette, cfg: Mapping[str, Any] | None = None, **kw: Any) -> Any:
    label = get(cfg, "plots.map.colorbar_label", "Predicted NO2 (ppb)") if cfg else "Predicted NO2 (ppb)"
    if pal.continuous:
        cb = fig.colorbar(mappable, extend=pal.extend, ticks=pal.boundaries, **kw)
    else:
        ticks = pal.boundaries[:: max(1, len(pal.boundaries) // 10)]
        cb = fig.colorbar(mappable, extend=pal.extend, ticks=ticks, **kw)
        cb.ax.set_yticklabels([f"{t:g}" if abs(t - round(t)) < 1e-6 else f"{t:.1f}" for t in ticks])
    cb.set_label(label, fontsize=12)
    return cb


# -----------------------------------------------------------------------------
# 縣市界線（純 Python 讀 .shp polygon，免 geopandas）
# -----------------------------------------------------------------------------
_SHP_CACHE: dict[str, list[np.ndarray]] = {}


def read_shapefile_rings(path: str | Path) -> list[np.ndarray]:
    """讀取 ESRI Shapefile（Polygon/PolygonZ/PolygonM）所有 ring 的經緯度座標。"""
    key = str(path)
    if key in _SHP_CACHE:
        return _SHP_CACHE[key]
    rings: list[np.ndarray] = []
    data = Path(path).read_bytes()
    pos = 100
    while pos + 8 <= len(data):
        _, length = struct.unpack(">ii", data[pos:pos + 8])
        rec = data[pos + 8: pos + 8 + length * 2]
        pos += 8 + length * 2
        if len(rec) < 44:
            continue
        stype = struct.unpack("<i", rec[:4])[0]
        if stype not in (5, 15, 25):
            continue
        n_parts, n_points = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts])) + [n_points]
        pts = np.frombuffer(rec, dtype="<f8", count=2 * n_points, offset=44 + 4 * n_parts).reshape(-1, 2)
        rings.extend(pts[parts[i]:parts[i + 1]] for i in range(n_parts))
    _SHP_CACHE[key] = rings
    return rings


def _draw_boundaries(ax: plt.Axes, cfg: Mapping[str, Any]) -> None:
    shp = resolve_path(get(cfg, "paths.county_shapefile", None))
    if shp is None or not shp.exists():
        return
    try:
        x0, x1, y0, y1 = get(cfg, "plots.map.extent")
        for r in read_shapefile_rings(shp):
            if r[:, 0].max() < x0 or r[:, 0].min() > x1 or r[:, 1].max() < y0 or r[:, 1].min() > y1:
                continue
            ax.plot(r[:, 0], r[:, 1], color="black", linewidth=0.6, zorder=5)
    except Exception as e:  # pragma: no cover
        log.warning("畫縣市界線失敗：%s", e)


# -----------------------------------------------------------------------------
# 1. 空間分佈圖
# -----------------------------------------------------------------------------
def spatial_mean(df: pd.DataFrame, lon_col: str, lat_col: str, value_col: str, by: str | None = None) -> pd.DataFrame:
    """每個 pixel（或測站點位）在期間內的平均值；``by`` 可再依某欄（如小時段）分組。"""
    keys = ([by] if by else []) + [lon_col, lat_col]
    return df.groupby(keys, observed=True)[value_col].agg(["mean", "size"]).reset_index().rename(
        columns={"mean": value_col, "size": "n_hours"})


def plot_spatial_map(
    agg: pd.DataFrame, lon_col: str, lat_col: str, value_col: str, out_path: str | Path,
    cfg: Mapping[str, Any], title: str, mode: str = "grid", metrics: Mapping[str, float] | None = None,
    ax: plt.Axes | None = None, colorbar: bool = True, palette: Palette | None = None,
) -> Path | None:
    """畫全台 NO2 分佈。

    * ``mode="grid"``：規則網格 → pcolormesh（每個 pixel 一格）
    * ``mode="station"``：沒有網格資料時的退回模式 → 以測站點位圓點著色
    * ``palette``：同一組圖請傳入同一個 Palette（色階一致）；None 則依本圖數值自動決定
    """
    pal = palette or load_palette(cfg, agg[value_col].to_numpy())
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.5, 9))
    else:
        fig = ax.figure
    x0, x1, y0, y1 = get(cfg, "plots.map.extent")
    lon, lat, val = agg[lon_col].to_numpy(float), agg[lat_col].to_numpy(float), agg[value_col].to_numpy(float)
    artist = None
    if mode == "grid" and len(agg) > 3:
        ulon, ulat = np.unique(lon), np.unique(lat)
        dlon = np.median(np.diff(ulon)) if len(ulon) > 1 else 0.01
        dlat = np.median(np.diff(ulat)) if len(ulat) > 1 else 0.01
        ix = np.rint((lon - ulon[0]) / dlon).astype(int)
        iy = np.rint((lat - ulat[0]) / dlat).astype(int)
        nx, ny = ix.max() + 1, iy.max() + 1
        if nx * ny <= 2e7:
            grid = np.full((ny, nx), np.nan)
            grid[iy, ix] = val
            xe = ulon[0] + (np.arange(nx + 1) - 0.5) * dlon
            ye = ulat[0] + (np.arange(ny + 1) - 0.5) * dlat
            artist = ax.pcolormesh(xe, ye, np.ma.masked_invalid(grid), cmap=pal.cmap, norm=pal.norm, shading="flat", zorder=2)
    if artist is None and mode == "grid":  # 曲線網格：以小方塊散點鋪滿
        artist = ax.scatter(lon, lat, c=val, cmap=pal.cmap, norm=pal.norm, s=max(0.5, 2.5e4 / max(len(val), 1)),
                            marker="s", linewidths=0, zorder=2, rasterized=True)
    if artist is None:
        order = np.argsort(val)
        artist = ax.scatter(lon[order], lat[order], c=val[order], cmap=pal.cmap, norm=pal.norm,
                            s=float(get(cfg, "plots.map.station_marker_size", 60)), edgecolors="black",
                            linewidths=0.4, zorder=6)
    _draw_boundaries(ax, cfg)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad((y0 + y1) / 2)))
    ax.grid(False)
    from matplotlib.ticker import MultipleLocator

    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=12)
    if metrics is not None:
        draw_metrics_box(ax, metrics, fontsize=9)
    if colorbar:
        _colorbar(fig, artist, pal, cfg, ax=ax, shrink=0.75, pad=0.04)
    if own:
        return _save(fig, out_path, cfg)
    return None


def plot_map_panels(
    agg: pd.DataFrame, panel_col: str, labels: Sequence[Any], lon_col: str, lat_col: str, value_col: str,
    out_path: str | Path, cfg: Mapping[str, Any], suptitle: str, mode: str, palette: Palette | None = None,
) -> Path:
    """把多張空間分佈圖並排成一張總覽（2 × 4），所有子圖共用同一色階。"""
    pal = palette or load_palette(cfg, agg[value_col].to_numpy())
    n = len(labels)
    ncol = 4 if n > 4 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 4.6 * nrow), squeeze=False)
    for ax, lab in zip(axes.flat, labels):
        plot_spatial_map(agg[agg[panel_col] == lab], lon_col, lat_col, value_col, "", cfg, str(lab), mode, ax=ax,
                         colorbar=False, palette=pal)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=pal.cmap, norm=pal.norm)
    _colorbar(fig, sm, pal, cfg, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
    fig.suptitle(suptitle, fontsize=13)
    return _save(fig, out_path, cfg)


# -----------------------------------------------------------------------------
# 2./3. Density scatter
# -----------------------------------------------------------------------------
def _point_density(x: np.ndarray, y: np.ndarray, cfg: Mapping[str, Any]) -> tuple[np.ndarray, str]:
    """每個點的局部密度。

    ``hist``（預設）：把散佈圖切成 ``bins × bins`` 格，點的密度 = 該格點數；``scale: ln`` 時取 ln(點數)
    → 孤立點 = 0（最冷色），密集區同一格同色（呈色塊）。``kde``：高斯核密度（N <= kde_max_n 時）。
    """
    method = get(cfg, "plots.density.method", "hist")
    if method == "kde" and len(x) <= int(get(cfg, "plots.density.kde_max_n", 20000)) and len(x) > 2:
        from scipy.stats import gaussian_kde

        return gaussian_kde(np.vstack([x, y]))(np.vstack([x, y])), "Local point density"
    bins = int(get(cfg, "plots.density.bins", 100))
    lim = float(max(np.max(x), np.max(y), 1e-9))
    edges = np.linspace(min(0.0, float(np.min(x)), float(np.min(y))), lim, bins + 1)
    H, xe, ye = np.histogram2d(x, y, bins=[edges, edges])
    if get(cfg, "plots.density.smooth", False):
        from scipy.ndimage import gaussian_filter

        H = gaussian_filter(H, sigma=1.0)
    ix = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(ye, y, side="right") - 1, 0, bins - 1)
    z = H[ix, iy]
    scale = get(cfg, "plots.density.scale", "ln")
    if scale == "ln":
        z = np.log(np.maximum(z, 1.0))
    elif scale == "log10":
        z = np.log10(np.maximum(z, 1.0))
    return z, "Local point density"


def plot_density_scatter(
    y_true: np.ndarray, y_pred: np.ndarray, metrics: Mapping[str, float], out_path: str | Path,
    cfg: Mapping[str, Any], title: str, unit: str = "ppb", lims: tuple[float, float] | None = None,
) -> Path:
    """Ground Truth vs. Model 密度散佈圖（紅色虛線 1:1、局部密度著色 + colorbar、左上角指標方塊）。"""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    if len(y):
        z, zlabel = _point_density(y, p, cfg)
        order = np.argsort(z)
        q = float(get(cfg, "plots.density.axis_percentile", 100))
        hi = max(np.percentile(y, q), np.percentile(p, q)) * 1.01
        lo = min(0.0, float(np.min(y)), float(np.min(p)))
        if lims is not None:  # 多張圖共用同一座標範圍，方便互相比較
            lo, hi = lims
        sc = ax.scatter(y[order], p[order], c=z[order], s=float(get(cfg, "plots.density.marker_size", 2)),
                        cmap=get(cfg, "plots.density.cmap", "Spectral_r"), vmin=0, edgecolors="none", rasterized=True)
        cb = fig.colorbar(sc, ax=ax, pad=0.04, fraction=0.05)
        cb.set_label(zlabel)
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, zorder=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"GROUND TRUTH (unit : {unit})", fontsize=13)
    ax.set_ylabel(f"MODEL (unit : {unit})", fontsize=13)
    ax.set_title(title, fontsize=13)
    draw_metrics_box(ax, metrics, fontsize=11)
    return _save(fig, out_path, cfg)


def shared_limits(pairs: list[tuple[Any, Any]], cfg: Mapping[str, Any]) -> tuple[float, float]:
    """多張 scatter 共用的座標範圍（0 或最小值 ~ 指定百分位 × 1.01）。"""
    q = float(get(cfg, "plots.density.axis_percentile", 100))
    his, los = [], []
    for y, p in pairs:
        y, p = np.asarray(y, float), np.asarray(p, float)
        ok = np.isfinite(y) & np.isfinite(p)
        if ok.any():
            his.append(max(np.percentile(y[ok], q), np.percentile(p[ok], q)) * 1.01)
            los.append(min(0.0, float(y[ok].min()), float(p[ok].min())))
    return (min(los) if los else 0.0, max(his) if his else 1.0)


def plot_train_test_scatters(
    train_true: Any, train_pred: Any, test_true: Any, test_pred: Any, out_dir: str | Path, cfg: Mapping[str, Any],
    unit: str = "ppb", mape_min_true: float = 0.0, labels: tuple[str, str] = ("Train", "Test"),
) -> dict[str, dict[str, float]]:
    """最終模型對「全部訓練集」與「測試集」的 density scatter，兩張共用同一座標範圍。

    ``labels`` 只改圖內標題（檔名固定為 density_scatter_train/test_over_period.png）。"""
    from .metrics import compute_metrics

    lims = shared_limits([(train_true, train_pred), (test_true, test_pred)], cfg)
    out = {}
    for name, label, y, p in (("train", labels[0], train_true, train_pred), ("test", labels[1], test_true, test_pred)):
        m = compute_metrics(np.asarray(y, float), np.asarray(p, float), mape_min_true)
        out[name] = m
        plot_density_scatter(y, p, m, Path(out_dir) / f"density_scatter_{name}_over_period.png", cfg,
                             f"GROUND TRUTH vs Model\n({label})", unit, lims=lims)
    return out


def plot_hourly_scatters(
    df: pd.DataFrame, hour_col: str, true_col: str, pred_col: str, out_dir: str | Path,
    cfg: Mapping[str, Any], unit: str = "ppb", mape_min_true: float = 0.0, label: str = "Test",
    title_label: str | None = None,
) -> list[Path]:
    """每個小時一張 Ground Truth vs. Model density scatter（例如 8–15 時 → 8 張），共用同一座標範圍。"""
    from .metrics import compute_metrics

    d = df[[hour_col, true_col, pred_col]].dropna()
    if d.empty:
        return []
    q = float(get(cfg, "plots.density.axis_percentile", 100))
    hi = max(np.percentile(d[true_col], q), np.percentile(d[pred_col], q)) * 1.01
    lo = min(0.0, float(d[true_col].min()), float(d[pred_col].min()))
    out = []
    for h, g in d.groupby(d[hour_col].astype(int)):
        m = compute_metrics(g[true_col].to_numpy(), g[pred_col].to_numpy(), mape_min_true)
        out.append(plot_density_scatter(g[true_col], g[pred_col], m, Path(out_dir) / f"density_scatter_{label.lower()}_{int(h):02d}LT.png",
                                        cfg, f"GROUND TRUTH vs Model\n({title_label or label}, {int(h):02d} LT)", unit, lims=(lo, hi)))
    return out


# -----------------------------------------------------------------------------
# 4. 時間序列
# -----------------------------------------------------------------------------
def plot_station_timeseries(
    times: pd.Series, y_true: np.ndarray, y_pred: np.ndarray, metrics: Mapping[str, float],
    out_path: str | Path, cfg: Mapping[str, Any], title: str, unit: str = "ppb",
    subtitle: str = "", pred_label: str = "Predicted", box_note: str = "(hourly, whole period)",
) -> Path:
    """單一測站時間序列：Observed 黑線、Predicted 紅線，每個資料點加小圓點，
    相鄰的資料點直接連線（夜間與缺測時段不斷線）。"""
    s = pd.DataFrame({"t": pd.to_datetime(times).to_numpy(), "gt": y_true, "pr": y_pred}).groupby("t").mean().sort_index()
    gt, pr = s["gt"].dropna(), s["pr"].dropna()  # 各自去掉 NaN 後依時間順序連線
    fig, ax = plt.subplots(figsize=tuple(get(cfg, "plots.timeseries.figsize", [20, 6])))
    ms = float(get(cfg, "plots.timeseries.marker_size", 3))
    ax.plot(gt.index, gt.to_numpy(), color=GT_COLOR, linewidth=0.9, marker="o", markersize=ms, label="Observed")
    ax.plot(pr.index, pr.to_numpy(), color="#d62728", linewidth=0.9, marker="o", markersize=ms, label=pred_label)
    ax.set_ylabel(f"NO2 ({unit})")
    ax.set_xlabel("time")
    fig.suptitle(title, fontsize=14)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=12)
    ax.legend(loc="upper right", frameon=True, fontsize=11)
    if len(s):
        ax.set_xlim(s.index.min() - pd.Timedelta(hours=1), s.index.max() + pd.Timedelta(hours=1))
    text = format_metrics(metrics) + (f"\n{box_note}" if box_note else "")
    ax.text(0.008, 0.975, text, transform=ax.transAxes, ha="left", va="top", fontsize=10, zorder=10, linespacing=1.0,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#888888", linewidth=1.2))
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    return _save(fig, out_path, cfg)


# -----------------------------------------------------------------------------
# 5. 訓練收斂趨勢
# -----------------------------------------------------------------------------
def plot_learning_curves(
    curves: pd.DataFrame, out_path: str | Path, cfg: Mapping[str, Any], title: str, best_iteration: int | None = None,
) -> Path:
    """五個子圖：r、R²、RMSE、MD、MAPE 隨 boosting round 變化（train / val / test）。"""
    specs = [("r", "r"), ("R2", "R²"), ("RMSE", "RMSE (ppb)"), ("MD", "MD (ppb)"), ("MAPE", "MAPE (%)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, label) in zip(axes.flat, specs):
        for name, g in curves.groupby("dataset", sort=False):
            ax.plot(g["iteration"], g[col], color=DATASET_COLORS.get(str(name), None), linewidth=2, label=str(name))
        if col == "MD":
            ax.axhline(0, color="#888888", linewidth=0.8)
        if best_iteration is not None:
            ax.axvline(best_iteration + 1, color="#555555", linestyle=":", linewidth=1)
        ax.set_title(label)
        ax.set_xlabel("Boosting round")
    leg_ax = axes.flat[-1]
    leg_ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if best_iteration is not None:
        handles.append(plt.Line2D([], [], color="#555555", linestyle=":"))
        labels.append(f"best iteration = {best_iteration + 1}")
    leg_ax.legend(handles, labels, loc="center", frameon=False, fontsize=12)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, out_path, cfg)


# -----------------------------------------------------------------------------
# 6. SHAP
# -----------------------------------------------------------------------------
def plot_shap(
    shap_values: np.ndarray, X: pd.DataFrame, out_dir: str | Path, cfg: Mapping[str, Any], max_display: int = 20,
) -> tuple[Path, Path, pd.DataFrame]:
    """輸出 ``shap_importance.png``（mean|SHAP|）與 ``shap_summary.png``（beeswarm）。"""
    out = Path(out_dir)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(shap_values).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False).reset_index(drop=True)
    top = imp.head(max_display)

    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(top) + 1.5))
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color="#2a6fdb", height=0.7)
    ax.set_xlabel("mean(|SHAP value|)  (ppb)")
    ax.set_title("Feature importance (Test set)")
    ax.grid(axis="y", visible=False)
    p1 = _save(fig, out / "shap_importance.png", cfg)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(top) + 1.5))
    feats = list(top["feature"])
    for i, f in enumerate(reversed(feats)):
        j = X.columns.get_loc(f)
        sv = shap_values[:, j]
        xv = X[f].to_numpy(float)
        finite = np.isfinite(xv)
        col = np.full(len(xv), np.nan)
        if finite.any():
            lo, hi = np.nanpercentile(xv, [5, 95])
            col[finite] = np.clip((xv[finite] - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
        jitter = rng.normal(0, 0.12, len(sv))
        ax.scatter(sv[~finite], i + jitter[~finite], color="#b0b0b0", s=4, rasterized=True)
        sc = ax.scatter(sv[finite], i + jitter[finite], c=col[finite], cmap="coolwarm", vmin=0, vmax=1, s=4, rasterized=True)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(list(reversed(feats)))
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on NO$_2$ prediction, ppb)")
    ax.set_title("SHAP summary (Test set)")
    ax.grid(axis="y", visible=False)
    cb = fig.colorbar(sc, ax=ax, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"])
    cb.set_label("Feature value (gray = missing)")
    p2 = _save(fig, out / "shap_summary.png", cfg)
    return p1, p2, imp


def plot_optuna_history(values: np.ndarray, best_so_far: np.ndarray, out_path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(1, len(values) + 1)
    ax.scatter(x, values, s=18, color="#9aa5b1", label="trial (val RMSE)")
    ax.plot(x, best_so_far, color="#c4314b", linewidth=2, label="best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation RMSE (ppb)")
    ax.set_title("Optuna optimization history")
    ax.legend(frameon=False)
    p = Path(out_path)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p
