"""評估指標（所有圖表左上角方塊共用同一套定義）。

設 y 為 Ground Truth、ŷ 為 Prediction，僅納入兩者皆非 NaN 的樣本（N）：

* r    : Pearson 相關係數
* R²   : 1 − Σ(ŷ−y)² / Σ(y−ȳ)²
* RMSE : sqrt(mean((ŷ−y)²))
* MD   : mean(ŷ − y)（正值 = 模型高估）
* MAPE : 100% × mean(|(y−ŷ)/y|)，只納入 |y| > ``mape_min_true`` 的樣本（避免除以零）
* N    : 有效樣本數
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

METRIC_NAMES: tuple[str, ...] = ("r", "R2", "RMSE", "MD", "MAPE")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mape_min_true: float = 0.0) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n = int(y.size)
    out: dict[str, float] = {"r": np.nan, "R2": np.nan, "RMSE": np.nan, "MD": np.nan, "MAPE": np.nan, "N": n, "N_MAPE": 0}
    if n == 0:
        return out
    diff = p - y
    out["RMSE"] = float(np.sqrt(np.mean(diff**2)))
    out["MD"] = float(np.mean(diff))
    if n >= 2 and np.std(y) > 0 and np.std(p) > 0:
        out["r"] = float(np.corrcoef(y, p)[0, 1])
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot > 0:
        out["R2"] = float(1.0 - np.sum(diff**2) / ss_tot)
    m = np.abs(y) > mape_min_true
    out["N_MAPE"] = int(m.sum())
    if m.any():
        out["MAPE"] = float(100.0 * np.mean(np.abs(diff[m] / y[m])))
    return out


def format_metrics(m: Mapping[str, float]) -> str:
    """左上角文字方塊內容（6 行）：r、R²、RMSE、MD 取 3 位小數，MAPE 取 1 位小數加 %，N 為整數。"""

    def f(v: float, fmt: str) -> str:
        return "nan" if v is None or not np.isfinite(v) else format(v, fmt)

    return "\n".join(
        [
            f"r = {f(m['r'], '.3f')}",
            f"R² = {f(m['R2'], '.3f')}",
            f"RMSE = {f(m['RMSE'], '.3f')}",
            f"MD = {f(m['MD'], '.3f')}",
            f"MAPE = {f(m['MAPE'], '.1f')}%",
            f"N = {int(m['N'])}",
        ]
    )
