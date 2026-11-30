"""設定讀取、合併與覆寫。

流程：``base.yaml`` → 深度合併實驗 YAML → 套用 ``--set a.b=value`` 覆寫 →
套用各主程式的具名 CLI 參數（例如 ``--months``）。

此檔是「通用機制」，調整實驗參數時請修改 ``configs/*.yaml`` 或使用 CLI，
**不需要也不應該**改動這裡。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_BASE: Path = PROJECT_ROOT / "configs" / "base.yaml"

_MISSING = object()


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """遞迴合併兩個 dict；``override`` 的值優先，巢狀 dict 逐層合併。"""
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def read_yaml(path: str | Path) -> dict[str, Any]:
    """讀取 YAML 檔；空檔回傳 ``{}``。"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get(cfg: Mapping[str, Any], dotted: str, default: Any = _MISSING) -> Any:
    """以點號路徑取值，例如 ``get(cfg, "data.target")``。"""
    cur: Any = cfg
    for part in dotted.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif default is not _MISSING:
            return default
        else:
            raise KeyError(f"設定中找不到 '{dotted}'")
    return cur


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """以點號路徑設定值，中間層不存在時自動建立。"""
    parts = dotted.split(".")
    cur = cfg
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def apply_overrides(cfg: dict[str, Any], overrides: Iterable[str] | None) -> dict[str, Any]:
    """套用 ``key.sub=value`` 形式的覆寫；value 以 YAML 解析（``0.1``→float、``[1,2]``→list）。"""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set 參數格式錯誤（應為 key.sub=value）：{item}")
        key, raw = item.split("=", 1)
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def load_config(
    experiment_yaml: str | Path | None = None,
    base_yaml: str | Path | None = None,
    overrides: Iterable[str] | None = None,
) -> dict[str, Any]:
    """讀取並合併 base + 實驗設定，再套用覆寫。

    Args:
        experiment_yaml: 實驗專屬 YAML（可為 None，只用 base）。
        base_yaml: 共用設定檔，預設 ``configs/base.yaml``。
        overrides: ``["training.val_fraction=0.2", ...]``。
    """
    cfg = read_yaml(base_yaml or DEFAULT_BASE)
    if experiment_yaml:
        cfg = deep_merge(cfg, read_yaml(experiment_yaml))
    cfg = apply_overrides(cfg, overrides)
    cfg.setdefault("_meta", {})
    cfg["_meta"].update(
        {
            "base_yaml": str(base_yaml or DEFAULT_BASE),
            "experiment_yaml": str(experiment_yaml) if experiment_yaml else None,
            "overrides": list(overrides or []),
        }
    )
    return cfg


def resolve_path(path: str | Path | None) -> Path | None:
    """相對路徑以專案根目錄解析；絕對路徑原樣回傳。"""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def dump_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    """把最終生效的設定寫成 YAML（每次實驗都存一份，確保可重現）。"""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, allow_unicode=True, sort_keys=False)
