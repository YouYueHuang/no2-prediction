"""共用小工具：logging、輸出目錄、JSON 存取、選用的 MLflow 追蹤。"""

from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logging(log_file: str | Path | None = None, name: str = "no2") -> logging.Logger:
    """建立同時輸出到終端機與檔案的 logger（UTF-8，Windows 也能寫中文）。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    try:  # Windows 主控台預設 cp950，遇到特殊字元時不要整個崩潰
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return super().default(o)


def save_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, cls=_NumpyEncoder)
    return p


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def mlflow_run(cfg: Mapping[str, Any], run_name: str, logger: logging.Logger) -> Iterator[Any]:
    """若 ``tracking.mlflow: true`` 則開啟一個 MLflow run，否則 yield None。"""
    tcfg = cfg.get("tracking", {}) or {}
    if not tcfg.get("mlflow", False):
        yield None
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("tracking.mlflow=true 但未安裝 mlflow，略過追蹤")
        yield None
        return
    from .config import PROJECT_ROOT

    uri = str(tcfg.get("tracking_uri", "sqlite:///mlflow.db"))
    if uri.startswith("sqlite:///") and not Path(uri[len("sqlite:///"):]).is_absolute():
        uri = "sqlite:///" + (PROJECT_ROOT / uri[len("sqlite:///"):]).as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(tcfg.get("experiment_name", "no2-prediction"))
    with mlflow.start_run(run_name=run_name) as run:
        logger.info("MLflow run: %s (%s)", run.info.run_id, uri)
        yield mlflow


# -----------------------------------------------------------------------------
# 可重現性：記錄 seed、執行緒、套件版本、git commit
# -----------------------------------------------------------------------------
_PACKAGES = ("xgboost", "optuna", "numpy", "pandas", "pyarrow", "scipy", "matplotlib", "xarray", "netCDF4", "yaml")


def _git_commit(root: Path) -> str | None:
    """不呼叫 git 指令，直接讀 .git（避免沒裝 git 或權限問題）。"""
    try:
        head = (root / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head.split(" ", 1)[1]
        p = root / ".git" / ref
        if p.exists():
            return p.read_text().strip()[:12]
        packed = root / ".git" / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(ref):
                    return line.split()[0][:12]
    except Exception:
        pass
    return None


def environment_info(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """實驗環境摘要：結果對不上時，比對這裡就知道是 seed、執行緒、套件版本還是程式版本不同。"""
    import importlib
    import os
    import platform

    from .config import PROJECT_ROOT

    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception:
            versions[name] = None
    n_jobs = (cfg.get("model") or {}).get("n_jobs", -1)
    return {
        "seed": (cfg.get("project") or {}).get("seed"),
        "n_jobs": n_jobs,
        "threads_used": int(n_jobs) if n_jobs and int(n_jobs) > 0 else os.cpu_count(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git_commit": _git_commit(PROJECT_ROOT),
        "packages": versions,
    }


def log_environment(env: Mapping[str, Any], logger: logging.Logger) -> None:
    pk = ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v)
    logger.info("環境：seed=%s、執行緒=%s（n_jobs=%s，CPU %s 核）、Python %s、%s、git %s",
                env["seed"], env["threads_used"], env["n_jobs"], env["cpu_count"], env["python"],
                env["hostname"], env["git_commit"] or "—")
    logger.info("套件版本：%s", pk)
