#!/usr/bin/env python
"""【Entry Point】把 batch 的實驗結果寫進 MLflow（新 batch 或補記舊 batch 皆可，可重複執行）。

先在另一個視窗啟動本機 MLflow server（專案根目錄）：
    mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000

用法：
    python scripts/mlflow_log.py outputs/batch_20261130_103440 --note "加入 SHAP 篩選的 13 個衍生特徵"
    python scripts/mlflow_log.py outputs/batch_20261126_084355 outputs/batch_20261130_103440     # 一次記多個
    python scripts/mlflow_log.py --all                                                           # outputs/ 下全部 batch
    python scripts/mlflow_log.py outputs/batch_... --force                                       # 已記錄過也重記一份

記錄內容（每組實驗一個 run，掛在該 batch 的 parent run 底下）：
    params ：季節、缺值處理、方法、特徵清單 / 數量、衍生與剃除的特徵、seed、Optuna trial 數、最佳超參數（hp.*）
    metrics：CV OOF / Hourly Mean / 各折 RMSE / 逐時 RMSE；LOSO OOF 與各留出站 RMSE、r、MD；地圖在測站點位的指標
    tags   ：batch、group、season、missing、method、feature_set（特徵清單雜湊，相同 = 同一組特徵）、git commit…
    檔案   ：config_used.yaml、run_summary.json、best_params.json、最終模型、主要報表與圖、全台地圖
    （預設不上傳逐筆預測與各折模型；需要時加 --with-predictions / --with-fold-models）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import read_yaml  # noqa: E402
from src.tracking import connect, log_batch, resolve_uri  # noqa: E402
from src.utils import setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="batch 結果 → MLflow")
    ap.add_argument("batches", nargs="*", help="batch 資料夾，可多個")
    ap.add_argument("--all", action="store_true", help="記錄 outputs/ 下全部 batch_*")
    ap.add_argument("--uri", help="MLflow tracking URI（預設 configs/base.yaml tracking.tracking_uri 或環境變數 MLFLOW_TRACKING_URI）")
    ap.add_argument("--experiment", help="MLflow experiment 名稱（預設 tracking.experiment_name）")
    ap.add_argument("--note", help="這個 batch 的說明（顯示在 MLflow 的 parent run 描述）")
    ap.add_argument("--force", action="store_true", help="已記錄過的組別也重新記錄")
    ap.add_argument("--with-predictions", action="store_true", help="一併上傳 test_predictions.csv（檔案較大）")
    ap.add_argument("--with-fold-models", action="store_true", help="一併上傳 LOSO 各折模型")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(None)
    cfg = read_yaml(ROOT / "configs" / "base.yaml")
    tcfg = cfg.get("tracking") or {}
    uri = resolve_uri(cfg, args.uri)
    exp = args.experiment or tcfg.get("experiment_name", "no2-prediction")
    batches = [Path(b).resolve() for b in args.batches]
    if args.all:
        batches += sorted(p for p in (ROOT / "outputs").glob("batch_*") if p.is_dir())
    if not batches:
        sys.exit("請指定 batch 資料夾，或用 --all")
    try:
        mlflow = connect(uri, exp)
    except ImportError:
        sys.exit("沒有安裝 mlflow：pip install mlflow")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"無法連到 MLflow（{uri}）：{e}\n請先啟動 server："
                 "mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000")
    log.info("MLflow：%s｜experiment「%s」", uri, exp)
    for b in batches:
        log.info("── %s", b.name)
        r = log_batch(b, mlflow, exp, force=args.force, note=args.note if len(batches) == 1 else None,
                      with_predictions=args.with_predictions, with_fold_models=args.with_fold_models)
        log.info("   新記錄 %d 組、已存在略過 %d 組（parent run %s）", len(r["logged"]), len(r["skipped"]), r["parent_run_id"])
    if uri.startswith("http"):
        print(f"\n開啟 {uri} → experiment「{exp}」查看與比較")


if __name__ == "__main__":
    main()
