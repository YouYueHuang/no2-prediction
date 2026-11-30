#!/usr/bin/env python
"""批次執行全部實驗組合（預設 8 組）並對全台網格做該季的預測。

實驗組合 = 季節 × 缺值處理 × 方法
  * 季節      ：spring = 03-05、summer = 06-08
  * 缺值處理  ：drop = 訓練時任一特徵缺值就剔除；keep = 所有特徵都允許缺值（只剔除 target 缺值）
  * 方法      ：cv（Temporal blocked 5-fold CV + Optuna）、loso（Leave-One-Station-Out + 自己的 Optuna，不做 ensemble）

每個「季節 × 缺值處理」依序執行（兩種方法各自調參，互不共用超參數）：
  1. cv  ：依日期切 5 段連續區間 → Optuna（目標 = 5 折 pooled OOF RMSE，無 validation set）
           → 5 折 OOF 評估 → 以全部資料 + 最佳參數訓練單一最終模型（不做 ensemble）→ SHAP、density scatter
  2. loso：Optuna（排除留出測站，以測站分組 5 折 CV）→ 每個留出測站訓練一個 fold 模型 → OOF 評估、時間序列圖
           → 全部測站 + LOSO 超參數訓練單一最終模型
  3. 地圖：cv、loso 的最終模型各自對全台網格 × 該季時間範圍預測 → 期間平均地圖 + 逐時（8–15 時）平均地圖
  缺值：drop 組的 test（CV 每折 test、LOSO 留出測站）比照訓練集規則剔除特徵缺值的列；全台網格不過濾

用法（Anaconda Prompt / Linux / 國網中心皆同）：

    python run_all_experiments.py                              # 全部 8 組
    python run_all_experiments.py --seasons spring             # 只跑春季（4 組）
    python run_all_experiments.py --missing keep --methods cv
    python run_all_experiments.py --optuna-trials 5            # 快速測試
    python run_all_experiments.py --resume outputs/batch_20261123_040000   # 中斷後續跑（已完成的步驟略過）

輸出：outputs/batch_<時間>/
    <season>_<missing>/cv/            實驗一（OOF 評估、最終模型、圖表、報告）
    <season>_<missing>/loso/          實驗二（fold 模型、時間序列、指標）
    <season>_<missing>/map_cv/        cv 最終模型的全台地圖
    <season>_<missing>/map_loso/      loso 最終模型的全台地圖
    batch_summary.csv                 全部實驗的評估指標總表
    run_all.log                       完整 log
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ============================== 設定集中區（皆可用 CLI 參數覆寫） ==============================
SEASONS = {"spring": "03-05", "summer": "06-08"}
MISSING = {"drop": "false", "keep": "true"}        # → --set training.keep_missing_features=<值>
METHODS = ["cv", "loso"]
OPTUNA_TRIALS = 50                                  # cv 與 loso 各自的 Optuna trial 數
CV_FOLDS = 5                                        # Temporal blocked K-fold 的折數
LOSO_EARLY_STOPPING = 0                             # LOSO 的 early stopping；0 = 不切 validation set，訓練滿 n_estimators
LOSOCV_STATIONS = "15,31,42,53"                     # 15 松山、31 忠明、42 嘉義、53 楠梓
OUTPUT_ROOT = "outputs"
# ===========================================================================================


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="批次執行 季節 × 缺值處理 × 方法 的全部實驗與全台地圖預測")
    ap.add_argument("--seasons", default=",".join(SEASONS), help=f"逗號分隔，可選 {list(SEASONS)}，或自訂 name=MM-MM")
    ap.add_argument("--missing", default=",".join(MISSING), help=f"逗號分隔，可選 {list(MISSING)}")
    ap.add_argument("--methods", default=",".join(METHODS), help=f"逗號分隔，可選 {METHODS}")
    ap.add_argument("--optuna-trials", type=int, default=OPTUNA_TRIALS)
    ap.add_argument("--cv-folds", type=int, default=CV_FOLDS, help="cv 的折數（預設 5）")
    ap.add_argument("--loso-early-stopping", type=int, default=LOSO_EARLY_STOPPING,
                    help="LOSO 的 early stopping 輪數（預設 0 = 不切 validation set）")
    ap.add_argument("--stations", default=LOSOCV_STATIONS, help="LOSO 留出測站，逗號分隔")
    ap.add_argument("--output-root", default=OUTPUT_ROOT)
    ap.add_argument("--resume", help="續跑既有的 batch 資料夾：已完成的步驟（有 summary 檔）會略過")
    ap.add_argument("--stop-on-error", action="store_true", help="任一步驟失敗就停止（預設：記錄失敗、繼續下一組）")
    ap.add_argument("--mlflow", action="store_true",
                    help="跑完後把這個 batch 記錄到 MLflow（scripts/mlflow_log.py；configs/base.yaml tracking.mlflow: true 時自動）")
    ap.add_argument("--note", help="這個 batch 的說明，例如「加入 SHAP 篩選的衍生特徵」（寫進 MLflow 與 batch 資料夾）")
    ap.add_argument("--extra", default="", help='額外傳給兩個訓練腳本的參數，例如 "--set model.max_depth=8"')
    return ap.parse_args()


def parse_seasons(spec: str) -> dict[str, str]:
    out = {}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
        elif item in SEASONS:
            out[item] = SEASONS[item]
        else:
            raise SystemExit(f"未知季節 {item}（可用 {list(SEASONS)} 或 name=MM-MM）")
    return out


def parse_choice(spec: str, allowed: list[str], what: str) -> list[str]:
    items = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad:
        raise SystemExit(f"未知{what} {bad}（可用 {allowed}）")
    return items


class Tee:
    """同時寫到終端機與 log 檔。"""

    def __init__(self, log_path: Path) -> None:
        self.f = open(log_path, "a", encoding="utf-8")

    def write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()
        self.f.write(text)
        self.f.flush()

    def close(self) -> None:
        self.f.close()


class StepFailed(RuntimeError):
    def __init__(self, step: str, code: int) -> None:
        super().__init__(step)
        self.step, self.code = step, code


def run_step(name: str, cmd: list[str], tee: Tee, env: dict[str, str], done_marker: Path | None) -> str:
    """執行一個步驟；若 done_marker 已存在（--resume）則略過。回傳 done / skipped。"""
    bar = "=" * 78
    if done_marker is not None and done_marker.exists():
        tee.write(f"\n⏭ {name}：已完成（{done_marker.name} 存在），略過\n")
        return "skipped"
    tee.write(f"\n{bar}\n▶ {name}   [{datetime.now():%Y-%m-%d %H:%M:%S}]\n  {' '.join(shlex.quote(c) for c in cmd)}\n{bar}\n")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        tee.write(line)
    code = proc.wait()
    if code != 0:
        raise StepFailed(name, code)
    tee.write(f"✔ {name} 完成（{(time.time() - t0) / 60:.1f} 分鐘）\n")
    return "done"


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def collect_summary(batch: Path, combos: list[tuple[str, str, str]]) -> list[dict]:
    """彙整每組實驗的評估指標（cv：5 折 OOF；loso：全部留出測站的 OOF）。"""
    rows = []
    keys = ("r", "R2", "RMSE", "MD", "MAPE", "N")
    for season, months, miss in combos:
        base = batch / f"{season}_{miss}"
        t = _read_json(base / "cv" / "run_summary.json")
        for part in ("cv_oof", "cv_hourly_mean"):
            m = (t.get("metrics") or {}).get(part)
            if m:
                rows.append({"season": season, "months": months, "missing": miss, "method": "cv",
                             "eval": part, **{k: m.get(k) for k in keys}})
        lo = _read_json(base / "loso" / "run_summary.json")
        for meth, m in (lo.get("overall_metrics") or {}).items():
            rows.append({"season": season, "months": months, "missing": miss, "method": "loso",
                         "eval": f"held-out stations ({meth})", **{k: m.get(k) for k in keys}})
    return rows


def main() -> int:
    try:
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    args = parse_args()
    seasons = parse_seasons(args.seasons)
    missing = parse_choice(args.missing, list(MISSING), "缺值處理")
    methods = parse_choice(args.methods, METHODS, "方法")
    py = sys.executable
    batch = Path(args.resume) if args.resume else Path(args.output_root) / f"batch_{datetime.now():%Y%m%d_%H%M%S}"
    batch = batch if batch.is_absolute() else ROOT / batch
    batch.mkdir(parents=True, exist_ok=True)
    tee = Tee(batch / "run_all.log")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}
    extra = shlex.split(args.extra, posix=(os.name != "nt")) if args.extra else []

    combos = [(s, m, miss) for s, m in seasons.items() for miss in missing]
    n_exp = len(combos) * len(methods)
    tee.write(
        f"專案根目錄 : {ROOT}\nPython     : {py} ({sys.version.split()[0]})\n輸出       : {batch}\n"
        f"季節       : {seasons}\n缺值處理   : {missing}（drop = 任一特徵缺值剔除；keep = 所有特徵允許缺值）\n"
        f"方法       : {methods}\nOptuna     : 各自 {args.optuna_trials} trials（cv：{args.cv_folds} 折 temporal CV；LOSO：分站 CV，"
        f"不沿用 cv 的參數）| LOSO ES: {args.loso_early_stopping}{'（無 validation set）' if args.loso_early_stopping == 0 else ''} | "
        f"LOSO 測站: {args.stations}\n共 {n_exp} 組實驗、{n_exp} 組全台地圖預測\n"
    )
    t_start = time.time()
    failures: list[str] = []
    k = 0
    for season, months, miss in combos:
        base = batch / f"{season}_{miss}"
        tag = f"[{season} {months} | missing={miss}]"
        common = ["--months", months, "--set", f"training.keep_missing_features={MISSING[miss]}"]
        c_dir, l_dir = base / "cv", base / "loso"
        try:
            if "cv" in methods:
                k += 1
                run_step(f"({k}/{n_exp}) {tag} {args.cv_folds}-fold temporal CV 訓練", [
                    py, "scripts/train_cv.py", *common, "--n-folds", str(args.cv_folds),
                    "--optuna-trials", str(args.optuna_trials),
                    "--skip-maps", "--output-dir", str(c_dir), *extra], tee, env, c_dir / "run_summary.json")
            if "loso" in methods:
                k += 1
                run_step(f"({k}/{n_exp}) {tag} LOSO 訓練（自己的 Optuna）", [
                    py, "scripts/train_losocv.py", *common, "--early-stopping-rounds", str(args.loso_early_stopping),
                    "--stations", args.stations, "--optuna-trials", str(args.optuna_trials),
                    "--model-dir", str(l_dir / "models"), "--output-dir", str(l_dir), *extra], tee, env,
                    l_dir / "run_summary.json")
            # 全台地圖：用最終模型對該季時間範圍預測
            if "cv" in methods:
                run_step(f"{tag} 全台地圖：cv 最終模型", [
                    py, "scripts/predict_map.py", "--model-path", str(c_dir / "model" / "model.json"),
                    "--months", months, "--hourly-maps", "--output-dir", str(base / "map_cv")], tee, env,
                    base / "map_cv" / "map_summary.json")
            if "loso" in methods:
                run_step(f"{tag} 全台地圖：LOSO 最終模型", [
                    py, "scripts/predict_map.py", "--model-path", str(l_dir / "model" / "model.json"),
                    "--months", months, "--hourly-maps", "--output-dir", str(base / "map_loso")], tee, env,
                    base / "map_loso" / "map_summary.json")
        except StepFailed as e:
            failures.append(f"{e.step}（exit {e.code}）")
            tee.write(f"\n❌ 失敗：{e.step}（exit code {e.code}）\n")
            if args.stop_on_error:
                break
            tee.write("   → 略過這組剩下的步驟，繼續下一組\n")
        except KeyboardInterrupt:
            tee.write(f"\n⏹ 使用者中斷。之後可用  python run_all_experiments.py --resume {batch}  續跑\n")
            tee.close()
            return 130

    # ---------------------------------------------------------------- 總表
    rows = collect_summary(batch, combos)
    if rows:
        with open(batch / "batch_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def fm(v: object, fmt: str) -> str:
            return format(v, fmt) if isinstance(v, (int, float)) and v == v else "-"

        tee.write("\n評估指標總表（batch_summary.csv）：\n")
        tee.write(f"{'season':<8}{'missing':<9}{'method':<10}{'eval':<32}{'r':>7}{'R2':>8}{'RMSE':>8}{'MD':>8}{'N':>8}\n")
        for r in rows:
            tee.write(f"{r['season']:<8}{r['missing']:<9}{r['method']:<10}{r['eval'][:31]:<32}"
                      f"{fm(r['r'], '7.3f')}{fm(r['R2'], '8.3f')}{fm(r['RMSE'], '8.3f')}{fm(r['MD'], '8.3f')}{fm(r['N'], '8d')}\n")

    # ---------------------------------------------------------------- MLflow
    if args.note:
        (batch / "NOTE.txt").write_text(args.note + "\n", encoding="utf-8")
    use_ml = args.mlflow
    try:
        import yaml

        use_ml = use_ml or bool(((yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8")) or {})
                                 .get("tracking") or {}).get("mlflow", False))
    except Exception:
        pass
    if use_ml:
        try:
            run_step("MLflow 記錄", [py, "scripts/mlflow_log.py", str(batch)] + (["--note", args.note] if args.note else []),
                     tee, env, None)
        except StepFailed as e:
            tee.write(f"\n⚠ MLflow 記錄失敗（exit {e.code}）；實驗結果不受影響，可之後手動執行：\n"
                      f"   python scripts/mlflow_log.py {batch}\n")

    el = int(time.time() - t_start)
    tee.write(f"\n{'=' * 78}\n{'全部完成' if not failures else '完成（有失敗的步驟）'}！總耗時 "
              f"{el // 3600:02d}:{el % 3600 // 60:02d}:{el % 60:02d}\n輸出：{batch}\n")
    for season, months, miss in combos:
        tee.write(f"  {season}_{miss}/  → cv/、loso/、map_cv/、map_loso/\n")
    if failures:
        tee.write("失敗的步驟：\n" + "".join(f"  - {x}\n" for x in failures)
                  + f"修正後可用  python run_all_experiments.py --resume {batch}  只補跑未完成的部分\n")
    tee.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
