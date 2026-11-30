#!/usr/bin/env python
"""【Entry Point】全台 NO2 平均濃度地圖推論（單一模型或 LOSOCV 多模型 Ensemble）。

範例：
    python scripts/predict_map.py --model-path outputs/temporal/<run>/model/model.json --months 03-05
    python scripts/predict_map.py --model-path outputs/losocv/<run>/models --months 03-05 --hourly-maps
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import dump_config, get, load_config, resolve_path  # noqa: E402
from src.data.preprocessing import HOUR_COL, TIME_COL, load_dataset, months_tag, parse_months  # noqa: E402
from src.models.predictor import (  # noqa: E402
    PRED_COL, load_models, map_hours, predict_ensemble, spatial_means,
)
from src.utils import environment_info, log_environment, ensure_dir, save_json, setup_logging, timestamp  # noqa: E402
from src.visualization import plots  # noqa: E402
from src.visualization.metrics import compute_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="全台 NO2 期間平均濃度地圖")
    ap.add_argument("--model-path", required=True, help="model.json，或含多個 fold_*/model.json 的資料夾（→ Ensemble）")
    ap.add_argument("--months", help="預測月份範圍，例如 03-05")
    ap.add_argument("--base", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--config", default=None, help="（選用）額外合併的實驗 YAML")
    ap.add_argument("--hourly-maps", action="store_true", help="另外輸出逐時平均地圖（每個小時一張，例如 8–15 時）")
    ap.add_argument("--no-metrics-box", action="store_true", help="期間平均地圖不顯示左上角的測站指標方塊")
    ap.add_argument("--output-dir", help="輸出目錄（預設 outputs/maps/<時間>_<模型名>_<月份>）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.base, args.set)
    if args.months:
        cfg["data"]["months"] = args.months
    months = parse_months(cfg["data"]["months"])
    mpath = Path(args.model_path).resolve()
    tag = mpath.parent.parent.name if mpath.is_file() else mpath.parent.name if mpath.name == "models" else mpath.name
    model_label = f"{tag}__{'ensemble' if mpath.is_dir() else 'model'}"
    run_dir = (Path(args.output_dir).resolve() if args.output_dir
               else resolve_path(cfg["paths"]["output_root"]) / "maps" / f"{timestamp()}_{tag}_{months_tag(months)}")
    ensure_dir(run_dir)
    log = setup_logging(run_dir / "predict_map.log")
    plots.setup_style(cfg)
    t0 = time.time()

    d = cfg["data"]
    target, lon, lat = d["target"], d["lon_col"], d["lat_col"]
    mape_min = float(get(cfg, "metrics.mape_min_true", 0.0))
    models = load_models(mpath)
    label = "single model" if len(models) == 1 else f"{len(models)}-model ensemble"
    log.info("地圖推論｜%s｜%s｜月份 %s", mpath, label, months)
    env = environment_info(cfg)
    log_environment(env, log)

    # 有 Ground Truth 的點位：測站資料（同期間）→ 計算左上角指標（不過濾 NaN feature）
    st, _ = load_dataset(cfg, months)
    st[PRED_COL] = predict_ensemble(models, st)[0]
    m = compute_metrics(st[target], st[PRED_COL], mape_min)
    log.info("測站點位指標（期間內所有有 GT 的小時）：%s", {k: round(v, 4) for k, v in m.items()})
    period = f"{st[TIME_COL].min():%Y-%m-%d} ~ {st[TIME_COL].max():%Y-%m-%d}"

    # 全台 pixel 推論（讀網格 nc，逐日預測並累加平均；無網格資料 → 測站模式）
    sr = spatial_means(cfg, models, months, st)
    mode, agg = sr.mode, sr.period
    agg.to_csv(run_dir / "period_mean_by_pixel.csv", index=False)
    note = "" if mode == "grid" else "  [station mode]"
    if sr.start is not None:
        period = f"{sr.start:%Y-%m-%d %H:%M} ~ {sr.end:%Y-%m-%d %H:%M}"
    out = plots.plot_spatial_map(agg, lon, lat, PRED_COL, run_dir / "map_period_mean.png", cfg,
                                 f"Mean predicted NO2 ({model_label}){note}\n{period}  ({sr.n_times} hours, {sr.n_pixels} pixels)",
                                 mode, metrics=None if args.no_metrics_box else m)
    log.info("期間平均地圖：%s", out)

    if args.hourly_maps:
        hours = map_hours(sr.hourly, cfg)
        hb = sr.hourly[sr.hourly[HOUR_COL].isin(hours)].copy()
        hb.to_csv(run_dir / "hourly_mean_by_pixel.csv", index=False)
        pal_h = plots.load_palette(cfg, hb[PRED_COL].to_numpy())  # 逐時圖共用同一色階
        hb["_label"] = hb[HOUR_COL].map(lambda h: f"{int(h):02d} LT")
        labels = [f"{h:02d} LT" for h in hours]
        for i, h in enumerate(hours, 1):
            plots.plot_spatial_map(hb[hb[HOUR_COL] == h], lon, lat, PRED_COL, run_dir / f"map_{i:02d}_{h:02d}LT.png", cfg,
                                   f"Mean predicted NO2 at {h:02d} LT ({model_label}){note}\n{period}  "
                                   f"({sr.n_times // max(len(hours), 1)} days, {sr.n_pixels} pixels)", mode, palette=pal_h)
        plots.plot_map_panels(hb, "_label", labels, lon, lat, PRED_COL, run_dir / "maps_overview.png", cfg,
                              f"Mean predicted NO2 by hour ({model_label}){note}\n{period}  ({sr.n_pixels} pixels)", mode, palette=pal_h)

    save_json({"model_path": str(mpath), "model_label": model_label, "n_models": len(models), "months": months,
               "map_mode": mode, "n_hours": sr.n_times, "n_pixels": sr.n_pixels,
               "start": None if sr.start is None else f"{sr.start:%Y-%m-%d %H:%M}",
               "end": None if sr.end is None else f"{sr.end:%Y-%m-%d %H:%M}",
               "metrics_at_stations": m, "elapsed_seconds": round(time.time() - t0, 1), "environment": env}, run_dir / "map_summary.json")
    dump_config(cfg, run_dir / "config_used.yaml")
    log.info("完成，耗時 %.1f 秒", time.time() - t0)
    print(f"MAP_DIR={run_dir}")


if __name__ == "__main__":
    main()
