#!/usr/bin/env python
"""【Entry Point】把一個 batch 資料夾的 8 組實驗整理成一份 HTML 報告。

    python scripts/build_report.py outputs/batch_20261123_040000
    python scripts/build_report.py outputs/batch_20261123_040000 --embed      # 圖片內嵌，單一檔案可直接分享
    python scripts/build_report.py outputs/batch_20261123_040000 -o report.html

每組實驗展示：
  * 全台 NO2 期間平均預測地圖 + 右側 Optuna 最佳超參數表
  * 逐時（8–15 時）平均地圖總覽
  * temporal：Hourly Mean density scatter
  * loso    ：每個留出測站的時間序列（station left out；舊 batch 可切換 ensemble）
頂端固定的導覽列：8 個色塊 = 8 組實驗；點色塊後，下方對應的實驗設定按鈕會變成同一顏色；
也可以直接點設定按鈕切換實驗。

實驗編號（與導覽列一致）：
  1 Temporal · With Missing · Spring    2 Temporal · With Missing · Summer
  3 Temporal · Without Missing · Spring 4 Temporal · Without Missing · Summer
  5–8 同上順序，方法為 LOSO
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent

COLORS = ["#F88A8A", "#FFC07E", "#FAF3A0", "#BDE8A9", "#80EFD9", "#9AD9F8", "#C6B0F6", "#F88CBF"]
METHODS = [("temporal", "80/20 Temporal"), ("loso", "LOSO")]   # 新版 batch（有 <組>/cv/）會在 build() 改成 5-fold CV


def set_mode(batch: Path) -> str:
    """新版 batch（5-fold temporal CV）的資料夾是 cv/、map_cv/；舊版是 temporal/、map_temporal/。"""
    is_cv = any((batch / f"{s}_{m}" / "cv").exists() for s, _, _ in SEASONS for m in ("drop", "keep"))
    METHODS[0] = ("cv", "Temporal 5-Fold CV") if is_cv else ("temporal", "80/20 Temporal")
    return METHODS[0][0]
MISSING = [("keep", "With Missing"), ("drop", "Without Missing")]
SEASONS = [("spring", "Spring", "03–05"), ("summer", "Summer", "06–08")]
SEASON_ZH = {"spring": "春季", "summer": "夏季"}

PARAM_ROWS = [  # (key, 顯示名稱, 說明)
    ("n_estimators", "n_estimators", "樹的數量（ES 決定或直接搜尋）"),
    ("learning_rate", "learning_rate", "每棵樹的學習步長"),
    ("max_depth", "max_depth", "單棵樹最大深度＝特徵交互階數"),
    ("min_child_weight", "min_child_weight", "葉節點最小樣本權重"),
    ("subsample", "subsample", "每棵樹抽樣的資料比例"),
    ("colsample_bytree", "colsample_bytree", "每棵樹抽樣的特徵比例"),
    ("reg_alpha", "reg_alpha", "L1 正則化"),
    ("reg_lambda", "reg_lambda", "L2 正則化"),
    ("objective", "objective", "損失函數"),
    ("early_stopping_rounds", "early_stopping", "ES 輪數（0 = 無 val set）"),
]


def experiments() -> list[dict[str, Any]]:
    out = []
    for method, mlabel in METHODS:
        for miss, misslabel in MISSING:
            for season, slabel, months in SEASONS:
                out.append({"id": len(out) + 1, "method": method, "method_label": mlabel, "missing": miss,
                            "missing_label": misslabel, "season": season, "season_label": slabel, "months": months,
                            "color": COLORS[len(out)]})
    return out


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_yaml(p: Path) -> dict:
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


class ImageRef:
    """圖片路徑 → <img src>：相對路徑或 base64 內嵌。"""

    def __init__(self, out_file: Path, embed: bool) -> None:
        self.base = out_file.parent
        self.embed = embed

    def __call__(self, p: Path) -> str:
        if self.embed:
            mime = mimetypes.guess_type(p.name)[0] or "image/png"
            return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"
        return Path(os.path.relpath(p, self.base)).as_posix()


def fmt_val(v: Any) -> str:
    if isinstance(v, bool) or v is None:
        return "—" if v is None else str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.4g}"
    return html.escape(str(v))


def fmt_range(sp: dict | None) -> str:
    if not sp:
        return "fixed"
    if sp.get("type") == "categorical":
        return " / ".join(map(str, sp.get("choices", [])))
    lo, hi = sp.get("low"), sp.get("high")
    scale = " · log" if sp.get("log") else ""
    return f"{fmt_val(lo)} – {fmt_val(hi)}{scale}"


def metric_chips(m: dict | None, label: str) -> str:
    if not m:
        return ""
    def f(k: str, d: int = 3) -> str:
        v = m.get(k)
        return "—" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))
    return (f'<div class="chips"><span class="chip-label">{html.escape(label)}</span>'
            f'<span class="chip">r <b>{f("r")}</b></span><span class="chip">R² <b>{f("R2")}</b></span>'
            f'<span class="chip">RMSE <b>{f("RMSE", 2)}</b></span><span class="chip">MD <b>{f("MD", 2)}</b></span>'
            f'<span class="chip">N <b>{m.get("N", "—")}</b></span></div>')


def figure(src: str | None, title: str, subtitle: str = "", cls: str = "") -> str:
    if not src:
        return (f'<figure class="card fig missing {cls}"><figcaption><h3>{html.escape(title)}</h3></figcaption>'
                f'<div class="placeholder">尚未產生此圖</div></figure>')
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    return (f'<figure class="card fig {cls}"><figcaption><h3>{html.escape(title)}</h3>{sub}</figcaption>'
            f'<img loading="lazy" src="{src}" alt="{html.escape(title)}" onclick="zoom(this)"></figure>')


def params_table(e: dict, params: dict, source: str, best_rmse: Any, space: dict, n_trials: Any, env: dict | None = None,
                 note: str | None = None, rmse_label: str = "best val RMSE") -> str:
    rows = []
    for key, name, desc in PARAM_ROWS:
        if key not in params:
            continue
        rows.append(f'<tr><td><div class="pname">{name}</div><div class="pdesc">{desc}</div></td>'
                    f'<td class="pval">{fmt_val(params[key])}</td>'
                    f'<td class="prange">{fmt_range(space.get(key)) if key in space else ("—" if key in ("objective", "early_stopping_rounds") else "fixed")}</td></tr>')
    note = note or ("沿用同組 80/20 Temporal 的 Optuna 最佳參數" if e["method"] == "loso" else "Optuna 搜尋結果")
    env_html = ""
    if env:
        pk = env.get("packages") or {}
        bits = [f"seed <b>{env.get('seed')}</b>", f"<b>{env.get('threads_used')}</b> threads",
                f"xgboost <b>{pk.get('xgboost') or '—'}</b>", f"optuna <b>{pk.get('optuna') or '—'}</b>"]
        if env.get("git_commit"):
            bits.append(f"git <b>{html.escape(str(env['git_commit']))}</b>")
        env_html = ('<div class="envline" title="' + html.escape(f"{env.get('hostname')} · Python {env.get('python')} · {env.get('platform')}")
                    + '">' + " · ".join(bits) + "</div>")
    stat = []
    if n_trials:
        stat.append(f'<div class="stat"><span>{n_trials}</span>trials</div>')
    if isinstance(best_rmse, (int, float)):
        stat.append(f'<div class="stat"><span>{best_rmse:.3f}</span>{rmse_label}</div>')
    return f"""
<aside class="card params" style="--c:{e['color']}">
  <div class="params-head">
    <div class="eyebrow">Hyperparameters</div>
    <h3>XGBoost · Optuna best</h3>
    <p>{note}</p>
    <div class="stats">{''.join(stat)}</div>
  </div>
  <table>
    <thead><tr><th>Parameter</th><th>Value</th><th>Search range</th></tr></thead>
    <tbody>{''.join(rows) or '<tr><td colspan="3" class="pdesc">找不到超參數檔</td></tr>'}</tbody>
  </table>
  <div class="params-foot">來源：{html.escape(Path(source).name if source else '—')}{env_html}</div>
</aside>"""



def test_period(run: dict) -> str:
    sp = (run.get("split") or {}).get("test_period") or []
    return " ~ ".join(str(x)[:16].replace("T", " ") for x in sp) if sp else "—"


def ensure_train_test_scatters(edir: Path) -> tuple[Path | None, Path | None, str]:
    """取得最終模型的 Train / Test density scatter。

    新版 train_temporal.py 會直接產生（兩張共用座標範圍）；舊的 batch 沒有 Train 那張時，
    載入 temporal/model/model.json 與 config_used.yaml，重建同樣的切分與缺值處理後補畫
    （需要 xgboost、pyarrow；回傳第三個值為補畫失敗時的原因）。
    """
    fig = edir / "figures"
    tr, te = fig / "density_scatter_train_over_period.png", fig / "density_scatter_test_over_period.png"
    marker = edir / "reports" / "train_test_metrics.json"
    if tr.exists() and (marker.exists() or (edir / "reports" / "train_predictions.csv.gz").exists()):
        return tr, te, ""
    if not (edir / "config_used.yaml").exists() or not (edir / "model" / "model.json").exists():
        return None, (te if te.exists() else None), "此 batch 沒有這組實驗的模型"
    try:
        sys.path.insert(0, str(ROOT))
        from src.data.preprocessing import audit_and_filter_training, load_dataset, parse_months
        from src.data.splits import temporal_split
        from src.models.predictor import load_models
        from src.utils import save_json
        from src.visualization import plots

        cfg = read_yaml(edir / "config_used.yaml")
        plots.setup_style(cfg)
        d = cfg["data"]
        df, spec = load_dataset(cfg, parse_months(d["months"]))
        train_all, test, _ = temporal_split(df, float(cfg["split"]["train_fraction"]), verbose=False)
        train, _ = audit_and_filter_training(train_all, spec.feature_cols, cfg, None, verbose=False)
        model = load_models(edir / "model" / "model.json")[0]
        mt = plots.plot_train_test_scatters(train[d["target"]], model.predict(train), test[d["target"]], model.predict(test),
                                            fig, cfg, d.get("target_unit", "ppb"),
                                            float((cfg.get("metrics") or {}).get("mape_min_true", 0.0)))
        save_json(mt, marker)
        print(f"  補畫 Train / Test scatter：{fig}")
        return tr, te, ""
    except Exception as ex:
        reason = f"{type(ex).__name__}: {ex}"
        print(f"  ⚠ 無法補畫 Train scatter（{reason}）— 請在已安裝 xgboost / pyarrow 的環境執行 build_report.py")
        return (tr if tr.exists() else None), (te if te.exists() else None), reason



def ensure_hourly_scatters(edir: Path) -> list[Path]:
    """取得 temporal/figures/hourly_scatter/*.png；舊的 batch 沒有時，從 reports/test_predictions.csv 補畫。"""
    out = edir / "figures" / "hourly_scatter"
    files = sorted(out.glob("density_scatter_test_*LT.png"))
    if files:
        return files
    tp = edir / "reports" / "test_predictions.csv"
    if not tp.exists():
        return []
    try:
        import pandas as pd

        sys.path.insert(0, str(ROOT))
        from src.visualization import plots

        cfg = read_yaml(edir / "config_used.yaml")
        plots.setup_style(cfg)
        df = pd.read_csv(tp)
        d = cfg.get("data", {})
        hour_col, target = d.get("hour_col", "Hr"), d.get("target", "NO2_gnd")
        df["_h"] = pd.to_numeric(df[hour_col], errors="coerce") % 24
        plots.plot_hourly_scatters(df, "_h", target, "NO2_pred", out, cfg, d.get("target_unit", "ppb"),
                                   float((cfg.get("metrics") or {}).get("mape_min_true", 0.0)))
        print(f"  補畫逐時 scatter：{out}")
    except Exception as ex:  # pragma: no cover
        print(f"  ⚠ 無法補畫逐時 scatter（{ex}）")
    return sorted(out.glob("density_scatter_test_*LT.png"))


# ---------------------------------------------------------------- 資料流程（新版 run_summary.data_flow；舊版從 log 解析）
import re  # noqa: E402

_NUM = r"([\d,]+)"


def _i(x: str | None) -> int | None:
    return None if x is None else int(str(x).replace(",", ""))


def _log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _loaded_from_log(txt: str) -> dict:
    m = re.search(r"資料載入完成：(\d+) 列、(\d+) 測站、期間 (.+?) ~ (.+?)；", txt)
    return {"n_rows": _i(m.group(1)), "n_stations": _i(m.group(2)), "start": m.group(3), "end": m.group(4)} if m else {}


def _audit_block(txt: str, tag: str) -> dict:
    m = re.search(rf"\[Missing Value 稽核 \| {re.escape(tag)}\] 總筆數 (\d+) → 保留 (\d+)、剔除 (\d+)", txt)
    if not m:
        return {}
    seg = txt[m.end(): m.end() + 1500]
    f = re.search(r"因 ≥1 個.*?feature 為 NaN 剔除：(\d+)", seg)
    t = re.search(r"僅因 target\(.*?\) 為 NaN 剔除：(\d+)", seg)
    k = re.search(r"保留含缺值的列 (\d+) 筆", seg)
    return {"n_total": _i(m.group(1)), "n_kept": _i(m.group(2)), "n_dropped": _i(m.group(3)),
            "n_dropped_feature_nan": _i(f.group(1)) if f else None, "n_dropped_target_nan": _i(t.group(1)) if t else None,
            "n_kept_with_missing": _i(k.group(1)) if k else 0}


def temporal_flow(edir: Path, run: dict) -> dict:
    if run.get("data_flow"):
        return run["data_flow"]
    txt = _log(edir / "train_temporal.log")
    cfg = read_yaml(edir / "config_used.yaml")
    flow: dict[str, Any] = {"loaded": _loaded_from_log(txt), "split": run.get("split", {})}
    a = _audit_block(txt, "train")
    a["policy"] = (cfg.get("training") or {}).get("keep_missing_features", False)
    flow["train_filter"] = a
    o = re.search(r"Optuna 開始：(\d+) trials.*?tuning fit (\d+) / val (\d+)", txt)
    flow["optuna"] = ({"n_trials": _i(o.group(1)), "n_fit": _i(o.group(2)), "n_val": _i(o.group(3)),
                       "val_fraction": (cfg.get("optuna") or {}).get("tuning_val_fraction", 0.2)} if o else None)
    es = int((cfg.get("training") or {}).get("early_stopping_rounds", 0))
    vf = float((cfg.get("training") or {}).get("val_fraction", 0.1))
    v = None
    for mm in re.finditer(r"validation = 訓練集時間尾端 (\d+)%（(.+?) 起）：fit (\d+) / val (\d+)", txt):
        if es > 0 and abs(int(mm.group(1)) - vf * 100) < 0.5:
            v = mm
            break
    fits = re.findall(r"開始訓練 XGBoost：(\d+) 列", txt)
    flow["final"] = {"n_fit": _i(fits[-1]) if fits else None, "n_val": _i(v.group(4)) if v else 0, "es": es,
                     "val_fraction": vf if v else 0, "val_start": v.group(2) if v else None}
    t = re.search(r"Test set 不過濾：(\d+) 列中 (\d+) 列含 NaN feature.*?；(\d+) 列 target 為 NaN", txt)
    flow["test"] = {"n_rows": _i(t.group(1)) if t else (run.get("split") or {}).get("n_test"),
                    "n_nan_features": _i(t.group(2)) if t else None, "n_target_nan": _i(t.group(3)) if t else None,
                    "n_eval": ((run.get("metrics") or {}).get("test") or {}).get("N")}
    return flow


def loso_flow(edir: Path, run: dict) -> dict:
    if run.get("data_flow"):
        return run["data_flow"]
    txt = _log(edir / "train_losocv.log")
    cfg = read_yaml(edir / "config_used.yaml")
    es = int((cfg.get("training") or {}).get("early_stopping_rounds", 0))
    vf = float((cfg.get("training") or {}).get("val_fraction", 0.1))
    n_eval = {}
    try:
        import csv

        with open(edir / "reports" / "station_metrics.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("method") == "oof":
                    n_eval[str(r["station"])] = _i(r["N"])
    except Exception:
        pass
    folds = []
    blocks = list(re.finditer(r"Fold (\d+)：留出測站 (\d+) \((.*?)\)｜train (\d+) 列（(\d+) 站）／test (\d+) 列", txt))
    for i, b in enumerate(blocks):
        seg = txt[b.start(): blocks[i + 1].start() if i + 1 < len(blocks) else len(txt)]
        s = b.group(2)
        a = _audit_block(seg, f"fold_{s}")
        tn = re.search(rf"測站 {s} test 不過濾：(\d+) 列含 NaN", seg)
        v = re.search(r"validation = 訓練集時間尾端 \d+%（.+? 起）：fit (\d+) / val (\d+)", seg)
        fit = re.search(r"開始訓練 XGBoost：(\d+) 列", seg)
        folds.append({"fold": _i(b.group(1)), "station": _i(s), "name": b.group(3), "n_train_stations": _i(b.group(5)),
                      "n_train_raw": _i(b.group(4)), "n_dropped_feature_nan": a.get("n_dropped_feature_nan"),
                      "n_dropped_target_nan": a.get("n_dropped_target_nan"), "n_train_kept": a.get("n_kept"),
                      "n_kept_with_missing": a.get("n_kept_with_missing", 0),
                      "n_fit": _i(v.group(1)) if v else (_i(fit.group(1)) if fit else None),
                      "n_val": _i(v.group(2)) if v else 0, "n_test": _i(b.group(6)),
                      "n_test_nan_features": _i(tn.group(1)) if tn else None, "n_eval": n_eval.get(s)})
    return {"loaded": _loaded_from_log(txt), "es": es, "val_fraction": vf if es > 0 else 0,
            "policy": (cfg.get("training") or {}).get("keep_missing_features", False), "folds": folds}


def map_flow(mdir: Path) -> dict:
    ms = read_json(mdir / "map_summary.json")
    txt = _log(mdir / "predict_map.log")
    px = re.search(r"保留 (\d+) 個 pixel", txt)
    hrs = re.search(r"網格推論：月份 (\[.*?\])、小時 (\[.*?\])、(\d+) 個模型", txt)
    tot = re.search(r"網格推論完成：共預測 ([\d,]+) 筆", txt)
    grid = re.search(r"網格 (\d+) × (\d+)", txt)
    return {"months": ms.get("months"), "mode": ms.get("map_mode"), "n_pixels": ms.get("n_pixels") or (_i(px.group(1)) if px else None),
            "n_hours": ms.get("n_hours"), "start": ms.get("start"), "end": ms.get("end"),
            "hours": hrs.group(2) if hrs else None, "n_models": ms.get("n_models") or (_i(hrs.group(3)) if hrs else None),
            "n_pred": _i(tot.group(1)) if tot else None, "grid": f"{grid.group(1)} × {grid.group(2)}" if grid else None}


def _t(v: Any) -> str:
    """時間字串統一成 YYYY-MM-DD HH:MM。"""
    return str(v or "")[:16].replace("T", " ") or "—"


def _n(v: Any) -> str:
    return "—" if v is None else (f"{v:,}" if isinstance(v, int) else html.escape(str(v)))


def _pct(a: Any, b: Any) -> str:
    return f"{a / b * 100:.1f}%" if isinstance(a, int) and isinstance(b, int) and b else "—"


def _policy_text(p: Any) -> str:
    if p is True:
        return "所有特徵允許缺值：只剔除 target（NO2_gnd）缺值的列，含特徵缺值的列保留，XGBoost 學習缺值的分岔方向"
    if isinstance(p, (list, tuple)) and p:
        return f"只允許 {', '.join(map(str, p))} 缺值；其他特徵缺值或 target 缺值的列剔除"
    return "任一特徵缺值或 target（NO2_gnd）缺值的列剔除"


# 資料流程配色：同一血緣同一色系，再切分用深淺區分；剔除 = 灰色斜線；子集 = 紫；網格 = 綠
FC = {
    "all": "#495057",                                   # 全部載入資料
    "train": "#4C6EF5", "kept": "#4C6EF5",              # Train 血緣（保留 = 沿用 Train 色）
    "opt_fit": "#364FC7", "opt_val": "#A5B4FC",          # Optuna 再切分（靛藍深 / 淺）
    "fit": "#1971C2", "val": "#74C0FC",                  # 最終模型再切分（天藍深 / 淺）
    "test": "#F76707", "eval": "#F76707",               # Test 血緣
    "fold_a": "#F76707", "fold_b": "#FFA94D",           # CV 各折（每折都是一段 test，橘色深淺交替）
    "drop": "#ADB5BD", "test_drop": "#FFC078",           # 剔除（斜線）
    "subset": "#AE3EC9",                                # 子集（含缺值）
    "grid": "#12B886",                                  # 全台網格（新資料來源）
}
HATCHED = {"drop", "test_drop"}


def _fill(key: str) -> str:
    c = FC[key]
    if key in HATCHED:
        return f"background:repeating-linear-gradient(45deg,{c} 0 3px,#fff 3px 6px)"
    return f"background:{c}"


def _bar(segs: list[tuple[str, Any, str]], scale: float = 1.0, parent: tuple[str, str] | None = None,
         subsets: list[tuple[str, Any, Any]] | None = None, note: tuple[str, str] | None = None) -> str:
    """一條比例條。scale = 此條總量 / 全部資料（寬度隨資料量縮小，呈現血緣）；parent = (名稱, 色 key)。"""
    tot = sum(v for _, v, _ in segs if isinstance(v, int)) or 1
    w = max(8.0, min(100.0, scale * 100))
    seg_html = "".join(f'<span style="flex:{v if isinstance(v, int) else 0};{_fill(k)}" title="{html.escape(lab)}：{_n(v)}"></span>'
                       for lab, v, k in segs)
    leg = "".join(f'<span><i style="{_fill(k)}"></i>{html.escape(lab)} <b>{_n(v)}</b>（{_pct(v, tot)}）</span>' for lab, v, k in segs)
    par = (f'<div class="lineage" style="--pc:{FC[parent[1]]}">⤷ 來自 <b>{html.escape(parent[0])}</b>'
           f'<span class="lin-w">{w:.0f}% of 全部資料</span></div>' if parent else "")
    sub = ""
    for lab, v, of in subsets or []:
        if isinstance(v, int) and isinstance(of, int) and of:
            sub += (f'<div class="subset"><div class="sub-track" style="width:{w}%"><span style="width:{v / of * 100:.2f}%"></span></div>'
                    f'<span class="sub-leg"><i></i>子集：{html.escape(lab)} <b>{_n(v)}</b>（{_pct(v, of)}）</span></div>')
    if note:  # 不是延續前一階段，而是新的資料來源
        par = f'<div class="lineage" style="--pc:{FC[note[1]]}">{html.escape(note[0])}</div>'
    bord = f"border-left:3px solid {FC[parent[1]]};padding-left:10px" if parent else ""
    return (f'<div class="barwrap" style="{bord}">{par}<div class="pbar" style="width:{w}%">{seg_html}</div>'
            f'<div class="pleg">{leg}</div>{sub}</div>')


def _step(i: int, title: str, body: str, pills: list[tuple[str, Any]] | None = None, bar: str = "",
          dot: str | None = None) -> str:
    ph = "".join(f'<span class="pill"><em>{html.escape(k)}</em><b>{_n(v)}</b></span>' for k, v in (pills or []))
    ds = f' style="background:{FC[dot]};color:#fff"' if dot else ""
    return (f'<li class="step"><div class="dot"{ds}>{i}</div><div class="sbody"><h4>{title}</h4><p>{body}</p>'
            f'<div class="pills">{ph}</div>{bar}</div></li>')


def _flow_legend() -> str:
    items = [(["all"], "全部資料"), (["train"], "Train 血緣"), (["opt_fit", "opt_val"], "Optuna fit / val"),
             (["fit", "val"], "最終模型 fit / val"), (["test"], "Test 血緣"), (["drop", "test_drop"], "剔除"),
             (["subset"], "子集（含缺值）"), (["grid"], "全台網格")]
    def sw(keys: list[str]) -> str:
        return "".join('<i style="' + _fill(k) + '"></i>' for k in keys)

    out = "".join(f'<span class="lg">{sw(keys)}{html.escape(lab)}</span>' for keys, lab in items)
    return ('<div class="flow-legend">' + out +
            '<span class="lg-note">同一色系 = 同一份資料的延續；深 / 淺 = 再切分；條的寬度 = 佔全部資料的比例</span></div>')


def data_flow_html(e: dict, edir: Path, mdir: Path, run: dict) -> str:
    mp = map_flow(mdir)
    zh = SEASON_ZH.get(e["season"], e["season_label"])
    steps = []
    if e["method"] == "cv":
        steps, last, ld = cv_flow_steps(e, run, zh)
    elif e["method"] == "temporal":
        f = temporal_flow(edir, run)
        ld, sp, tf, op, fn, te = (f.get(k) or {} for k in ("loaded", "split", "train_filter", "optuna", "final", "test"))
        N = ld.get("n_rows") or sp.get("n_train", 0) + sp.get("n_test", 0) or 1
        sc = (lambda n: (n or 0) / N)
        steps.append(_step(1, "載入資料", f"{zh}（{e['months']}）測站逐時資料（8–15 時），期間 {_t(ld.get('start', ''))} ~ {_t(ld.get('end', ''))}。",
                           [("總筆數", ld.get("n_rows")), ("測站數", ld.get("n_stations"))],
                           _bar([("全部資料", ld.get("n_rows"), "all")]), dot="all"))
        steps.append(_step(2, "80/20 Temporal Split",
                           f"依「時間戳」排序後切分（同一小時的所有測站必在同一側），切點 {_t(sp.get('cut_time', ''))}；"
                           f"train {_t((sp.get('train_period') or [''])[0])} ~ {_t((sp.get('train_period') or ['', ''])[-1])}，"
                           f"test {_t((sp.get('test_period') or [''])[0])} ~ {_t((sp.get('test_period') or ['', ''])[-1])}。"
                           "此步驟在缺值過濾<strong>之前</strong>進行，確保 test 時段固定。", None,
                           _bar([("Train", sp.get("n_train"), "train"), ("Test", sp.get("n_test"), "test")], 1.0, ("全部資料", "all")),
                           dot="all"))
        steps.append(_step(3, "訓練集缺值處理", _policy_text(tf.get("policy")) + "（只作用在 Train；Test 不過濾）。", None,
                           _bar([("保留", tf.get("n_kept"), "kept"), ("剔除：特徵缺值", tf.get("n_dropped_feature_nan"), "drop"),
                                 ("剔除：target 缺值", tf.get("n_dropped_target_nan"), "drop")],
                                sc(tf.get("n_total")), ("Train", "train"),
                                [("保留列中含特徵缺值", tf.get("n_kept_with_missing"), tf.get("n_kept"))]), dot="train"))
        if op:
            steps.append(_step(4, "Optuna 調參", f"從<strong>保留的 Train</strong> 時間尾端切出 {float(op.get('val_fraction') or 0) * 100:.0f}% 當 tuning-validation，"
                               f"以 val RMSE 為目標跑 {_n(op.get('n_trials'))} 個 trial（TPE + MedianPruner），n_estimators 由 early stopping 決定。Test 不參與。", None,
                               _bar([("Tuning fit", op.get("n_fit"), "opt_fit"), ("Tuning val", op.get("n_val"), "opt_val")],
                                    sc(tf.get("n_kept")), ("保留的 Train（步驟 3）", "kept")), dot="opt_fit"))
        n0 = 5 if op else 4
        if fn.get("n_val"):
            body = (f"以最佳超參數訓練最終模型：從<strong>保留的 Train</strong> 重新切分，時間尾端 {float(fn.get('val_fraction') or 0) * 100:.0f}% 為 validation"
                    f"（{_t(fn.get('val_start') or '')} 起），early stopping = {fn.get('es')} 輪。（與步驟 4 是同一份資料的另一次切分）")
        else:
            body = "以最佳超參數訓練最終模型：early stopping = 0，不切 validation，使用全部保留的 Train 訓練滿 n_estimators。"
        steps.append(_step(n0, "最終模型訓練", body, None,
                           _bar([("Fit", fn.get("n_fit"), "fit"), ("Validation", fn.get("n_val"), "val")],
                                sc(tf.get("n_kept")), ("保留的 Train（步驟 3）", "kept")), dot="fit"))
        steps.append(_step(n0 + 1, "Test 評估", "Test 不過濾缺值：含 NaN 特徵的列照樣預測；只有 target 缺值的列在計算指標時排除。", None,
                           _bar([("評估", te.get("n_eval"), "eval"), ("target 缺值（不計分）", te.get("n_target_nan"), "test_drop")],
                                sc(te.get("n_rows")), ("Test（步驟 2）", "test"),
                                [("含 NaN 特徵（仍預測）", te.get("n_nan_features"), te.get("n_rows"))]), dot="test"))
        last = n0 + 2
    else:
        f = loso_flow(edir, run)
        ld = f.get("loaded") or {}
        folds = f.get("folds") or []
        N = ld.get("n_rows") or 1
        steps.append(_step(1, "載入資料", f"{zh}（{e['months']}）測站逐時資料（8–15 時），期間 {_t(ld.get('start', ''))} ~ {_t(ld.get('end', ''))}。",
                           [("總筆數", ld.get("n_rows")), ("測站數", ld.get("n_stations"))],
                           _bar([("全部資料", ld.get("n_rows"), "all")]), dot="all"))
        es_txt = (f"每折從<strong>保留的 Train</strong> 時間尾端切 {float(f.get('val_fraction') or 0) * 100:.0f}% 當 validation（early stopping = {f.get('es')} 輪）"
                  if f.get("es") else "early stopping = 0，不切 validation")
        tu = f.get("tuning")
        if "filter_test" in f or "tuning" in f:
            scope = "Train 與留出測站的 Test 同一規則" if f.get("filter_test") else "只作用在 Train；留出測站不過濾"
            hp = (f"超參數由 LOSO 自己的 Optuna 決定（見步驟 3），不沿用 temporal CV 的參數。" if tu
                  else "超參數使用 base.yaml 預設值（未調參），不沿用 temporal CV 的參數。")
        else:
            scope, hp = "只作用在 Train；留出測站不過濾", "超參數沿用同組 80/20 Temporal 的 Optuna 結果。"
        avg = (lambda k: int(round(sum(r.get(k) or 0 for r in folds) / len(folds))) if folds else None)
        steps.append(_step(2, "Leave-One-Station-Out 切分",
                           f"留出 {len(folds)} 個測站，每折以「其餘所有測站」為 Train、留出的測站為 Test；{es_txt}。"
                           f"缺值處理：{_policy_text(f.get('policy'))}（{scope}）。{hp}"
                           "下方比例條為各折平均。", None,
                           _bar([("Train（其餘測站）", avg("n_train_raw"), "train"), ("Test（留出測站）", avg("n_test"), "test")], 1.0,
                                ("全部資料", "all")), dot="all"))

        def mini(r: dict) -> str:
            parts = [(r.get("n_fit"), "fit", "Fit"), (r.get("n_val"), "val", "Val"),
                     ((r.get("n_dropped_feature_nan") or 0) + (r.get("n_dropped_target_nan") or 0), "drop", "剔除"),
                     (r.get("n_test"), "test", "Test")]
            return '<div class="mini">' + "".join(
                f'<span style="flex:{v or 0};{_fill(k)}" title="{lab}：{_n(v)}"></span>' for v, k, lab in parts) + "</div>"

        nxt = 3
        if tu:
            steps.append(_step(3, "LOSO 超參數搜尋（Optuna）",
                               f"調參資料 = 排除<strong>全部 {len(tu.get('excluded_stations') or [])} 個留出測站</strong>後的其餘 {_n(tu.get('n_stations'))} 站"
                               f"（缺值規則同訓練集）；把這些測站隨機分成 {_n(tu.get('n_folds'))} 組，每折留出一組測站，"
                               f"以 pooled OOF RMSE 為目標跑 {_n(tu.get('n_trials'))} 個 trial（樹數一起搜尋，無 early stopping）。"
                               f"最佳分站 CV RMSE = {tu.get('best_cv_rmse', float('nan')):.3f} ppb；所有 LOSO fold 共用這組參數，留出測站從未參與調參。",
                               [("調參列數", tu.get("n_rows")), ("每組站數", "/".join(str(len(g)) for g in tu.get("groups") or []))],
                               _bar([("調參資料（其餘測站）", tu.get("n_rows"), "opt_fit")], (tu.get("n_rows") or 0) / N, ("全部資料", "all")),
                               dot="opt_fit"))
            nxt = 4
        rows = "".join(
            f"<tr><td><b>{_n(r.get('station'))}</b> {html.escape(str(r.get('name') or ''))}</td><td class='comp'>{mini(r)}</td>"
            f"<td>{_n(r.get('n_train_stations'))}</td><td class='c-train'>{_n(r.get('n_train_raw'))}</td><td class='c-drop'>{_n(r.get('n_dropped_feature_nan'))}</td>"
            f"<td class='c-drop'>{_n(r.get('n_dropped_target_nan'))}</td><td class='c-train'>{_n(r.get('n_train_kept'))}</td>"
            f"<td class='c-sub'>{_n(r.get('n_kept_with_missing'))}</td><td class='c-fit'>{_n(r.get('n_fit'))}</td>"
            f"<td class='c-val'>{_n(r.get('n_val'))}</td><td class='c-test'>{_n(r.get('n_test_raw', r.get('n_test')))}</td>"
            f"<td class='c-drop'>{_n(r.get('n_test_dropped_feature_nan', 0 if not f.get('filter_test') else None))}</td><td class='c-sub'>{_n(r.get('n_test_nan_features'))}</td>"
            f"<td class='c-test'><b>{_n(r.get('n_eval'))}</b></td></tr>" for r in folds)
        steps.append(f"""<li class="step"><div class="dot" style="background:{FC['fit']};color:#fff">{nxt}</div><div class="sbody"><h4>各折資料量</h4>
<p>每一列為一折：Train（其餘測站，藍）→ 缺值處理（剔除為灰）→ 保留的 Train 再切成 <span class="kw" style="color:{FC['fit']}">Fit</span> /
<span class="kw" style="color:#1c7ed6">Val</span>；Test（留出測站，橘）{'比照訓練集規則剔除特徵缺值後預測' if f.get('filter_test') else '全部預測'}，評估 N 為 target 非缺值的筆數；紫色欄為含缺值的子集。</p>
<div class="ftable-wrap"><table class="ftable"><thead><tr><th>留出測站</th><th>組成</th><th>訓練站數</th><th class='c-train'>Train<br>原始</th><th class='c-drop'>剔除<br>特徵缺值</th>
<th class='c-drop'>剔除<br>target 缺值</th><th class='c-train'>保留</th><th class='c-sub'>保留中<br>含缺值</th><th class='c-fit'>Fit</th><th class='c-val'>Val</th>
<th class='c-test'>Test<br>原始</th><th class='c-drop'>Test 剔除<br>特徵缺值</th><th class='c-sub'>Test 含<br>NaN 特徵</th><th class='c-test'>評估 N</th></tr></thead>
<tbody>{rows or '<tr><td colspan="14">找不到各折紀錄</td></tr>'}</tbody></table></div></div></li>""")
        fin = f.get("final") or {}
        if fin:
            steps.append(_step(nxt + 1, "OOF 評估", "每個留出測站只用「沒看過它」的 fold 模型預測（station left out），不做 ensemble。", dot="test"))
            steps.append(_step(nxt + 2, "最終模型", f"以<strong>全部 {_n(fin.get('n_stations'))} 站的可用資料</strong>（{_n(fin.get('n_fit'))} 列）+ LOSO 超參數"
                               "重新訓練單一模型（不做 ensemble、無 validation），只用於全台地圖；它看過所有測站，不拿來算評估指標。", None,
                               _bar([("Fit（全部測站可用資料）", fin.get("n_fit"), "fit")], (fin.get("n_fit") or 0) / N, ("全部資料", "all")),
                               dot="fit"))
            last = nxt + 3
        else:
            steps.append(_step(nxt + 1, "Ensemble / OOF 評估", "OOF（station left out）：只用沒看過該站的模型；Ensemble：所有 fold 模型平均（其他模型訓練時看過該站）。",
                               dot="test"))
            last = nxt + 2
    # 舊版 map_summary 沒有時間範圍 / 時間點數：以「預測筆數 ÷ pixel 數」與該季資料期間補上
    if not mp.get("n_hours") and isinstance(mp.get("n_pred"), int) and mp.get("n_pixels"):
        mp["n_hours"] = mp["n_pred"] // mp["n_pixels"]
    if not mp.get("start"):
        mp["start"], mp["end"] = _t(ld.get("start")), _t(ld.get("end"))
    model_txt = ({"temporal": "80% 訓練集的最終模型", "cv": "全部資料重訓的單一最終模型"}.get(e["method"])
                 or ("全部測站重訓的單一最終模型" if mp.get("n_models") == 1 or (edir / "model" / "model.json").exists()
                     else f"{_n(mp.get('n_models'))} 個 fold 模型取平均（Ensemble）"))
    steps.append(_step(last, "全台地圖預測",
                       f"以 {model_txt} 對網格 nc 預測 {zh}每一天 8–15 時（{_n(mp.get('start'))} ~ {_n(mp.get('end'))}），"
                       f"網格 {_n(mp.get('grid'))} 裁切至台灣陸地；網格特徵缺值不過濾。期間平均 = 每個 pixel 所有小時平均；逐時圖 = 每個 pixel 每天同一小時平均。",
                       [("Pixels", mp.get("n_pixels")), ("時間點（日×時）", mp.get("n_hours")), ("預測筆數", mp.get("n_pred"))],
                       _bar([("網格 pixel × 時間", mp.get("n_pred"), "grid")], note=("✦ 新資料來源：全台網格 nc（與測站資料不同）", "grid")),
                       dot="grid"))
    return f'<h2 class="block-title">Data Flow</h2><div class="card flowcard">{_flow_legend()}<ol class="flow">{"".join(steps)}</ol></div>'


def cv_flow_steps(e: dict, run: dict, zh: str) -> tuple[list[str], int, dict]:
    """新版 5-fold temporal CV 的資料流程（run_summary.data_flow）。"""
    f = run.get("data_flow") or {}
    ld, fl, op, fn = (f.get(k) or {} for k in ("loaded", "filter", "optuna", "final"))
    folds = f.get("folds") or []
    N = ld.get("n_rows") or 1
    k = len(folds) or run.get("n_folds") or 5
    steps = [_step(1, "載入資料", f"{zh}（{e['months']}）測站逐時資料（8–15 時），期間 {_t(ld.get('start', ''))} ~ {_t(ld.get('end', ''))}。",
                   [("總筆數", ld.get("n_rows")), ("測站數", ld.get("n_stations"))], _bar([("全部資料", ld.get("n_rows"), "all")]), dot="all")]
    steps.append(_step(2, f"Temporal Blocked {k}-Fold 切分",
                       f"依<strong>日期</strong>排序後均分成 {k} 段連續區間，每段輪流當 test、其餘 {k - 1} 段當 train"
                       "（同一天的所有測站、所有小時一定在同一折）。此步驟在缺值過濾<strong>之前</strong>進行，各折時段固定。不做 ensemble、不切 validation。", None,
                       _bar([(f"Fold {r.get('fold')}", r.get("n_test_raw"), "fold_a" if i % 2 == 0 else "fold_b") for i, r in enumerate(folds)], 1.0,
                            ("全部資料", "all")), dot="all"))
    scope = "Train 與 Test 用同一條規則" if fl.get("filter_test") else "只作用在 Train；Test 不過濾"
    steps.append(_step(3, "缺值處理", f"{_policy_text(fl.get('policy'))}（{scope}）。下方為全部資料的判定結果；每折的 train / test 都取自這份判定。", None,
                       _bar([("可用", fl.get("n_kept"), "kept"), ("剔除：特徵缺值", fl.get("n_dropped_feature_nan"), "drop"),
                             ("剔除：target 缺值", fl.get("n_dropped_target_nan"), "drop")], (fl.get("n_total") or 0) / N, ("全部資料", "all"),
                            [("可用列中含特徵缺值", fl.get("n_kept_with_missing"), fl.get("n_kept"))]), dot="train"))
    n = 4
    if op:
        steps.append(_step(n, "Optuna 調參", f"目標 = 同一組 {k} 折的 pooled OOF RMSE；{_n(op.get('n_trials'))} 個 trial（TPE + MedianPruner，以折為剪枝單位），"
                           f"樹數直接列入搜尋（無 early stopping）。最佳 CV RMSE = {op.get('best_cv_rmse', float('nan')):.3f} ppb。"
                           "調參與評估用同一組折，CV 分數略偏樂觀。", dot="opt_fit"))
        n += 1
    rows = "".join(
        f"<tr><td><b>{_n(r.get('fold'))}</b></td><td>{_t(r.get('start'))[:10]} ~ {_t(r.get('end'))[:10]}</td><td>{_n(r.get('n_days'))}</td>"
        f"<td class='c-train'>{_n(r.get('n_train_raw'))}</td><td class='c-fit'>{_n(r.get('n_train'))}</td>"
        f"<td class='c-test'>{_n(r.get('n_test_raw'))}</td><td class='c-drop'>{_n(r.get('n_test_dropped_feature_nan'))}</td>"
        f"<td class='c-sub'>{_n(r.get('n_test_nan_features'))}</td><td class='c-test'><b>{_n(r.get('n_eval'))}</b></td>"
        f"<td>{r.get('RMSE', float('nan')):.3f}</td><td>{r.get('r', float('nan')):.3f}</td><td>{r.get('MD', float('nan')):+.3f}</td></tr>" for r in folds)
    steps.append(f"""<li class="step"><div class="dot" style="background:{FC['fit']};color:#fff">{n}</div><div class="sbody"><h4>各折訓練與 OOF 評估</h4>
<p>每折以最佳超參數在 <span class="kw" style="color:{FC['fit']}">Train</span>（可用列）訓練一個模型，只預測該折的 <span class="kw" style="color:{FC['test']}">Test</span>；
5 折的預測合併成 OOF 後計算主要指標。評估 N 為 target 非缺值的筆數。</p>
<div class="ftable-wrap"><table class="ftable"><thead><tr><th>Fold</th><th>Test 期間</th><th>天數</th><th class='c-train'>Train<br>原始</th><th class='c-fit'>Train<br>可用</th>
<th class='c-test'>Test<br>原始</th><th class='c-drop'>Test 剔除<br>特徵缺值</th><th class='c-sub'>Test 含<br>NaN 特徵</th><th class='c-test'>評估 N</th><th>RMSE</th><th>r</th><th>MD</th></tr></thead>
<tbody>{rows or '<tr><td colspan="12">找不到各折紀錄</td></tr>'}</tbody></table></div></div></li>""")
    n += 1
    steps.append(_step(n, "最終模型", f"以<strong>全部可用資料</strong>（{_n(fn.get('n_fit'))} 列）+ 最佳超參數重新訓練單一模型（不做 ensemble、無 validation），"
                       "用於 SHAP 與全台地圖；它沒有 hold-out，因此不用它算評估指標。", None,
                       _bar([("Fit（全部可用資料）", fn.get("n_fit"), "fit")], (fn.get("n_fit") or 0) / N, ("缺值處理後的可用資料（步驟 3）", "kept")),
                       dot="fit"))
    return steps, n + 1, ld


def cv_special(edir: Path, run: dict, img: "ImageRef") -> str:
    fig = edir / "figures"
    m = run.get("metrics") or {}
    k = run.get("n_folds") or 5
    tr, te = fig / "density_scatter_train_over_period.png", fig / "density_scatter_test_over_period.png"
    files = sorted((fig / "hourly_scatter").glob("density_scatter_test_*LT.png"))
    cells = "".join(figure(img(f), f"{f.stem[-4:-2]}:00 LT", "", "hs") for f in files) \
        or '<div class="card placeholder">找不到逐時 scatter</div>'
    sd = run.get("metrics_by_fold_rmse") or {}
    return f"""
<h2 class="block-title">Final Model / CV Scatter</h2>
<p class="block-sub">左：最終模型（全部資料重訓）對自己訓練資料的擬合（in-sample，會偏樂觀，用來看擬合程度）；右：{k} 折 CV 的 out-of-fold 預測
（每筆都由沒看過那段時間的模型預測，是主要評估）。兩張共用同一座標範圍。各折 RMSE 平均 {sd.get('mean', float('nan')):.3f}、sd {sd.get('sd', float('nan')):.3f} ppb。</p>
<div class="row tt">{figure(img(tr) if tr.exists() else None, "Final model — all training data (in-sample)", "", "scatter")}
{figure(img(te) if te.exists() else None, f"{k}-fold CV — out-of-fold", "", "scatter")}</div>
<div class="tt-chips">{metric_chips(m.get("train_all"), "Final model (in-sample)")}{metric_chips(m.get("cv_oof"), "CV OOF")}{metric_chips(m.get("cv_hourly_mean"), "CV OOF · Hourly Mean")}</div>
<h2 class="block-title">Hourly Scatter · CV OOF</h2>
<p class="block-sub">{k} 折 OOF 預測依小時拆開：每張圖是該小時所有測站、所有日期的逐時樣本；8 張共用同一座標範圍。</p>
<div class="hs-grid">{cells}</div>"""


def build_section(e: dict, batch: Path, img: ImageRef) -> tuple[str, bool]:
    gdir = batch / f"{e['season']}_{e['missing']}"
    edir = gdir / e["method"]
    mdir = gdir / f"map_{e['method']}"
    exists = edir.exists() or mdir.exists()
    title = f"{e['season_label']} ({e['months']}) · {e['method_label']} · {e['missing_label']}"
    run = read_json(edir / "run_summary.json")
    new_loso = e["method"] == "loso" and ("tuning" in run or METHODS[0][0] == "cv")
    loso_single = e["method"] == "loso" and (edir / "model" / "model.json").exists()
    desc = {"temporal": "依時間順序前 80% 訓練、後 20% 測試；Optuna 於訓練集尾端調參。",
            "cv": "依日期切成 5 段連續區間輪流當 test（不做 ensemble、無 validation set）；Optuna 以 5 折 OOF RMSE 選參；地圖用全部資料重訓的單一最終模型。",
            "loso": ("Leave-One-Station-Out：超參數由 LOSO 自己的 Optuna（排除留出測站、以測站分組 CV）決定，不沿用 temporal CV；"
                     + ("評估只用 OOF（不做 ensemble），地圖用全部測站重訓的單一最終模型。" if loso_single else "地圖使用各 fold 模型的 Ensemble 平均。")
                     if new_loso else "Leave-One-Station-Out：每次留出一個測站訓練，地圖使用各 fold 模型的 Ensemble 平均。")}[e["method"]]
    filt = ((run.get("data_flow") or {}).get("filter") or {}).get("filter_test", (run.get("data_flow") or {}).get("filter_test"))
    if e["missing"] == "keep":
        miss_desc = "保留特徵缺值的資料（只剔除 target 缺值）"
    else:
        miss_desc = "剔除任一特徵缺值的資料" + ("，train 與 test 同一規則" if filt else "（只作用在訓練集）")

    def find(p: Path) -> str | None:
        return img(p) if p.exists() else None

    # ---- 指標
    chips = ""
    if e["method"] == "cv":
        chips = metric_chips((run.get("metrics") or {}).get("cv_oof"), "5-fold CV (out-of-fold)")
    elif e["method"] == "temporal":
        chips = metric_chips((run.get("metrics") or {}).get("test"), "Test")
    else:
        om = run.get("overall_metrics") or {}
        chips = metric_chips(om.get("oof"), "Held-out (station left out)") + (metric_chips(om.get("ensemble"), "Held-out (ensemble)") if om.get("ensemble") else "")

    # ---- 模型實際使用的特徵（model_meta.json）
    mm = read_json(edir / "model" / "model_meta.json") if (edir / "model" / "model_meta.json").exists() else {}
    if not mm:
        mm = read_json(next(iter(sorted((edir / "models").glob("*/model_meta.json"))), Path("/nonexistent"))) if (edir / "models").exists() else {}
    fc = mm.get("feature_cols") or []
    if fc:
        nder = len((mm.get("feature_spec") or {}).get("derived") or [])
        chips += (f'<div class="feat-line" style="font-size:12.5px;color:#6b7280;margin-top:6px">模型特徵 <b>{len(fc)}</b> 個'
                  + (f'（原始 {len(fc) - nder}、衍生 {nder}）' if nder else '（原始特徵）') + '</div>')

    # ---- 超參數
    pnote, rlabel = None, "best val RMSE"
    if e["method"] in ("temporal", "cv"):
        bp = read_json(edir / "best_params.json")
        params, source, best_rmse = bp.get("params", {}), str(edir / "best_params.json") if bp else "", bp.get("optuna_best_val_rmse")
        cfg = read_yaml(edir / "config_used.yaml")
        if e["method"] == "cv":
            pnote, rlabel = "Optuna 以 5 折 temporal CV 的 pooled OOF RMSE 為目標", "best CV RMSE"
    elif new_loso:
        params, source = run.get("params", {}), run.get("params_source", "")
        tu = run.get("tuning") or {}
        best_rmse = tu.get("best_cv_rmse")
        cfg = read_yaml(edir / "config_used.yaml")
        if tu:
            pnote = (f"LOSO 自己的 Optuna：排除留出測站後 {tu.get('n_stations')} 站，以測站分組 {tu.get('n_folds')} 折 CV 選參"
                     "（不沿用 temporal CV）")
            rlabel = "best 分站 CV RMSE"
        else:
            pnote = "未調參：使用 base.yaml 預設值（不沿用 temporal CV）"
            cfg = {**cfg, "optuna": {**(cfg.get("optuna") or {}), "n_trials": 0, "search_space": {}}}
    else:
        params, source = run.get("params", {}), run.get("params_source", "")
        tbp = read_json(gdir / "temporal" / "best_params.json")
        best_rmse = tbp.get("optuna_best_val_rmse")
        cfg = read_yaml(gdir / "temporal" / "config_used.yaml") or read_yaml(edir / "config_used.yaml")
    ocfg = cfg.get("optuna", {}) or {}
    table = params_table(e, params, source, best_rmse, ocfg.get("search_space", {}) or {}, ocfg.get("n_trials"),
                         run.get("environment"), pnote, rlabel)

    # ---- 地圖
    ms = read_json(mdir / "map_summary.json")
    period = f"{ms['start']} ~ {ms['end']}" if ms.get("start") else ""
    extra = f"（{ms['n_hours']} hours, {ms['n_pixels']:,} pixels）" if ms.get("n_hours") else ""
    model_desc = {"temporal": "80% 訓練集的最終模型", "cv": "全部資料 + 最佳超參數重訓的單一最終模型"}.get(
        e["method"], "全部測站 + LOSO 超參數重訓的單一最終模型" if loso_single else "各 fold 模型 Ensemble 平均")
    mode_note = "" if ms.get("map_mode", "grid") == "grid" else " ⚠ 測站模式（無網格資料）"
    zh = SEASON_ZH.get(e["season"], e["season_label"])
    map_fig = figure(find(mdir / "map_period_mean.png"), f"全台 NO₂ {zh}期間平均預測",
                     f"{html.escape(model_desc)} · 該季每日 8–15 時逐時預測後平均 · {period} {extra}{mode_note}", "map")
    hourly_fig = figure(find(mdir / "maps_overview.png"), f"全台 NO₂ {zh}逐時平均預測（08–15 LT）",
                        "每張 = 每個 pixel 在該季每一天同一小時的預測平均；8 張共用同一色階", "wide")

    # ---- 方法專屬
    if e["method"] == "cv":
        special = cv_special(edir, run, img)
    elif e["method"] == "temporal":
        files = ensure_hourly_scatters(edir)
        by_hour = run.get("metrics_test_by_hour") or {}
        cells = "".join(figure(img(f), f"{f.stem[-4:-2]}:00 LT", "", "hs") for f in files) \
            or '<div class="card placeholder">找不到 test_predictions.csv，無法產生逐時 scatter</div>'
        tr_png, te_png, why = ensure_train_test_scatters(edir)
        tt = read_json(edir / "reports" / "train_test_metrics.json")
        m_tr = (run.get("metrics") or {}).get("train_all") or tt.get("train")
        m_te = (run.get("metrics") or {}).get("test") or tt.get("test")
        sp = run.get("split") or {}
        tr_fig = (figure(img(tr_png), "Ground Truth vs. Model — Train",
                         f"最終模型對全部訓練集（缺值處理後的 fit + validation，{html.escape(_t((sp.get('train_period') or [''])[0]))} ~ "
                         f"{html.escape(_t((sp.get('train_period') or ['', ''])[-1]))}）的逐時樣本", "scatter")
                  if tr_png else f'<div class="card placeholder">尚未產生 Train scatter。{html.escape(why)}</div>')
        te_fig = figure(find(te_png) if te_png else None, "Ground Truth vs. Model — Test",
                        f"最終模型對 test set（{html.escape(test_period(run))}）所有 target 非缺值的逐時樣本；含缺值特徵的列照樣預測", "scatter")
        special = f"""
<h2 class="block-title">Train / Test Scatter</h2>
<p class="block-sub">同一個最終模型（80% 訓練集）分別對訓練集與測試集的預測；兩張共用同一座標範圍，可直接比較擬合程度與泛化能力。</p>
<div class="row tt">{tr_fig}{te_fig}</div>
<div class="tt-chips">{metric_chips(m_tr, "Train")}{metric_chips(m_te, "Test")}</div>
<h2 class="block-title">Hourly Scatter · Test</h2>
<p class="block-sub">Test 期間（{html.escape(test_period(run))}）依小時拆開：每張圖是該小時所有測站、所有日期的逐時樣本，
Ground Truth vs. Model；8 張共用同一座標範圍，可直接比較不同時段的表現。</p>
<div class="hs-grid">{cells}</div>"""
    else:
        ts = []
        kinds = [k for k in ("oof", "ensemble") if (edir / "figures" / "timeseries" / k).exists()] or ["oof"]
        for kind in kinds:
            files = sorted((edir / "figures" / "timeseries" / kind).glob("timeseries_station_*.png"),
                           key=lambda p: int(p.stem.rsplit("_", 1)[-1]) if p.stem.rsplit("_", 1)[-1].isdigit() else 0)
            figs = "".join(figure(img(f), f"測站 {f.stem.rsplit('_', 1)[-1]}",
                                  "黑：觀測　紅：" + ("留出該站的模型預測" if kind == "oof" else "各 fold 模型 Ensemble 平均"), "ts")
                           for f in files) or '<div class="card placeholder">尚未產生時間序列圖</div>'
            ts.append(f'<div class="ts-group" data-kind="{kind}"{"" if kind == "oof" else " hidden"}>{figs}</div>')
        toggle = ("""<span class="seg" role="tablist">
    <button class="on" onclick="tsKind(this,'oof')">Station left out</button><button onclick="tsKind(this,'ensemble')">Ensemble</button>
  </span>""" if len(kinds) > 1 else "")
        special = f"""
<h2 class="block-title">Station Time Series {toggle}</h2>
<p class="block-sub">每個留出測站的逐時觀測與預測（8–15 時，相鄰資料點直接連線）。「Station left out」只用沒看過該站的模型，是嚴格的 LOSO 評估。</p>
{''.join(ts)}"""

    body = f"""
<section class="exp" id="exp-{e['id']}" data-id="{e['id']}" style="--c:{e['color']}" hidden>
  <header class="exp-head">
    <div class="badge">{e['id']}</div>
    <div>
      <h1>{html.escape(title)}</h1>
      <p>{desc}{miss_desc}。</p>
      {chips}
    </div>
  </header>
  {"" if exists else '<div class="card placeholder big">此 batch 中沒有這組實驗的輸出</div>'}
  <h2 class="block-title">Prediction Map</h2>
  <div class="row map-row">{map_fig}{table}</div>
  {hourly_fig}
  {special}
  {data_flow_html(e, edir, mdir, run) if exists else ""}
</section>"""
    return body, exists


CSS = """
:root{--ink:#1f2328;--muted:#6b7280;--line:#e6e8eb;--bg:#f7f8fa;--card:#fff;--radius:14px}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;font-family:"Inter","Segoe UI","Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif;color:var(--ink);background:var(--bg)}
nav.top{position:sticky;top:0;z-index:50;display:flex;align-items:stretch;gap:0;background:#14161b;
        box-shadow:0 6px 24px rgba(0,0,0,.18);min-height:76px}
.ovbtn{flex:none;width:64px;border:0;background:#262a33;color:#e9ecef;font-family:inherit;font-size:11.5px;line-height:1.25;
       font-weight:600;cursor:pointer;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;
       border-right:1px solid rgba(255,255,255,.12);transition:background .15s}
.ovbtn span{font-size:18px;line-height:1}
.ovbtn:hover{background:#323743}
.ovbtn.on{background:#fff;color:#111}
.tiles{display:grid;grid-template-columns:repeat(4,46px);grid-template-rows:repeat(2,38px);flex:none}
.tile{border:0;font-family:inherit;font-size:19px;font-weight:700;line-height:1;text-align:left;padding:0 8px;cursor:pointer;color:#111;
      position:relative;transition:filter .15s, transform .15s, box-shadow .15s}
.tile:hover{filter:brightness(1.05) saturate(1.1)}
.tile.on{box-shadow:inset 0 0 0 3px #14161b, inset 0 0 0 5px rgba(255,255,255,.85);z-index:1}
.tile[disabled]{opacity:.3;cursor:not-allowed}
.opts{display:flex;align-items:center;gap:12px;padding:8px 16px;flex-wrap:wrap}
.grp{display:flex;align-items:center;gap:12px;border:1px solid rgba(255,255,255,.18);border-radius:14px;padding:6px 8px 6px 14px;
     background:rgba(255,255,255,.03)}
.grp .lab{font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;color:rgba(255,255,255,.55);font-weight:600;line-height:1.35;min-width:58px}
.btns{display:flex;flex-direction:column;gap:4px}
.opt{border:0;background:rgba(255,255,255,.08);color:rgba(255,255,255,.82);min-width:136px;height:26px;border-radius:7px;
     font-family:inherit;font-size:12.5px;cursor:pointer;transition:background .2s,color .2s,transform .1s;padding:0 12px}
.opt:hover{background:rgba(255,255,255,.16)}
.opt[aria-pressed="true"]{color:#111;font-weight:700;box-shadow:0 2px 10px rgba(0,0,0,.35)}
.now{margin-left:auto;display:flex;align-items:center;padding:0 20px;color:rgba(255,255,255,.7);font-size:12.5px;white-space:nowrap}
.now b{display:inline-grid;place-items:center;width:24px;height:24px;border-radius:7px;margin-right:10px;color:#111;font-size:13px}
@media (max-width:1180px){.now{display:none}}
main{max-width:1320px;margin:0 auto;padding:26px 22px 80px}
.exp-head{display:flex;gap:18px;align-items:flex-start;margin-bottom:8px}
.badge{flex:none;width:54px;height:54px;border-radius:14px;background:var(--c);display:grid;place-items:center;font-size:26px;font-weight:700;box-shadow:0 4px 14px rgba(0,0,0,.08)}
.exp-head h1{margin:2px 0 6px;font-size:26px;letter-spacing:-.01em}
.exp-head p{margin:0 0 10px;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:4px 0}
.chip-label{font-size:12px;color:var(--muted);margin-right:4px;min-width:150px}
.chip{font-size:12.5px;background:#fff;border:1px solid var(--line);border-radius:999px;padding:3px 10px;color:#374151}
.chip b{font-variant-numeric:tabular-nums}
.block-title{font-size:15px;text-transform:uppercase;letter-spacing:.08em;color:#374151;margin:34px 0 12px;display:flex;align-items:center;gap:14px}
.block-title::before{content:"";width:10px;height:10px;border-radius:3px;background:var(--c)}
.block-sub{color:var(--muted);margin:-4px 0 14px;font-size:14px}
.row{display:grid;gap:18px}
.map-row{grid-template-columns:minmax(0,1.35fr) minmax(320px,1fr)}
.row.two{grid-template-columns:minmax(0,1fr) minmax(280px,.8fr)}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:0 1px 2px rgba(0,0,0,.03)}
.fig{margin:0;padding:16px 16px 12px;overflow:hidden}
.fig.wide{margin-top:18px}
.fig figcaption h3{margin:0 0 4px;font-size:16px}
.fig figcaption p{margin:0 0 10px;color:var(--muted);font-size:13px;line-height:1.5}
.fig img{width:100%;height:auto;display:block;border-radius:8px;cursor:zoom-in}
.fig.map img{max-height:820px;object-fit:contain}
.ts-group{display:grid;gap:16px}
.placeholder{padding:40px;text-align:center;color:var(--muted);background:repeating-linear-gradient(45deg,#fafafa,#fafafa 10px,#f3f4f6 10px,#f3f4f6 20px);border-radius:10px}
.placeholder.big{margin:20px 0}
.note{padding:20px}
.note p{color:#374151;line-height:1.7;font-size:14px}
code{background:#f3f4f6;padding:1px 6px;border-radius:5px;font-size:12.5px}
.eyebrow{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
/* ---- designer hyperparameter card ---- */
.params{overflow:hidden;align-self:start}
.params-head{padding:20px 22px 16px;background:linear-gradient(135deg,color-mix(in srgb,var(--c) 70%,#fff),color-mix(in srgb,var(--c) 25%,#fff));
             border-bottom:1px solid var(--line)}
.params-head .eyebrow{color:rgba(0,0,0,.55)}
.params-head h3{margin:4px 0 4px;font-size:20px;letter-spacing:-.01em}
.params-head p{margin:0;color:rgba(0,0,0,.6);font-size:13px}
.stats{display:flex;gap:10px;margin-top:14px}
.stat{background:rgba(255,255,255,.75);backdrop-filter:blur(4px);border-radius:10px;padding:8px 12px;font-size:11px;color:#4b5563;text-transform:uppercase;letter-spacing:.06em}
.stat span{display:block;font:700 20px/1.1 "JetBrains Mono","Consolas",monospace;color:#111;letter-spacing:0;text-transform:none}
.params table{width:100%;border-collapse:collapse;font-size:13px}
.params th{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);text-align:left;padding:12px 18px 8px;font-weight:600}
.params td{padding:10px 18px;border-top:1px solid #f0f1f3;vertical-align:middle}
.params tbody tr:hover{background:color-mix(in srgb,var(--c) 12%,#fff)}
.pname{font:600 13px "JetBrains Mono","Consolas",monospace}
.pdesc{font-size:11.5px;color:var(--muted);margin-top:2px}
.pval{font:700 14px "JetBrains Mono","Consolas",monospace;text-align:right;white-space:nowrap}
.pval::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--c);margin-right:8px;vertical-align:middle;
              box-shadow:0 0 0 3px color-mix(in srgb,var(--c) 30%,transparent)}
.prange{font:12px "JetBrains Mono","Consolas",monospace;color:#6b7280;white-space:nowrap}
.params-foot{padding:10px 18px 14px;font-size:11.5px;color:var(--muted);border-top:1px solid #f0f1f3}
.envline{margin-top:6px;font:11px "JetBrains Mono","Consolas",monospace;color:#6b7280}
.envline b{color:#111;font-weight:700}
.seg{display:inline-flex;background:#eef0f3;border-radius:999px;padding:3px;text-transform:none;letter-spacing:0}
.seg button{border:0;background:transparent;padding:6px 14px;border-radius:999px;font-family:inherit;font-size:13px;cursor:pointer;color:#4b5563}
.seg button.on{background:#fff;color:#111;box-shadow:0 1px 3px rgba(0,0,0,.12)}
.lightbox{position:fixed;inset:0;background:rgba(15,17,20,.85);display:grid;place-items:center;z-index:100;cursor:zoom-out}
.lightbox img{max-width:95vw;max-height:94vh;border-radius:8px;background:#fff}
.row.tt{grid-template-columns:repeat(2,minmax(0,1fr))}
.tt-chips{margin-top:10px}
.hs-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.fig.hs{padding:10px 10px 8px}
.fig.hs figcaption h3{font-size:13px;margin-bottom:6px}
.flowcard{padding:18px 26px 6px}
.flow{list-style:none;margin:0;padding:10px 0 0}
.flow-legend{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;padding:10px 14px;border:1px dashed var(--line);border-radius:10px;
             font-size:12px;color:#4b5563;background:#fcfcfd}
.flow-legend .lg{display:inline-flex;align-items:center;gap:3px}
.flow-legend .lg i:last-of-type{margin-right:4px}
.flow-legend i,.pleg i,.sub-leg i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px}
.lg-note{margin-left:auto;color:var(--muted);font-size:11.5px}
.step{display:grid;grid-template-columns:34px 1fr;gap:16px;position:relative;padding-bottom:24px}
.step:not(:last-child)::before{content:"";position:absolute;left:16px;top:34px;bottom:0;width:2px;background:#e5e7eb}
.dot{width:34px;height:34px;border-radius:50%;background:var(--c);display:grid;place-items:center;font-weight:700;font-size:14px;
     box-shadow:0 0 0 4px #fff, 0 0 0 5px #e5e7eb}
.sbody h4{margin:5px 0 4px;font-size:15px}
.sbody p{margin:0 0 8px;color:#4b5563;font-size:13.5px;line-height:1.65}
.kw{font-weight:700}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pill{display:inline-flex;align-items:baseline;gap:6px;border:1px solid var(--line);border-radius:8px;padding:4px 10px;background:#fafbfc;font-size:12px}
.pill em{font-style:normal;color:var(--muted)}
.pill b{font:700 13px "JetBrains Mono","Consolas",monospace}
.barwrap{max-width:640px;margin-top:8px}
.lineage{font-size:11.5px;color:var(--pc);margin-bottom:5px;display:flex;align-items:center;gap:8px}
.lineage b{font-weight:700}
.lin-w{margin-left:auto;color:var(--muted);font-family:"JetBrains Mono","Consolas",monospace}
.pbar{display:flex;height:12px;border-radius:999px;overflow:hidden;gap:2px;background:#fff;box-shadow:inset 0 0 0 1px rgba(0,0,0,.04)}
.pleg{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:#4b5563;margin-top:6px}
.pleg b{font-family:"JetBrains Mono","Consolas",monospace}
.subset{margin-top:6px}
.sub-track{height:5px;border-radius:999px;background:#f3e8f8;overflow:hidden}
.sub-track span{display:block;height:100%;background:#AE3EC9;border-radius:999px}
.sub-leg{font-size:11.5px;color:#862e9c;display:inline-block;margin-top:4px}
.sub-leg i{background:#AE3EC9;width:10px;height:5px;border-radius:999px;vertical-align:2px;margin-right:6px}
.sub-leg b{font-family:"JetBrains Mono","Consolas",monospace}
.ftable-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;margin-top:6px}
.ftable{border-collapse:collapse;width:100%;font-size:12.5px;white-space:nowrap}
.ftable th{background:#f8f9fb;color:#6b7280;font-weight:600;font-size:11px;letter-spacing:.04em;padding:8px 10px;text-align:right;border-bottom:1px solid var(--line)}
.ftable td{padding:8px 10px;text-align:right;border-top:1px solid #f1f2f4;font-family:"JetBrains Mono","Consolas",monospace}
.ftable td:first-child,.ftable th:first-child{text-align:left;font-family:inherit}
.ftable td.comp{min-width:150px}
.mini{display:flex;height:10px;border-radius:999px;overflow:hidden;gap:1px}
.c-train{color:#4C6EF5}.c-fit{color:#1971C2}.c-val{color:#1c7ed6;opacity:.8}.c-test{color:#E8590C}.c-drop{color:#868e96}.c-sub{color:#AE3EC9}
@media (max-width:980px){.hs-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.row.tt{grid-template-columns:1fr}}
.mchips{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 14px}
.mchip{font:12px "JetBrains Mono","Consolas",monospace;background:#fff;border:1px solid var(--line);border-radius:6px;padding:3px 8px}
.ov-table td{vertical-align:top;white-space:normal;font-family:inherit;text-align:left}
.ov-table td.num{text-align:right;font-family:"JetBrains Mono","Consolas",monospace;white-space:nowrap}
.ov-table td.num.hi{color:#E8590C;font-weight:700}
.ov-table th{text-align:left}.ov-table th.sh{text-align:center;border-left:1px solid var(--line)}
.ov-table td.fname,.mdef td.fname{font:600 12.5px "JetBrains Mono","Consolas",monospace;white-space:nowrap}
.ov-table td.unit{white-space:nowrap}
.ov-table td:nth-child(3){min-width:260px}
.ov-table td.src{min-width:170px}
.ov-table .src{font-size:12px;color:#4b5563}.ov-table .res{font-size:11px;color:var(--muted);margin-top:2px}
.gchip{display:inline-block;font-size:11px;font-weight:600;padding:2px 8px;border-radius:999px;white-space:nowrap;
       color:var(--g);background:color-mix(in srgb,var(--g) 12%,#fff);border:1px solid color-mix(in srgb,var(--g) 35%,#fff)}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:5px;font-weight:600;white-space:nowrap}
.t-raw{background:#edf2ff;color:#364fc7}.t-enc{background:#e3fafc;color:#0b7285}.t-drop{background:#f1f3f5;color:#868e96}
.tbc{color:#E8590C;font-size:11px;font-weight:600}
.block-sub.small{font-size:12px;margin-top:8px}
.unused{margin:6px 0 0;padding-left:18px;font-size:13px;color:#374151;line-height:1.7}
.mx td{font-family:inherit;text-align:left}.mx-id{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:7px;font-weight:700}
.mdef td{font-family:inherit;text-align:left;white-space:normal}
footer{color:var(--muted);font-size:12px;text-align:center;padding:20px}
@media (max-width:980px){.map-row,.row.two{grid-template-columns:1fr}}
"""

JS = """
const EXPS = __EXPS__;
const DIMS = ['method','missing','season'];
let current = null;
function select(id){
  document.querySelector('.ovbtn').classList.toggle('on', id === 0);
  if(id === 0){
    document.querySelectorAll('section.exp').forEach(s => s.hidden = (+s.dataset.id !== 0));
    document.querySelectorAll('.tile').forEach(t => t.classList.remove('on'));
    document.querySelectorAll('.opt').forEach(b => { b.style.background = ''; b.setAttribute('aria-pressed', false); });
    document.getElementById('now').innerHTML = '<b style="background:#fff">ⓘ</b>方法總覽：輸入特徵與前處理';
    history.replaceState(null, '', '#exp=0');
    return;
  }
  const e = EXPS.find(x => x.id === id); if(!e) return;
  current = e;
  document.querySelectorAll('section.exp').forEach(s => s.hidden = (+s.dataset.id !== id));
  document.querySelectorAll('.tile').forEach(t => t.classList.toggle('on', +t.dataset.id === id));
  document.querySelectorAll('.opt').forEach(b => {
    const on = e[b.dataset.dim] === b.dataset.val;
    b.style.background = on ? e.color : '';
    b.setAttribute('aria-pressed', on);
  });
  const lab = d => document.querySelector(`.opt[data-dim="${d}"][data-val="${e[d]}"]`).textContent;
  document.getElementById('now').innerHTML = `<b style="background:${e.color}">${e.id}</b>${lab('method')} · ${lab('missing')} · ${lab('season')}`;
  history.replaceState(null, '', '#exp=' + id);   // 切換實驗時保留目前的捲動位置
}
function pick(dim, val){
  const want = Object.assign({}, current || EXPS[0], {[dim]: val});
  const e = EXPS.find(x => DIMS.every(d => x[d] === want[d]));
  if(e) select(e.id);
}
function tsKind(btn, kind){
  const sec = btn.closest('section');
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.toggle('on', b === btn));
  sec.querySelectorAll('.ts-group').forEach(g => g.hidden = g.dataset.kind !== kind);
}
function zoom(img){
  const lb = document.createElement('div'); lb.className = 'lightbox';
  lb.innerHTML = '<img src="' + img.src + '">'; lb.onclick = () => lb.remove();
  document.body.appendChild(lb);
}
document.addEventListener('keydown', ev => { if(ev.key === 'Escape') document.querySelectorAll('.lightbox').forEach(l => l.remove()); });
const m = location.hash.match(/exp[-=](\\d+)/);
const initial = EXPS.find(x => x.available) || EXPS[0];
select(m ? +m[1] : initial.id);
"""


# ---------------------------------------------------------------- 方法總覽（獨立於 8 組實驗）
def _first(paths: list[Path]) -> Path | None:
    return next((p for p in paths if p.exists()), None)


def overview_stats(batch: Path, cfg: dict, features: list[str]) -> tuple[dict, str]:
    """各季原始特徵的缺值比例與數值範圍。優先讀測站 parquet（需 pyarrow），結果快取在 <batch>/overview_stats.json；
    無法讀取時，退回使用 temporal（drop）實驗訓練集的缺值稽核報告。"""
    cache = batch / "overview_stats.json"
    if cache.exists():
        c = read_json(cache)
        have = set().union(*[set((v or {}).get("features", {}).keys()) for v in c.get("stats", {}).values()] or [set()])
        if not c.get("stats") or set(features) <= have or not c.get("basis", "").startswith("測站資料"):
            return c.get("stats", {}), c.get("basis", "")
        # 快取缺少新加入的（衍生）特徵 → 重新計算
    stats: dict[str, dict] = {}
    try:
        sys.path.insert(0, str(ROOT))
        from src.data.preprocessing import load_dataset, parse_months
        from src.utils import save_json

        for season, _, months in SEASONS:
            df, _ = load_dataset(cfg, parse_months(months.replace("–", "-")))
            s = {"n_rows": int(len(df)), "n_stations": int(df[cfg["data"]["station_col"]].nunique()),
                 "target_mean": float(df[cfg["data"]["target"]].mean()), "target_missing": float(df[cfg["data"]["target"]].isna().mean() * 100),
                 "features": {}}
            for f in features:
                if f in df.columns:
                    v = df[f].astype(float)
                    s["features"][f] = {"missing": float(v.isna().mean() * 100),
                                        "p5": float(v.quantile(.05)), "p50": float(v.quantile(.5)), "p95": float(v.quantile(.95))}
            stats[season] = s
        basis = "測站資料（.ml-parquet）全季逐時樣本"
        save_json({"stats": stats, "basis": basis}, cache)
        return stats, basis
    except Exception:
        if cache.exists():  # 無法重算（例如沒有 pyarrow）→ 沿用既有快取（新特徵的統計留空）
            c = read_json(cache)
            if c.get("stats"):
                return c["stats"], c.get("basis", "") + "（衍生特徵的統計需在可讀取 parquet 的環境重新產生報告）"
    import csv

    for season, _, _ in SEASONS:
        p = _first([batch / f"{season}_drop" / "cv" / "data_audit" / "missing_by_feature_all.csv",
                    batch / f"{season}_drop" / "temporal" / "data_audit" / "missing_by_feature_train.csv"])
        if p is None:
            continue
        s = {"features": {}}
        with open(p, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                name = r.get("") or r.get("feature") or next(iter(r.values()))
                try:
                    s["features"][name] = {"missing": float(r["pct_of_rows"])}
                except Exception:
                    pass
        stats[season] = s
    return stats, "temporal 實驗訓練集（前 80% 時段）的缺值稽核；數值範圍需在安裝 pyarrow 的環境重新產生報告"


def _fmt_num(v: Any) -> str:
    if not isinstance(v, (int, float)) or v != v:
        return "—"
    a = abs(v)
    if a != 0 and (a < 1e-2 or a >= 1e5):
        return f"{v:.2e}"
    return f"{v:.3g}"


DERIVED_COLORS = {"calendar": "#4C6EF5", "met_derived": "#12B886", "sat_gap": "#F59F00", "landuse": "#AE3EC9"}


def build_overview(batch: Path) -> str:
    cat = read_yaml(ROOT / "configs" / "feature_catalog.yaml")
    groups, fcat = cat.get("groups", {}), cat.get("features", {})
    tcfg_p = _first([batch / f"{s}_{m}" / k / "config_used.yaml" for k in ("cv", "temporal") for s, _, _ in SEASONS for m in ("drop", "keep")])
    is_cv = bool(tcfg_p) and tcfg_p.parent.name == "cv"
    lcfg_p = _first([batch / f"{s}_{m}" / "loso" / "config_used.yaml" for s, _, _ in SEASONS for m in ("drop", "keep")])
    cfg = read_yaml(tcfg_p) if tcfg_p else read_yaml(ROOT / "configs" / "base.yaml")
    lcfg = read_yaml(lcfg_p) if lcfg_p else {}
    d = cfg.get("data", {})
    raw = list(d.get("features", []))
    cyc = d.get("cyclic", []) or []
    drop_raw = set(d.get("drop_raw_cyclic", []) or [])
    kept = [f for f in raw if f not in drop_raw]
    cyc_cols = [f"{c['name']}_{t}" for c in cyc for t in ("sin", "cos")]
    # 衍生特徵與剃除的特徵（configs/features.yaml；data.derived_features / data.exclude_features）
    excluded = set(d.get("exclude_features") or [])
    try:
        sys.path.insert(0, str(ROOT))
        from src.features.derived import load_registry, resolve

        reg, reg_ver = load_registry(cfg)
        derived = resolve(d.get("derived_features") or [], cfg)
    except Exception:  # noqa: BLE001
        reg, reg_ver, derived = {}, "", list(d.get("derived_features") or [])
    model_feats = [f for f in kept + cyc_cols + derived if f not in excluded]
    # 以實際訓練好的模型為準（model_meta.json 的 feature_cols）
    meta_p = _first([batch / f"{s_}_{m}" / k / "model" / "model_meta.json" for k in ("cv", "temporal", "loso")
                     for s_, _, _ in SEASONS for m in ("drop", "keep")])
    if meta_p:
        mf = read_json(meta_p).get("feature_cols")
        if mf:
            model_feats = list(mf)
            derived = [f for f in model_feats if f in (reg.get("features") or {})] or derived
    stats, basis = overview_stats(batch, cfg, raw + [f for f in derived if f not in raw])

    def how(f: str) -> str:
        if f in excluded:
            return '<span class="tag t-drop">讀入但不進模型</span>（data.exclude_features，依 SHAP 篩選剃除）'
        if f in drop_raw:
            enc = [c for c in cyc if c.get("source") == f or c.get("name") == f]
            if enc:
                c = enc[0]
                per = "365/366（依年份）" if str(c.get("period")) == "auto" else c.get("period")
                return f'<span class="tag t-enc">sin/cos 週期 {per}</span>（{c["name"]}_sin、{c["name"]}_cos）'
            return '<span class="tag t-drop">不直接使用</span>（資訊由 DOY sin/cos 涵蓋）'
        return '<span class="tag t-raw">原值</span>'

    # ---------- 特徵表
    rows = []
    for f in raw:
        c = fcat.get(f, {})
        g = groups.get(c.get("group", ""), {"label": "—", "color": "#999"})
        unit = html.escape(str(c.get("unit", "—")))
        unit = unit.replace("＊待確認", '<span class="tbc">＊待確認</span>')
        cells = []
        for season, _, _ in SEASONS:
            fs = ((stats.get(season) or {}).get("features") or {}).get(f, {})
            miss = fs.get("missing")
            rng = f'{_fmt_num(fs.get("p5"))} ~ {_fmt_num(fs.get("p95"))}' if "p5" in fs else "—"
            mcls = "hi" if isinstance(miss, float) and miss >= 10 else ""
            cells.append(f'<td class="num {mcls}">{"—" if miss is None else f"{miss:.1f}%"}</td><td class="num">{rng}</td>')
        rows.append(
            f'<tr><td><span class="gchip" style="--g:{g["color"]}">{html.escape(g["label"])}</span></td>'
            f'<td class="fname">{html.escape(f)}</td><td>{html.escape(str(c.get("description", "—")))}</td><td class="unit">{unit}</td>'
            f'<td class="src">{html.escape(str(c.get("source", "—")))}<div class="res">{html.escape(str(c.get("resolution", "")))}</div></td>'
            f'<td>{how(f)}</td>{"".join(cells)}</tr>')
    dgroups = reg.get("groups") or {}
    dfeat = reg.get("features") or {}
    for f in derived:
        c = dfeat.get(f, {})
        gk = c.get("group", "")
        gl = (dgroups.get(gk) or {}).get("label", gk)
        cells = []
        for season, _, _ in SEASONS:
            fs = ((stats.get(season) or {}).get("features") or {}).get(f, {})
            miss = fs.get("missing")
            rng = f'{_fmt_num(fs.get("p5"))} ~ {_fmt_num(fs.get("p95"))}' if "p5" in fs else "—"
            mcls = "hi" if isinstance(miss, float) and miss >= 10 else ""
            cells.append(f'<td class="num {mcls}">{"—" if miss is None else f"{miss:.1f}%"}</td><td class="num">{rng}</td>')
        rows.append(
            f'<tr><td><span class="gchip" style="--g:{DERIVED_COLORS.get(gk, "#868e96")}">{html.escape(gl)}</span></td>'
            f'<td class="fname">{html.escape(f)}</td><td>{html.escape(str(c.get("desc", "—")))}</td><td class="unit">{html.escape(str(c.get("unit", "—")))}</td>'
            f'<td class="src">衍生：由 {html.escape("、".join(map(str, c.get("inputs", []))))} 計算<div class="res">configs/features.yaml</div></td>'
            f'<td><span class="tag t-enc">衍生特徵</span></td>{"".join(cells)}</tr>')
    season_heads = "".join(f'<th colspan="2" class="sh">{SEASON_ZH[s]}（{m}）</th>' for s, _, m in SEASONS)
    sub_heads = "<th>缺值</th><th>P5 ~ P95</th>" * len(SEASONS)
    feat_table = f"""
<div class="ftable-wrap"><table class="ftable ov-table">
<thead><tr><th rowspan="2">類別</th><th rowspan="2">特徵</th><th rowspan="2">說明</th><th rowspan="2">單位</th><th rowspan="2">來源 / 解析度</th>
<th rowspan="2">進入模型方式</th>{season_heads}</tr><tr>{sub_heads}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="block-sub small">模型實際使用 {len(model_feats)} 個特徵（原始 {len([f for f in model_feats if f not in derived])} 個、衍生 {len([f for f in model_feats if f in derived])} 個）{('；讀入但不進模型：' + html.escape('、'.join(sorted(excluded)))) if excluded else ''}{('；衍生特徵登記表版本 ' + html.escape(reg_ver)) if derived else ''}。
衍生特徵允許缺值、不參與缺值剔除。缺值與範圍統計來源：{html.escape(basis)}。缺值 ≥ 10% 以橘色標示。單位標「＊待確認」者為依資料夾與慣例推定（原始 nc 無 units 屬性），可在
<code>configs/feature_catalog.yaml</code> 修改。</p>"""
    chips = "".join(f'<span class="mchip">{html.escape(f)}</span>' for f in model_feats)
    unused = "".join(f'<li><b>{html.escape(u["name"])}</b>（{html.escape(u.get("source", ""))}）：{html.escape(u.get("note", ""))}</li>'
                     for u in cat.get("unused", []))

    # ---------- 資料範圍
    tg = cat.get("target", {})
    scope = []
    for season, slabel, months in SEASONS:
        s = stats.get(season) or {}
        if s.get("n_rows"):
            scope.append(f'<span class="pill"><em>{SEASON_ZH[season]}（{months}）</em><b>{s["n_rows"]:,} 筆 · {s["n_stations"]} 站 · '
                         f'平均 {s["target_mean"]:.2f} ppb · target 缺值 {s["target_missing"]:.1f}%</b></span>')

    # ---------- 網格
    mdir = _first([batch / f"{s}_{m}" / f"map_{k}" for s, _, _ in SEASONS for m in ("drop", "keep") for k in ("cv", "temporal", "loso")])
    mp = map_flow(mdir) if mdir else {}
    spacing = ""
    if mdir and (mdir / "period_mean_by_pixel.csv").exists():
        try:
            import csv

            with open(mdir / "period_mean_by_pixel.csv", encoding="utf-8") as fh:
                r = list(csv.DictReader(fh))
            lons = sorted({round(float(x[d.get("lon_col", "Lon")]), 6) for x in r})
            lats = sorted({round(float(x[d.get("lat_col", "Lat")]), 6) for x in r})
            import statistics

            dl = statistics.median([b - a for a, b in zip(lons, lons[1:])]) if len(lons) > 1 else None
            dt = statistics.median([b - a for a, b in zip(lats, lats[1:])]) if len(lats) > 1 else None
            if dl and dt:
                spacing = f"網格間距約 {dl:.3f}° × {dt:.3f}°（經 × 緯）"
        except Exception:
            pass

    # ---------- 前處理與建模流程
    tr = cfg.get("training", {})
    op = cfg.get("optuna", {})
    keep_txt = "drop：任一特徵缺值或 target 缺值就剔除；keep：所有特徵允許缺值，只剔除 target 缺值（XGBoost 學習缺值分岔方向）"
    steps = [
        ("all", "載入測站資料", f"讀取 <code>{html.escape(str(cfg.get('paths', {}).get('data_dir', '')))}</code> 的月檔 parquet，依季節（春 03–05、夏 06–08）挑選月份，"
                               "再依 monitordate 二次確認月份。目標變數為 NO2_gnd（ppb），資料為各測站 8–15 時逐時值。"),
        ("all", "時間欄位與週期編碼", "以 monitordate + Hr 組成時間戳。"
         + "；".join(f"{c['name']}（來源 {c.get('source', c['name'])}）→ sin / cos，週期 {'365/366（依年份）' if str(c.get('period')) == 'auto' else c.get('period')}" for c in cyc)
         + f"。原始 {', '.join(sorted(drop_raw))} 不直接進模型。最終模型輸入 {len(model_feats)} 個特徵。"),
        *([("all", "衍生特徵與特徵篩選",
            (f"依 <code>configs/features.yaml</code>（版本 {html.escape(reg_ver)}）新增 {len(derived)} 個衍生特徵："
             + "；".join(f"<b>{html.escape((dgroups.get(g) or {}).get('label', g))}</b> {html.escape('、'.join(x for x in derived if (dfeat.get(x) or {}).get('group') == g))}"
                        for g in dict.fromkeys((dfeat.get(x) or {}).get("group", "") for x in derived))
             + "。測站資料與全台網格用同一份程式計算；衍生特徵允許缺值、不參與缺值剔除。" if derived else "")
            + (f"依 SHAP 篩選剃除（讀入但不進模型）：{html.escape('、'.join(sorted(excluded)))}。" if excluded else ""))]
          if (derived or excluded) else []),
        ("train", "資料切分（只用在訓練與評估）", f"<b>80/20 Temporal</b>：依時間戳排序，前 {float(cfg.get('split', {}).get('train_fraction', 0.8)) * 100:.0f}% 時段為 Train、其餘為 Test（同一小時的所有測站同側；切分在缺值處理之前）。"
         f"<b>LOSO</b>：留出測站 {html.escape(', '.join(map(str, (lcfg.get('losocv') or {}).get('stations', []))) or '—')} 各一折，其餘測站為 Train。"),
        ("drop", "缺值處理（只作用在 Train）", keep_txt + "。Test、留出測站、全台網格一律<b>不過濾</b>，含缺值的列照樣預測；只有 target 缺值的列在計算指標時排除。"),
        ("opt_fit", "超參數搜尋（Optuna）", f"在缺值處理後的 Train 時間尾端切 {float(op.get('tuning_val_fraction', 0.2)) * 100:.0f}% 當 tuning-validation，"
         f"TPE sampler + MedianPruner，{op.get('n_trials', '—')} trials，最小化 val RMSE；n_estimators 由 early stopping（{op.get('early_stopping_rounds', '—')} 輪）決定。LOSO 沿用同組 Temporal 的最佳參數。"),
        ("fit", "模型訓練（XGBoost）", f"objective = {html.escape(str(cfg.get('model', {}).get('objective', '')))}，tree_method = {html.escape(str(cfg.get('model', {}).get('tree_method', '')))}，seed = {cfg.get('project', {}).get('seed')}。"
         f"Temporal：early stopping = {tr.get('early_stopping_rounds')}（validation = Train 時間尾端 {float(tr.get('val_fraction', 0.1)) * 100:.0f}%）；"
         + (lambda es: f"LOSO：early stopping = {es}" + ("（無 validation，每折訓練滿 n_estimators）。" if str(es) == "0" else "。"))(
             (lcfg.get('training') or {}).get('early_stopping_rounds', '—'))),
        ("test", "評估", "Temporal：最終模型（80% Train）對 Test 逐時預測；LOSO：OOF（只用沒看過該站的模型）與 Ensemble（各 fold 平均）。"
         "另以「每個測站 × 每個小時，期間內每一天同一小時取平均」計算 Hourly Mean 指標。"),
        ("grid", "全台網格預測", f"讀取 <code>{html.escape(str(cfg.get('paths', {}).get('grid_nc_dir', '')))}</code> 的月檔 nc（day × hour × lat × lon），"
         "每個月整塊讀入記憶體後逐日預測 8–15 時；先在測站所在 pixel 比對 nc 與測站特徵以自動對齊 hour / day；以縣市界線裁切至台灣陸地；網格特徵缺值不過濾。"
         "期間平均 = 每個 pixel 所有時間點平均；逐時圖 = 每個 pixel 每天同一小時平均。Temporal 用 80% Train 的最終模型，LOSO 用各 fold Ensemble。"),
    ]
    if is_cv:
        k = (cfg.get("cv") or {}).get("n_folds", 5)
        lop = lcfg.get("optuna") or {}
        filt = (cfg.get("evaluation") or {}).get("filter_test_like_training", True)
        cvmap = {
            "train": ("資料切分（只用在訓練與評估）",
                      f"<b>Temporal {k}-Fold CV</b>：依日期排序後均分成 {k} 段連續區間，每段輪流當 Test（同一天的所有測站、所有小時同一折；切分在缺值處理之前）。"
                      f"<b>LOSO</b>：留出測站 {html.escape(', '.join(map(str, (lcfg.get('losocv') or {}).get('stations', []))) or '—')} 各一折，其餘測站為 Train。"),
            "drop": ("缺值處理", keep_txt + ("。drop 組的 Test（CV 每折 Test、LOSO 留出測站）<b>比照訓練集規則</b>剔除特徵缺值的列，兩種實驗評估口徑一致"
                                           if filt else "。Test 不過濾，含缺值的列照樣預測")
                     + "；全台網格一律<b>不過濾</b>；target 缺值的列只在計算指標時排除。"),
            "opt_fit": ("超參數搜尋（Optuna，兩種實驗各自調參）",
                        f"兩者都沒有 validation set / early stopping，樹數直接列入搜尋空間；TPE + MedianPruner（以折為剪枝單位）。"
                        f"<b>CV</b>：目標 = 同一組 {k} 折的 pooled OOF RMSE，{op.get('n_trials', '—')} trials。"
                        f"<b>LOSO</b>：排除全部留出測站後，以測站分組 {(lcfg.get('losocv') or {}).get('tuning', {}).get('n_folds', 5)} 折 CV 的 OOF RMSE 為目標，"
                        f"{lop.get('n_trials', '—')} trials；<b>不沿用</b> CV 的超參數。"),
            "fit": ("模型訓練（XGBoost）", f"objective = {html.escape(str(cfg.get('model', {}).get('objective', '')))}，tree_method = {html.escape(str(cfg.get('model', {}).get('tree_method', '')))}，seed = {cfg.get('project', {}).get('seed')}。"
                    f"CV：每折一個模型產生 OOF，最後以全部可用資料重訓<b>單一最終模型</b>（不做 ensemble）；LOSO：每個留出測站一個 fold 模型產生 OOF（early stopping = 0），再以全部測站重訓<b>單一最終模型</b>供地圖使用（不做 ensemble）。"),
            "test": ("評估", f"CV：{k} 折 OOF 預測合併計算（每筆都由沒看過那段時間的模型預測）；LOSO：OOF（只用沒看過該站的模型，不做 ensemble）。"
                     "另以「每個測站 × 每個小時，期間內每一天同一小時取平均」計算 Hourly Mean 指標。"),
        }
        steps = [(kk, *cvmap[kk]) if kk in cvmap else (kk, t, b) for kk, t, b in steps]
        steps = [(kk, t, b.replace("Temporal 用 80% Train 的最終模型", "CV 用全部資料重訓的單一最終模型")
                  .replace("LOSO 用各 fold Ensemble", "LOSO 用全部測站重訓的單一最終模型")) for kk, t, b in steps]
    step_html = "".join(_step(i, t, b, dot=kk) for i, (kk, t, b) in enumerate(steps, 1))

    # ---------- 實驗矩陣
    exps = experiments()
    mx = "".join(f'<tr><td><span class="mx-id" style="background:{e["color"]}">{e["id"]}</span></td><td>{e["method_label"]}</td>'
                 f'<td>{e["missing_label"]}</td><td>{e["season_label"]}（{e["months"]}）</td></tr>' for e in exps)

    # ---------- 指標
    mape_min = (cfg.get("metrics") or {}).get("mape_min_true", 0.0)
    metrics = [("r", "Pearson 相關係數：預測與觀測的線性相關（只看趨勢，不受偏差與振幅影響）"),
               ("R²", "1 − Σ(ŷ−y)² / Σ(y−ȳ)²：相對於「直接猜平均」的改善比例"),
               ("RMSE", "√mean((ŷ−y)²)，單位 ppb：整體誤差大小，對大誤差懲罰較重"),
               ("MD", "mean(ŷ − y)，單位 ppb：平均偏差，正值 = 高估"),
               ("MAPE", f"100% × mean(|ŷ−y| / y)，只納入 |y| > {mape_min} 的樣本：低濃度時會被放大"),
               ("N", "納入計算的有效樣本數（ŷ、y 皆非缺值）")]
    mt = "".join(f"<tr><td class='fname'>{k}</td><td>{v}</td></tr>" for k, v in metrics)

    return f"""
<section class="exp" id="exp-0" data-id="0" style="--c:#1f2328" hidden>
  <header class="exp-head"><div class="badge" style="background:#1f2328;color:#fff">ⓘ</div><div>
    <h1>方法總覽：輸入特徵與前處理</h1>
    <p>獨立於各組實驗，說明模型使用的資料、特徵、前處理與評估方式。內容依本 batch 實際使用的設定檔（config_used.yaml）產生。</p>
  </div></header>

  <h2 class="block-title">目標變數與資料範圍</h2>
  <div class="card note"><p><b>{html.escape(tg.get('name', 'NO2_gnd'))}</b>：{html.escape(tg.get('description', ''))}，單位 {html.escape(tg.get('unit', 'ppb'))}。
  資料為 2023 年各測站 8–15 時逐時值；特徵取自測站所在網格的對應時間點。</p><div class="pills">{''.join(scope) or '<span class="pill"><em>資料筆數</em><b>需在安裝 pyarrow 的環境產生報告</b></span>'}</div></div>

  <h2 class="block-title">輸入特徵</h2>
  <p class="block-sub">原始特徵 {len(raw)} 個 → 經週期編碼後，實際進入模型的特徵 {len(model_feats)} 個：</p>
  <div class="mchips">{chips}</div>
  {feat_table}
  {'<div class="card note"><div class="eyebrow">資料夾中有、但未作為輸入</div><ul class="unused">' + unused + '</ul></div>' if unused else ''}

  <h2 class="block-title">前處理與建模流程</h2>
  <div class="card flowcard"><ol class="flow">{step_html}</ol></div>

  <h2 class="block-title">實驗設計矩陣</h2>
  <div class="row two"><div class="ftable-wrap"><table class="ftable mx"><thead><tr><th>#</th><th>Exp</th><th>Training set</th><th>Season</th></tr></thead>
  <tbody>{mx}</tbody></table></div>
  <div class="card note"><div class="eyebrow">全台網格</div>
  <p>網格資料：<code>{html.escape(str(cfg.get('paths', {}).get('grid_nc_dir', '')))}</code><br>
  網格大小：{_n(mp.get('grid'))}；裁切至台灣陸地後 {_n(mp.get('n_pixels'))} 個 pixel<br>{spacing}<br>
  預測時段：各季每一天 8–15 時</p></div></div>

  <h2 class="block-title">評估指標定義</h2>
  <div class="ftable-wrap"><table class="ftable mdef"><tbody>{mt}</tbody></table></div>
</section>"""


def build(batch: Path, out: Path, embed: bool) -> Path:
    img = ImageRef(out, embed)
    set_mode(batch)
    exps = experiments()
    sections = [build_overview(batch)]
    for e in exps:
        body, ok = build_section(e, batch, img)
        e["available"] = ok
        sections.append(body)

    tiles = "".join(
        f'<button class="tile" data-id="{e["id"]}" style="background:{e["color"]}" onclick="select({e["id"]})" '
        f'title="{e["method_label"]} · {e["missing_label"]} · {e["season_label"]}"{"" if e["available"] else " disabled"}>{e["id"]}</button>'
        for e in exps)
    opt_rows = [("Exp", "method", METHODS), ("Training set", "missing", MISSING),
                ("Season", "season", [(k, v) for k, v, _ in SEASONS])]
    opts = "".join(
        f'<div class="grp"><div class="lab">{lab.replace(" ", "<br>")}</div><div class="btns">' + "".join(
            f'<button class="opt" data-dim="{dim}" data-val="{k}" onclick="pick(\'{dim}\',\'{k}\')">{v}</button>'
            for k, v in choices) + '</div></div>'
        for lab, dim, choices in opt_rows)
    js_exps = json.dumps([{k: e[k] for k in ("id", "method", "missing", "season", "color", "available")} for e in exps])

    doc = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NO₂ 實驗報告 · {html.escape(batch.name)}</title><style>{CSS}</style></head>
<body>
<nav class="top">
  <button class="ovbtn" data-id="0" onclick="select(0)" title="方法總覽：輸入特徵與前處理"><span>ⓘ</span>方法<br>總覽</button>
  <div class="tiles">{tiles}</div>
  <div class="opts">{opts}</div>
  <div class="now" id="now"></div>
</nav>
<main>{''.join(sections)}</main>
<footer>{html.escape(str(batch))} · 產生時間 {datetime.now():%Y-%m-%d %H:%M}</footer>
<script>{JS.replace('__EXPS__', js_exps)}</script>
</body></html>"""
    out.write_text(doc, encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="把 batch 資料夾的 8 組實驗整理成一份 HTML 報告")
    ap.add_argument("batch", help="run_all_experiments.py 產生的 outputs/batch_<時間> 資料夾")
    ap.add_argument("-o", "--output", help="輸出 HTML 路徑（預設 <batch>/report.html）")
    ap.add_argument("--embed", action="store_true", help="把所有圖片以 base64 內嵌（單一檔案可分享，但檔案較大）")
    args = ap.parse_args()
    batch = Path(args.batch).resolve()
    if not batch.exists():
        sys.exit(f"找不到 batch 資料夾：{batch}")
    out = Path(args.output).resolve() if args.output else batch / "report.html"
    build(batch, out, args.embed)
    size = out.stat().st_size / 1e6
    print(f"已產生報告：{out}（{size:.1f} MB）")


if __name__ == "__main__":
    main()
