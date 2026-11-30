# 台灣地表 NO₂ 濃度預測 Pipeline（XGBoost）

目標變數 `NO2_gnd`（ppb）。測站逐小時資料 → XGBoost → 評估、SHAP、全台地圖。

* **實驗一** `scripts/train_cv.py`：Temporal blocked 5-fold CV（依日期切 5 段連續區間），Optuna 以 5 折 OOF RMSE 選參，
  不做 ensemble、無 validation set；地圖用全部資料重訓的單一最終模型（舊版 80/20：`scripts/train_temporal.py`，保留供舊 batch 使用）
* **實驗二** `scripts/train_losocv.py`：Leave-One-Station-Out CV，LOSO 自己的 Optuna（排除留出測站、以測站分組 CV），評估只用 OOF、不做 ensemble；地圖用全部測站重訓的單一最終模型
* **地圖推論** `scripts/predict_map.py`：單一模型（也支援舊 batch 的多模型 Ensemble），輸出全台期間平均地圖
* **一鍵執行** `run_all_experiments.py`：實驗一 → 實驗二 → 地圖（Windows / Linux / 國網中心通用）

---

## 1. 設計理念：設定與程式碼分離

| 層 | 位置 | 職責 | 什麼時候改 |
|---|---|---|---|
| 設定 | `configs/*.yaml` | 路徑、特徵、超參數、搜尋空間、繪圖參數 | 調整實驗時 **只改這裡**（或用 CLI `--set`） |
| 核心模組 | `src/` | 可重用的邏輯（讀檔、切分、訓練、預測、指標、繪圖） | 新增功能時 |
| 主程式 | `scripts/` | 串接流程，解析 CLI 參數 | 幾乎不用改 |
| 色階 | `color_palette.py` | 20 階 `hex_colors` + `boundaries` | 換色階時 |

設定生效順序（後者覆蓋前者）：

```
configs/base.yaml  →  configs/exp_*.yaml  →  --set key.sub=value  →  具名 CLI 參數（--months 等）
```

每次執行都會把**最終生效的設定**寫到輸出目錄的 `config_used.yaml`，可完整重現。

---

## 2. 目錄架構

```text
mlflow-exp/                      ← 專案根目錄（等同規格書中的 no2-prediction/）
├── README.md
├── run_all_experiments.py       ← Entry point：一鍵執行（任何平台：python run_all_experiments.py）
├── smoke_test.bat               ← Anaconda Prompt 快速測試（建環境 + 安裝 + 小設定跑完全部）
├── color_palette.py             ← 地圖色階（hex_colors, boundaries）
├── requirements.txt
├── configs/
│   ├── base.yaml                ← 共用設定
│   ├── exp_temporal.yaml        ← 實驗一（切分比例、Optuna 搜尋空間、SHAP）
│   ├── exp_losocv.yaml          ← 實驗二（測站、LOSO 調參設定、搜尋空間）
│   └── feature_catalog.yaml     ← 輸入特徵說明（報告「方法總覽」用）
├── src/
│   ├── config.py                ← YAML 讀取／合併／覆寫（通用機制，不需修改）
│   ├── utils.py                 ← logging、JSON、選用的 MLflow 追蹤
│   ├── data/
│   │   ├── preprocessing.py     ← 讀 parquet、月份過濾、sin/cos、missing value 稽核
│   │   ├── grid.py              ← 讀全台網格 nc（逐日）、時間軸自動對齊檢查、陸地裁切
│   │   └── splits.py            ← temporal split、validation、LOSOCV
│   ├── models/
│   │   ├── trainer.py           ← XGBoost 訓練、逐輪指標、Optuna、超參數輸出
│   │   └── predictor.py         ← 模型載入、預測、Ensemble、全台空間推論（邊預測邊累加平均）
│   └── visualization/
│       ├── metrics.py           ← r, R², RMSE, MD, MAPE, N
│       └── plots.py             ← 地圖、density scatter ×2、時間序列、訓練曲線、SHAP
├── scripts/
│   ├── train_temporal.py        ← Entry point：實驗一
│   ├── train_losocv.py          ← Entry point：實驗二
│   ├── predict_map.py           ← Entry point：地圖推論
│   └── build_report.py          ← 把 batch 資料夾整理成 HTML 報告
├── data/raw/...                 ← 既有資料（不變動）
├── outputs/                     ← 所有實驗產出（自動建立）
└── logs/                        ← run_all_experiments.py 的 log
```

---

## 3. 依賴關係圖

```mermaid
flowchart LR
    classDef entry fill:#ffe9b3,stroke:#b07800,stroke-width:2px,color:#000
    classDef cfg fill:#e3f0ff,stroke:#2a6fdb,color:#000
    classDef mod fill:#f4f4f4,stroke:#777,color:#000

    SH[run_all_experiments.py]:::entry
    T[scripts/train_temporal.py]:::entry
    L[scripts/train_losocv.py]:::entry
    P[scripts/predict_map.py]:::entry

    B[configs/base.yaml]:::cfg
    ET[configs/exp_temporal.yaml]:::cfg
    EL[configs/exp_losocv.yaml]:::cfg
    CP[color_palette.py]:::cfg

    C[src/config.py]:::mod
    U[src/utils.py]:::mod
    PRE[src/data/preprocessing.py]:::mod
    GR[src/data/grid.py]:::mod
    SPL[src/data/splits.py]:::mod
    TR[src/models/trainer.py]:::mod
    PD[src/models/predictor.py]:::mod
    ME[src/visualization/metrics.py]:::mod
    PL[src/visualization/plots.py]:::mod

    SH -->|Step 1| T
    SH -->|Step 2: best_params.json| L
    SH -->|Step 3: model.json / models/| P

    T --> C & U & PRE & SPL & TR & PD & ME & PL
    L --> C & U & PRE & SPL & TR & PD & ME & PL
    P --> C & U & PRE & PD & ME & PL

    C -.reads.-> B
    T -.reads.-> ET
    L -.reads.-> EL
    PL -.import.-> CP

    TR --> PD & ME
    PD --> PRE & GR
    GR --> PRE
    SPL --> PRE
    PL --> ME
```

ASCII 版本：

```text
                       ┌──────────────────────────┐
                       │  run_all_experiments.py  │  ★ Entry point
                       └───┬──────────┬───────────┘
            Step 1         │          │ Step 2 (傳入 Step 1 的 best_params.json)
      ┌────────────────────┘          └──────────────────┐
      ▼                                                   ▼
┌──────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
│ scripts/train_temporal.py│   │ scripts/train_losocv.py  │   │ scripts/predict_map.py   │ ◀─ Step 3
│ ★ Entry point（實驗一）    │   │ ★ Entry point（實驗二）    │   │ ★ Entry point（地圖）      │
└──────┬───────────────────┘   └──────┬───────────────────┘   └──────┬───────────────────┘
       │ reads exp_temporal.yaml      │ reads exp_losocv.yaml        │ reads base.yaml
       └──────────────┬───────────────┴──────────────┬───────────────┘
                      ▼                              ▼
              src/config.py ── reads ──▶ configs/base.yaml (+ exp_*.yaml)
                      │
   ┌──────────────────┼────────────────────────────┬───────────────────────────────┐
   ▼                  ▼                            ▼                               ▼
src/data/          src/models/                 src/visualization/              src/utils.py
 preprocessing.py   trainer.py ──▶ predictor.py  metrics.py ◀── plots.py ── import ──▶ color_palette.py
 splits.py ──▶ preprocessing.py   predictor.py ──▶ preprocessing.py
```

---

## 4. 安裝

```bat
REM Anaconda Prompt
conda create -n no2 python=3.11
conda activate no2
cd /d C:\Users\ychuang\Desktop\mlflow-exp
pip install -r requirements.txt
```

（或直接執行 `smoke_test.bat`，會自動完成以上步驟並跑一次小規模測試。）

SHAP 使用 XGBoost 內建 TreeSHAP（`pred_contribs=True`），**不需安裝 `shap` 套件**，數值與 `shap.TreeExplainer` 相同。

### 4.1 資料

| 用途 | 路徑（`configs/base.yaml: paths`） | 備註 |
|---|---|---|
| 測站 × 小時訓練資料 | `data/raw/nc_datas/data_2023/.ml-parquet/YYYYMM.parquet` | 訓練與評估用 |
| **全台網格特徵** | `data/raw/nc_datas/data_2023/Merged/2023/YYYYMM.nc` | 全台地圖用（`paths.grid_nc_dir`） |
| 測站英文名（圖標題） | `.station-parquet/station_meta.parquet` | 缺少則只顯示 siteid |
| 縣市界線 | `data/raw/shape/COUNTY_MOI_1140318.shp` | 畫界線、裁切陸地；純 Python 讀取 |

#### 全台網格地圖的做法（`src/data/grid.py` + `predictor.spatial_means`）

1. 讀 `Merged/2023/YYYYMM.nc`（維度 `day × hour × lat × lon`，變數名稱 = 訓練特徵名稱）。
   名稱不同時用 `grid.var_map` 對應；`Hr`、`MM`、`day`、`Lon`、`Lat` 若不是 nc 變數則由座標與檔名產生。
2. **自動對齊檢查**：在每個測站所在的 pixel，比對 nc 與 `.ml-parquet` 的特徵值，自動判斷 hour 是「座標值」還是
   「索引 + 偏移」（例如索引 0–7 = 8–15 時）、day 是否從 0 起算，並在 log 印出每個特徵的吻合率。
   吻合率低於 `grid.min_match_rate`（預設 80%）會警告：代表網格特徵和訓練資料定義不一致，地圖不可信。
   也可用 `grid.time_mapping` 手動指定。
3. 以縣市界線只保留台灣陸地 pixel（`grid.clip_to_shapefile`）。
4. **逐日**讀取、只預測訓練資料中出現的小時（8–15 時），預測後立即累加到「pixel 期間平均」與「pixel × 小時平均」，
   不保留所有逐時預測 → 記憶體用量固定，全台 × 多個月也可在本機或國網中心執行。
5. 不過濾 NaN：pixel 特徵缺值照樣送入 XGBoost。

找不到網格 nc 時會退回「測站模式」（以測站點位著色，log 警告、圖標題標 `[station mode]`）。

### 4.2 色階

* **地圖**：預設連續色階 `Spectral_r`（`color_palette.mode: continuous`），範圍 0 ~ vmax，超過 vmax 以最深色 + 箭頭顯示，刻度自動。
  `vmax: auto` 取同一組圖數值的 P99；同一組圖（8 張逐時圖 + 總覽）共用同一色階。
  要固定範圍（跨實驗比較）：`--set color_palette.vmax=10 --set color_palette.tick_step=2`。
  要改用 `color_palette.py` 的 20 階分段色：`--set color_palette.mode=discrete`（boundaries 0~1 × vmax）。
* **Density scatter**：`Spectral_r`；局部密度 = ln(該點所在 2D 格子內的點數)（`plots.density.bins: 100`），孤立點 = 0。
* 指標方塊：圓角白底灰框，r / R² / RMSE / MD 取 3 位小數、MAPE 為 %、N 為整數。

---

## 5. 使用方式

### 5.0 Windows 快速測試（Anaconda Prompt）

```bat
cd /d C:\Users\ychuang\Desktop\mlflow-exp
smoke_test.bat
```

會建立 conda 環境 `no2`（已存在就沿用），安裝 `requirements.txt`，再以 `run_all_experiments.py --optuna-trials 5`
依序跑完 實驗一 → 實驗二 → 地圖推論。結果在 `outputs\smoke\`，log 在 `logs\run_<時間>.log`（pip 安裝紀錄在 `logs\pip_install.log`）。

### 5.1 批次執行全部實驗：`run_all_experiments.py`

預設執行 **8 組實驗** = 季節 2 × 缺值處理 2 × 方法 2，並用每組的最終模型對全台網格 × 該季時間範圍做預測：

| 維度 | 選項 | 說明 |
|---|---|---|
| 季節 `--seasons` | `spring`（03-05）、`summer`（06-08） | 也可自訂 `name=MM-MM` |
| 缺值處理 `--missing` | `drop`、`keep` | drop：任一特徵缺值就剔除（train 與 test 同一規則）；keep：所有特徵允許缺值，只剔除 target 缺值 |
| 方法 `--methods` | `cv`、`loso` | cv：temporal blocked 5-fold CV + Optuna；loso：Leave-One-Station-Out + 自己的 Optuna |

每個「季節 × 缺值處理」依序執行（兩種方法**各自調參、互不共用超參數**）：
1. **cv**：依日期切 5 段連續區間 → Optuna（目標 = 5 折 pooled OOF RMSE，樹數一起搜尋）→ 5 折 OOF 評估
   → 全部可用資料 + 最佳參數重訓單一最終模型（不做 ensemble）→ SHAP、density scatter
2. **loso**：Optuna（排除全部留出測站，其餘測站分 5 組做分站 CV）→ 每個留出測站訓練一個 fold 模型 → OOF 評估、時間序列圖
   → 全部測站 + LOSO 超參數重訓單一最終模型（不做 ensemble）
3. **全台地圖**：cv、loso 的最終模型各自預測該季每一天 8–15 時 → 期間平均地圖 + 8 張逐時地圖

```bash
python run_all_experiments.py                                  # 全部 8 組
python run_all_experiments.py --seasons spring                 # 只跑春季 4 組
python run_all_experiments.py --missing keep --methods cv
python run_all_experiments.py --optuna-trials 5                # 快速測試
python run_all_experiments.py --resume outputs/batch_20261123_040000   # 中斷後續跑，已完成的步驟自動略過
```

其他參數：`--optuna-trials`（cv 與 loso 各自的 trial 數，預設 50）、`--cv-folds`（預設 5）、`--loso-early-stopping`（LOSO，預設 0 = 無 validation set）、
`--stations`（預設 15,31,42,53 = 松山、忠明、嘉義、楠梓）、
`--output-root`、`--extra "..."`（附加到兩個訓練腳本）、`--stop-on-error`（預設失敗時記錄並繼續下一組）。

輸出：

```text
outputs/batch_<時間>/
├── spring_drop/ spring_keep/ summer_drop/ summer_keep/
│   ├── cv/             實驗一：OOF 預測、各折指標、最終模型、density scatter、SHAP、Optuna 報告
│   ├── loso/           實驗二：fold 模型、各站時間序列、指標、Optuna 報告
│   ├── map_cv/         cv 最終模型的全台期間平均 + 逐時地圖
│   └── map_loso/       loso 最終模型的全台期間平均 + 逐時地圖
├── batch_summary.csv   8 組實驗的評估指標總表（cv OOF / hourly mean；loso OOF）
└── run_all.log         完整 log
```

缺值處理也可單獨用在任一腳本：`--set training.keep_missing_features=true`（或 `[no2, ozone]` 只允許部分特徵缺值）。

### 5.2 實驗一：`scripts/train_cv.py`（Temporal blocked 5-fold CV）

```bash
python scripts/train_cv.py --months 06-08 --optuna-trials 50 --skip-maps
python scripts/train_cv.py --months 03-05 --params path/to/best_params.json   # 不調參，指定超參數
```

* **切分**：依日期排序後均分成 `cv.n_folds`（預設 5）段連續區間，每段輪流當 test；同一天的所有測站、所有小時一定在同一折。切分在缺值處理之前，各折時段固定。
* **缺值**：以 `training.keep_missing_features` 對全部資料判定一次；`evaluation.filter_test_like_training: true`（預設）時，每折的 test 也用同一條規則（drop 組剔除特徵缺值的列）。
* **調參**：`configs/exp_cv.yaml` 的 `optuna`；目標 = 同一組 5 折的 pooled OOF RMSE；沒有 validation / early stopping，`n_estimators` 列入搜尋空間。調參與評估用同一組折，CV 分數略偏樂觀。
* **評估**：以最佳超參數重跑 5 折，每折模型只預測自己沒看過的那段時間；5 折 OOF 合併計算主要指標（`run_summary.json` 的 `metrics.cv_oof`），各折指標在 `reports/folds.csv`。
* **最終模型**：全部可用資料 + 最佳超參數重訓**一個**模型（`model/model.json`），用於 SHAP 與全台地圖；它沒有 hold-out，不拿來算評估指標。

### 5.2b 舊版實驗一：`scripts/train_temporal.py`（80/20，保留供舊 batch 使用）

```bash
# Optuna 50 trials + early stopping 50
python scripts/train_temporal.py --months 03-05 --optuna-trials 50 --early-stopping-rounds 50

# 用上次 Optuna 的最佳參數、不切 validation（完整 80% 訓練）
python scripts/train_temporal.py --months 03-05 --params latest --early-stopping-rounds 0

# 臨時改任意設定
python scripts/train_temporal.py --months 11-02 --set split.train_fraction=0.7 --set model.max_depth=8
```

| 參數 | 說明 |
|---|---|
| `--months` | `03-05`、`11-02`（跨年）、`3,4,7`、`all` |
| `--optuna-trials N` | `0` = 不調參。調參只用訓練集（尾端 20% 當 tuning-val），**test set 不參與** |
| `--params latest\|<path>` | `latest` = `outputs/temporal/best_params_latest.json`；也可給 `.json` 或 `hyperparameters.csv` |
| `--early-stopping-rounds N` | `0` = 不切 validation；`>0` = 從訓練集**時間尾端**切 `training.val_fraction` 做 early stopping |
| `--output-dir` | 預設 `outputs/temporal/<時間>_<月份>/` |
| `--set key=value` | 覆寫任何 YAML 設定，可重複 |
| `--skip-shap` / `--skip-maps` | 略過耗時步驟 |
| `--config` / `--base` | 換用其他 YAML |

超參數優先順序：`configs` 的 `model:` → `--params` 檔案 → Optuna 結果。

### 5.3 實驗二：`scripts/train_losocv.py`

```bash
python scripts/train_losocv.py --months 03-05 --stations 15,31,42,53 \
    --params-path latest --model-dir outputs/losocv/models --early-stopping-rounds 0
```

| 參數 | 說明 |
|---|---|
| `--stations` | 逗號分隔的 siteid；N 個測站 = N 折 = N 個模型 |
| `--params-path` | 實驗一的 `best_params.json` / `latest` / `hyperparameters.csv` |
| `--model-dir` | 各折模型存放處（`fold_<siteid>/model.json`），預設 `<output-dir>/models` |
| `--months`、`--early-stopping-rounds`、`--output-dir`、`--set` | 同實驗一 |

### 5.4 地圖推論：`scripts/predict_map.py`

```bash
python scripts/predict_map.py --model-path outputs/temporal/<run>/model/model.json --months 03-05
python scripts/predict_map.py --model-path outputs/losocv/<run>/models --months 03-05 --hourly-maps
```

| 參數 | 說明 |
|---|---|
| `--model-path` | 單一 `model.json`，或資料夾（遞迴找所有 `model.json` → 取平均） |
| `--months` | 推論期間 |
| `--hourly-maps` | 另外輸出逐時平均地圖（每個小時一張；資料為 8–15 時 → 8 張） |
| `--output-dir`、`--set`、`--base`、`--config` | 同上 |

### 5.5 實驗報告：`scripts/build_report.py`

把 `run_all_experiments.py` 產生的 batch 資料夾整理成一份 HTML 報告（8 組實驗）：

```bash
python scripts/build_report.py outputs/batch_20261123_040000            # → outputs/batch_.../report.html
python scripts/build_report.py outputs/batch_20261123_040000 --embed    # 圖片內嵌成單一檔案（可直接寄送，較大）
```

* 頂端固定導覽列：8 個色塊 = 8 組實驗（1–4 = 實驗一：新 batch 為 Temporal 5-Fold CV、舊 batch 為 80/20 Temporal，5–8 = LOSO；各列依序為
  With Missing·Spring、With Missing·Summer、Without Missing·Spring、Without Missing·Summer）。
  點色塊後，下方對應的 Exp / Training set / Season 按鈕會變成同一顏色；也可直接點設定按鈕切換。
* 每組：全台該季期間平均預測地圖 + 右側 Optuna 最佳超參數表（含搜尋範圍、trial 數、best val RMSE）、該季逐時地圖總覽。
* Temporal 另有：最終模型對全部訓練集（缺值處理後的 fit + validation）與 test set 的 density scatter（兩張共用座標範圍；舊 batch 沒有時會載入模型自動補畫，需 xgboost / pyarrow），以及 8 張逐時 scatter（test 期間 08–15 時各一張，共用座標範圍）；LOSO 另有每個留出測站的時間序列
  （station left out；舊 batch 可切換 ensemble）。舊的 batch 沒有逐時 scatter 時，會自動從 `reports/test_predictions.csv` 補畫。
* Data Flow：載入 → 切分 → 訓練集缺值處理 → Optuna → 最終訓練（fit / validation）→ test → 全台地圖，每一步的資料筆數；
  LOSO 另列各折資料量。新版從 `run_summary.json` 的 `data_flow` 讀取，舊版自動從 log 解析。
* **方法總覽**（導覽列最左邊「ⓘ 方法總覽」，獨立於 8 組實驗）：目標變數與資料範圍、輸入特徵表（來源、說明、單位、解析度、進入模型方式、各季缺值比例與 P5–P95 範圍）、前處理與建模流程、實驗設計矩陣、全台網格、評估指標定義。特徵說明寫在 `configs/feature_catalog.yaml`，標「＊待確認」的單位請確認後修改；數值範圍需要 pyarrow，結果快取在 `<batch>/overview_stats.json`。
* 切換實驗時保留目前的捲動位置；點圖片可放大；網址列 `#exp=6` 可直接開啟第 6 組（`#exp=0` = 方法總覽）。

---

### 5.6 雜訊底線與設定比較：`scripts/noise_floor.py`、`scripts/compare_loso.py`

不重跑 batch，只拿其中一組實驗當參考，量測「什麼都不改、只換 seed」時 RMSE 的波動，作為之後比較設定的門檻。

```bat
:: 80/20 temporal 的雜訊底線（換 10 個 XGBoost seed + test 的測站/日 bootstrap）
python scripts\noise_floor.py outputs\batch_20261124_123043 --group summer_drop

:: LOSO A/B：參考實驗的超參數 vs base.yaml 預設（同一組 seed 配對、日 block 配對 bootstrap）
python scripts\compare_loso.py outputs\batch_20261124_123043 --group summer_drop
:: 自訂比較臂（第一個為基準）；來源 run / base / 超參數檔，可用 + 覆寫
python scripts\compare_loso.py outputs\batch_... --arm "沿用 Optuna=run" --arm "Optuna 但 300 棵=run+n_estimators=300"
```

輸出 `outputs/noise_floor/…/report.html`、`outputs/compare/…/report.html`。判定規則：|ΔRMSE| 超過雜訊門檻（A/A P95 與 2 sd 取大）、
日 block 配對 95% CI 不含 0、各留出測站方向一致，三者都成立才算真的不同。LOSO 主指標為 OOF RMSE。

### 5.7 衍生特徵：`configs/features.yaml` + `scripts/build_features.py`

衍生特徵只在 `src/features/derived.py` 實作一次；測站資料（`load_dataset`）與全台網格（`GridReader`）呼叫同一個函式，
兩邊算法必定一致。定義、群組與參數（例如 2023 國定假日、補班日）在 `configs/features.yaml`，版本雜湊會存進模型 meta。

| 群組 | 特徵 |
|---|---|
| `calendar` | `dow_sin`、`dow_cos`、`is_offday`（週末 / 國定假日 = 1，補班週六 = 0） |
| `met_derived` | `wind_speed`、`ventilation`（PBLH × 風速）、`inv_pblh`、`no2_per_pblh`、`pblh_runmean`、`ws_runmean`（08 時到當下的平均） |
| `sat_gap` | `no2_missing`、`no2_daymean`、`no2_prev1d`、`no2_mean3d`、`no2_filled`（原值 → 當天平均 → 前一天平均） |

```bat
:: 檢查與快速初篩：基本統計、和現有模型 OOF 殘差的關聯（ε²）、網格一致性與外插範圍
python scripts\build_features.py --months 06-08 --residuals outputs\batch_<ts>\summer_drop\loso outputs\batch_<ts>\summer_drop\cv

:: 用在實驗（預設 data.derived_features: [] = 基準）
python run_all_experiments.py --extra "--set data.derived_features=[calendar,met_derived]"
```

* 衍生特徵**允許缺值**，缺值稽核只看原始特徵 → 加入任何衍生特徵都不改變訓練 / 評估的資料列，可做成對比較。
* 只能用全台網格上也有的輸入；不可用 target 或測站專屬資訊。
* 新增特徵：在 `features.yaml` 登記，並在 `derived.py` 的 `IMPL` 加一個函式。

### 5.8 特徵篩選：`scripts/feature_selection.py`

全部候選特徵（衍生 14 個 + 土地利用 7 層）一起訓練，以 SHAP 排序、逐步剃除並驗證：

```bat
python scripts\feature_selection.py outputs\batch_20261126_084355                      :: 預設 spring_drop、summer_drop，3 次重複
python scripts\feature_selection.py outputs\batch_... --groups summer_drop,summer_keep --seeds 2
```

* 資料：各組 LOSO 設定，**排除 4 個 LOSO 留出站**（保留作最終確認）；其餘測站以測站分組 5 折 CV × 重複 3 次
* 超參數固定為各組 LOSO 的 Optuna 結果；baseline / full / 每個剃除步驟用同一組分組與 seed 成對比較
* 規則：sin/cos 成對；先依 SHAP share 逐級剃除（< 0.25% → 0.5% → 1%），再把高度相關（|ρ| ≥ 0.9）的冗餘特徵**逐一**試剃；
  每一步相對 full 的 RMSE 變差不超過「只換分組 / seed 的 sd」才採用
* 結果以 `data.derived_features` + `data.exclude_features`（不進模型但仍讀入）套用，報告附上完整指令
* 土地利用新增第 0–6 層（森林、建成區、水體、農業、混合、草地比例與森林邊緣密度）；第 7–11 層內容與名稱對不上，不使用

### 5.9 兩個 batch 逐項比較：`scripts/compare_batches.py`

```bat
python scripts\compare_batches.py outputs\batch_20261126_084355 outputs\batch_<新> --labels 原設定,新特徵
```

* 設定差異（config_used.yaml 逐鍵、模型特徵清單、最佳超參數）
* 每組 × 方法：兩邊 OOF 預測以 (測站, 日期, 小時) 對齊成對比較；ΔRMSE 與日 block 配對 bootstrap 95% CI；改善站數
* LOSO 逐站（4 個留出站從沒參與特徵篩選，是採用與否最重要的依據）
* 全台期間平均地圖並排 + 差異圖（B − A），檢查新特徵是否在地圖上造成格子狀等假紋理
* 輸出 `<新 batch>/compare_vs_<舊 batch>/report.html`、`summary.csv`、`station_deltas.csv`

### 5.10 報告匯出 PDF：`scripts/export_pdf.py`

```bat
python scripts\export_pdf.py outputs\batch_20261126_084355\report.html            :: A4 橫式（預設）
python scripts\export_pdf.py outputs\...\report.html --portrait -o 報告.pdf
```

* 適用所有報告（實驗報告、compare_batches、feature_selection、build_features、noise_floor、compare_loso）
* 實驗報告會展開全部 8 組與方法總覽，每組從新的一頁開始；整份依頁寬等比例縮放，版面與螢幕相同
* 圖片、圖卡、表格列、流程步驟不跨頁切開；單張圖最高一頁、時間序列一頁兩張
* 用 Playwright（若有安裝）或電腦上的 Microsoft Edge / Google Chrome 無頭列印，不需另外安裝

### 5.11 MLflow：比較多個實驗的設定與結果

```bat
:: 視窗 1：啟動本機 server（保持開著）
conda activate no2
cd /d C:\Users\ychuang\Desktop\mlflow-exp
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000

:: 視窗 2：把 batch 記錄進去（舊 batch 也可補記，可重複執行）
python scripts\mlflow_log.py outputs\batch_20261126_084355 --note "原設定（21 個原始特徵）"
python scripts\mlflow_log.py outputs\batch_20261130_103440 --note "SHAP 篩選：+13 衍生、-4 原始"
:: 之後跑新 batch 時直接記錄
python run_all_experiments.py --mlflow --note "這次改了什麼"
```

瀏覽器開 http://127.0.0.1:5000 → experiment `no2-prediction`。一個 batch = 一個 parent run，8 組實驗是它底下的 child run。
* params：季節、缺值處理、方法、特徵清單 / 數量、衍生與剃除特徵、seed、Optuna trials、最佳超參數 `hp.*`
* metrics：`cv_oof_*`、`cv_hourly_mean_*`、`cv_fold*_RMSE`、`cv_oof_RMSE_hNN`；LOSO `oof_*`、`stNN_RMSE / r / MD`
* tags：`batch`、`group`、`season`、`missing`、`method`、`feature_set`（特徵清單雜湊）
* 檔案：設定、run_summary、最佳超參數、最終模型、主要報表與圖、全台地圖

## 6. 輸出內容

```text
outputs/temporal/<run>/
├── model/model.json, model_meta.json          ← 模型 + 特徵規格（推論時自動重建 sin/cos）
├── best_params.json                           ← 本次使用的超參數（Step 2 讀這個）
├── figures/
│   ├── density_scatter_test_over_period.png               ← 原始樣本點
│   ├── density_scatter_test_hourly_mean_over_period.png   ← Hourly Mean（每天同一小時的平均）
│   ├── training_curves.png                    ← r/R²/RMSE/MD/MAPE vs. boosting round
│   ├── shap_importance.png, shap_summary.png
│   └── maps/map_01_08LT.png … map_08_15LT.png, maps_overview.png
├── reports/
│   ├── hyperparameters.csv, hyperparameters_explained.md
│   ├── optuna_report.md, optuna_trials.csv, optuna_history.png   （有跑 Optuna 時）
│   ├── metrics_summary.csv, learning_curves.csv, test_predictions.csv
│   └── shap_feature_importance.csv, shap_values_test_sample.csv.gz
├── data_audit/                                ← missing value 稽核（見 §7.1）
├── run_summary.json, config_used.yaml, train_temporal.log

outputs/losocv/<run>/
├── models/fold_<siteid>/model.json                         ← 各折模型（只用於 OOF 評估）
├── model/model.json                                        ← 全部測站重訓的單一最終模型（全台地圖用）
├── best_params.json, reports/optuna_report.md               ← LOSO 自己的調參結果
├── figures/timeseries/oof/timeseries_station_<id>.png      ← GT 黑 / Model 紅
├── figures/training_curves/training_curves_fold_<id>.png
├── figures/density_scatter_all_stations_oof.png
└── reports/station_metrics.csv, test_predictions.csv, folds.csv, data_audit/

outputs/maps/<run>/map_period_mean.png（左上角為測站點位指標）, period_mean_by_pixel.csv, map_summary.json
```

---

## 7. 方法細節與設計決策

### 7.1 Missing value

* **訓練（含 validation、Optuna 的 tuning 資料）**：任一模型輸入特徵為 NaN → 剔除；target 為 NaN → 剔除（分開統計）。
* **稽核**：終端機與 log 會印出總筆數／剔除筆數、各 feature 的 NaN 數、「只因該 feature 缺值而被剔除」的筆數、
  每列缺值數分佈、最常見缺值組合、依月份與測站的分佈。`data_audit/` 另存
  `filtered_rows_<tag>.csv`（**每一筆**被剔除的資料：測站、日期、小時、原因、缺哪些 feature）、
  `missing_by_feature_*.csv`、`missing_by_station_*.csv`、`missing_value_report_*.json`。
* **評估用的 test（CV 每折 test、LOSO 留出測站）**：`evaluation.filter_test_like_training: true`（預設）時**比照訓練集規則**——
  drop 組剔除特徵缺值的列、keep 組不剔除；設為 `false` 則不過濾。target 為 NaN 的列只在算指標時排除。
* **網格 / 地圖預測**：一律**不過濾**，NaN 直接交給 XGBoost 的 default direction。`test_predictions.csv` 有 `n_missing_features` 欄可追查。

### 7.2 時間特徵

`Hr` → `Hr_sin/cos`（週期 24）；`DOY` 由 `monitordate` 計算 → `DOY_sin/cos`（週期依年份 365/366）。
原始 `Hr`、`MM`、`day` 預設不進模型（資訊已由 sin/cos 涵蓋），可在 `data.drop_raw_cyclic` 調整。

### 7.3 切分

* Temporal blocked K-fold 以**日期**為單位切成連續區間，同一天的所有測站、所有小時必在同一折。
* LOSO 調參用的分站 CV 先排除全部留出測站，再把其餘測站固定 seed 隨機分成 `losocv.tuning.n_folds` 組。
* （舊版）80/20 Temporal split 以**唯一時間戳**計算切點，同一小時的所有測站必在同一側。
* Validation 永遠來自訓練集的時間尾端，test 不參與 early stopping 與調參。

### 7.4 LOSOCV：只用 OOF，不做 Ensemble

每個留出測站 s 只用「沒看過 s」的那個 fold 模型預測（OOF），這是嚴格的未見測站泛化能力。
舊版曾把 K 個 fold 模型平均（ensemble），但其他 K−1 個模型訓練時看過 s，分數會偏樂觀，已移除。
全台地圖改用「全部測站 + LOSO 超參數」重訓的單一最終模型（`loso/model/model.json`）；它看過所有測站，不拿來算評估指標。

### 7.5 兩種 Density Scatter 與逐時地圖的聚合方式

資料中的小時只有 **8–15 時**。

* **Over Period（原始樣本點）**：test set 每一筆 target 非 NaN 的小時資料各為一點。
* **Hourly Mean（Over Period）**＝**每一天同一個小時的濃度平均**：先剔除 target NaN，
  對每個小時 h，把 test 期間內每一天 h 時的 GT 與預測各自取平均。
  預設分測站計算（每點 = 測站 × 小時，最多 測站數 × 8 點）；
  `--set evaluation.hourly_mean_by_station=false` 則所有測站合併（共 8 點）。
* **8 張空間分佈圖**：每個小時一張（08、09 … 15 LT），每張 = 每個 pixel 在整段期間每一天該小時預測值的平均。
  小時清單預設取資料中實際存在的小時，可用 `plots.map.hours: [8, 9, 10]` 指定。

### 7.6 指標

定義見 `src/visualization/metrics.py`。MD = mean(Model − GT)，正值代表高估。
MAPE 只納入 `|GT| > metrics.mape_min_true` 的樣本（預設 0，即排除 GT = 0）；
低濃度時段（< 1–2 ppb）會讓 MAPE 爆大，建議視需要設 `--set metrics.mape_min_true=1.0`。

### 7.7 MLflow（選用）

`configs/base.yaml` 設 `tracking.mlflow: true` 即會把參數、指標與整個輸出目錄記錄到既有的 `mlflow.db`。
