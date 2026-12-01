# eeg-bench

English: [README.md](README.md)

eeg-bench 是一套 EEG 實驗 pipeline，給需要比較同一個分析的許多變化版本（特徵、正規化、平滑、模型）的人用。每一層都能透過 YAML spec 換掉；兩次 run 的數字能不能並排比較，由程式依兩者共有的 spec 欄位判斷，不靠人記得。

![dashboard 的 run 列表，內容是五筆 demo 紀錄](docs/images/dashboard-runs.png)

## 為什麼要做

我寫它是為了取代自己先前的研究程式碼，那是一批沒有公開、用在 SEED 資料集上的 EEG 實驗腳本。時間一久，同一個實驗在這些腳本裡的各個副本彼此對不起來：45 個 fold 的跨 session 切分被複製貼上到 32 支腳本；同一個 Kalman 平滑器出現在 18 個檔案裡，流通中的 alpha 有兩種；random forest 的設定散在 25 處，樹的數量有四種；11 支腳本對「calibration trial 要不要排除」各有不同做法。兩支聲稱量同一個設定的腳本印出了兩個不同的數字。

eeg-bench 把這些不一致各自變成一個 spec 欄位，或一則回報的錯誤：

- 一次 run 完全由 spec 與它讀到的資料決定，所有設定都寫在 spec 裡。
- spec 的每個欄位都屬於三個比較層級之一。兩次 run 只要 tier 1 欄位（資料集、protocol、task、統計規則、實際讀到的資料）不同，就回報為不可比較，不會並排列在同一張表。
- 載入資料之前，plan 步驟會把整份 spec 對照資料集檢查一次，先擋下已經看得出來的錯誤：某個 fold 沒有測試資料、有狀態的步驟會在訓練 trial 之前先看到測試 trial、特徵步驟與 montage 留下的通道對不上。
- 結果存成帶內容雜湊、不會被覆寫的紀錄，任何數字都能追回產生它的 spec、資料清單與套件版本。

## 安裝

需要 Python 3.11 以上。用 [uv](https://docs.astral.sh/uv/)：

```
git clone https://github.com/Camel031/eeg-bench.git
cd eeg-bench
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows：.venv\Scripts\activate
uv pip install -e ".[dev]"
```

以下指令都假設虛擬環境已啟用，`eegbench` 已在 PATH 上。

在任何虛擬環境裡用 `pip install -e ".[dev]"` 也可以。核心相依套件是 numpy、scipy、scikit-learn 與 PyYAML。兩個神經網路 estimator（`eegnet`、`dgcnn`）需要選用的 `torch` extra：`pip install -e ".[torch]"`；只有 spec 指定這兩個模型時才會 import torch。

## 第一次執行（不需要 EEG 資料）

`synthetic` adapter 會產生效應量、漂移與受試者結構都已知的合成資料，整條 pipeline 可以在筆電上跑完。`specs/presets/demo_*.yaml` 這幾個 preset 的資料集、protocol、task 與種子都相同，只差在特徵處理或模型。每次 run 約十秒。

```
eegbench run specs/presets/demo_rf_causal_chain.yaml --results-dir runs
eegbench run specs/presets/demo_lda.yaml --results-dir runs
eegbench run specs/presets/demo_other_recordings.yaml --results-dir runs
eegbench compare runs/*.json
eegbench dashboard runs --out runs/dashboard.html
```

`compare` 會把前兩筆紀錄放進同一組，列出兩者差在哪些欄位，並給出差值的受試者 bootstrap 配對信賴區間。第三個 preset 讀的是另一組合成資料，所以自成一組；跨組的每一對都會印出 `not comparable:` 與原因（`data.manifest` 與 `dataset.seed` 不同）。

dashboard 是單一個 HTML 檔，有 run 列表、比較分組、sweep、單一 run 的細節，以及每個 fold 用哪些受試者與 session 訓練、測試。

![Compare 頁：共同設定、主要指標與不同的欄位](docs/images/dashboard-compare.png)

## 指令

| 指令 | 用途 |
|---|---|
| `eegbench show SPEC` | 解析 spec，依層級列出每個欄位 |
| `eegbench check SPEC` | 對照資料做 plan，但不執行 |
| `eegbench run SPEC` | plan、執行並存成紀錄 |
| `eegbench compare RECORD...` | 把紀錄分成可比較的組，列出差異 |
| `eegbench verify RECORD` | 重跑紀錄裡的 spec，檢查每個 fold 是否重現 |
| `eegbench sweep SWEEP` | 對幾個 spec 欄位做組合，已存在的點略過 |
| `eegbench dashboard [PATH...]` | 從已存的紀錄產生靜態 HTML dashboard |
| `eegbench serve` | 即時顯示 dashboard，並提供設定與排隊執行的頁面 |

真實資料集用 `--data-root DATASET=PATH` 指定位置。exit code 是介面的一部分：0 完成、1 有發現（例如不只一個比較組、某個 fold 沒有重現）、2 報錯並中止、3 指令列格式錯誤、4 內部錯誤。完整說明見 [docs/cli.md](docs/cli.md)（英文）。

`eegbench serve` 預設只綁 127.0.0.1，以一次性連結登入一個瀏覽器；Configure 頁可以從已註冊的元件組出 spec、送出前先檢查，再排成一次 run 或一個 sweep，Queue 頁可以看進度、讀 log、取消工作。多人共用的伺服器模式見 [docs/serve-deployment.md](docs/serve-deployment.md)。

## 一次 run 的組成

spec 每個階段一個區段，每個區段都能換成另一個已註冊的元件：dataset、montage、features、smoother、contrasts、baseline、assembly、preprocessing（只在每個 fold 的訓練資料上擬合）、protocol、task、model、controls、statistics、seeds、execution。

一次 run 分四步：resolve（合併 `extends`、補預設值、擋下未知欄位與超出範圍的值）、plan（建立每個元件並在載入前對照資料集資訊檢查）、execute（依序處理每個 recording、擬合每個 fold）、record（寫出 fingerprint、逐 epoch 預測、統計與環境資訊）。

三個層級決定比較的意義：

- Tier 1，共同設定（程式輸出裡叫 common ground）：資料集、montage、protocol、task、controls、預先指定的統計規則，以及實際讀到的資料清單。任何一項不同，兩次 run 就不可比較。
- Tier 2，比較的變因：特徵、平滑、基線、assembly、preprocessing 與模型。差異會列出，數字照常比較。
- Tier 3，重現用資訊：run 名稱、種子、執行設定、套件版本與原始碼雜湊。會記錄與顯示，不影響能否比較。

spec 可以在限制內調整欄位的層級：tier 1 欄位可以移到 tier 2，當作比較的變因；會影響量測數字的欄位不能移到 tier 3。sweep 會自動把它變動的欄位移到 tier 2。

細節見 [docs/comparability-and-records.md](docs/comparability-and-records.md)；spec 每個欄位的說明見 [docs/spec-reference.md](docs/spec-reference.md)；新增資料集、特徵、模型或對照見 [docs/extending.md](docs/extending.md)。

## 資料集

本 repo 不含任何 EEG 資料，也不會自動下載。每個 adapter 讀的是資料集原始發行版，放在你指定的資料夾；各資料集請依其授權或資料使用協議自行取得。

| adapter | 資料集 | 標籤 |
|---|---|---|
| `synthetic` | 執行時產生 | 任意指定的層級 |
| `seed` | SEED 情緒資料集 | 情緒，trial 層級 |
| `sadt` | 持續注意力駕駛作業 | alert / drowsy、反應時間 |
| `ds004902` | OpenNeuro ds004902，睡眠剝奪 | 正常睡眠 / 睡眠剝奪，session 層級 |
| `dortmund` | OpenNeuro ds005385，Dortmund Vital Study | 眼睛開閉；性別、年齡、身分 |
| `m3cv` | M3CV 多受試者、多 session 資料庫 | 身分；作業 |

## 測試

```
python -m pytest
```

測試全部跑在合成資料上，約需數分鐘。讀真實資料集的測試要設 `EEGBENCH_REAL_DATA=1` 才會跑；只能在 Linux 跑的伺服器模式測試在其他系統會略過；沒裝 torch 時 torch 相關測試也會略過。

## 目前狀態與限制

這是 0.1 版的研究用軟體，由一個人開發。

- SEED random-forest causal baseline（`specs/seed_rf_causal_baseline.yaml`）已寫好，並與我先前未公開的研究程式碼裡的腳本逐行對照過，但還沒用 eeg-bench 在真實 SEED 資料上執行。
- `eegbench serve` 的伺服器模式是在 Windows 上開發的；透過 Unix socket 辨識使用者的程式路徑還沒在 Linux 上跑過，見 [docs/serve-deployment.md](docs/serve-deployment.md) 第 9 節。
- 尚未實作：cross-frequency coupling 特徵、`cross_dataset` protocol、電極座標與缺通道的最近鄰替代、重疊 epoch、epoch 層級標籤的時間區塊置換檢定，以及 torch 模型的波形分批讀取。

## 授權

MIT，見 [LICENSE](LICENSE)。
