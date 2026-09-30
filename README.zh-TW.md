# eeg-bench 中文入門文件

這份文件寫給熟悉 EEG 研究、但還沒讀過這個程式庫的實驗室成員、指導老師與合作者，說明系統在做什麼、怎麼用、各元件的意思與限制。完整而精確的規則（每一條會報錯的條件、紀錄格式、擴充介面）在英文的 `README.md`，兩者有出入時以 `README.md` 與程式為準。

文中的元件 id、參數名稱與指令都保留英文，方便直接複製到 spec 或終端機。

名詞速查：

| 名詞 | 意思 |
|---|---|
| spec | 描述一次實驗的 YAML 檔，見第 1 節 |
| recording | 一名受試者一個 session 的資料；很多步驟以 recording 為單位各跑一次 |
| session / trial / epoch | session 是受試者同一次到場記錄的資料；trial 是 session 內的一段試驗（例如 SEED 的一段影片）；epoch 是從 trial 切出的固定長度片段（長度為 `epoch_sec`；M3CV 這類資料集的檔案本身就是預切好的 epoch），也是設計矩陣的一列 |
| adapter | 把某個資料集的原始檔案讀成統一 epoch 格式的程式 |
| plan | 載入資料前的相容性檢查，見第 3.2 節 |
| fold | 交叉驗證的一輪切分，每個 fold 有自己的訓練樣本與測試樣本（設計矩陣的列） |
| 處理順序（stream） | epoch 依序送進步驟的順序，預設依時間排列；smoother、running mean 這類步驟沿著這個順序一個一個處理 |
| 有狀態（stateful） | 會累積前面 epoch 資訊的步驟，例如 running mean、Kalman 濾波 |
| causal | 這一步只用當下與之前的資料，可以在即時串流上執行 |
| fold safe | 這一步即使在 fold 之外（切分之前）計算，也不會把測試資料的資訊帶進訓練 |
| tier | 每個 spec 欄位所屬的可比性層級，決定兩次實驗能不能比較，見第 3.5 節 |
| fingerprint | 由解析後的 spec 與資料清單算出的識別資訊，見第 3.5 節 |
| 紀錄 | 一次 `run` 存下的結果檔（單行 JSON），見第 3.4 節 |
| 里程碑 | 重現舊 pipeline 在 SEED 上 0.787 的目標，見第 7 節 |
| exp01 到 exp09 | 舊 the earlier probe code 實驗腳本的編號；本系統把這些腳本的做法做成可選的元件 |

## 1. 這是什麼、為什麼要做

eeg-bench 是一個模組化的 EEG 實驗 pipeline，每個處理步驟都可以抽換。一次實驗由一個 YAML spec 檔完整描述：用哪個資料集、選哪些電極、算什麼特徵、怎麼平滑與校正基線、怎麼切訓練與測試、用什麼模型、報什麼指標。spec 加上系統實際讀到的資料，就決定了這次實驗的全部結果。

它和一般實驗腳本最大的不同，是「兩個結果能不能放在一起比」由系統判斷，而不是靠人記得。每個 spec 欄位都歸到一個可比性層級（tier）。兩次實驗只要在資料、切分方式、任務、指標這類比較前提上有一處不同，`compare` 就不讓它們並列，並指出是哪個欄位。

舉例來說，兩次實驗用同一個資料集、同一個 protocol、同一個 task 與指標，只把模型從 random forest 換成 LDA，這兩個結果可以比較；如果其中一次把 protocol 從 `cross_subject` 改成 `within_subject_cross_session`，`compare` 會回報兩者不能比較，並列出不同的欄位（例如 `protocol.id` 與兩邊各自的 protocol 參數）。

## 2. 安裝與快速開始

### 安裝

需要 Python 3.11 以上（`pyproject.toml` 的 `requires-python`）。在 repo 根目錄建立虛擬環境並以可編輯模式安裝：

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
```

`dev` extra 裝 pytest 與 pytest-timeout。要用 torch 模型（`eegnet`、`dgcnn`）時再加 torch extra：

```
.venv/Scripts/python.exe -m pip install -e ".[dev,torch]"
```

英文 README 用的是 uv，效果相同：

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

沒有裝 torch 時，eegbench 本身完全不會 import torch；只有 spec 指定 `eegnet` 或 `dgcnn` 時，才會在解析 spec 的階段報錯並中止，訊息會告訴你要裝哪個 extra。本機驗證過的是 CPU 版 torch。

安裝後 `eegbench` 指令會出現在 `.venv/Scripts/` 裡。下面的例子假設虛擬環境已啟用，否則把 `eegbench` 換成 `.venv/Scripts/eegbench.exe`。

### 先檢查、再執行

`specs/synthetic_smoke.yaml` 是用合成資料的 smoke test spec，不需要任何資料集就能跑完整條 pipeline：

```
eegbench check specs/synthetic_smoke.yaml
eegbench run specs/synthetic_smoke.yaml --results-dir <紀錄資料夾>
```

`check` 只跑 plan，不讀任何 recording。它會印出：

- 資料集資訊（capabilities）的摘要；
- protocol、task、模型（estimator）與種子；
- 這次實驗的紀錄識別碼（record keys：experiment、run、data manifest）；
- 一行 `expected_data_manifest`，貼到 spec 的 `execution:` 下面就能鎖定資料（spec 已經鎖定資料時不再印這一行）。

能在載入前發現的錯誤，都會在這一步報錯並中止，訊息以 `refused:` 開頭，結束碼是 2。

`run` 先跑 plan、再執行，最後把一筆紀錄存成 `<run name>_<experiment>_<run>.json`。紀錄永遠不會被覆寫：同名時會自動編號 `_2`、`_3`。紀錄資料夾依下列順序決定，先找到的優先：

1. 命令列的 `--results-dir`；
2. spec 的 `execution.results_dir`；
3. 環境變數 `EEGBENCH_RESULTS_DIR`；
4. `~/eegbench-runs`。

`--out` 可以直接指定紀錄路徑。repo 的 `.gitignore` 已經忽略 `runs/`，但紀錄本來就不該放進版本控制，所以最好放在 repo 之外。

其他常用指令：

| 指令 | 做什麼 |
|---|---|
| `eegbench show <spec>` | 解析 spec，把每個欄位依 tier 印出來；它印的識別碼只由 spec 算出，不含資料清單，所以和紀錄檔名裡的識別碼不同 |
| `eegbench compare <紀錄...>` | 把紀錄依比較前提分組，列出每一對的差異、結果差，以及配對差的 95% 信賴區間（預設以受試者為單位 bootstrap 2000 次，見第 9 節） |
| `eegbench verify <紀錄>` | 在這臺機器上重跑紀錄裡存的 spec，逐 fold 比對每一列的預測結果 |
| `eegbench sweep <sweep 檔> --results-dir <資料夾>` | 展開 sweep 檔的所有組合依序執行，已有紀錄的組合會跳過 |
| `eegbench dashboard <紀錄或資料夾> --out <頁面>.html` | 產生一個不依賴網路的單檔 HTML 頁面 |
| `eegbench serve` | 啟動本機網頁服務，見第 8 節 |

讀真實資料集時用 `--data-root DATASET=PATH`（`run`、`check`、`verify`、`sweep` 都接受，可重複給），例如 `--data-root sadt=D:/sadt_raw`。`--log-file X.log` 要寫在子指令之前，會替任何指令多寫一份 log。

### 跑一個 preset

`specs/presets/` 裡的檔案都是完整的 spec。合成資料的 `demo_*` preset 直接交給 `check` 或 `run` 即可：

```
eegbench run specs/presets/demo_lda.yaml --results-dir <紀錄資料夾>
```

四個真實資料集的 preset 也可以直接跑，只要用 `--data-root` 指出資料在哪裡：

```
eegbench check specs/presets/sadt_fatigue_glasses4.yaml --data-root sadt=D:/sadt_raw
```

每次 plan 都會替選到的每個檔案算 checksum。想讓之後的 plan 重用這些 checksum，可以在 repo 之外寫一個小 spec，用 `extends` 繼承 preset，再補上快取資料夾並打開 hash cache（`execution.hash_cache: true`，同時要設定 `execution.cache_dir`）。`extends` 可以是絕對路徑，或相對於這個檔所在資料夾的路徑：

```
# 例如 <本機資料夾>/sadt_local.yaml
extends: <repo 路徑>/specs/presets/sadt_fatigue_glasses4.yaml
execution:
  cache_dir: <快取資料夾>
  hash_cache: true
```

每個 preset 的用途見第 9 節。

### 網頁服務與一次性連結

```
eegbench serve --results-dir <紀錄資料夾>
```

它會在 `127.0.0.1` 上開一個埠（`--port` 可指定，預設找一個空的），並印出一行 `open   http://127.0.0.1:.../...` 的一次性連結。用瀏覽器打開這個連結，該瀏覽器就登入了。一個連結只能讓一個瀏覽器登入：尚未登入的瀏覽器會被提示去開印出的連結；如果那個連結已經在別的瀏覽器用過，就要重新啟動 `eegbench serve`，用它新印出的連結。`--open` 會直接幫你用預設瀏覽器打開。按 Ctrl+C 停止。細節見第 8 節。

### 跑測試

```
.venv/Scripts/python.exe -m pytest tests/
```

`pyproject.toml` 替每個測試設了 300 秒的逾時，超過就算失敗。

## 3. 一次實驗怎麼跑

一次 `run` 依序經過四個階段。

### 3.1 resolve：解析 spec

系統讀 YAML，補上預設值，檢查每個值的型別與範圍，並把每個元件建構一次。schema 沒有定義的鍵、超出範圍的值、打錯的元件 id 都會在這裡報錯並中止。YAML 的讀法是嚴格的：重複的鍵會報錯，`010`、`0x1F`、`2024-01-01` 這類 YAML 1.1 的特殊寫法不會被當成數字。

spec 必須有 `dataset`、`features`、`task`、`model` 四個區段。省略的元件區段會使用預設值：montage `all_channels`、contrasts `none`、baseline `none`、smoother `none`、assembly `flatten`、protocol `within_subject_cross_session`，不開任何 control。spec 可以用 `extends: <相對路徑>` 繼承另一個 spec 檔，逐區段合併。

### 3.2 plan：載入資料前的相容性檢查

這是 eeg-bench 最重要的一步。在讀進任何 recording 之前，plan 先確認這份 spec 在這個資料集上能不能正確執行，有問題就在這裡報錯並中止。做法分三步：

1. 向資料集 adapter 取得資料集資訊：有哪些受試者與 session、標籤在哪個層級（subject、session、trial 或 epoch）、通道名稱、取樣率、每個 trial 最少與最多幾個 epoch 等等。這一步成本很低，不讀 recording 的內容。
2. 逐一檢查每個元件在這些資料集資訊下能不能運作。
3. 只用每個 recording 的 trial 清單（不讀訊號）先模擬一次切分與處理順序的排列。

任何一項有問題，plan 就報錯並中止，這時還沒有讀進任何 recording。

plan 也計算資料清單（data manifest）：每個要讀的檔案的 checksum（合成資料則是產生器參數），並把它加進 fingerprint。資料清單在執行前就算進 fingerprint，所以讀不同資料的兩次實驗會得到不同的紀錄檔名，sweep 也不會把它們當成同一個已完成的組合而跳過。

在載入前就會被擋下的例子：

| 情況 | 為什麼會被擋下 |
|---|---|
| session 層級的標籤（例如 ds004902 的睡眠狀態）配 `within_subject_cross_session` | 每個 fold 只測一個 session，所以每個 fold 只有一個類別，標籤與被留出的 session 完全共線；訊息會建議改用 `cross_subject` |
| subject 層級的標籤（例如 `identity`）配 within-subject protocol 做 classification | 同上，標籤跟著受試者走 |
| spec 裡有有狀態的步驟（例如 running mean），而處理順序上測試 trial 排在訓練 trial 之前 | 測試資料會影響訓練特徵 |
| 在特徵處理步驟（representation）裡放了不是 fold safe 的步驟 | 這種步驟必須放到 `preprocessing`，每個 fold 只用訓練樣本擬合（fold-fitted） |
| 資料集缺少 montage 要求的電極 | 例如資料集沒有 FT9 卻選了 `glasses4`；固定電極組（glasses4、glasses4_t7、t7tp7、ten_twenty_19）不允許丟掉缺的那顆 |
| `exclude_trials` 把全部 trial 排除，或 coverage 設定（`coverage.skip_after_boundary_sec`，見第 4.11 節）把所有訓練 epoch 都跳過 | 沒有東西可以訓練 |
| `pca` 的 `n_components` 大於訓練樣本最少的那個 fold 的訓練樣本數 | 擬合一定失敗 |
| verification task 配 classification 用的 protocol，或反過來 | task 與 protocol 的類型不合 |
| `execution.expected_data_manifest` 與算出來的不同 | 資料和上次鎖定的不是同一份 |
| `leace` 要消除的概念在某個 fold 的訓練樣本裡是常數 | 例如 within-subject protocol 下的 `subject_id` |

以合成資料實際跑 `check` 的一個例子（session 層級標籤配預設 protocol）：

```
refused: blocked: the label is inherited at the session level and within_subject_cross_session
tests one session per fold, so every fold tests a single class and the label is collinear with
the session held out; use cross_subject
```

plan 也會產生警告，警告不會擋下執行，例如：

- 用了隨機模型，卻只給一個模型種子；
- 資料集標示有重複呈現的刺激，而同一個刺激 id（adapter 沒有提供刺激 id 時就用 trial 編號）同時出現在訓練與測試；
- 二元標籤隨 session 時間單調變化。

警告會印在 `check` 的輸出，並寫進紀錄。

### 3.3 execute：執行

通過 plan 之後才真正讀資料，依序進行：

1. 每個 recording 各跑一次特徵處理步驟（features、smoother、contrasts、baseline、assembly），得到設計矩陣。
2. 對每個 fold、每個模型種子，先用該 fold 的訓練樣本擬合 `preprocessing` 的步驟，再擬合模型、預測測試樣本。
3. 依 task 的規則計分。

執行時還會用實際的陣列再檢查一次，詳見第 5.5 節。

### 3.4 record：存成紀錄

紀錄是一個單行 JSON，schema 版本 3，附 sha256 的 `content_digest`。它存了解析後的完整 spec、fingerprint、每個 fold 每一列的預測、摘要、警告、環境資訊與時間。因為存了逐 epoch 的預測，`compare` 與 dashboard 不必重新擬合，就能算出配對差的信賴區間與各種計分單位的結果。紀錄寫入時不會覆蓋既有檔案，即使重跑或多個處理程序同時執行也一樣。

### 3.5 fingerprint 的三個層級

fingerprint 決定兩次實驗能不能比較：`compare` 靠它分組，紀錄的檔名與 sweep 的續跑判斷也靠它。解析後的 spec 會攤平成一組欄位，欄位名稱以點號分隔（例如 `baseline.id`、`protocol.exclude_trials`），每個欄位屬於一個 tier：

| tier | 名稱 | 包含什麼 | 兩次實驗在這層不同時 |
|---|---|---|---|
| 1 | 比較前提（common ground） | dataset、montage、protocol、task、controls、預先指定的統計規則、tier 設定本身、實際讀到的資料清單 | 不允許比較，並列出不同的欄位 |
| 2 | 比較的變因（axis under test） | features、contrasts、smoother、baseline、assembly、representation order、preprocessing、model，以及推導出的 `causal` 與 `fold_safe` | 可以比較，這些差異就是比較的對象 |
| 3 | 重現資訊（reproducibility） | run 名稱、種子、執行設定、統計層的次數與種子、eegbench 與各套件版本、外部元件的原始碼雜湊 | 只記錄與顯示，不擋比較；版本不同會加註，因為結果差異可能來自那裡 |

由此得到兩個識別碼（key）：`experiment` 涵蓋 tier 1 與 2，換機器或換套件版本不變；`run` 涵蓋三層。兩筆紀錄的 experiment 識別碼相同、資料相同、種子相同，結果卻不同時，`compare` 會標為 clash，並指出原因是程式版本不同；找不到原因時，也會註明紀錄裡沒有任何差異能解釋它。

`comparability.tiers` 可以調整層級，但有限制：tier 1 的欄位可以移到 tier 2（例如把 coverage 設定當成比較的變因），任何會改變量測內容的欄位都不能移到 tier 3。`sweep` 會自動把被掃描的 tier 1 欄位移到 tier 2。

## 4. 各類元件

下面依 pipeline 的順序介紹每一類元件。每張表列出目前註冊的全部 id，內容取自 registry（`eegbench.registry.REGISTRY`）與程式。所有參數的完整說明都寫在元件註冊時的 `docs=` 裡，serve 的 Configure 頁會以提示文字顯示；也可以用 `eegbench show` 看解析後的每個欄位。

表中「causal」指這一步能不能在即時串流上執行（不用到之後時間點的資料）；「fold safe」指這一步即使在 fold 之外計算，也不會把測試資料的資訊洩漏進訓練。兩者是分開的問題：整段 session z-score 是 fold safe 但不是 causal；跨受試者擬合的 scaler 是 causal 但不是 fold safe。

### 4.1 dataset：資料集

資料集 adapter 把原始檔案讀成統一的 epoch 格式（每個 epoch 帶受試者、session、trial、標籤、在 trial 內與 session 內的起始時間），並回報資料集資訊與資料清單。epoch 長度是資料集參數 `epoch_sec`。

| id | 內容 | 標籤層級 | 主要參數與預設 |
|---|---|---|---|
| `seed` | SEED 情緒資料集，62 通道、200 Hz，標籤 negative / neutral / positive | trial | `epoch_sec` 1.0、`trial_length_from: extracted_features`、`precomputed`（要一併讀的 `de_LDS`、`de_movingAve`）、`subjects`、`sessions`、`trials` |
| `synthetic` | 可完全重現（deterministic）的合成資料，見第 6 節 | 可選 | `n_subjects` 4、`n_sessions` 3、`n_trials` 6、`epochs_per_trial` 20、`n_channels` 8、`n_classes` 3、`fs` 200、`epoch_sec` 1.0、`effect_size` 0.6、`drift` 0.4、`noise` 1.0、`subject_signature` 0、`label_level` trial、`seed` 0、`target`（none 或 label） |
| `sadt` | Cao 2019 持續注意力駕駛，32 電極，每個 lane departure 是一個 trial，依 Cui 2021 的反應時間規則標 alert / drowsy | trial | `fs` 500、`epoch_sec` 4、`trial_window_sec` 4、`rt_min_sec` 0.3、`alert_percentile` 5、`global_window_sec` 90、`alert_factor` 1.5、`drowsy_factor` 2.5、`target`（none 或 reaction_time） |
| `ds004902` | OpenNeuro 睡眠剝奪靜息 EEG，只讀 eyes open，61 通道；session 1 是 NormalSleep，session 2 是 SleepDeprived | session | `fs` 500、`epoch_sec` 4、預設受試者不含 1、28、44（`.fdt` 檔被截斷） |
| `dortmund` | Dortmund Vital Study（ds005385）EDF 靜息 block，64 通道，兩次 session 相隔約五年 | 依 `label` | `label`（eye_state、sex、age、identity）、`tasks` 預設 `[EyesClosed_pre, EyesOpen_pre]`、`fs` 1000、`epoch_sec` 4、`trim_sec` 0、`age_bins` [40] |
| `m3cv` | M3CV 生物辨識資料，預切的 4 秒 epoch、250 Hz、64 通道 | 依 `label` | `label`（identity 或 task）、`parts` 預設 `[Enrollment, Calibration]`、`fs` 250、`epoch_sec` 4 |

除了 `seed` 與 `synthetic`，其他 adapter 都有 `channel_names`（預設 `modern`，把 T3、T4、T5、T6 改名為 T7、T8、P7、P8）。取樣率不是檔案原生值時，adapter 以 `resample_poly` 重取樣並把比例寫進紀錄。各資料集的注意事項見第 7 節。

### 4.2 montage：選電極與重新參考

montage 決定哪些電極進入特徵計算，也可以在選電極之前對波形做重新參考。它可以寫成頂層區段 `montage:`，也可以簡寫在 `dataset.montage`。內建的五個電極組（all62、glasses4、glasses4_t7、t7tp7、ten_twenty_19）會把通道清單寫進解析後的 spec（all62 寫的是 SEED 62 個通道的名稱），所以用了哪幾顆電極在 fingerprint 裡看得到。`glasses4` 與 `glasses4_t7` 只差一顆電極，若沒有寫進 spec，兩者在結果表上無法分辨。

| id | 電極 | 什麼時候用 |
|---|---|---|
| `all_channels` | 檔案裡的全部通道，保留原順序 | 預設；不做電極選擇時 |
| `all62` | SEED 的 62 通道，保留檔案中的順序，要求名稱完全吻合 | SEED 的里程碑 spec |
| `custom` | `channels` 自己列 | 任意組合；唯一真的會執行 `on_missing: drop` 的 montage |
| `glasses4` | F8、FT8、FT9、TP7 | 眼鏡電極的 FT9 版本 |
| `glasses4_t7` | F8、FT8、T7、TP7 | 眼鏡電極的 T7 版本；sadt、ds004902、dortmund 三個 preset 用的是這一組 |
| `t7tp7` | T7、TP7 | 兩電極對照 |
| `ten_twenty_19` | FP1、FP2、F7、F3、FZ、F4、F8、T7、C3、CZ、C4、T8、P7、P3、PZ、P4、P8、O1、O2 | 標準 10-20 的 19 電極 |

共同參數：

- `on_missing`：`error` 或 `drop`。固定電極組（glasses4、glasses4_t7、t7tp7、ten_twenty_19）只接受 `error`，因為丟掉一顆之後電極組已經不同，名稱卻沒變。
- `rereference`：`none`、`average`、`linked_mastoid`。
- `mastoids`：預設 `[TP9, TP10]`；SADT 的乳突是 A1、A2。

`average` 減去 recording 上全部通道的平均，不只是選到的通道。重新參考以 float64 計算；`features: precomputed` 時不能重新參考，因為附帶的特徵已經用原參考算好。

### 4.3 features：特徵

features 把每個 epoch 的波形變成一個 FeatureSet，形狀是（epoch、通道、頻帶）三軸。各特徵在每一軸放什麼，見第 5.2 節。

| id | 算什麼 | 什麼時候用 | 主要參數與預設 |
|---|---|---|---|
| `de_stft` | 單窗 STFT 各頻帶功率的 differential entropy | SEED 系列的標準特徵 | `win_sec` 1、`hop_sec` 1（兩者都要等於 `epoch_sec`）、`bands` five_standard、`window` hann、`edge_rule` closed |
| `band_power` | 同一個 STFT 各頻帶內 \|Z\|² 的平均 | 想要線性功率或 log 功率時 | 同上，另有 `log` false、`log_eps` 1e-12 |
| `hjorth` | 每通道的 Hjorth activity、mobility、complexity；平坦通道或線性斜坡的 mobility 與 complexity 為 0 | 不分頻帶的時域描述；三者是不同的量，不能接任何頻帶對比 | `log_activity` false、`eps` 1e-12（只在 `log_activity` 為 true 時加進 log） |
| `kurtosis` | 每通道的超額峰度，寬頻或逐頻帶 | 偵測尖峰型訊號 | `bands` null（寬頻）、`edge_rule` |
| `covariance` | 每個濾波後的頻帶訊號（各頻帶，以及 `broadband` 開啟時的寬頻訊號）的通道共變異數，每一對電極一個值 | 空間結構特徵 | `bands` low12、`broadband` true、`filter_order` 4、`ridge` 1e-5 |
| `log_euclidean_tangent` | 共變異數矩陣取 log 後的切空間向量（參考點為單位矩陣） | 黎曼幾何特徵，距離等於 log 矩陣的 Frobenius 距離 | 同上，另有 `eig_floor` 1e-8 |
| `precomputed` | 資料集附帶的特徵（SEED 的 `de_LDS`、`de_movingAve`） | 重現用附帶特徵的舊結果 | `key` de_LDS、`causal` false |
| `session_time` | 只有一個特徵：epoch 在 session 內的起始秒數 | 「只用時間能預測多少」的時間參考基準，不是 chance level | 無參數 |

內建的頻帶組有兩個：`five_standard`（delta 1–4、theta 4–8、alpha 8–14、beta 14–31、gamma 31–51 Hz）與 `low12`（1 到 13 Hz 的十二個 1 Hz 頻帶）。`covariance` 的 `ridge` 是絕對值，資料以伏特儲存時會壓過訊號，要留意單位。

### 4.4 smoother：沿時間平滑

smoother 依處理順序對每個（通道、頻帶）的特徵值做平滑。`reset` 決定狀態在哪裡重新開始：`per_trial`（每個 trial 重來）或 `per_session`。`alpha` 可以是一個數，或每個頻帶一個值的清單。

| id | 算什麼 | causal | 主要參數與預設 |
|---|---|---|---|
| `none` | 不平滑 | Yes | 無 |
| `kalman_local_level` | local-level Kalman 濾波，R = 1，Q/R 的值設成讓穩態增益等於 alpha | Yes | `alpha` 0.05、`initial_gain` 0.5、`reset` per_trial |
| `kalman_adaptive` | 同上，但 innovation 超過門檻時把變異數重設回 P0 | Yes | `alpha` 0.02、`threshold` 3.0 |
| `kalman_fixed_lag` | local-level 濾波加上往前看 `lag_sec` 的 RTS 反向平滑 | No | `alpha` 0.05、`lag_sec` 5 |
| `ewma` | 固定增益的指數移動平均，以半衰期或直接給 alpha 設定 | Yes | `half_life_sec` 8、`alpha` null |
| `lds` | SEED `de_LDS` 那一類的線性動態系統平滑 | No | `prior_variance` 0.01、`process_noise` 1e-4、`observation_noise` 1.0、`rts` true |

`representation.order` 決定 smoother 與 baseline 的先後，預設是 `[features, smoother, baseline, assembly]`，也就是 SEED 里程碑腳本的順序。時變的 smoother 與 running mean 不可交換，所以順序本身是 tier 2 欄位。

### 4.5 contrasts：頻帶對比

contrasts 在頻帶軸上加入同一通道內兩個頻帶的差。設了 contrasts 區段時，`representation.order` 必須列出 `contrasts`，決定它在 smoother、baseline 之前或之後。

| id | 算什麼 | 主要參數 |
|---|---|---|
| `none` | 不做（預設）；對比也可以改在 assembly 裡做 | 無 |
| `band_contrasts` | 把指定頻帶對的差（a 減 b）接在頻帶軸後面 | `band_contrasts` adjacent_4（相鄰四對）或 all_10（兩兩十對），都要求 5 個頻帶，也可自己列；`keep_raw` true |
| `bandrel` | 每個頻帶減去該通道所有頻帶的平均，頻帶改名為 `<band>-bandmean` | 無，至少要 2 個頻帶 |

`hjorth`、`covariance` 與 `session_time` 不接受任何頻帶對比：contrasts 必須是 `none`（`band_contrasts` 與 `bandrel` 都不允許），assembly 也不能列 `band_contrasts`。它們頻帶軸上的各項彼此相減沒有意義，詳見第 5.3 節的 `band_contrasts_ok`。

在 running mean 基線下，對比放在 contrasts 步驟或 assembly 裡，兩者在 float64 下只差捨入誤差；在 z-score 類基線下兩者給出不同的結果。SEED 里程碑 spec 用 contrasts 步驟並放在基線之前，與原腳本相同。

### 4.6 baseline：基線校正

baseline 去除每個 recording 的偏移或尺度。這是 causal 與否差別最大的一類，選擇時要先問「部署時拿得到這個資訊嗎」。

| id | 算什麼 | causal | 主要參數與預設 |
|---|---|---|---|
| `none` | 不校正 | Yes | 無 |
| `causal_running_mean` | 減去處理順序上到目前為止所有 epoch 的平均 | Yes | `reset` per_session |
| `causal_running_z` | 減去 running mean 再除以 running 標準差 | Yes | `reset` per_session、`eps` 1e-12 |
| `causal_warmup_z` | 舊 exp01、exp02 `_causal` 的 running z：標準差有下限，前 `warmup_sec` 秒輸出設為 0 | Yes | `warmup_sec` 20、`sd_floor` 1e-6 |
| `ewma_z` | 舊 exp05 以半衰期加權的 running z | Yes | `half_life_sec` 60、`warmup_sec` 20、`sd_floor` 1e-6 |
| `whole_session_mean` | 減去整個 recording 的平均（用到之後時間點的資料，但不用其他受試者的資料） | No | 無 |
| `whole_session_z` | 以整個 recording 標準化 | No | `eps` 1e-12 |
| `calibration_reference` | 從每個 recording 的校正部分（前幾秒或指定 trial）估一次統計量，凍結後套到全部 epoch | No | `source` first_seconds、`first_sec` 60、`trials` [2]、`mode` zscore、`per_channel` true |
| `feature_car` | 在特徵域每個 epoch、每個頻帶減去跨通道平均 | Yes | 無 |
| `reference_channel` | 減去或除以 spec 指定的參考通道（設計文件 `the design document` 的 diff-ref，以及舊腳本的 ratio_ref；該文件不在本 repo 內） | Yes | `channel`（必填，無預設）、`mode` subtract |
| `seeded_running_mean` | 舊 exp08 的 running mean，開頭以每個 fold 擬合的校正偏移修正 | `warmup_hold_sec` 為 0 時 Yes | `correction` delta_bar、`calibration_trial` 2、`warmup_hold_sec` 0、`fit_scope` |
| `fitted_reference_channel` | 每個頻帶選出在訓練池中 recording 平均最穩定的通道當參考 | Yes | `mode` subtract、`fit_scope` |
| `predicted_session_baseline` | 以每個 fold 擬合的預測模型，從校正 trial 預測每個 recording 的 session 平均並減去 | `predictor: global` 時 Yes | `predictor` const（global、const、ridge、mlp）、`calibration_trials` [2]、`fit_scope` |
| `train_deploy` | 訓練 recording 用一種基線，其他 recording（部署端）用另一種 | 依部署端 | `train` 預設 whole_session_mean，`deploy` 預設以 trial 2 為校正的 calibration_reference |

最後四個是 fold-fitted 的基線：它們在每個 fold 的訓練池上擬合，再套用。`fit_scope` 決定訓練池是什麼：`training_recordings`（預設，含訓練樣本且不含測試樣本的 recording）、`training_rows`，或 `other_subjects`。`other_subjects` 重現舊腳本的做法，但它用的資料不在該 fold 的訓練樣本內，會讓紀錄的 `derived.fold_safe` 變成 false。一條處理鏈裡只能有一個 fold-fitted 步驟。

### 4.7 assembly：組成設計矩陣

assembly 把（epoch、通道、頻帶）攤平成每列一個 epoch 的設計矩陣，也可以在這裡加頻帶對比與時間延遲。

| id | 算什麼 | 主要參數與預設 |
|---|---|---|
| `flatten` | 直接攤平，不做對比或延遲（預設） | `order` channel_major（或 band_major） |
| `contrast_lag` | 先做頻帶對比，再加延遲後的副本或延遲差 | `band_contrasts` none、`lags_sec` [0]、`lag_mode` difference（或 raw）、`lag_pad` clip_to_first、`flatten_order` channel_major、`keep_raw_bands` true |

`contrast_lag` 輸出的欄數是通道數乘以（保留的頻帶數加對比數）再乘以延遲數。`lags_sec` 必須含 0，每個延遲都要是 hop 的整數倍。延遲沿著每個 recording 的處理順序取，會跨越 trial 邊界。

### 4.8 preprocessing：每個 fold 只用訓練樣本擬合的步驟

特徵處理步驟對每個 recording 各跑一次；`preprocessing` 則是一個清單，裡面的步驟（程式裡稱為 fold step）在每個 fold 只用該 fold 的訓練樣本擬合，再套到測試樣本。不是 fold safe 的處理一律放這裡。寫法是 `preprocessing: [{id: standard_scaler}, {id: pca, n_components: 0.95}]`。

| id | 算什麼 | 主要參數與預設 |
|---|---|---|
| `standard_scaler` | 以訓練樣本的平均與標準差標準化每一欄 | `with_mean` true、`with_std` true |
| `pca` | 在訓練樣本上做完整 SVD 的主成分分析，結果可完全重現 | `n_components` 0.99（小數為解釋變異比例，整數為成分數）、`whiten` false |
| `leace` | LEACE 線性概念消除（Belrose et al. 2023） | `concept`（必填：label、subject_id、session_id、recording）、`whiten` true、`shrinkage` 0 |

讀波形或未攤平特徵的模型（`eegnet`、`dgcnn`）不接受任何 preprocessing 步驟。

### 4.9 protocol：切分方式

protocol 決定每個 fold 誰訓練、誰測試。它與資料集的標籤層級一起，決定模型能不能不靠 EEG、只靠切分留下的捷徑猜出標籤（shortcut learning），例如 session 層級標籤配留出 session 的切分。

| id | 每個 fold 是什麼 | 什麼時候用 | 主要參數與預設 |
|---|---|---|---|
| `within_subject_cross_session` | 一名受試者的一個 session 當測試，同一人其他 session 訓練 | 預設；跨 session 穩定性 | `test_sessions` null、`exclude_trials` []、`short_subjects` refuse、`min_epochs_per_cell` 0 |
| `within_session` | 同一個 recording 內，指定的 trial 當測試、其餘訓練 | session 內的上限參考 | `test_trials` 預設 [10, 11, 12, 13, 14, 15]（依 SEED 的 15 個 trial 設定）、`inner_validation_trials` 2 |
| `cross_subject` | 留一名受試者當測試，其他受試者訓練 | session 或 subject 層級標籤、跨人泛化 | `subjects`、`sessions`、`train_stride` 1、`inner_validation_subjects` 1 |
| `cross_subject_cross_day` | 以受試者 s 的 session e 當測試，訓練資料是其他受試者在 e 以外的 session | 跨人又跨日 | `test_sessions` null、`short_subjects` refuse |
| `verification_gallery` | 單一 fold：gallery 受試者在測試端，另給互斥的訓練受試者 | verification 與 identification | `gallery_subjects` null、`training_subjects` []、`exclude_trials` [] |

除了 `verification_gallery`，每個 protocol 都有 tier 1 的 `inner_split` 參數，說明需要驗證集的模型會怎麼從訓練樣本切出驗證集。目前每個 protocol 只提供它原本就用的那一種規則，也還沒有內建模型用到驗證集。

### 4.10 estimator（spec 區段名為 `model`）：模型

模型分三類：predictor（分類）、scorer（比對模板，用於 verification 與 identification）、regressor（連續目標）。每個模型也標明它讀的是設計矩陣、未攤平特徵，還是波形（`input_kind`），以及是否具有隨機性。

| id | 類型 | 讀什麼 | 隨機 | 說明與主要參數 |
|---|---|---|---|---|
| `random_forest` | predictor | design | Yes | scikit-learn random forest，種子每次由 spec 給；`n_estimators` 200、`max_features` sqrt |
| `lda` | predictor | design | No | 線性判別分析；`solver` svd、`shrinkage` 只能配 lsqr 或 eigen |
| `logistic` | predictor | design | No | lbfgs 加 L2；`C` 1.0、`max_iter` 1000；未收斂仍計入並記錄 |
| `svm` | predictor | design | `probability: true` 時 Yes | SVC；`kernel` rbf、`C` 1.0、`probability` false |
| `gradient_boosting` | predictor | design | Yes | HistGradientBoosting，關閉 early stopping；`max_iter` 100、`learning_rate` 0.1 |
| `eegnet` | predictor | waveform | Yes | EEGNet-8,2，需要 torch extra；`training_epochs` 100、`learning_rate` 0.001、`kernel_sec` 0.5 |
| `dgcnn` | predictor | features | Yes | DGCNN，需要 torch extra，只接受以電極為通道的特徵（不接受電極對）；`training_epochs` 80、`k` 2、`hidden` 32 |
| `cosine` | scorer | design | No | 平均向量模板，以 cosine 相似度比對；`center` none（或 training_mean） |
| `mahalanobis` | scorer | design | No | 以受試者內合併共變異數的負 Mahalanobis 距離比對，需要訓練受試者；`shrinkage` ledoit_wolf |
| `ridge` | regressor | design | No | ridge regression；`alpha` 1.0 |
| `random_forest_regressor` | regressor | design | Yes | 隨機森林迴歸；`n_estimators` 200、`max_features` 1.0 |

隨機的模型只給一個模型種子時會發警告，因為只跑一個種子的結果看不出種子造成的變異。`execution.n_jobs` 的作用依模型而不同：

- scikit-learn 的森林（`random_forest`、`random_forest_regressor` 與 `recording_id_leak` 診斷用的森林）直接把它當成 `n_jobs` 參數；
- `gradient_boosting` 以它限制 OpenMP 執行緒數；
- torch 模型把它當成執行緒數；
- `lda`、`svm`、`logistic`、`mahalanobis` 不讀它；
- numpy 與 scipy 自己開的 BLAS 執行緒也不受它限制。

### 4.11 task：任務與計分

task 決定怎麼計分、以什麼單位計分、怎麼彙總。

| id | 做什麼 | 主要參數與預設 |
|---|---|---|
| `classification` | 每個 fold 擬合 predictor，對 coverage 規則保留的單位計分 | `metric` accuracy（或 balanced_accuracy）、`scored_unit` epoch、`coverage` {}、`aggregation` pooled（或 per_fold_mean）、`class_weight` null |
| `verification` | 以一個 session 建立模板（enrollment）、另一個 session 當 probe，報 equal error rate | `enrol_session` 1、`probe_session` 2、`template_k` 0、`probe_k` 1、`pairs` all（或 sampled，需要 `seeds.pair`） |
| `identification` | 封閉集辨識：對每個 probe 單位排序 gallery 受試者，報 top-k 正確率 | 同 verification 的 enrollment 參數，另有 `k` 1 |
| `regression` | 每個 fold 擬合 regressor 預測資料集的連續目標，以 MAE 或 Pearson r 計分 | `metric` mae（或 pearson）、`aggregation` pooled、`scored_unit` epoch |

`scored_unit` 可以是 `epoch`、`template`（一個 trial 內連續 k 個 epoch）、`trial_mean` 或 `session_mean`；非 epoch 單位以機率加總或多數決投票，平手時給最小的標籤代碼。`coverage.skip_after_boundary_sec` 把每個 trial 開頭幾秒的 epoch 從訓練、計分或兩者中去掉，舊 pipeline 的 exp07 問的就是這個問題。

### 4.12 controls：對照

controls 是和主實驗並列的對照，用來判讀主實驗的結果，例如打亂處理順序或打亂標籤之後結果還剩多少。spec 寫法是 `controls: {<id>: {enabled: true, ...}}`。每個 control 有一個影響的位置（application point）：

- `layout`：改變主實驗的處理順序；
- `labels` 與 `design`：另外跑的對照，只改標籤（labels）或設計矩陣（design）其中一項，每次抽樣都把每個 fold 重新擬合一次；
- `diagnostic`：從設計矩陣算一個診斷值，不影響任何主要指標。

| id | 影響的位置 | 做什麼 | 主要參數與預設 |
|---|---|---|---|
| `clip_order_permutation` | layout | 打亂每個 recording 內 trial 的處理順序，檢查有狀態的步驟是否利用了位置 | `variant` calibration_first（或 uniform、calibration_first_fixed）、`calibration_trial` 2、`rng_scope` per_recording（或 global_walk、subject_seed）、`generator` mt19937（或 pcg64） |
| `random_labels` | labels | 以打亂的訓練標籤重新擬合每個 fold，得到「學不到東西時」的結果與配對差 | `unit` cell（或 subject_flip） |
| `random_projection` | design | 把 `pca` 換成同秩的隨機正交投影，檢查 PCA 方向本身有沒有貢獻 | 只有 `enabled` |
| `recording_id_leak` | diagnostic | 以 random forest 從設計矩陣預測每個 epoch 來自哪個 recording，量測 recording 身分的洩漏 | `grouping` trial、`cv` 3、`stride` 6、`n_estimators` 120、`random_state` 42 |

會抽隨機數的 control 用 `seeds.control` 的種子。開啟 control 會改變 tier 1，要把有開與沒開的兩次實驗放在一起比，需要用 `comparability.tiers` 把該 control 移到 tier 2。

## 5. 特徵格式與相容性檢查

只跑實驗的讀者看 5.2、5.4 與 5.5 即可；5.1、5.3、5.6 是給要新增元件的人。

不同特徵在（通道、頻帶）兩軸上放的東西很不一樣。這一節說明系統怎麼確保後面的步驟與模型拿到的是它們能處理的資料。

### 5.1 FeatureSet 的格式規定

每個特徵步驟輸出一個 FeatureSet，陣列形狀固定是（epoch、通道、頻帶）三軸，以 float64 儲存，並帶通道名稱、頻帶名稱與 `channel_kind`。`channel_kind` 只有兩種值：`electrode`（通道軸是電極）或 `pair`（通道軸是電極對）。建構時就檢查維度數、epoch 數與索引一致、通道數與名稱數一致、頻帶數與名稱數一致，以及 `channel_kind` 是否合法。

### 5.2 各特徵在每一軸放什麼

| features | 通道軸 | channel_kind | 頻帶軸 | 頻帶數 |
|---|---|---|---|---|
| `de_stft`、`band_power` | 選到的電極 | electrode | 頻帶組的各頻帶 | five_standard 為 5，low12 為 12 |
| `hjorth` | 選到的電極 | electrode | activity、mobility、complexity | 3 |
| `kurtosis` | 選到的電極 | electrode | `broadband`，或各頻帶 | 1，或頻帶數 |
| `covariance`、`log_euclidean_tangent` | 電極對 `A~B`（對角為 `A~A`），C 個電極得 C(C+1)/2 對 | pair | `broadband`（若開啟）加各濾波頻帶 | 預設 1 + 12 |
| `precomputed` | 資料集附帶特徵的通道 | electrode | 附帶特徵的頻帶 | 由資料集決定，事先可能未知 |
| `session_time` | 一個名為 `session_time` 的通道 | electrode | 一個名為 `seconds` 的頻帶 | 1 |

`covariance` 的對角是原始變異數、非對角是上三角；切空間版本把非對角乘以 √2，所以向量距離等於 log 矩陣的 Frobenius 距離。

### 5.3 各步驟宣告什麼

系統不去猜每個步驟能處理什麼，而是要求每個步驟在註冊時自己宣告。plan 用這些宣告，在載入前算出每一步接到的通道數、頻帶數與最終設計矩陣的欄數。

| 宣告 | 誰宣告 | 意思 |
|---|---|---|
| `n_bands(capabilities)` | features | 輸出幾個頻帶；沒宣告的特徵不能接頻帶對比 |
| `n_channels_out(n)`、`channel_names_out(names)` | 通道軸不是電極的 features（電極對、session_time） | 由輸入電極數與名稱算出輸出通道數與名稱 |
| `channel_kind` | features | 輸出的通道軸是 electrode 或 pair，未宣告視為 electrode |
| `band_contrasts_ok` | features | 設為 false 時不接受任何頻帶對比（contrasts 步驟與 assembly 的 `band_contrasts`），見表下說明 |
| `causal`、`fold_safe` | 每個特徵處理步驟，註冊時宣告 | 見第 4 節開頭；兩者都推導進紀錄的 `derived` |
| `state_scope` | 每個特徵處理步驟 | `none`、`trial` 或 `recording`：狀態的作用範圍；未宣告視為 `recording` |
| `positional` | features | 特徵本身編碼 epoch 在 session 內的位置（`session_time`）；重複呈現刺激的警告會另外列出它，因為打亂處理順序不會改變從 recording 讀出的時間 |
| `channel_kinds` | 每個 contrasts、baseline、smoother、assembly 步驟，以及讀特徵的模型 | 接受哪些通道種類，未宣告只接受電極 |
| `n_bands_out(n_bands)` | contrasts | 對比之後的頻帶數 |
| `output_width(...)` | assembly 與 preprocessing 步驟 | assembly 由通道數與頻帶數算欄數；preprocessing 步驟由輸入欄數算出輸出欄數（`pca` 小數 `n_components` 回傳未知） |
| `input_kind` | estimator | `design`、`features` 或 `waveform` |

內建特徵的 `band_contrasts_ok`：

- false：`hjorth`（activity、mobility、complexity 是不同的量）、`session_time`、`covariance`（原始共變異數的差沒有意義）；
- true：切空間版本 `log_euclidean_tangent` 與其他內建特徵。

每個內建特徵都明確宣告這個值；runner 對未宣告的特徵仍當成 true。

只接受電極通道的步驟目前有：`feature_car`、`reference_channel`、`fitted_reference_channel`、`per_channel: false` 的 `calibration_reference`，以及模型 `dgcnn`。`train_deploy` 只接受它的 `train` 與 `deploy` 兩個基線都接受的種類。其他 contrasts、baseline、smoother、assembly 步驟都接受電極與電極對。

### 5.4 plan 的相容性檢查

plan 在載入前，依 `representation.order` 逐步建一個 `PlanContext`，交給每個步驟的 `plan_problems` 檢查。它帶的是這一步能事先知道的輸入：

- 資料集資訊；
- 進入這一步的通道名稱：montage 與 features 的輸入是 montage 保留的電極，features 之後的步驟的輸入是特徵的輸出通道；
- 進入這一步的頻帶數：contrasts 若排在前面，會改變後面步驟收到的頻帶數；
- features 的 id；
- features 是否讀波形；
- `channel_kind`。

實際會被擋下的組合，舉例：

| 組合 | 為什麼會被擋下 |
|---|---|
| `covariance` 後接 `baseline: feature_car` | `feature_car` 只接受電極，而 `covariance` 產生電極對 |
| `covariance`、`hjorth` 或 `session_time` 後接任何 contrasts 步驟（含 `bandrel`）或 assembly 的 `band_contrasts` | `band_contrasts_ok` 為 false |
| `session_time` 後接 `baseline: causal_running_mean` | 時間參考基準的唯一特徵必須原封不動進入設計矩陣，有狀態的步驟會改變它 |
| 沒宣告頻帶數的特徵後接 contrasts | 無法確定對比是否在範圍內 |
| `band_contrasts: adjacent_4` 或 `all_10` 用在 `low12` 上 | 兩者都要求正好 5 個頻帶，其他頻帶數要自己列頻帶對 |
| `eegnet` 配任何 contrasts、smoother、baseline、非 flatten 的 assembly、preprocessing 或 `precomputed` | 讀波形的模型不經過這些步驟，紀錄卻會寫成有用到它們 |
| `dgcnn` 配電極對特徵 | `dgcnn` 只宣告接受電極 |
| `reference_channel` 指定 montage 沒保留的通道 | 參考通道不存在 |
| `lags_sec` 或 `warmup_sec` 不是 hop 的整數倍 | 無法換算成整數個 epoch |
| `covariance`、`log_euclidean_tangent` 的頻帶邊界小於等於 0 或大於等於 fs/2 | 濾波器無法設計 |

以合成資料實際跑 `check` 得到的兩個訊息：

```
refused: this spec cannot run on this dataset:
  baseline 'feature_car' accepts electrode channels only, but features 'covariance' produces
  electrode pairs (channel_kind pair)
```

```
refused: this spec cannot run on this dataset:
  features 'session_time' is a time-only reference arm, whose one feature must reach the design
  unchanged (contrasts none, a stateless baseline and smoother, assembly flatten), but baseline
  'causal_running_mean' carry state along the stream and would transform it
```

`hjorth` 接 `contrasts: {id: band_contrasts}`（預設 adjacent_4）時，兩個原因會一起列出：

```
refused: this spec cannot run on this dataset:
  band_contrasts 'adjacent_4' is defined for 5 bands but the features have 3; give explicit pairs
  instead
  features 'hjorth' does not take band contrasts (band_contrasts_ok is false): the differences
  between its streams are not meaningful features, so the contrasts step must be none and the
  assembly must list no band_contrasts
```

plan 另外會在以下情況發出警告：

- 頻帶在一個 epoch 內不到 3 個週期；
- `rereference: average` 配電極對特徵：共變異數的秩變成 C-1；
- `linked_mastoid` 參考配電極對特徵，而且 montage 保留了全部乳突電極：秩同樣變成 C-1；只保留一顆乳突時，那一顆的訊號全為 0；
- 事先不知道 epoch 長度或通道名稱；
- 估計的設計矩陣超過 8 GB。

plan 把算出的設計矩陣欄數記成 `derived.design_columns_expected`。事先算不出欄數時（例如 `precomputed` 的頻帶數未知），plan 會在警告裡說明原因。

### 5.5 執行時的再次檢查

plan 的判斷來自宣告，執行時再用實際的陣列檢查一次：

- FeatureSet 建構時檢查三軸形狀與名稱數，不符就報錯。
- 特徵抽取器實際輸出的 `channel_kind` 或通道數與宣告不符時，run 報錯並中止。
- 組出的設計矩陣欄數與 `derived.design_columns_expected` 不同時，run 報錯並中止；這代表 eegbench 本身有缺陷。
- 設計矩陣含 NaN 或無限大時，run 報錯並中止。這通常是某一步除以零、對零取 log，或 `eps` 設得太小。
- 各元件的建構子與 `apply` 裡也保留檢查，在 plan 之後再檢查一次。

### 5.6 要求每個元件都宣告的 registry 測試

有幾個測試會掃過 registry 裡的每一個元件，新元件沒宣告就會失敗：

| 測試 | 保證什麼 |
|---|---|
| `tests/test_feature_channel_kind.py` | 每個註冊的 contrasts、baseline、smoother、assembly 都宣告 `channel_kinds`；plan 擋下接不上的組合；執行時不允許與宣告矛盾的輸出 |
| `tests/test_parameter_docs.py` | 每個參數都有說明、每個列出的選項都有選項說明，長度有上限 |
| `tests/test_regressions_representation.py` | 每個註冊的 features 都明確宣告 `band_contrasts_ok`，不靠 runner 的預設值 |
| `tests/test_spec_hardening.py` | 每個元件用自己的預設值就能解析（`custom`、`reference_channel`、`leace` 例外，因為它們各有一個必填參數，另有測試確認缺了會報錯） |
| `tests/test_refusals_before_loading.py` | 每個 protocol 都宣告 plan 檢查時需要的屬性；一系列報錯確實發生在載入之前（測試用的 fixture 在讀到任何 recording 時就讓測試失敗） |
| `tests/test_plan_declarations.py` | adapter 的警告、預切 epoch 與每個 recording 的 trial 清單確實傳到 plan 與紀錄 |

## 6. synthetic 資料是什麼

`synthetic` adapter 讓整個系統可以在沒有任何資料集的機器上運作。它產生的訊號是這樣組成的（`src/eegbench/datasets/synthetic.py`）：

1. 每個 epoch、每個通道、每個取樣點都是獨立的高斯雜訊，標準差為 `noise`（預設 1.0）。
2. 加上一個代表類別的正弦波，振幅為 `effect_size`（預設 0.6）。class0 到 class3 的頻率分別是 3、10、22、40 Hz，所以 `n_classes` 只能是 2 到 4。
3. 若 `subject_signature` 大於 0，雜訊與正弦波一起乘上每名受試者固定的通道增益 max(1 + subject_signature × N(0,1), 0.1)，同一人的每個 session 相同。這是 verification 任務能辨認的「受試者空間特徵」。預設為 0，也就是沒有受試者特徵。
4. 最後加上一個每個 recording、每個通道各抽一次的常數偏移，標準差為 `drift`（預設 0.4）。它模擬 session 間的偏移，讓 causal 基線有東西可以去除。這個偏移在 recording 內是常數，不是隨時間漂移。

標籤依 `label_level` 產生：`subject` 時受試者 s 的標籤是 (s - 1) mod n_classes；`session` 時是 (session - 1) mod n_classes；`trial` 時是 (trial - 1) mod n_classes；`epoch` 時每個 epoch 隨機抽。

每個 recording 用以（seed、受試者、session）為種子的獨立產生器，所以單獨重讀一個 recording 會得到和整批讀取完全相同的資料。資料清單的每一列就是產生器參數本身，改任何參數（包含 `dataset.seed`）就是換了一份資料。session 內的 trial 首尾相接，所以 session 時間設為 `cumulative`。`target: label` 會把標籤代碼當成浮點目標，只是為了測試 regression 的程式路徑。

它能說明的事：pipeline 能從頭跑到尾、切分確實照 spec 設定進行、各種選項在一個已知效應與已知偏移的資料上如何影響結果、比較引擎如何分組與擋下比較。它不能說明的事：任何關於 EEG 的結論。從它產生的每一筆紀錄都帶著這個警告。

## 7. 資料集與資料位置

| 資料集 | 本機位置 | 標籤 | 狀態 |
|---|---|---|---|
| `seed` | 不在本機 | 情緒，trial 層級 | 里程碑 spec `specs/seed_rf_causal_baseline.yaml` 已寫好，等待資料 |
| `sadt` | `D:/sadt_raw` | alert / drowsy，trial 層級；可選反應時間目標 | 可跑 |
| `ds004902` | `D:/ds004902` | NormalSleep / SleepDeprived，session 層級 | 可跑 |
| `dortmund` | `D:/dortmund_ds005385` | eye_state（trial）或 sex、age、identity（subject） | 可跑 |
| `m3cv` | `D:/m3cv_full` | identity（subject）或 task（trial） | 可跑 |

用法是在指令後加 `--data-root`，例如：

```
eegbench check specs/presets/dortmund_eye_state_glasses4.yaml --data-root dortmund=D:/dortmund_ds005385
```

第一次 plan 要替每個檔案算 checksum，全體受試者時會花不少時間（2026-09-30 在本機實測，SADT 全體 26 人第一次 `check` 約 40 秒）。打開 hash cache（`execution.hash_cache: true`，同時要設定 `execution.cache_dir`）可以讓之後的 plan 不必重算；也可以先縮小 `dataset.subjects` 試跑。在 Windows 上 hash cache 認不出「大小與修改時間都沒變的就地修改」，資料可能被就地改動時不要開。

已知的注意事項：

- SEED：本機沒有原始資料，第一個里程碑（重現 0.787）因此卡住，見 `docs/milestone_seed_0787.md`。
- SADT：
  - 跨 trial 的 warmup、半衰期、延遲與平滑增益，算的是處理順序上的 epoch 數，不是駕駛秒數。原因是處理順序上只有每個 trial 的視窗（偏離發生前的 `trial_window_sec`），相鄰視窗在駕駛中相隔數秒到數分鐘（s01 第一次駕駛是 6.6 到 537 秒）。預設 `warmup_sec` 20 會把前五個視窗歸零，約等於那次駕駛的前三分鐘。adapter 標示了 `stream_gaps`，plan 會在警告中列出每個跨 trial 的有狀態步驟。
  - `target: reaction_time` 的目標只涵蓋被標為 alert 或 drowsy 的 trial（反應時間的兩端）。這個目標沒有上限，長反應時間形成重尾，所以 MAE 容易被少數極端值主導。
  - 受試者 5 預設排除，因為 `s05_051120m.set` 與 `s04_051130m.set` 是同一段 EEG。
  - 乳突電極是 A1、A2。
- ds004902：標籤在 session 層級，只能用 `cross_subject` 這類留出整個受試者的 protocol；留出 session 的 protocol 會在 plan 被擋下。受試者 1、28、44 的 session 2 檔案被截斷，預設排除。每個檔依自己的取樣率重取樣到 `fs`，通道統一成固定的 61 通道順序。
- Dortmund：
  - 每個要求的 block 是一個 trial，編號固定（EyesClosed_pre 1、EyesOpen_pre 2、EyesClosed_post 3）；兩個 pre block 的先後沒有文件記載，trial 編號不代表時間順序。
  - 缺某個 block 的 session 保留其他 block，plan 會警告資料集不完整；本機副本有資料夾的 358 人中，208 人兩個 session 都有三個 block，150 人只有第一個 session 的 EyesClosed_pre 一個 block。
  - EDF 的開始時間是轉檔時間，所以 session 時間未知，`session_time` 特徵無法使用。
  - eye_state 標籤與 block 完全重合（兩個 block 各是一種眼睛狀態）。
- M3CV：
  - 通道名稱不在檔案內，用的是 the earlier probe code 從競賽資料頁轉述的 64 個名稱，順序沒有核實，任何以名稱選電極的 montage 都依賴這份清單。
  - 資料是預切 epoch，`onset_sec` 只是位置不是時間；adapter 標示 `precut_epochs`，plan 會在警告中列出依賴處理順序的步驟。
  - task 編號對應哪個 paradigm 沒有公開。
- `identity` 標籤（Dortmund、M3CV）是給 verification 與 identification 用的。拿來做 classification 時，within-subject protocol 會被擋下；`cross_subject` 雖然能跑，但模型從沒看過被測受試者這個類別，正確率必然是 0。

## 8. 網頁服務 eegbench serve

`eegbench serve` 把 dashboard 做成即時頁面，並能從頁面設定與送出實驗。

### 本機模式

不給 `--config` 就是本機模式。服務只監聽 `127.0.0.1`，啟動時印出紀錄資料夾、log 位置、一次性連結，並提醒「the link signs in one browser」。第一次開啟連結時，頁面會拿到一個 session credential，存在該埠的 localStorage，之後每個 API 請求都帶著它。它刻意不用 cookie，因為瀏覽器會把 127.0.0.1 的 cookie 送給同一臺機器上任何埠的程式。用過的連結或錯誤的代碼會被導回首頁。服務的 log 寫在紀錄資料夾內的 `eegbench-serve.log`。

頁面有七個分頁：

| 分頁 | 內容 |
|---|---|
| Runs | 紀錄列表，可以依任何 fingerprint 欄位篩選 |
| Compare | 可比性分組、組內每一對的差異與配對差的信賴區間、組與組之間擋下比較的欄位 |
| Sweeps | 每個分組內的 sweep |
| Run detail | 單一實驗的細節；分類任務顯示混淆矩陣，regression 顯示目標面板 |
| Protocol | 每個 fold 在哪個受試者與 session 上訓練與測試，以及 Controls 卡片 |
| Configure | 從服務的元件與欄位清單組出 spec，在送出前對每個組合（sweep point）說明會發生什麼（可以跑、已有紀錄、或被擋下與原因），可以送出單次或 sweep（grid 為全組合，paired 為逐一配對） |
| Queue | 查看送出的工作、讀工作的 log 與 spec、取消工作 |

前五頁與 `eegbench dashboard` 產生的離線單檔相同，結果來自同一個比較引擎。每個工作是佇列資料夾（預設 `<紀錄資料夾>/jobs`）下的一個子資料夾，由獨立的處理程序執行，所以服務重啟後工作仍在，會從磁碟讀回。

目前從頁面只能跑不需要本機資料的資料集，實際上就是 `synthetic`。真實資料集請用命令列的 `run` 或 `sweep`，紀錄寫進同一個資料夾後就會出現在頁面上。原因是服務目前有這些限制：

- 它不會把 `--data-root` 指定的資料夾傳給送出的工作；
- spec 不能自己設 `execution.data_roots`、`cache_dir`、`results_dir`、`num_workers`；
- spec 不能用 `extends`（服務不會讀取頁面指定的檔案，要送合併後的 spec）。

### 伺服器模式

以 `--config serve.yaml` 並設定 `mode: server` 時，服務改為監聽一個 Unix socket，由作業系統告訴服務每個連線是哪個帳號，所有能連上 socket 的人共用一個紀錄資料夾與一個佇列。瀏覽器經由 SSH 轉發連到頁面。伺服器模式需要 Linux，必須指定 `log_file`，給管理者的完整說明在 `docs/serve_deployment.md`。

### 機器資源限制

serve.yaml 的 `limits` 決定佇列與送出的 spec 能用多少資源：

| 設定項 | 意思 | 本機模式的預設 |
|---|---|---|
| `slots` | 同時跑幾個工作 | 0，表示不排隊（伺服器模式沒寫時預設一次一個） |
| `extra_slots` | Start now 可以超出 `slots` 幾個 | 1 |
| `start_now_accounts` | 可以用 Start now 的帳號 | 空白，表示不限（伺服器模式下管理者一律可以用） |
| `sweep_points` | 一次送出最多幾個點 | 200 |
| `n_jobs` | `execution.n_jobs` 的上限 | 0，表示不設上限 |
| `devices` | 允許的裝置 | 空白，表示不限 |
| `job_days` | 完成的工作資料夾保留幾天 | 0，表示不設上限 |

本機模式除了 `sweep_points` 的預設上限 200 之外沒有限制。

`n_jobs` 與 `devices` 是以工作實際會用的值判斷，不是 spec 寫了什麼：spec 沒寫 `execution.n_jobs` 時預設是 -1，也就是用上所有處理器，會超過任何上限，所以在有上限的伺服器上必須明確寫一個數字。

## 9. preset 與 demo 比較流程

### 9.1 specs/presets 裡的每個檔

| 檔案 | 內容 |
|---|---|
| `demo_milestone_chain.yaml` | SEED 里程碑的處理鏈（de_stft、Kalman、causal running mean、contrast_lag、random forest）搬到合成資料上 |
| `demo_lda.yaml` | 同上，只把模型換成 shrinkage LDA |
| `demo_band_power_logistic.yaml` | 特徵換成 log band power、模型換成 logistic regression |
| `demo_exp01_causal_z.yaml` | 基線換成 `causal_warmup_z`，即舊 exp01、exp02 的 causal z-score |
| `demo_exp09_session_z.yaml` | 基線換成 `whole_session_z`，舊 exp09 的整段 session z-score，不是 causal |
| `demo_other_recordings.yaml` | 與 demo_milestone_chain 相同，只有合成產生器的 `seed` 是 1，也就是另一份資料 |
| `design_section16.yaml` | 設計文件 `eeg_pipeline_design_20260911.md`（見第 10 節的文件索引）第 16 節的預設組態照字面寫出，供 `extends` 使用；它不是產生 0.787 的組態，差在五處，見 `docs/design_deviations.md` 第一節 |
| `sadt_fatigue_glasses4.yaml` | SADT alert 對 drowsy，glasses4_t7 電極，cross_subject，balanced accuracy |
| `ds004902_sleep_deprivation_glasses4.yaml` | ds004902 正常睡眠對睡眠剝奪，glasses4_t7 電極，cross_subject |
| `dortmund_eye_state_glasses4.yaml` | Dortmund 閉眼對睜眼，glasses4_t7 電極，同一受試者跨 session，只有一個 session 的人略過 |
| `m3cv_identity_verification.yaml` | M3CV 跨 session 身分驗證，cosine 模板，`template_k` 5，報 EER；只選兩個 session 都有的受試者 1 到 20；沒指定 montage，所以用全部通道 |

sadt、ds004902、dortmund 三個 preset 的檔名寫 glasses4，實際用的 montage 是 `glasses4_t7`（F8、FT8、T7、TP7），與 the earlier probe code 的 prepared 資料相同；`m3cv_identity_verification.yaml` 沒有指定 montage，用的是全部 64 通道。M3CV 只有 Calibration 那 20 人有第二個 session，選全部受試者時 gallery 裡會有缺 session 2 的人，plan 會擋下，所以這個 preset 把受試者限定為 1 到 20。四個都是起始組態，不是任何已發表數字的重現；加上 `--data-root` 就能直接跑，要重用檔案 checksum 時照第 2 節補上 `cache_dir`。

`specs/` 下另有 `synthetic_smoke.yaml`（第 2 節用的合成資料 smoke test）、`seed_rf_causal_baseline.yaml`（SEED 里程碑）與 `sweeps/synthetic_coverage.yaml`（把 coverage 跳過秒數掃過 0、5、10 的 sweep）。

### 9.2 demo 比較流程

`demo_*` preset 共用同一個資料集設定、protocol、task、controls 與種子，差別只在特徵處理或模型，所以它們的紀錄落在同一個可比性分組裡，正好用來看比較引擎怎麼運作。唯一的例外是 `demo_other_recordings`：它刻意把合成產生器的 `seed` 換成 1，用來示範資料不同時比較會被擋下。

```
eegbench run specs/presets/demo_milestone_chain.yaml --results-dir <資料夾>
eegbench run specs/presets/demo_lda.yaml --results-dir <資料夾>
eegbench run specs/presets/demo_exp09_session_z.yaml --results-dir <資料夾>
eegbench run specs/presets/demo_other_recordings.yaml --results-dir <資料夾>
eegbench compare <資料夾>/demo_*.json
```

2026-09-30 在本機實跑這四個 preset 再比較，輸出的重點如下（結果會隨程式修改而變，這裡只說明結構）：

1. 分組結果是 `4 record(s) in 2 comparability group(s)`：前三筆在第一組，`demo_other_recordings` 自成一組。
2. 第一組內模型不同的一對是 `demo_lda` 對 `demo_milestone_chain`。順序如此，是因為 `compare` 依命令列的順序兩兩比較，而 shell 展開 `demo_*.json` 時依字母排序（exp09、lda、milestone_chain、other_recordings）。這一對列出 `model.id: 'lda' vs 'random_forest'` 與兩邊各自的模型參數（對方沒有的參數顯示為 `not set`），`run.name` 則列在「recorded differences (not blocking)」，因為它在 tier 3。
3. 這一對有配對差的信賴區間：兩邊種子相同、受試者與計分單位相同，所以 `compare` 給出主要指標的差（前者減後者），以及以受試者為單位重抽樣 2000 次（`--paired-n` 的預設）得到的配對差 95% 信賴區間。這次 LDA 減 milestone chain 是 -0.0281，區間 [-0.0581, +0.0010] 跨過 0。
4. 整段 session z 不是 causal：`demo_exp09_session_z` 對 milestone chain 除了 `baseline.id`（以及兩個基線各自的 `eps`、`reset`）不同，還列出 `derived.causal: False vs True`。這一對另附一行 note，說明這是在把可部署的 pipeline 和用到之後時間點資料的 pipeline 放在一起比，兩者的差距在即時系統上拿不到。這次整段 z 高出 0.0486，區間 [+0.0124, +0.0967]。
5. 資料不同的組合無法比較：任一筆對 `demo_other_recordings`（例如 milestone chain 對它）都印出 `not comparable: the two runs do not share common ground`，並列出 `data.manifest` 與 `dataset.seed` 兩個不同的 tier 1 欄位。
6. 結束碼是 1，只表示紀錄分成了不只一組，不代表程式出錯。

這些結果來自合成資料，只說明 pipeline 能跑、比較引擎如何分組與擋下比較，以及選項在一個已知效應與已知偏移的資料上怎麼影響結果。它們對 EEG 沒有任何意義，不能拿來支持任何關於 EEG 方法好壞的結論。

## 10. 資料夾結構與文件索引

```
src/eegbench/
  spec/            spec 解析、schema、嚴格 YAML、fingerprint、比較
  registry.py      元件註冊：參數、旗標、legacy 值、參數說明
  epochs.py        統一的 epoch、FeatureSet、DesignMatrix 與其一致性檢查
  stream.py        處理順序（stream）與 reset 區段
  capabilities.py  adapter 回報的資料集資訊
  shortcuts.py     切分是否切斷標籤提供的捷徑（shortcut）
  datasets/        seed、synthetic、sadt、ds004902、dortmund、m3cv，以及共用的 EDF、EEGLAB 讀取器與重取樣工具
  representation/  montage、features、spatial（共變異數與切空間）、contrasts、smoother、baseline、assembly、fitted（fold-fitted 基線）
  protocols/       五種切分
  tasks/           classification、verification、identification、regression
  estimators/      各模型與 preprocessing 步驟（standard_scaler、pca、leace）
  controls/        四種對照與影響的位置
  context.py       每個 fold 拿到的東西，包括延遲讀取的波形與 preprocessing 步驟（fold step）的擬合輸入
  fitting.py       fold-fitted 的特徵處理步驟：訓練池、fit_scope、擬合結果的雜湊
  runner.py        plan（載入前的相容性檢查與 fingerprint）與 execute
  statistics.py    受試者 bootstrap、標籤置換檢定的虛無分配、materiality、決策規則
  record.py        紀錄的寫入、雜湊、載入與版本
  environment.py   程式與套件版本、外部元件的原始碼雜湊、硬體資訊
  dashboard/       dashboard 頁面
  serve/           網頁服務：設定、存取控制、路由、元件與欄位清單、送出檢查、工作佇列
specs/             可執行的 spec、preset 與 sweep
benchmarks/        seed_scale.py：以 SEED 規模的合成資料量測端對端成本
tests/             pytest 測試
docs/              設計差異、待辦、元件與 serve 的設計稿
```

文件索引：

| 文件 | 內容 |
|---|---|
| `README.md` | 英文完整參考：每個指令、結束碼、log、spec 規則、每個元件的精確定義、紀錄格式、擴充介面 |
| `the design document` | pipeline 設計文件（2026-09-11 第二版），不在本 repo 內；`design_section16.yaml` 與 `docs/design_deviations.md` 都以它為對照 |
| `docs/design_deviations.md` | 實作與上列設計文件的每一處差異與原因；第十一節是 2026-09-22 補齊元件時的定義與差異，2026-09-30 程式審查的修正也寫在這一節 |
| `docs/backlog.md` | 還沒實作的項目、需要研究決定的疑點，以及加入時要動哪一層 |
| `docs/components_architecture_design_20260922.md` | 補齊元件的架構設計，第 5 節說明與六項待決事項的關係 |
| `docs/serve_design_20260915.md` | `eegbench serve` 的設計（中文），含 Configure 與 Queue 頁的畫面 |
| `docs/serve_deployment.md` | 給管理者的伺服器模式部署說明（英文） |
| `docs/milestone_seed_0787.md` | SEED 0.787 里程碑的現況 |

## 11. 已知限制與待決事項

有六項研究取捨還沒有定案。定案之前，程式照現行行為運作：

1. 投票平手規則要不要進 fingerprint。非 epoch 計分單位投票平手時給最小的標籤代碼，這條規則目前不是 spec 欄位；改了規則只會改變 tier 3 的原始碼雜湊，experiment 識別碼不變。
2. verification 的受試者 bootstrap 加權。目前每個配對只依 probe 端受試者加權，另一種定義是同時考慮 probe 與 claimed 兩個受試者，兩者給出的區間不同。
3. block permutation。epoch 層級標籤配 `unit: cell` 的置換檢定虛無分配目前一律不允許；以時間區塊為單位的置換與分層的虛無分配還沒做。
4. 移到 tier 3 的實際作用。目前 `comparability.tiers` 只能把本來就在 tier 3 的欄位移回 tier 3；要不要讓元件宣告哪些參數不影響結果、從而可以移到 tier 3，待決。
5. golden record 的定位。`tests/golden/synthetic_tiny.json` 目前要求逐位元重現；它只當作同一環境的回歸檢查，或也當跨機器的重現基準，待決。
6. console log 延後。執行期間 console 的 log 與 Python 警告要到指令結束才印到 stderr（見 `docs/design_deviations.md` 第 51 條）；長時間的 run 在 console 上看不到即時 log，要即時 log 請加 `--log-file`。

仍在 backlog、目前沒有實作的主要項目：

- cross-frequency coupling 特徵
- importance top-k
- `cross_dataset` protocol
- 電極座標與缺通道的最近鄰替代
- 訓練池選項
- 時間區塊置換與分層的虛無分配
- SEED-IV 等其他資料集
- epoch 重疊
- 波形分批讀取（`eegnet` 在 SEED 規模會碰到記憶體峰值）
- CUDA 版 torch 的實測，以及 torch 模型的種子預算

每一條的細節與要動的層級都寫在 `docs/backlog.md`。
