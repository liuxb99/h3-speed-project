# Mac H3 原生 Metal 低記憶體配方 — INT8 Video VAE 調查報告（2026-12-28）

結論先行：目標 `minimax_h3_video_vae_int8_convrot.safetensors` 確為 mmh3 內建優先選用的最小 Video VAE（對比 FP16 5,207,808,496 B，INT8 2,797,685,328 B，約 0.54×）。但兩份同名副本並非同一檔案（SHA256 不同，差 13,381,856 B）；更小的成功 VAE 未找到；「整體約 10 GiB」無 124f 實測證據（僅見 RSS/小尺寸/設計目標）；Pika6 在 mmh3 中不存在（Pika H3 Flex 6-step 是 h3c/Comfy 生產配方）；生圖不共用 video VAE（獨立 image VAE）。

## 一、Git 證據

- mmh3-src（`~/AI/h3-speed-project-20261210/agent-b/mmh3-src`，分支 agent-b/mmhspeed，HEAD 102dd6c）：
  - `git log --diff-filter=A`：`models/vae/minimax_h3_video_vae_int8_convrot.safetensors` 與 `tools/models/video_vae_int8.py` 首次出現於 **03b24cd**（agent-b r4-r6，2026-12-10/11 期間的批次提交）。該提交同時是 `VIDEO_VAE_INT8_FILE` 常數首次出現。
  - `src/models.rs:23` 定義 `VIDEO_VAE_INT8_FILE`；`video_vae_path()`：`--video-vae` 明示時用明示路徑，否則 models 目錄有 INT8 檔則用 INT8，否則退 FP16。`src/bin/mmh3/main.rs` usage 明示 generate 優先 INT8。
  - `src/worker.rs:36,89-94`：worker 角色 `video_vae.h3.int8_convrot` 優先於 `video_vae.h3.fp16`。
  - `docs/models.md:16,68-70`：INT8 video VAE 來自 yniw/MiniMax-H3-mmh3；FastH3 影片上相對 FP16 解碼約 61 dB PSNR；由 `tools/models/video_vae_int8.py` 由 FP16 權重校準建構。
  - `docs/metal.md`：Metal 上 text encoder 與 video VAE 的 transformer 走 MPP/Neural Accelerators；linear-precision 預設 int8（macOS 26+）、attention 預設 fp16；FP32 為參照模式。
- h3c（`~/AI/h3c_mac_20261125/h3c`）：
  - Pika H3 Flex 6-step 配方真值表 `docs/research/production_assets_audit_20261205.md`（@1d79d92）：生產 workflow 為 ComfyUI（MPS 兼容版），LoRA strength 1.0，含 rho-erratum 更正；其 VAE 來源為 Comfy/pristine FP16 體系，h3c 原生對應為 GGUF/IQ1_S DiT + convrot sidecar（`2c4064c` Pika H3 Flex Ref2VA convrot-int8 + 6-step adapter）。
  - h3c 設計文件 `docs/design/2026-11-25_低記憶體串流引擎設計_v4.md:20`：「階段生命週期…VAE（tile ≤10GiB）」——10 GiB 為設計上限目標，非實測峰值。
  - `docs/research/image_stack_port_20261206.md:65`：註記 int8 convrot decoder Metal -1797 崩潰（h3.c 引擎，當時阻塞）；`h3c R23 sol_vae low-memory decode` 預估 1344×768×124 峰值 3.36+1.27 GiB（預估，實跑 queued）。

## 二、本機證據

| 檔案 | bytes | SHA256 | 結構 |
|---|---|---|---|
| `~/AI/h3-speed-project-20261210/agent-b/mmh3-src/models/vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2,797,685,328 | 7c0b2e270d4b04923c7bbc07358a842b19255635fb08792210f36355e2c6adfd | 850 tensors：F32×288、F16×274、I8×144、U8×144 |
| `~/ComfyUI-Shared/models/vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2,811,065,184 | 52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e | 850 tensors：F32×527、F16×35、I8×144、U8×144 |
| `~/ComfyUI-Shared/models/vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522 | 562 tensors 全 F16 |

- mmh3 正式執行檔：`target/release/mmh3`（10,533,312 B，2026-12-12 03:36）；`mmh3-tools`（8,337,168 B，2026-12-12 10:53）。`mmh3-tools device`：Apple M5 Max、tensor operations true、單進程可用記憶體 115.45 GB。
- 退回邏輯（靜默退回存在）：`video_vae_path()` 在 models 目錄缺 INT8 檔時自動用 FP16（無警告）；`--video-vae fp16` 可強制；`--video-vae none`（DWD 路徑）跳過 video VAE 解碼。DWD 的首/尾幀條件仍需 video VAE encoder。
- Image（生圖）：`mmh3 image` 用獨立 image DiT + `minimax_h3_image_vae_fp16.safetensors`（1.2 GB，預設），可選 `minimax_h3_image_vae_int8_convrot`（63 dB PSNR，僅略快）——與 video VAE 無共用。
- Director/TELA/配方選擇器：本輪對 `~/AI/director-unified-sources`、`~/AI/director-h3-os-available-20261225` grep `video_vae|int8_convrot|--video-vae` 無命中；Director 層未在這些目錄明示 VAE 選擇（UNKNOWN：Director 實際調用的 mmh3 models 目錄/預設未在這兩個目錄落盤）。

## 三、配方盤點（mmh3，Mac M5 Max 128GB，Strata 常駐）

### Turbo4（lightx2v Turbo LoRA）
- 定義：`docs/lightx2v-turbo.md`：4 步、shift-video 6 / shift-audio 3、INT8/FP8 attention、Sol-Attn 從第 1 步；LoRA `minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16`（rank 128，qkv 384），作用於 INT8 權重。
- 解析度/幀數：訓練為 768p；Mac 實測僅「one prompt and seed only」視覺比較（上游文件自述）。
- VAE 配置：未單獨指定，沿 `video_vae_path()` 預設（INT8 在場即用）。無 Mac 124f 完整 e2e/峰值記憶體專屬數據。
- 畫質驗收：僅視覺對比（DGX Spark 1344×768×124f 81s 每步 14s 為上游參考，非 Mac）。

### Pika6（Pika H3 Flex 6-step）
- mmh3 中不存在 Pika6 配方（grep 無 pika 配方；mmh3 schedule 僅 uniform/taomate/pih3/anyflow2）。Pika H3 Flex 6-step 屬 h3c/Comfy 生產鏈（Ref2VA，LoRA strength 1.0，rho-erratum 更正）；其 VAE 為 FP16 體系 / h3.c convrot 移植，生產數據見 production_assets_audit_20261205.md。
- Mac 原生 6-step 實證：h3c R18 首支真 MP4 階段（640×352×22f 階梯，Strata 97/97 sha 穩定）；未達 1344×768×124f×6-step 全量（階梯未完成）。

### AnyFlow2
- 定義：`src/generation.rs:434-439` + `src/metal.rs:124-147`：固定 4 步，head bank 在蒸餾 sigma 材質化；shift 必須 12/3（否則報錯）；`--schedule anyflow2` 固定 4 步、禁止 --steps。
- VAE：沿 `video_vae_path()` 預設（INT8 在場即用）。無 Mac 124f 專屬 e2e/峰值數據記錄。

### 其他 mmh3 配方實測（agent-a/b，1344×768×124f，除註明）
- FastH3（4 步，VSA）：agent-a T3 mmh3 resident cold+warm PASS：256.5 / 269.4 / 210.2 s（DiT reuse 驗證）；cold 期間 wired 40.3 GB、compressor 20.4 GB、swap used 27.1 GB。agent-b T1 FastH3 e2e 48.8 s、peak RSS 12.7 GB（小尺寸）。
- piH3（2 步，video VAE）：agent-b T3 piH3VAE 124f PASS 145.2 s、peak RSS 15.5 GB；DWD 90f PASS 68.7 s、124f refiner FAIL（packed matrix shape mismatch）。
- PDMD（2 步）：agent-b T2 69.6 s、peak RSS 8.5 GB（T2 尺寸）。
- T1 DWD：33.5–35.5 s、peak RSS 12.4–15.8 GB。

### 「整體約 10 GiB 或更低」
- 未找到 124f 實測總峰值 ≤10 GiB 的配方：所有 124f 實測 peak RSS 均 ≥14.8 GB（且 RSS 不含 Metal IOMemory，agent-a MEMORY_BUDGET 註 mmh3 server RSS 僅 3.6 GB、模型走 Metal IOMemory）。
- 10 GiB 出現處：(a) rgov swap warn 10 GB（閘門門檻，非配方峰值）；(b) h3c 設計文件 VAE tile ≤10GiB（設計目標）；(c) h3capp GGUF survey SSD streaming 模式 peak 8.5–9 GiB（TE 階段，GGUF DiT 串流，非 mmh3 INT8 配方）。
- 22 幀測試（h3c R18 階梯 640×352×22f）記憶體結果不代表 124f 正式成果（已按要求標記，不作結論）。

## 四、是否最小 / 更小 VAE
- mmh3 盤點 Video VAE：FP16 5.21 GB（562 tensors）；INT8 ConvRot 2.80 GB（850 tensors，含 I8/U8 權重）。INT8 為現有兩種中最小，且 `video_vae_path()` 優先選它。
- 更小且成功出片的 VAE：未找到。無 IQ4/Q4/NVFP4 video VAE 實測出片記錄；image VAE 的 INT8 版僅 63 dB PSNR 且非 video VAE。

## 五、三套有效配方推薦（Mac 日常）

1. **畫質最好**：FastH3 4-step + VSA，INT8 video VAE（61 dB PSNR vs FP16），agent-a 1344×768×124f cold+warm PASS（256.5/269.4/210.2 s）。代價：全 INT8 集合碟上 ~50.5 GB、常駐時 compressor/swap 單調爬升（每 req +2~5 GB）。
2. **速度最快**：piH3 2-step（video VAE 模式）145.2 s / 124f 1344×768（agent-b，peak RSS 15.5 GB）；DWD 90f 68.7 s 但 124f refiner 上限。
3. **記憶體最低**：PDMD 2-step（T2 實測 peak RSS 8.5 GB）或 AnyFlow2 4-step（固定 shift 12/3，尚缺 124f Mac 峰值實測）；mmh3 集合中 Video VAE INT8（2.6–2.8 GB）+ DiT INT8 19.5 GB 為主要常駐項。

**推薦日常正式預設**：mmh3 generate + FastH3 patch（4 步、VSA、Metal 預設精度）、`--models` 指向含 `minimax_h3_video_vae_int8_convrot.safetensors` 的目錄、**不加** `--video-vae`（讓 `video_vae_path()` 自動選 INT8）、1344×768×124f 時以 rgov /admit 閘門放行、Strata 保護不動。若需最快出片改 piH3 2-step（video VAE 模式，避 DWD refiner 124f 上限）。

## 六、共用 INT8 VAE 驗證（生圖/視頻/首幀/參考圖/Pose/多人舞蹈/批次）
- 視頻（T2V/FL2VA）：✅ `video_vae_path()` 預設 INT8（generate 路徑，含首/尾幀條件的 VAE encoder）。
- 參考圖（Ref2VA）：✅ 同 generate 路徑，INT8 VAE 解碼；h3c Pika Flex Ref2VA 亦有 6-step 實證。
- 首幀（FL2VA）：✅ `--first-frame` 走 VAE encoder（DWD 需 `--video-vae int8` 明示；video VAE 模式預設）。
- 生圖：❌ 不共用：`mmh3 image` 用獨立 image VAE（FP16 預設 / 可選 image INT8），DiT 亦獨立。
- Pose / 多人舞蹈：UNKNOWN：mmh3 docs 無 pose 專屬配方/出片記錄；h3c 有 `research/mac-pose-*` 分支（bounded-dit / after-encode-trim 等），但未見 INT8 video VAE 專屬出片日誌。
- 批次：✅ agent-d d3-batch 全解析度 1344×768×124f 十鏡 10/10 PASS（均值 ~256 s）；agent-a resident server 3 連發 PASS。批次時需注意 swap 單調爬升（>8–10 req 觸 swap hard DENY）。

## 七、尚未驗證事項
1. 兩份 INT8 副本差異來源：ComfyUI-Shared 版 F32×527（mmh3 版 F32×288+F16×274）——是否同一校準的不同存檔/轉存，及哪份為 mmh3 實際加載（取決 --models 指向）。
2. Turbo4 / AnyFlow2 的 Mac 1344×768×124f e2e、峰值（RSS + Metal IOMemory + swap）、畫質定量驗收（僅 Turbo4 上游 DGX 81 s、AnyFlow2 無專屬數據）。
3. Pose / 多人舞蹈用 INT8 video VAE 出片（mmh3 側無記錄）。
4. Director / TELA / 配方選擇器實際傳入的 `--models` 與 `--video-vae`（本輪目錄 grep 無命中）。
5. h3c R23 sol_vae 低記憶體解碼 1344×768×124 預估 3.36+1.27 GiB 的實跑。
6. 22 幀階梯（h3c R18）與 124f 的峰值對比：22f 數據不作 124f 結論。

## 八、統一新任務預設配方的最小修改方案
1. 固定單一 `--models` 目錄（取 mmh3-src/models，含 INT8 video VAE 7c0b2e27… 版），刪除/不混用 ComfyUI-Shared 版（避免同名異 SHA 混淆）。
2. 新任務預設命令不帶 `--video-vae`（自動 INT8），僅在需對照時明示 `--video-vae fp16`。
3. 預設配方：FastH3 4-step + VSA（畫質）/ piH3 2-step（速度）；1344×768×124f 前先 rgov /admit。
4. 不改 Strata / Hermes Gateway / Director / RDC 任何配置（本輪僅調查，未改動）。
