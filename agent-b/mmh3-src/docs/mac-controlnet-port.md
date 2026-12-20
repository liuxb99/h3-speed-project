# Mac 原生 ControlNet 移植，第一個可驗證片段

- 對照 TELA CUDA `181e218e45b15e0d383b516f39f5855f22948f0a`，`native/src/models/h3/pipeline/encode.cpp:337–350`：控制片經同一生成畫布 decode/resize → VAE，既非文字條件，也不是加入噪聲的 reference clip。
- `native/src/models/h3/controlnet.cpp:142–166` 讀取 pruned AdaLN checkpoint 結構及注入層；`:85–100` 從投影矩陣每列保留 latent channels 對應的前 4C 欄；`:256–275` 先複製打包 hidden、替換 video patch 投影、將 keyframe/reference video 替換為 input projection bias，再計算 `c0 = h0 + before_proj(c) + before_bias`。對應 Rust packed layout 以 segment 描述，不假設硬寫 token 區間。
- `controlnet.cpp:277–296` 逐個控制區塊產生 branch hidden，`h = h + strength * (after_proj(c) + bias)`，保留 text / video / image condition，跳過所有 audio 區段。把普通 skip 誤限制為生成影片 token 會改變 R77/R78 對照基準的語意。
- `controlnet.cpp:212–217` 的 start/end 屬去噪 sigma 範圍，不是影片幀範圍。

本提交：以現有 mmap safetensors API probe pruned header/shape/注入層，不遍歷權重值，也不分配 GPU 權重；以現有 Metal Array 線性/向量/切片算子跑 branch 初始化與有選擇的 skip 加法。玩具 FP32 測試的七類 token row 精確結果已實測。這不是 BF16/INT8 端到端相符驗證；CUDA 的低精度中間捨入不能等同本測試值域。

仍未接上推理：真實權重表及 INT8 ConvRot scales 載入、VAE 編碼控制素材與 control latent 驗證、branch 獨立 block/原有 RoPE 與 modulation 核對、native DiT 迴圈注入、資源核算。應沿用 ODA `c906fee22c5797084bd5556e9349753b7c4b3888` 的內容雜湊及尺寸/權重版本/精度/後端防錯思路；首輪 Metal 編碼不可讀取 CUDA cache blob，須以 Metal 後端與實際 VAE/精度命名空間分開。0 次完整 H3，無 MP4，不修改正式配方及服務。

## 第二 checkpoint：原生 dense DiT ＋無噪控制 latent

- 使用現有 `Weights::load_selected`，每個 branch block 各使用自己 AdaLN／QK norm／dense attention／MLP 權重。在 matched base block 完成後，再加 branch skip；fused base path 在目標層先結清 pending MLP contribution。執行後 drain，確保不累積 branch blocks。真實 CUDA 順序由 `native/src/models/h3/dit.cpp:452–490, 949–1093` 核對。配置不符、非 local dense、缺 tensor、INT8 不是 ConvRot、輸入/排程不符及單區塊 checkpoint byte 超出呼叫端預算皆失敗關閉。該預算沒有替代整機安全預算。
- 既有 VideoToolbox decoder 可讀 exact CFR、exact canvas 素材，明確拒絕 fps/尺寸/影格差異；不是呼叫 reference clip 自動 resize 的路。Metal VAE 將 RGB 以 normalized posterior mean 編碼，沒有 reference posterior sampling/noise；CUDA `video_vae_encode.cpp:221–245, 455–487` 採相同類型的輸出統計。124 幀為 37 latent time positions。尚未承諾真實素材的 RGB 或 CUDA/Metal 位元相符。
- 原生 Safetensors cache key 綁定 Pose/VAE SHA-256、像素與 latent 完整 grid、fps，以及 Metal VT exact-CFR RGB FP16 mean namespace；不會誤用既有 ODA CUDA 或未來 INT8 encoder latent。提供暫存寫入和嚴格讀入 API，呼叫者仍須保證內容雜湊來源、原子發布及資源預算。
- O87 同版現有 Union2 INT8 檔頭（SHA256 `890af58bb350f0c2f6c409b1c67ea8f4196654297d037769b72de1e6f504c612`，4,531,220,608 B）實際讀證：40 組 `int8_tensorwise, convrot: true, groupsize: 256`，逐輸出 FP32 scale、pruned `adaln_basis`，注入層 0/5/10/15/20/25/30/35/40/45。這與現有 Metal INT8 ConvRot loader 格式相符，並非已載入 Mac 真實權重。
- 真機 tiny fixtures：VAE 3/3、DiT 10/10、residual 1/1；零 strength/no-control 完全一致，兩個控制 latent 產生不同受控輸出，原模式可還原。CPU header+cache 2/2，`cargo check --features metal` 通過。Strata 8080 前後 HTTP 200。沒有載入 production GPU weights、不做完整 H3、不產出 MP4、不修改現役服務。
- 仍未達成：正式 CLI／recipe 接線、帶現有 request global memory guard 的權重與 activations 聯合核算、實際 O87 checkpoint 在 Mac 前向、Spark／AnyFlow2／Metal 耗時比較及正式 MV 視覺驗收。不得將本研究分支標記為 Mac 正式生產配方。

## 研究 CLI 資源前置硬閘

沿用 R81 的 23 GiB 程序配置上限，不把這個值當全機。單一研究路徑另保留 1 GiB 重用 pool、整個既有 Union2 檔案 4,531,220,608 B（對 mmap／I/O 緩衝的保守計帳，不代表全部常駐），再保留 8 GiB 實體餘裕。23 GiB 配置時嚴格實體 free 下限 **38,890,958,976 B（36.220 GiB）**。這是允許啟動的最小物理餘裕，**不是實測整機峰值或數學上界**。局部限制另計：Pose RGB 最多 1664 MiB（1344×768×124×3×4 = 1464.75 MiB 原始 FP32 RGB，不含工作區），單 ControlBlock 1536 MiB。不可為取得通過而任意降低程序上限。

前置狀態實測：2026-12-20 Mac 128 GiB，Strata 4/4 slots 閒置、health loaded；既有 governor 預估准許（swap 22.35 GiB 穩定、free 約 27.5 GiB、磁碟 183.4 GiB），但同時 `vm_stat` 嚴格 free 26.49 GiB，小於 36.220 GiB，故研究執行仍 **BLOCKED_SAFETY**。不調低或繞過任一閘。日後須同時通過現有 governor、獨立 GPU lease 和 Strata 監督，再走原生 CLI 的局部 veto；研究分支本身不替代外層監控。

必要但尚缺的控制權重只列同檔：O87 既有 `minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors`，4,531,220,608 B，SHA256 `890af58bb350f0c2f6c409b1c67ea8f4196654297d037769b72de1e6f504c612`。Mac 的共享 ControlNet 目錄空；其他 TE、DiT、音訊及影片 VAE 和 AnyFlow2 既有檔可在本機讀，未重抓。磁碟有空間容納 4.22 GiB 私網同檔搬移並保留 100 GiB 底線，但不代表 RAM 已放行。本輪不搬權重，0 次完整生成。

## 第三 checkpoint：研究 CLI 與保護閘

在隔離 worktree 建置，不是現役 TELA 服務的命令；驗收前須由既有 Mac 全機 governor 取得單線租約並監控 Strata。CLI 額外執行嚴格 physical free/pressure/swap veto；無法證明安全就不開始，且在 VAE、各去噪步、輸出前重查。正常門檻不是加速目標，不為出片下修。

```sh
MMH3_METAL_POSE_RESEARCH=1 MMH3_METAL_BOUNDED_TE=1 MMH3_METAL_TRIM_PHASES=1 MMH3_POOL_LIMIT_GB=1 \
mmh3 generate --pose-control POSE_1344x768_124f_24fps.mp4 \
 --pose-controlnet EXISTING_UNION2_PRUNED_CONVROT.safetensors \
 --pose-rgb-budget-mib 1550 --pose-block-budget-mib 768 --vram-budget 23 \
 --attention dense --pose-strength ACTUAL_BASELINE_STRENGTH \
 --width 1344 --height 768 --frames 124 --reference EXISTING_CHARACTER.png \
 --prompt-file EXISTING_PROMPT.txt --seed ACTUAL_BASELINE_SEED --out ISOLATED_OUTPUT.mp4
```

上例骨架與模組參數仍以既有正式配方的實際數值為準；不得把範例當成已通過的生成命令。它沒有選新採樣策略，任何真機試驗先鎖 scheduler、steps、LoRA、weights 及 all input hashes。此分支未把選項公開給正式 server，也未把持久快取寫入 CLI 預設，避免尚未驗證的跨請求誤重用。

- VideoToolbox 精確模式只配置一次 `[124,768,1344,3]` FP32 RGB（1,535,901,696 B，約 1464.75 MiB）；加 32 MiB 局部保留，拒絕 metadata／解碼實際尺寸不符。生成仍需整機安全閘額外為 VT surface 與 VAE scratch 核算。
- 37×24×42 = 37,296 video rows，未計入 reference/text/audio。單一 FP32 hidden 765 MiB、QKV 3,059 MiB、expanded FFN 4,079 MiB。這些只是原始張量大小，不是峰值或總和，實際生命週期與多重緩衝仍要測。
- Union2 INT8 4,531,220,608 B，linears 約 367.5 MiB/層，BF16 after_proj 約 55.1 MiB/層，首層額外 55.1 MiB before_proj；分層讀入使用單槽，先 sync 再離開分支 cur block。整份檔案保護預算仍以全額計入，不得以單層數字取代整機 peak。
- 真機下一步：先在完全不載大型權重的狀態查安全閘，再做現有資源內的第一個有明確預算真實診斷。若要搬 Union2，只能使用已登錄的 O87 既有同 SHA 原檔、不下載新權重；若普通壓力、實體餘裕、Swap、Strata 健康或互斥條件未通過，不讀正式權重、不跑影片。不與其他 Mac 生產工作並行。

驗證：原生 VideoToolbox 從既有 H.264 MP4 解碼一幀，與原 decoder 逐值相同；尺寸不符與 raw 預算不足都拒絕。實際 `mmh3 generate` 缺研究隔離環境時 exit 1、無 MP4 落盤，訊息明確為研究模式及資源設定不足（未進入影片讀取）。現有硬閘單元測試 2/2，隔離 Metal CLI build/check 通過。

合流 CLI 真機負向測試：以 4,531,220,608 B **空白稀疏佔位檔**檢查尚未讀任何模型時的 preflight，`physical_free_bytes=26,566,688,768`、`required=38,890,958,976`、Darwin pressure 1，exit 1、無 MP4。不把空檔當權重。真正權重另以既有 `mmh3-tools inspect <union> --controlnet-for <dit>` 唯讀驗證結構，可報最大 block 檔內位元組，但不分配重模型。以實本 DiT 當不合規 ControlNet 候選時，工具確實拒絕 `missing control_proj_in.weight`。

在實際逐層載入，RTX 來源模型既有權重不改；Metal 為每層配置一個 page-aligned Region，先驗**對齊後**長度及 F_NOCACHE、每層完成 GPU fence 才放手。原生微型 DiT 10/10 含控制分支通過，另以 4-byte fixture 證實預算 4-byte 拒絕、整 page 才接納。這證明受控讀取與流程，不證明真實模型全片圖像或全機峰值。
## 第四 checkpoint：選用原生 Pose latent 快取

`--pose-cache-dir EXISTING_DIR` 選用（預設不開）。實際計算 Pose 與 VAE 檔 SHA256，不信任 CLI 輸入雜湊。沿用 macOS CryptoKit 256 KiB F_NOCACHE 讀取，避免為雜湊載入整份模型；讀取、解碼/編碼與重用前後核對檔身分、大小及修改/更動時間，變更則拒絕。使用既有 Safetensors，寫入當地獨立 0700 暫存目錄並 sync，再用 hard-link 原子發布，同 key 不覆寫。任何外來 metadata/shape/dtype、NaN、異常文件或變更均失敗關閉，不利用不可信資料填空。快取命中只跳過 Pose video decode/FP16 VAE encode，仍每個去噪步正常投影/注入 ControlNet。分開記錄 fingerprint、decode、VAE、cache hit。

CPU 路徑兩測試通過：原生已知 SHA-256 對照、來源變更拒絕，與重覆發布不覆寫、暫存清理。實際長素材冷啟／快取命中耗時、跨請求同畫質尚未量測；Native VAE FP16 不等於 ODA 的 Pose INT8 加速。

## 實檔收件與硬閘結果

O87 私網單次原檔傳送成功；Mac 端僅取授權檔名，串流雜湊並核對 **4,531,220,608 B**、SHA256 **890af58bb350f0c2f6c409b1c67ea8f4196654297d037769b72de1e6f504c612**。研究目錄隔離保存，未裝到現役模型路徑。原生 mmh3-tools inspect 對實機 DiT 驗證 PASS：hidden 5376、video latent 24 channels、control input 49 channels、10 個注入層 [0,5,10,15,20,25,30,35,40,45]，inpaint_post_norm=true；投影＋bias 4,236,288 B，最大第 0 block 504,728,352 B 原始檔內 bytes，非 GPU 峰值。

**小型 input projection：BLOCKED_SAFETY，未進入 Metal Device。** 只准已驗 4.04 MiB 投影子集，檔內上限 5 MiB、程序限額 64 MiB。一次呼叫前 Strata 4/4 閒置、既有 governor ALLOW，swap 22.35 GiB、壓力正常，但 physical free 13.43 GiB 低於既有 24 GiB 硬閘，Rust 停在取得 Device／配置前。未讀取投影權重 payload，未執行真實投影、完整影片或重試，不能視為品質 PASS 或 FAIL。後驗 Strata healthy/loaded 且 4 槽全閒；沒有 purge、停止程序或改動服務。

觀測上，在收件／雜湊前後 governor 剩餘 free 約 27.5→13.34 GiB、inactive 參考 47.61→59.49 GiB、compressed 1.72 GiB 和 swap 22.35 GiB 不變；後測 file-backed 約 52.36 GiB、系統壓力 free 指標 94%。分布支持有大量可回收頁，不證明 14 GiB 差都由該檔造成。這也不是物理 start gate 的替代數字；讓 OS 自然回收，唯讀觀察，待另行協調才重驗。

## 低記憶體 skip 工作區（研究 opt-in）

既有 h3.c 低記憶體分段邏輯的可重用原則是只保留一段活化並在段落完成後回收；mmh3 already 有 Metal 指令批次、fence、copy_rows 與 pool。新增 `MMH3_METAL_POSE_TILED_SKIP=1`（預設關閉）只針對 ControlNet skip 的後置加法，沿用同一 slice／bias add／scale／add 順序、音訊段原樣複製。各段切成 FP32 列 tile，寫入同一完整輸出，不再持有「所有分段輸出」及另一次 concat。每個 tile 結束 fence 防止後續 tile 配置堆疊；代價可能是額外 dispatch/等待。沒有把低畫質 IQ1_S、更換模型、放寬 gate 或加速時的鬼影引入這個候選。

以 hidden=5376 推算每 tile 最多 312 列；五個工作陣列 requested bytes ≤32 MiB，不含完整輸入/輸出、Metal bucket padding、pool、attention 或其他活化。672×384×124f 的 video-only 完整 hidden 約191 MiB、768×448 約255 MiB，舊 concat 至少會額外留一份所有分段的總輸出直到拷貝，因此這是局部生命週期改進，**不是實測全機峰值節省**。未減低 24／36.22 GiB 安全閘，既有原始配方不變。

唯讀 CPU tile 計畫測試確認範圍全覆蓋、每 tile 限額、音訊遮罩及錯誤尺寸拒絕；Metal CLI build 檢查通過。既有七段數值測試已加同方法逐值對照，但本輪不啟動 GPU，因此 tiled 真機等價、耗時、MP4、無鬼影仍 NOT_VERIFIED。
