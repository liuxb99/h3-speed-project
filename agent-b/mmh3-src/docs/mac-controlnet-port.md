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
