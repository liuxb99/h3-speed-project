# Mac 原生 ControlNet 移植，第一個可驗證片段

- 對照 TELA CUDA `181e218e45b15e0d383b516f39f5855f22948f0a`，`native/src/models/h3/pipeline/encode.cpp:337–350`：控制片經同一生成畫布 decode/resize → VAE，既非文字條件，也不是加入噪聲的 reference clip。
- `native/src/models/h3/controlnet.cpp:142–166` 讀取 pruned AdaLN checkpoint 結構及注入層；`:85–100` 從投影矩陣每列保留 latent channels 對應的前 4C 欄；`:256–275` 先複製打包 hidden、替換 video patch 投影、將 keyframe/reference video 替換為 input projection bias，再計算 `c0 = h0 + before_proj(c) + before_bias`。對應 Rust packed layout 以 segment 描述，不假設硬寫 token 區間。
- `controlnet.cpp:277–296` 逐個控制區塊產生 branch hidden，`h = h + strength * (after_proj(c) + bias)`，保留 text / video / image condition，跳過所有 audio 區段。把普通 skip 誤限制為生成影片 token 會改變 R77/R78 對照基準的語意。
- `controlnet.cpp:212–217` 的 start/end 屬去噪 sigma 範圍，不是影片幀範圍。

本提交：以現有 mmap safetensors API probe pruned header/shape/注入層，不遍歷權重值，也不分配 GPU 權重；以現有 Metal Array 線性/向量/切片算子跑 branch 初始化與有選擇的 skip 加法。玩具 FP32 測試的七類 token row 精確結果已實測。這不是 BF16/INT8 端到端相符驗證；CUDA 的低精度中間捨入不能等同本測試值域。

仍未接上推理：真實權重表及 INT8 ConvRot scales 載入、VAE 編碼控制素材與 control latent 驗證、branch 獨立 block/原有 RoPE 與 modulation 核對、native DiT 迴圈注入、資源核算。應沿用 ODA `c906fee22c5797084bd5556e9349753b7c4b3888` 的內容雜湊及尺寸/權重版本/精度/後端防錯思路；首輪 Metal 編碼不可讀取 CUDA cache blob，須以 Metal 後端與實際 VAE/精度命名空間分開。0 次完整 H3，無 MP4，不修改正式配方及服務。
