# Agent D 報告：SparkStreamer Metal 移植可行性審計

日期：2026-12-10（CST）｜分支：`agent-d/sparkstreamer-metal`｜任務：deleg_acb64150
標記慣例：**FACT**＝可直接驗證（原始碼/檔案/官方文件）；**INFERENCE**＝合理推論；**UNKNOWN**＝查無來源。
本報告由前一代理（250 次 API 呼叫之研究） findings + 本輪源碼抽驗共同構成；所有 file:line 引用皆在本輪對 `agent-d/src/SparkDiffusion-main/` 實際 grep 確認過。

---

## 1. 官方權重審計

### 1.1 HF repo 結構【FACT】

Repo：`alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8`（gated，需接受條款）。本地中繼資料：`agent-d/src/hf_meta/`。

| 路徑 | 大小 | 內容 |
|---|---:|---|
| `adapter.pt` | 7.74 GiB | live QAT MXFP8 adapter（step 600，推理用）【FACT: PROVENANCE.json】 |
| `ema.pt` | 15.48 GiB | FP32 rank-local EMA shadow |
| `merged/transformer/*.safetensors` ×10 shards | 44.35 GiB | 單卡打包合併 transformer（index total_size = 47,621,548,480 B）【FACT】 |
| `merged/writer/writer_correction.safetensors` | 7.73 GiB | SGF+ writer correction（rank=384/alpha=384，`merged__writer__manifest.json`）【FACT】 |
| `merged/` 合計 | **52.08 GiB** | 含 LICENSE/NOTICE/config sidecar【FACT: merged__PROVENANCE.json】 |
| repo 根合計（含 adapter+ema） | ≈75.3 GiB | 【INFERENCE：加總上表】 |

模型本體：MiniMax-H3 33B（33,122,992,896 參數；BF16 33.1B + FP32 17.2M，`checkpoint-manifest.json` parameter_inventory）【FACT】。Stage-7 checkpoint（`causal-few-rola-d2-dmd-cd-sgfplus-extrap`, step 600），七個訓練階段只 released stage 7【FACT: README】。

### 1.2 MXFP8 格式【FACT，本輪源碼+v2 雙重驗證】

- 合併權重以 **`weight_codes`（U8，FP8-E4M3）+ `weight_scales`（U8，E8M0，每 32 個元素一個）** 儲存。index 中 300 個 codes + 300 個 scales tensor（如 `transformer_blocks.0.attn.to_k.weight_codes` shape `[7168,5376]` U8、對應 `weight_scales` `[7168,168]` U8）【FACT：本輪 HTTP range 讀 shard-1 header 實測】。
- 量化核心：`sparkstreamer/serving/quantization.py`（`_mxfp8_kernel`、`_e8m0_f32`、`_e4m3_f32`、`_mxfp8_gemm_kernel`，L25–232）；QAT fake-quant 在 `sparkstreamer/backends/minimax_h3/qat_triton.py`（`_mxfp8_kernel` L28、`mxfp8_rows` L67）與 serving 端 `pipeline.py` 的 `_quantize_mxfp8_rows`（L735）【FACT】。
- 只 Quantize attention/FFN 的 LoRA/RoLA projections（`h3-qat.v1` record：block-32 scales, group size 128）；base 主體為 BF16 + FP32 I/O/timestep（`parameter_dtype_profile: bfloat16-blocks+float32-io-timestep-v1`）【FACT】。
- **Apple Silicon 無原生 MXFP8 MMA**（MPS/Metal 無 E4M3/E8M0 區塊縮放矩陣加速器）【INFERENCE：MPSGraph 無 MXFP8 op；Metal 3 無对应 scaled type】→ Metal 路徑必須在載入時 **dequant 成 BF16**（`value = E8M0_scale × E4M3_code`）或寫自訂 dequant kernel。本輪 dry-run 已驗證位元解碼數學（見第 7 節）【FACT：scripts/mxfp8_dryrun.py 實測輸出】。

### 1.3 Apple Silicon 可載入性【INFERENCE】

- 權重是標準 safetensors + PyTorch tensor，`torch` MPS backend 可讀；無 CUDA-only 格式鎖。真正的障礙是 **dequant kernel 是 Triton**（`quantization.py`/`qat_triton.py` 全部 `@triton.jit`），Apple Silicon 無 Triton CUDA 後端可用於这些 kernel → 需 (a) 離線轉 BF16（推薦，見第 7 節），或 (b) MPSGraph/MTL 重寫 dequant。
- 記憶體：dequant-to-BF16 上限 ≈61.7 GiB（33.1B×2B）；打包 FP8 44.35 GiB。128GB Mac 上與 Strata 共存需分時/admit（見第 4、6 節）【INFERENCE】。

### 1.4 下載大小表【FACT：merged__PROVENANCE.json 實測 bytes】

| 檔案 | GiB |
|---|---:|
| transformer shard 01–10 | 4.77 / 4.53 / 4.80 / 4.61 / 4.80 / 4.61 / 4.80 / 4.61 / 4.80 / 2.04 |
| writer_correction.safetensors | 7.73 |
| adapter.pt | 7.74 |
| ema.pt | 15.48 |
| **merged/ 最小可跑集合（不含 adapter/ema）** | **52.08** |
| 全 repo | ≈75.3 |

註：官方單卡需求声明为 32 GiB GPU（README「Single-card (32 GiB) serving」）【FACT】——那是 H100/A6000 等級；Mac 統一記憶體需另計。

---

## 2. RoLA 稀疏注意力審計

### 2.1 核心實作【FACT，本輪 grep 確認】

- **Triton block-sparse kernel**：`sparkstreamer/serving/rola_sparse_exact.py` — `_bsa_fwd_kernel`（L53）、`_compact_boolean_map_kernel`（L97，LUT 壓縮）、发射點 L129/L199；`block_size: int = 64`（L151）。
- **Hopper TMA 變體**：`sparkstreamer/serving/hopper_kernels.py` — `_bsa_fwd_tma`（L14），綁 SM90（TMA）【FACT】。
- **gate/fuse**：`sparkstreamer/serving/attention.py` — `fused_gate`（L288 起，`_gate_fusion` Triton kernel：sigmoid gate × low-rank 分支融合）、`SparkARServingRoLa` 在 `rola.py`（`block_size: int = 64` L42；provider 有 triton/flashinfer/torch，flashinfer 路徑要求 block_size==64 L57）。
- **合併權重設定**【FACT：merged config】：`sparkstreamer_rola_rank=128`、`topk_ratio=0.1`（90% 稀疏）、`block_size=64`、`dense_chunks=2`（前 2 chunk dense）、`force_current_block=true`。注意 RoLA 投影 rank=128，與 LoRA rank=384 是不同東西（見 2.3）。
- 演算法：LUT 選 top-k key blocks + 強制 prefix/current block；RoLA 另有 low-rank 分支（proj_q/proj_k rank 128，見 shard-1 中 `blocks.0.attn.rola.proj_q.weight` shape `[128,128]` BF16）【FACT】。

### 2.2 CUDA 依賴【FACT】

`_bsa_fwd_kernel`/`_compact_boolean_map_kernel`/TMA 變體全為 Triton；TMA 版限 Hopper。Apple Silicon：Triton 無 Metal 後端（或僅實驗性）→ 需重寫。

### 2.3 Metal 移植路徑【INFERENCE】

1. **正確性基線（最先做）**：`torch.nn.functional.scaled_dot_product_attention` + block mask。repo 已有純 torch fallback：`sparkstreamer/backends/minimax_h3/torch_mask.py`（flex_attention `BlockMask.from_kv_blocks`，L234）與 `rola.py` 的 `provider="torch"` 分支（tests 证实 `fallback="dense"/"torch"` 可用）。先用 dense/blocked SDPA 對拍 CUDA 參考輸出。
2. **MPSGraph**：block-sparse attention 可用 MPSGraph graph + gather/segment 實作；工作量大但效能較佳。
3. **自訂 MTL kernel**：最完整移植（對應 `_bsa_fwd_kernel` 語意：LUT 選 block → 對所選 block 做 flash-attention 風格 online softmax）。建議最後做。

### 2.4 「RoPE-384」名稱查證【INFERENCE：誤稱】

字串 `RoPE-384` 在 codebase/paper/README grep **0 次命中**（本輪再驗：`grep -rin "rope.384|384.*rope"` 無结果）。實際結構：
- head_dim=128（`backends/minimax_h3/config.py` L150 `("attention_head_dim", 128)`）。
- **MM-RoPE 只作用於前 96 通道**：`fused_rope_prope(..., rot=96)`（attention.py L234；`can_fuse` 檢查 `cos.shape[-1] != 96` L261；width 128 檢查 L237）→ 最後 32 通道走 **PRoPE（camera fusion）**（`cam` 矩徑、segment matrices；L999–1070 呼叫點）。
- 384 是 **LoRA rank**：`backends/minimax_h3/config.py` L172 `rank = 384`；`lora.py` L189「H3 adapter requires rank=alpha=384」；writer manifest rank=384/alpha=384；`pipeline.py` L1103「about 7.4 GiB for all 50 blocks at rank 384」。target=block_qkvo_ffn、312 個 linear modules（前一代理研究，與 lora.py contract 一致）【FACT】。
- 串流位置編碼本體：`native_video_position_grid`（transformer.py L370）+ `_WINDOW_ROTARY_CACHE`（attention.py L438，快取 key 含 `local_frames=(index-first+1)*5`，即每 latent block 5 幀 cadence `(1,4,4,4,4)`×5/3，transformer.py L394–397）【FACT】。

---

## 3. 串流 Scheduler 審計

### 3.1 Chunk-causal 去噪【FACT】

- `pipeline.py`：`DENOISING_STEPS = 4`（L258/L382）；固定排程 `stage2_timesteps`：`linspace(1,0,5)` base_sigma（L393–394），自訂 timesteps/sigmas 會被拒（L282–283）「fixed schedule」。
- 每 chunk：4 步去噪 → 1 次 commit forward（`commit(clean, ones)` L457/L511/L541）；非有限值偵測 `FloatingPointError`（L447/L510/L540）。AV 路徑 video/audio 分離 commit（L522–541）。
- 幾何：158 幀窗口（`h3.158f.av1`）、768×1344@24fps、32kHz stereo；`chunk_latents=5`、`audio_lag_latents=12`、`audio_layout=chunk_causal`（merged config + checkpoint-manifest）【FACT】。

### 3.2 位置編碼 / 狀態機【FACT】

- `SparkARPackedLayout`（transformer.py L403）：position_ids/token_tags/video/audio/text/condition indices；`build_layout` 把 text→(condition video rows)→audio→noisy video 串成單一序列，文字長度作為時間 origin。
- 串流狀態：`SparkARAttentionContext`（attention.py L450）持有 chunk_index、prefix_rotary、window_rotaries、segment cameras、prope matrices、rola、av_plan；`prepare_sparkar_rotaries`（L473）以 HISTORY_CHUNKS=5（cache.py L171，env `SPARKSTREAMER_HISTORY_CHUNKS`）滑動窗口，rotary 快取於 `_WINDOW_ROTARY_CACHE`。
- Scheduler/狀態機在 vLLM-Omni serving 層（`plugin.py` 註冊 `OMNI_PIPELINES`/`register_diffusion_model`）；native 路徑（`--set checkpoint.weight_source=live`）不經 vLLM-Omni → Metal 移植可走 native 路徑避開 serving 框架【INFERENCE：README 兩環境描述支持】。

### 3.3 SGF+（stage-gated forcing）【FACT】

`build_correction(denoiser, writer)`（pipeline.py L989）：writer correction 與 denoiser LoRA 做形状校驗後組 correction；`sparkstreamer_sgf_plus_split_rola=true`（merged config）。移植時 writer correction（7.73 GiB）是額外權重，需一併處理。

---

## 4. KV Cache 審計

### 4.1 快取策略【FACT】

- `sparkstreamer/serving/cache.py`：`SparkARServingKVCache`（L275）— per-layer、per-chunk raw KV（`history(layer, chunk_index)` 回 `(chunk_index, K, V)` list）；`HISTORY_CHUNKS=5` 滑動窗（L171、L321 `[-HISTORY_CHUNKS:]`）。
- `StreamingBlockStager`/`_HostWindowStager`（L56/L208）：host（CPU/RAM） residency + GPU chunk prefetch — 即 **KV 可整窗放 host RAM**，GPU 只留少量 chunk（`SPARKSTREAMER_KV_OFFLOAD`、`gpu_chunks` 自適應，pipeline.py L2690–2712）。
- 公式 `kv_window_bytes = layers × chunks × rows × 2(K+V) × heads × head_dim × itemsize`（L187–196），預設 heads=56、head_dim=128、itemsize=2(BF16)。

### 4.2 記憶體footprint（本輪實算）【FACT：公式+參數實算】

rows/chunk = 5 × (H/32) × (W/32)：

| 解析度 | rows/chunk | 6-chunk KV window (BF16) |
|---|---:|---:|
| 768×1344 (T3) | 5,040 | **40.4 GiB** |
| 960×544 (T2) | 2,550 | 20.4 GiB |
| 768×448 (T1) | 1,680 | 13.5 GiB |

### 4.3 128GB 是否放得下【INFERENCE】

- 權重：FP8 打包 44.35 GiB（或 dequant BF16 ≈61.7 GiB 上限；實際 mixed：只有 300 個 projection tensors 是 FP8，base BF16 → 介於兩者之间，約 50–55 GiB 量級）+ writer correction 7.73 GiB + KV window 40.4 GiB (T3) + activations/VAE/TE ≈10 GiB → **T3 全 resident 約 100–115 GiB，128GB 理論可容但與 Strata（常駐數 GiB–十數 GiB）共存時極緊**。
- 既有對策直接可用：KV offload 到 host（`_HostWindowStager`）+ `dense_chunks=2` + gpu_chunks 自適應 → Mac 上建議 **KV 全放統一記憶體（Mac 統一記憶體本就 host=device，offload 成本僅带宽）**，重點是控制峰值不觸發 swap 風暴（目前 swap ~24GB 警戒）。
- 結論：**128GB fit = 可行但需 T3 以下或分時**；T2（960×544） comfortably fits；T3 需配合 Strata admit gate（rgov heavy_wired_gate）【INFERENCE】。

---

## 5. vLLM-Omni 依賴分析

### 5.1 CUDA-bound / 可剝離分類【FACT：import 扫描】

| 層 | 檔案 | 依賴 | 可剝離性 |
|---|---|---|---|
| Serving 編排 | `serving/plugin.py`、`pipeline.py`（L10–16、55–59、139、1932 imports） | `vllm_omni.config/registry/inputs`、`vllm.distributed`（TP/SP）、`vllm.model_executor.layers.linear`、offloader | **可剝離**：純編排/註冊/parallel，Mac 單卡走 native 路徑即繞過 |
| Triton kernels | `serving/attention.py`、`hopper_kernels.py`、`rola_sparse_exact.py`、`quantization.py`、`backends/minimax_h3/qat_triton.py`、`sparkdiffusion/ops/fused_kernel/*`、`ops/quantization/fp8_linear.py` | `triton`（CUDA） | **需移植**（DiT 數學核心：fused RoPE+PRoPE、gate fusion、block-sparse、MXFP8 GEMM/dequant） |
| flash_attn | `backends/minimax_h3/model.py` L226/L422 | `flash_attn_func` | 替代：SDPA/MPSGraph（model.py 已有非 flash 分支路徑）【INFERENCE】 |
| flex_attention | `backends/minimax_h3/torch_mask.py` | torch flex（CPU/CUDA 實作；MPS 支援有限） | 已有 torch fallback 可當正確性基線 |
| 純 torch 參考實作 | `backends/minimax_h3/torch_prope.py`（logd4_relative_viewmats、SE3/K inversion 等） | torch only | **直接可用**＝Metal 正確性 gold standard |

### 5.2 結論【INFERENCE】

vLLM-Omni 匯聚點集中在 serving pipeline 層（plugin/cache/rola/quantization 路徑），屬可替換編排；**真正要移植的是 DiT 數學核心**：RoPE(96)/PRoPE(32)/RoLA block-sparse/MXFP8 dequant/KV staging/4-step 固定排程。`torch_prope.py` + `torch_mask.py` 提供純 torch 參考，讓 Metal 移植可以「先對拍、後加速」。

---

## 6. Metal 移植可行性總判定 + 分階段路線圖

### 總判定【INFERENCE】

**可行，中高難度**。理由：(1) 權重格式標準（safetensors + U8 codes/scales），dequant 數學簡單且本輪已驗證；(2) 所有核心 kernel 有純 torch 參考實作可對拍；(3) 4-step 固定排程 + chunk-causal 狀態機邏輯明確、不依賴 CUDA 特性；(4) 主要工作量在三個 Triton kernel 群的 Metal 重寫（fused rope+prope、block-sparse RoLA、MXFP8 dequant/GEMM），以及绕开 vLLM-Omni 的 native 推理路徑。風險：效能目標（BENCH_SPEC T3 ≤180s→90s）取決於 MTL kernel 品質與統一記憶體带宽；T3 KV 40 GiB 與 Strata 共存需 admit 分時。

### 分階段路線圖（每階段含驗收標準）

| 階段 | 內容 | 驗收標準 |
|---|---|---|
| P0 權重轉換 | 離線 script：10 shards MXFP8→BF16（E8M0×E4M3），輸出可被 torch-MPS 載入的 safetensors；含 writer correction 合併策略決定 | dry-run 位元解碼樣本與 CUDA 參考值 bit-level 一致（對 `quantization.py` `_mxfp8_tile` 邏輯）；轉換後權重載入無 missing/unexpected keys |
| P1 正確性基線 | Native（非 vLLM-Omni）推理路徑 + torch/MPS SDPA + `torch_mask.py` block mask + `torch_prope.py`；單 chunk 前向 | 與 CUDA reference（同 seed 同 prompt）per-layer cosine ≥0.999；4 步排程時間戳與 `stage2_timesteps` 一致 |
| P2 端到端短片 | T1（768×448×49f）端到端：TE→DiT×4step/chunk→VAE→MP4 | BENCH_SPEC T1 全流程跑通，記錄逐項時間；輸出可播放、與 CUDA 輸出 SSIM>0.9（同 prompt 對拍） |
| P3 RoLA 稀疏化 | block-sparse（LUT top-k + force prefix/current）以 MPSGraph 或 MTL kernel 實作，替代 dense SDPA | 稀疏 vs dense 輸出差异在 RoLA 容差內（參考 paper parity 資料：FP8 vs BF16 SSIM 0.756 量級）；attention 時間下降 ≥1.2× |
| P4 效能打磨 | fused rope+prope / gate fusion MTL kernel；KV 統一記憶體駐留策略；dequant-on-the-fly vs 離線 BF16 取捨 | T2（960×544×124f）≤ 目標；T3 ≤180s（第一階段目標）；Strata 8080 前後 health 零變化 |
| P5 穩定性 | 連續 10 支 T2（BENCH_SPEC 協議） | 0 失敗；RSS/swap 漂移記錄；不需重啟程序 |

---

## 7. 原型規劃：RoPE-96 / MXFP8 dequant 轉換腳本 dry-run

### 7.1 已完成的 dry-run【FACT：本輪實際執行】

腳本：`agent-d/scripts/mxfp8_dryrun.py`（輸出 log：`agent-d/scripts/mxfp8_dryrun_output.log`）。**不下載完整權重**，只用 HTTP range 讀 shard-1 的 safetensors header + 少量 bytes：

實測結果：
- shard-1 含 502 tensors：21 個 `weight_codes`（U8，如 `[7168,5376]`）、21 個 `weight_scales`（U8，`[7168,168]`＝K/32）、448 BF16、12 FP32。
- 位元解碼驗證：`scale[0]=86 → 2^(86-127)=4.55e-13`；`e4m3(20)=4.688e-2` 等；mid-row sample：scale=117→9.77e-4，dequant 值 `1.406e-1, 7.031e-2, -1.562e-1, -5.859e-2`（合理權重量級）。
- 轉換成本估算：每元素 1B code + 1/32 B scale → 2B BF16，**膨脹 ×1.939**；全模型 dequant-to-BF16 上限 61.7 GiB（33.12B×2B），打包 44.35 GiB。

### 7.2 RoPE-96 原型要點【INFERENCE→待實作】

- MM-RoPE：96 維（48 組 cos/sin for 96/2? 實作上 `cos.shape[-1]==96` 表示 96 個頻率維度），輸入 `native_video_position_grid` 的 (t,h,w) 3D 位置；Metal 版可用 MTLBuffer 預計算 cos/sin table（`_WINDOW_ROTARY_CACHE` 語意：per (local_frames,H,W,patch,origin,device) 快取）。
- PRoPE：32 通道 × camera matrix（stride-16 .row 佈局，`fused_rope_prope` L244 檢查）；`torch_prope.py` 有純 torch 參考（logd4 viewmats、SE3/K inversion）可直接對拍。
- 建議順序：P0 轉換腳本先做（纯 numpy/torch CPU 即可完成，不需 Metal），産出 BF16 權重後 P1 才需要 GPU/Metal。

### 7.3 未驗證聲明的處理【UNKNOWN】

- **「28.18 / 33.97 分鐘」聲明的出處**：前一代理搜尋 50+ 來源（arXiv PDF+HTML 2612.04263、HF model card、GitHub code search、vLLM-Omni、SGLang、LMSYS、MiniMax/NVIDIA 文件、中文媒體）均無此數字出處。本輪再驗：本地 README/程式碼 grep `28.18|33.97` **0 命中**。最接近的比對：NVIDIA Sol-H3 頁面有 **28.180 秒**（1×B300、10s 影片、4 steps）→ 懷疑是單位/來源混淆（秒↔分鐘、他模型↔SparkStreamer）。33.97 無任何比對。**結論：標記 UNKNOWN，不採信、不引用。**
- 對照組：**22× 加速声明已驗證**【FACT】：arXiv 2612.04263 — 20s/481 幀 rollout，4×H200 DiT 33.0s vs native H3 50-step 726.9s＝22.0×；4×RTX5090 25.0×（79.98s vs ~2000s）。分解：chunk-causal 4-step 13.9×、RoLA 1.37×、MXFP8 1.16×（HF README 表格同 Numbers：dense-bf16 52.4s → sparse-fp8 33.0s，1.588×；distill 13.87×）。

---

## 附：本輪抽驗證據索引（file:line）

| 聲稱 | 證據 |
|---|---|
| LoRA rank=384 | `backends/minimax_h3/config.py:172`、`lora.py:189`、`pipeline.py:1103`、`merged__writer__manifest.json` |
| MM-RoPE rot=96 / width128 | `serving/attention.py:234,237,261`（`fused_rope_prope`、`can_fuse`） |
| _WINDOW_ROTARY_CACHE / 5-frame cadence | `serving/attention.py:438,501-512`、`transformer.py:394-397` |
| RoLA block_size=64 | `serving/rola.py:42`、`rola_sparse_exact.py:151`、merged config `sparkstreamer_rola_block_size` |
| BSA kernel + LUT compaction | `rola_sparse_exact.py:53,97,129,199`、`hopper_kernels.py:14` |
| MXFP8 E4M3×E8M0 | `quantization.py:25-232`、`qat_triton.py:28-67`；shard-1 header 實測 |
| 4-step 固定排程 | `pipeline.py:258,382,393-394` |
| KV 公式/5-chunk 窗 | `cache.py:171,187-196,321` |
| vLLM-Omni import 集中 serving 層 | `plugin.py:10-59`、`pipeline.py:10,139,1932` |
| 純 torch 參考 | `torch_prope.py`、`torch_mask.py:23,234` |