# Phase 3 研發帳本（LEDGER）

主智能體：Hermes（單一，非群組）。分支：phase3/main（自 agent-a/h3speed @102dd6c 分出）。
固定規格：1344×768、124f、AnyFlow2 四步、完整有聲 MP4。目標：180s → 150s → 120s → 90s。
產線固化：phase3/configs/PROD_{FAST,QUALITY}.json（reference phase2-v1.0 tag；R&D 不覆蓋）。
紀律：Strata 8080 嚴禁中斷（單路推理）；heavy 前後 /health；gpu.lock；GATE_BYPASSED 如實標記；429 退避 60→120→180s；每輪 commit＋push；失败先根因再替代方案。

## 輪次計畫
- R01–R03 效能基線與瓶頸審計（E2E 時間帳本、124f vs 39f 差異、42s/step 組成）
- R04–R06 Metal Attention 最佳化（分塊/Flash/Online Softmax、時空分離、局部稀疏；先數值對拍）
- R07–R09 量化與 Metal GEMM（INT8 Projection 整合、video/audio 分支分驗、Fused Dequant、SIMD-group matrix、INT8 MLP 精度）
- R10–R12 Metal 融合與記憶體（Fused QKV/RMSNorm/RoPE/MLP、buffer 重用、消除中間張量、減少同步/command buffer 提交）
- R13–R15 常駐引擎與 VAE（DiT 常駐 worker、chunked VAE、VAE/audio/MP4 流水線重疊、cold/warm 分記）
- R16–R18 整合與全規格實測（固定 seed 對基準、人物/臉/手/舞蹈/大動作/背景/音訊同步、十鏡連拍）
- R19–R20 產品化與最終驗收（40 鏡壓力、零 OOM/無洩漏/斷點續跑、CLI/API/MCP/回滾、發布；未達 120s 如實標記）

## 輪次記錄

### R01 — 基線時間帳本（進行中）
- 產線固化 commit：PROD_FAST/PROD_QUALITY config。
- 既有證據彙整（免重跑部分）：
  - C R12 T3 cold：load 11.9s＋TE encode 1.7s＋4×step（42.5/41.9/42.0/41.8s，Sol-Attn routed 17.6–18.4%）＋VAE 28.2s＋audio 0.4s＝E2E 211s。
  - C R12 T3 warm：E2E 225s（step 44.5–45.2s×4）——warm 反而慢，需查（swap 22GB 高水位？）。
  - C R12 T2 960×544×124f：step 13.0–15.2s×4＋VAE 17.8s＝108s。
  - 39f vs 124f：1344×768 39f step 10.7s vs 124f 42s → 4× 超線性（token 3.2×）。
  - B R13–R15：int8proj 0.808（video PASS）、int8 attn-out 0.916、int8 MLP 0.702（relL2 3.43 過高不入產線）、SDPA head-major 排除。
- **插樁完成（2026-12-12）**：`crates/mmh3-metal/src/dit.rs` 加 `MMH3_DIT_PROFILE` 環境閘門計時——
  adaln_modulation／pre_attn(norm+pack)／attn.qkv_proj／attn.inputs(norm+rope)／attn.core(sparse/dense)／
  attn.out_proj／pre_mlp／mlp.fc1／mlp.fc2／STEP_WALL，每步印一行帳本；close 時 zero 成本。
  編譯 `CARGO_TARGET_DIR=~/AI/h3-phase3/mm3-target`（不碰生產 build）✅；models symlink 主 checkout 權重。
- **基線恢復**：phase3/main 基點缺 phase2 後期 commits（anyflow2/sol/head-bank）；主 checkout dirty tree
  ＝正式 production source，已套用＋提交（b263fe8），patch 存 evidence/r01/main_checkout_dirty.patch。
- **Profile run #1 結果（EXIT=0，E2E 238s，cold，swap 高水位 21.1GB，Strata health 前後 ok）**：
  四步逐 op 帳本（50 層、37768 tokens，步間變異 <3%）：
  | op | 均值 | 佔比 |
  |---|---|---|
  | adaln_modulation | 0.16s | 0.3% |
  | pre_attn(norm+pack) | 3.65s | 8.0% |
  | attn.qkv_proj | 0.32s | 0.7% |
  | attn.inputs(norm+rope) | 11.87s | 26.0% |
  | attn.core(sparse/dense) | 0.00s | ~0% |
  | attn.out_proj | 12.07s | 26.5% |
  | pre_mlp(res+norm+pack) | 2.10s | 4.6% |
  | mlp.fc1 | 1.70s | 3.7% |
  | mlp.fc2(gated) | 13.26s | 29.1% |
  | step wall | 45.0–46.5s | — |
  VAE 29.0s（12.2%）、audio 0.4s、TE/encode 含於 E2E 差額。
- **關鍵異常**：attn.core dispatch≈0 → Metal 非同步批次（64 ops/batch、inFlight≤2），GPU 等待被記在
  blocking 點（inputs/out_proj/fc2 合計 81.6%）→ 現行歸因失真，GPU-bound vs CPU/sync-bound 未定。
- E2E 238s vs C 基線 211s（+27s）：環境變異＋可能插樁開銷；R02 以同 binary A/B（關 profiling）分離。
- **R02 結果（三重實測矩陣，2026-12-12，全 EXIT=0）**：
  | run | 條件 | E2E | steps | gpu_busy/step | GPU busy% |
  |---|---|---|---|---|---|
  | C | 無插樁 | 233s | 54.3/44.7/44.2/44.3 | — | — |
  | A | PROFILE | 226s | ~43.9 | 28.9–30.5s | 59.6–69.5% |
  | B | PROFILE+SYNC | 234s | ~46 | 28.3–29.5s | 62.8–63.9% |
  - **插樁開銷≈0**（C 233s ≈ A 226s）；238 vs 211 差異＝環境變異（步間 44s 一致）。
  - **核心發現：GPU 忙碌僅 ~29–30s/step，wall ~44s/step → ~14–15s/step（31–37%）queue starvation**。
    瓶頸非純 GPU-bound：GPU 有 ~1/3 時間閒置等指令。
  - Sync 模式第一版缺陷：synchronize 在量測區外 → GPU 時間落入 other（已修正為區內量測）。
  - Sync 模式顯示纯 CPU encode 僅 ~1.4s/step → starvation 非 CPU encode 速度造成；
    假說指向 **inFlightLimit=2 管線過淺＋64-op 批次過小**（GPU 清完佇列後等 CPU 補貨），
    或 buffer 配置停頓（alloc 計數待 R03 輸出驗證）。
- **R03 旋鈕實驗（inFlight/batch 深度）＝无效**：
  | run | 條件 | E2E | steps | gpu_busy/step | busy% | cdb/step |
  |---|---|---|---|---|---|---|
  | D | default (2/64) | 220s | 42.4–43.3 | 29.6–30.3 | 70% | ~912 |
  | E | inflight=6/batch=256 | 221s | 43.5–45.3 | 29.2–29.7 | 66% | ~912 |
  | F | inflight=12/batch=512 | 217s | 42.4–43.4 | 29.6–30.4 | 70% | ~912 |
  - 旋鈕無effect → 非佇列深度問題。**根因發現**：`metalAlloc` 對 >256MB 分配無條件
    `flush(leaving:1)`（排空佇列至剩 1）→ **~912 cdb/step**（預期 ~7）→ 每次 flush 等 GPU 清空，
    CPU 分配期間 GPU 閒置 ＝ ~12s/step starvation。
  - 註：Swift 短字面量（≤15B）編譯為 immediates 不入 __cstring，`strings` 看不見 MMH3_INFLIGHT/BATCH_OPS（執行時確有作用，E/F cdb 相同因瓶頸不在批量）。
- **R04 alloc-flush 修復＝突破**：flush 移到 pool-miss 分支（hit 直接复用不停頓）＋
  `MMH3_ALLOC_LEAVING` 旋鈕（miss 時排空深度）：
  | run | 條件 | E2E | steps | gpu_busy/step | busy% | cdb/step | peak |
  |---|---|---|---|---|---|---|---|
  | G | 修復+leaving=1 | 215s | 41.8–41.9 | 29.9–30.4 | 72% | 560 | 41.4GB |
  | H | 修復+**leaving=4** | **168s** | **30.6–30.8** | 28.9–29.0 | **94–95%** | 662 | 42.0GB |
  | I | 修復無插樁 leaving=1 | 216s | — | — | — | — | — |
  - **GPU busy 72%→95%；step 42s→30.7s（−11.3s）；E2E 215→168s（−47s）**。
  - **第一階段目標 ≤180s 達成（168s）**。peak 僅 +0.6GB。
  - 剩餘非 DiT 時間 ~45s（load 13 + VAE 29 + TE 2）＝ R05+ 攻擊目標（≤150s 需 −18s）。
  - 修復 commit e76a0ac＋default=8 commit e2f9b10（phase3/main，已 push fork）。
  - **runK（leaving=16）無額外gain**：28.7–29.4s/step、E2E 166s → default 定為 8。

## R05（2026-12-12）：SYNC 誠實歸因＋GEMM 瓶頸定位

### runL（MMH3_DIT_SYNC=1＋leaving=8，1344×768×124f）
- step wall 43.1–45.0s（sync 開銷＋14s，仅歸因用）；gpu_busy 28.4–29.0s/step（66%）。
- **誠實 per-op 分佈（sync，per step）**：
  | op | s | % | per-layer |
  |---|---|---|---|
  | mlp.fc1 | 12.22 | 27.9% | 244ms |
  | attn.qkv_proj | 10.91 | 25.0% | 218ms |
  | attn.core | 9.62 | 22.0% | 192ms |
  | mlp.fc2(gated) | 3.84 | 8.8% | 77ms |
  | attn.out_proj | 2.36 | 5.4% | 47ms |
  | attn.inputs | 1.76 | 4.0% | 35ms |
  | pre_mlp | 1.71 | 3.9% | 34ms |
  | adaln/pre_attn/other | 1.32 | 3.0% | — |
- 非同步模式（runH）的 fc2=12.1s 是佇列錯位假象；誠實值 fc2=77ms/layer。
- **GEMM 速率對比（同為 mpp_int8_inside 家族）**：fc2-gated ≈154 GOP/s vs fc1 ≈24 GOP/s、qkv ≈27 GOP/s → 6×差距。
  假設：fc1/qkv K 深度浅（5120=20 depth iters）vs fc2 K=30720（120 iters）→ per-tile 開銷（weight tile load/dequant scale/fp32 output write）攤提差 6×＝速率差。
- INT8_PRODUCT_BAND=4（phase2 調校）、TILE=128、GROUP=(64,32)、DEPTH=256。
- **R05 攻擊順序**：①GEMM microbench（fc1/qkv shapes × band/variant sweep）②attn.core kernel 效率 ③VAE 28.7s（已 tile+chunk，調 tile size/worker）。
- 目標路徑：step 29s→18s（fc1+qkv+core −40%）＋VAE −9s＋load/TE warm → ≤120s。
### R05 GEMM microbench 結果（bench_h3_block_shapes，逐試同步＝誠實延遲）
- 原生 linear_int8 路徑（含 pack）@ 生產 shape：**qkv 101.8 / fc1 102.7 / fc2 93.7 / out_proj 94.1 GOP/s**（Int8）；Fp16 ≈ 55–59 GOP/s。
- MMH3_INT8_BAND 掃描 1/2/4/8/16/32：全部 ~102 GOP/s — **band 非瓶頸**（kernel 內部未用或已飽和）。
- **sync-mode 矛盾解析**：若 GEMM 真跑 sync 表層速率（fc1 24 GOP/s），50 層 GEMM＝30.9s 已耗盡 step gpu_busy 29s，放不下 attn.core(~7s)与其他(~5s) → 反推生產 GEMM 實際 ~90–100 GOP/s；sync 每 op +22ms/op（650 ops ≈ 14s/step）是 commit/alloc 串行化開銷，非 GEMM 慢。sync per-op 表僅供相對排序，绝对值膨脹。
- **結論：int8 GEMM 已達此路徑 ceiling；band 調參死路。剩餘槓桿：attn.core、finish/norm elementwise 融合、VAE 重疊、resident worker。**
- 每 step GPU 帳（反推）：GEMM ~14.5s＋attn.core ~7s＋elementwise/norm ~5–7s ≈ 29s ✓
- 目標路徑修正：stage2 ≤150s ＝ VAE −7s（重疊率）＋attn.core −3s＋load/TE warm −14s（R13）；stage3 ≤120s 需 finish 熔入 epilogue（−3–5s/step）＋core 再 −2s，或承認 ~130s 誠實標記。

## R06（2026-12-12）：attn.core 審計＋int8 attention 實測

### 單位修正（重要）
R05 bench 的「GOP/s」實為 **TFLOP/s**（2×37768×28672×5376=11.65 TFLOP，非 11.6 GOP）：
- int8 GEMM ≈ **103 TFLOP/s**、fp16 ≈ **59 TFLOP/s**（matrix-unit 路徑，皆近硬體上限）。
- GEMM FLOPs/step = 50×29.1 TFLOP = **1.455 PFLOP** → 14.1s@103T ✓ 與 gpu_busy 帳目吻合。
- attn.core ≈ 368 TFLOP/step ÷ ~7s ≈ **52 TFLOP/s = fp16 peak 的 88%** → kernel 效率已高。
- 每 step GPU 帳：GEMM 14.1 + attn.core ~7 + elementwise/other **~7.8s** ≈ 29s ✓

### int8 attention（--attention-precision int8-fp16，QK int8/V fp16）runM vs runH
| 指標 | runH fp16 | runM int8 | Δ |
|---|---|---|---|
| step wall | 30.6–30.8s | 29.0–29.2s | **−5%** |
| gpu_busy | 94–95% | **100%** | queue gaps 消失 |
| E2E | 168s | **162s** | −6s |

加速來源非 kernel rate（Int8Scores 為 fragment 純量乘積），而是 q/k buffer 減半 → pool flush 減少。
品質：引擎 determinism 基準（runH vs runK SSIM=1.000）；runM vs runH SSIM 0.686/PSNR 21.5dB，
但逐幀目視（f60/f96）結構完全一致（同一隻狐狸、同 pose、同場景）、無 banding/ghosting/warp → **可接受**，
標記為 stage2/3 候選（R16–18 全規格驗收再定預設值）。音訊未單獨比對（R16–18 補）。

### VAE 重疊審計
tile=256/overlap≥32 → 1344×768 解碼面積 ~1.24× canvas → 重疊調到 16 上限僅 −2.6s（小）。
VAE weights lazy-load（「留磁盤直到 decode 請求」）→ 28.4s 可能含 disk read；待 R09 查證。

### 結論與下一步
- ≤150s（stage2）：162 − resident worker 12.7s ≈ **149s，可達**。
- ≤120s（stage3）：还需 elementwise 融合（7.8s/step→~3s，−19s）＋VAE 重疊（−7s）≈ **136→120 需兩項全成**；
  若不足如實標記。
- R07：elementwise/finish 融合進 GEMM epilogue（最大剩餘槓桿 31s/step×4）。
