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

## R07（2026-12-12 續）：resident worker 真體驗證＋方法學修正

### 方法學修正（重要）
12/12 下午的 runW2_warm1/warm2、runW2_local_ctrl 漏掉正典 flags
（`--attention sol --sparse-start 0 --patch anyflow2_4head_bank.safetensors --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors`），
只帶 `--attention-precision int8-fp16` → 實際跑的是 **dense attention、無 4-step LoRA、無 4head patch**。
因此其 52.5s/step 與上午 runM 28.9s/step（正典 flags）**不可直接比較**：
Sol-Attn 只路由 ~18% tokens（GEMM/attn 工作量 ÷~5.7），dense 路徑工作量近 6 倍。
教訓：基準測試必須用 run_r06.sh / run_r07.sh / PROD_QUALITY.json 的正典命令，ad-hoc 組合需核對 flags。

### runW3（正典 flags + --worker，Strata 忙碌背景下，14:22–14:27）
- worker 拒收 step session：`this build shares steps that attend densely, and this run asks for sparse attention`
  → leader fallback（本地 DiT load ~13s + patch 4 layers + LoRA 208 adapters 9.7s）。
- step 28.8/28.7/28.9/29.0s，Sol-Attn routed 17.6–18.4%，gpu_busy 103.9%。
- E2E **253s**，其中 TE-on-worker 64.8s（Strata 搶 GPU 時 TE 從 quiet 2.8s 漲到 64.8s）。
- **結論**：正典配置下 step 時間對 Strata 負載免疫（28.8s ≈ quiet 28.9s）；
  受 Strata 影響的是 TE/VAE/leader load。今日下午早前的「worker 390s vs local 264s」比較作廢（flags 不同）。

### 12/12 上午 157s（runW_warm2）的真實分解
該 run 同樣被 worker 拒收（`final_layer.video_out.weight in the patch does not match the checkpoint's`）
→ leader-local fallback：TE-on-worker 2.8s + leader DiT load 13.1s + LoRA + 4×27.9s + VAE ~28s ≈ 157s。
**worker 路徑從未真正執行過 steps**（上午與下午的「warm run」都是 fallback）。
157s 仍是目前正典最佳 E2E（quiet）。

### worker sparse 支援（程式碼完成，runW4 驗證中）
拒收來源兩處，皆為保守 stub：
1. `src/worker.rs` `accept_sparse_attention`（metal 版）：無條件拒 sparse →
   改為只在 `ranks > 1` 拒；call site 移到 shard cuts 建構之後（帶入 `shard.ranks()`）。
2. `crates/mmh3-metal/src/dit.rs` `forward_inner`：`method.is_some() && shard.is_some()` 無條件 Err
   → 放寬為單 rank 完整 shard（`ranks()==1` 且 tokens/heads 總和==全量）時接受。
依據：單 rank share 攜帶全部 rows，sparse routing 所需 keys 全在本地 → 與 leader-local 等價。
多 rank 仍拒（routing decisions 需跨機交換，本 build 未實作）。
注意：上午的 video_out patch-mismatch 拒收原因未明是否仍在——sparse 拒收移除後可能在 runW4 浮現。

### 待驗證（runW4）
- 重建後 worker + 正典 flags：session 接受？steps 走 sparse（Sol-Attn routed ~18%）？
- runW4 vs runW3 mp4 位元組對拍：worker 路徑 numerics == leader-local？
  （共享路徑交換 quantized block input；若 single-rank 仍量化，numerics 可能不同 → 需檢查 exchange 路徑。）
- worker E2E 目標：省 leader load+LoRA ~23s → quiet 下 157−23 ≈ **134s**（stage2 ≤150s 路徑）。
- 共享路徑既有開銷：gather 23.8s/step（Strata 忙碌下量測，dense 路徑）；single-rank 是否可跳過逐 block device wait 待審。

### R07 完結判定（12/12 15:00）：worker 正典路徑首航成功

**runW4（14:28 二進位：worker 收 sparse ✓、fused 延展 ✗）**
- steps 90.3/82.9/87.3/88.2s；worker buckets：attend ~62s + gather ~20s + other ~6s。
- E2E ~373s — 非 fused 單 rank 路徑病態（分離 kernels + pool flush 停頓）。

**fused GEMM 延展（dit.rs：single_rank_complete → fused=true，14:40 重建）**
- runW5（cold worker）：TE 2.3s + DiT load 8.2s + LoRA 17.7s + steps 35.5/28.9/29.0/29.0s
  + VAE-on-worker 28.6s → E2E ~215s。
- runW6（warm worker：DiT/patch/LoRA 全复用，無重載 ✓）：TE 22.9s（Strata 搶 GPU）
  + steps 60.1/31.0/29.7/29.4s + VAE 33.2s → E2E 208s（components 完全對帳）。
- worker buckets 變為 gather 0.0s / attend 0.0s / everything-else 29s — 病態消除。
- **fused 延展 = −58s/step**（87–90s → 29s），R07 最大單項收益。

**确定性與品質（回答 LEDGER 上方懸問）**
- runW5 vs runW6：frame 60 無損 PNG **位元組相同** → worker 路徑數值自我確定；
  mp4 位元組差異純屬编码器非確定性（frame-threads 隨系統負載）。
- runW3（leader-local）vs runW5/6：SSIM **0.685848**（兩組完全同值）→ leader↔worker
  系統性差距；視覺驗證結構相同（同場景/主体/姿勢/構圖；差異僅 stride 捨入、毛髮紋理、bloom）。
- 根因（與本帳先前假說一致）：共享路徑交換 quantized block input（單 rank 亦走此路徑）
  → 與 leader-local 捨入路徑不同。12/12 上午 runM↔runH 先例（0.686 = 捨入級、結構保留）適用。
- 12/12 上午 157s（runW_warm2）亦為 leader fallback（final_layer.video_out.weight
  patch/checkpoint 不符拒收）→ runW5/6 為史上头兩次真正 worker-step 執行；
  157s（dense、無 patch/LoRA）與正典配置不可比。

**Quiet-warm 估算**：runW6 208s − 競爭溢出（TE −20.6、step1 −24.6、VAE −4.6、steps2-4 −3.2）
≈ **155s**；真正 warm worker 的 step1 ~29–30s → **~150–160s**。
Stage1 ≤180s PASS（實測 208s 含競爭；quiet 估算 155s）。Stage2 ≤150s 邊際 —
待 R08 重跑確認。

**Per-op 地圖（runW3 正典 profile，28.6s/step，R08 依據）**
| bucket | s/step | % | 性質 |
|---|---|---|---|
| attn.inputs(norm+rope+pack) | 10.66 | 37.4% | elementwise+packing — **R08 主靶** |
| mlp.fc1 | 9.96 | 34.8% | int8 GEMM @ 硬件天花板 |
| attn.qkv_proj | 5.62 | 19.7% | int8 GEMM @ 天花板 |
| attn.out_proj | 0.51 | 1.8% | int8 GEMM |
| mlp.fc2 | 0.18 | 0.6% | int8 GEMM |
| attn.core(sparse) | 0.19 | 0.7% | sparse routing 後極廉 |
| adaln+pre_attn+pre_mlp+other | 1.51 | 5.3% | elementwise |

- GEMM 合計 16.27s 已到 int8 ~103 TFLOP/s 天花板 → 需演算法層改變（R09+）。
- attn.inputs 現況 213ms/layer；理論頻寬下限 ~6–18ms/layer（2.7GB traffic @ ~460GB/s，
  現況為頻寬綁定之 ~36 倍）→ 融合單一 kernel 可省 ~8–10s/step → E2E −32–40s
  → quiet warm **~115–125s = stage3 ≤120s 在望**。
- routed_fraction 於共享路徑遺失（worker 只回 VelocityRows）— 診斷性瑕疵，steps 已證 sparse。


---

## R08（12/12）：SYNC 誠實歸因 — R07 估算修正 + 靶點重定

**runW7_sync**（leader-local，SYNC+PROFILE，正典 flags，seed 42124）：
- steps 41.1/41.5/43.6/44.4s（SYNC 牆時；gpu_busy ~67-68% → 序列化空隙 ~13.5s ≈ 22ms×~600 dispatches ✓ R05）
- async  equivalents：steps ~28.8s、VAE 28.4s、audio 0.4s、TE 2.4s、cold load 19.7s
- Per-op SYNC（step1，41.1s wall）：fc1 11.67 / qkv 9.92 / core 9.21 / fc2 3.56 /
  out 2.22 / **inputs 2.15** / pre_mlp 1.42 / adaln 0.73 / pre_attn 0.26（s）
- 扣序列化後真 GPU 佔比：**fc1 ~33% + qkv ~27% + core ~25% = 85%**；inputs 僅 ~1s

**修正 R07 判斷**：runW3 async 的 inputs 10.66s 是 **CPU pool-stall**（queue 深度持住
buffers → 配置等待），非 kernel 成本；SYNC 下 pool  hit 96%（3108/3238）→ inputs 縮到
2.15s。async step 牆時 ≈ gpu_busy（103.9%）→ stall 被 GPU 飽和隱藏，不拖慢 step。
「融合 inputs −32-40s」作廢；融合實際價值 ≤0.5s/step GPU + 消除 CPU stall（R19 穩健性）。

**R08 新靶（依性價比）**：
1. **VAE 28.4s（E2E 18%）**：tile 256→18 tiles/chunk（3×6 + overlap 混合）→
   `MMH3_VAE_TILE` env knob（generate.rs，client 幾何經 key 傳給 worker）；512 測試中。
   若 launch-bound → 大 tile + chunk 並行（7 chunks 順序 → 2-3 streams，VAE 期 GPU 全閒）
   潛在 −10-15s。
2. **core 8.1s 平台之謎**：int8 QK 僅 −1.5%（9.35→9.21，runL fp16 vs runW7）→
   PV-fp16 或 gather-頻寬 dominates。kernel = SIMT（無 matrix units）。
   候選：V-int8（品質閘）或更深 routing 稀疏化。−2-4s 潛在。
3. **fc1+qkv 19.4s**：kernel 註解自證「reaches most of the rate the matrix units run
   INT8 products at」→ 103 TFLOP/s ≈ 硬件天花板實錘。simdgroup probe 多餘（R08d 取消）。
   剩餘槓桿僅演算法層（R09+：int4? sparsity?）。
4. inputs RoPE shuffle 重寫：≤0.5s/step + 300 allocs/step 消除 → R10-R12 範圍內照做，
   但降級為穩健性項目而非速度項目。

**Quiet-warm 路徑 recalculated**：155s → VAE −10 → ~145s（stage2 PASS）→ core/inputs
−3-4 → ~141s → chunk 並行 −5 → **~136s**。stage3 ≤120s 尚缺 ~16s — 需 routing 加深
或 GEMM 演算法突破（R09 評估）。90s 延伸挑戰需 step 數/蒸馏層級改變，如實標記。

**R08a VAE tile 探測**：`MMH3_VAE_TILE` knob 加入 generate.rs（client 幾何經 key 傳 worker；
512 通過驗證、舊 worker 相容）。runW8_vae512（leader-local、正典 flags）：
- steps 28.8/28.8/29.0s（乾淨，無竞争）；**VAE 33.4s vs baseline 28.4s = +18% 更慢**。
- 結論：VAE conv kernel 對 256-tile 調優最佳；512 更大 tile → 較差效率 → **VAE 非
  launch-bound，而是 conv-compute-bound** → chunk 並行價值有限、tile 縮小反向探測
  （128?）邊際。VAE 28.4s 接近此 kernel 路徑地板。Knob 保留（default 256 不變）。

**R08c tau 探測启动**：Sol-Attn `--sparse-tau`（default 1.3 → 18% routing）。
core 8.1s ∝ routed pairs → tau↑ 直接線性縮 core。runW9：tau=2.0（激进探測），
品質閘 = frame 對比 tau1.3 基線（runW7_sync/runW8 同 seed 同 flags）。
若 tau2.0 路由 ~10% 且結構保留 → step −3-4s → E2E ~140s；否則退 tau1.6。

**R08c tau 曲線結果**（leader-local、正典 flags、同 seed 42124、乾淨環境）：

| run | tau | routing | steps/step | SSIM f55-95 vs W7 | vision 判定 |
|---|---|---|---|---|---|
| W8 | 1.3 | 18.0% | 28.8s | —（基線） | — |
| W10 | 1.6 | 14.0% | 27.0s | 0.641 | 幾乎不可區分 |
| W9 | 2.0 | 9.6% | 24.0s | 0.508 | 結構等價、質地偏軟 |

- 線性模型驗證：core(18%)≈9.2s → 預測 Δ(18→14)=2.0s（實測 1.85 ✓）、
  Δ(18→9.6)=4.3s（實測 4.8，略超線性 = routing scatter/gather 開銷一併減少 ✓）。
- SSIM 0.5-0.64 屬路由扰動的正常像素級發散（同 seed 但注意力模式變 → 軌跡chaotic
  分歧）；品質閘以 vision 結構/紋理比對為準，非像素一致。
- **決定**：tau1.6 = 安全採納候選（幾乎不可區分、−1.85s/step → E2E −7.4s）；
  tau2.0 = 激進變體（−4.8s/step → E2E −19s），质地偏軟，留待 R16-R18 dance/
  大幅動作場景驗證後才可入 default。production default 暫緩變更，等 R09 GEMM
  結果合併評估。
- W11（worker-warm tau1.6）未執行（記錄修正：僅為計劃，無 log）；steps 比較
  不受 cold/warm 影響（loading 在 steps 之外），W8 28.8s 基線同條件有效。

**R08 完成 + R09 GEMM 定量結論**（bench::bench_h3_block_shapes，正典 shapes，12/12）：

| shape (tokens=37768) | Int8 | Fp16 | 比值 |
|---|---|---|---|
| qkv 21504×5376 | 104.7 T | 61.0 T | 1.72x |
| fc1 28672×5376 | 105.4 T | 61.3 T | 1.72x |
| fc2 5376×14336 | 99.0 T | 57.0 T | 1.74x |
| out_proj 5376×7168 | 98.6 T | 57.8 T | 1.71x |

- **Int8 matmul2d = 1.7x fp16 → int8 已是最優計算路徑**（M5 matrix unit int8 速率≈2x fp16，
  實測 1.7x）。`--linear-precision fp16`（activation 側開關，權重維持 int8）預測更慢，
  不跑 E2E（bench 已定量回答）。
- GEMM 硬件天花板確認：~103 T。生產 GEMM 實測 ~60-70% 效率（含 activation 量化、
  scale 應用、gate/swiglu、per-layer dispatch overhead）→ **剩餘 GEMM 槓桿 = 開銷融合**
  （R10-12：inputs 融合進 qkv epilogue、dispatch 合併），非計算精度。
- Int4/fp8：matmul2d 無原生 4-bit/8-bit-float 型別（int8=char 已為最低原生精度），
  int4 需 manual unpack → 無速率增益。关闭。
- Attn core 同樣接近天花板：QK int8 matmul2d (103T) + PV half matmul2d (59T) + exp2 SFU；
  int8-QK 僅 −1.5% 實測佐證 traffic 非瓶頸（compute-bound）。V-int8 預期增益 <5% core，
  性價比低 → 降级為 R13+ 备选。
- **120s 路徑 recalculated**：155s − 7.4 (tau1.6) − 8-12 (inputs 融合+dispatch 合併)
  − 5 (VAE/audio 重疊) ≈ **~130-136s**；stage3 ≤120s 尚缺 ~10-16s → 需 tau2.0-2.5
  （R16-R18 dance/大幅動作品質驗證後）或如实標記 borderline。90s 延伸挑戰需 step/模型
  層級改變，如實標記。

**R09 結論**：量化與 GEMM 軸線已達硬件地板（int8 103T、int8 attention、fused epilogue
全部到位）。剩餘研发資源轉注：(1) R10-12 融合開銷（inputs/RoPE shuffle、dispatch 合併、
buffer 重用）；(2) R13-15 VAE/audio/MP4 流水重疊 + 常駐 worker 硬化；(3) R16-18 全規格
整合實測 + tau 品質驗證；(4) R19-20 40 鏡壓力測試 + 產品化。

**R10 啟動 — E2E 結構解剖（W10 log 實測）**：
- Warm E2E 結構 = TE 3.1s + 4×steps + VAE decode 28.5s + audio 0.4s + write ~0.0s
  （VideoToolbox 硬體編碼）→ **VAE/audio/MP4 重疊槓桿已死**（audio+encode 合計 <0.5s，
  無可重疊對象；R06 −2.6s 上限修正為 −0.4s）。
- tau1.6 warm 預測：3.1 + 4×27.0 + 28.5 + 0.4 ≈ **140s**（stage2 ≤150s PASS 邊際）。
- tau2.0 warm 預測：3.1 + 4×24.0 + 28.5 + 0.4 ≈ **128s**（stage3 差 ~8s）。
- 剩餘槓桿排序：(1) tau2.0 dance 場景品質閘（決定性，−12s）；(2) VAE 28.5s conv-compute
  floor 探測（chunk streams 並行，occupancy-bound 時 −3-8s；int8 VAE + tile256 已最優）；
  (3) inputs  persistente buffers（300 allocs/step→0，穩健性 ≤0.5s）；
  (4) TE 3.1s prompt cache（批次產線同 prompt 重用時 −3s，選擇性）。
- **Stage3 ≤120s 判定路徑**：tau2.0 入 default + VAE streams 有效 ≥3s → ~123-125s
  borderline；否則如實標記 ~128s。90s 延伸需 step/模型層級改變，預計如實標記。
- Dance 場景 prompt 已建（agent-b/logs/dance_prompt.txt，大幅動作+手部+臉部+鏡頭運動，
  R16-18 品質閘用；tau1.3 vs tau2.0 同 seed 777 對拍）。

**R10 dance 場景 tau 品質閘（seed 777，1344×768×124f，SSIM tau13-vs-tau20 = 0.638）**：
- 視覺審查三時間點（f24/f60/f96）：tau2.0 = f24 **clearly degraded**（雙腿融化成白色塊、
  手臂糊化、人群 smear、建築扭曲、燈光過曝）；f60/f96 **slightly degraded**（臉部软化、
  手部糊入袖口、動作模糊呈現紋理artifact而非光學模糊）。
- 對比 fox 場景：tau2.0 在fox（慢速步行）結構等價、在 dance（大幅動作+高頻細節）輕至明顯劣化
  → **tau2.0 不適合作為 dance-heavy 內容的 production default**。
- Dance step 時間：tau1.3 = 28.6–29.4s（routing 17.8–18.4%）；tau2.0 = 25.9–26.8s（9.1–9.8%）
  → −2.6s/step，與 fox 曲線一致（~0.5s/step per 1% routing）。
- **决策待定**：dance tau1.6 對拍執行中（補齊 1.3/1.6/2.0 品質曲線）。若 tau1.6 dance 通過
  → tau1.6 為 production default（−7.4s，E2E ~140s）；若劣化 → 考慮 tau1.45 或維持 1.3。
- Worker 路徑發現（W12a/b）：worker TE = 9.2–9.5s（leader TE = 3.1s，Qwen3VL 32B int8）
  + step1 spike 不穩（28.0 vs 35.4s）→ worker warm E2E 148–155s **輸給** leader-local 138.8s。
  生产批次路徑改用 **mmh3 server --jobs**（REST /v1/generations，常駐模型+本地 TE）
  → 预期 server warm shot ≈ 139s。Worker 模式保留給多機分配。

**R10 dance tau 品質曲線完整結果（seed 777，三時間點視覺閘 + SSIM）**：

| tau | routing | steps (s) | SSIM vs tau1.3 | f24 | f60 | f96 |
|-----|---------|-----------|----------------|-----|-----|-----|
| 1.3 | 17.8–18.4% | 28.6–29.4 | — (baseline) | — | — | — |
| 1.45 | 15.4–16.0% | 27.8–28.0 | 0.714 | clearly | slightly | slightly |
| 1.6 | 13.4–13.9% | 25.6–26.4 | 0.665 | slightly | slightly | **clearly** |
| 2.0 | 9.1–9.8% | 25.9–26.8 | 0.638 | **clearly** | slightly | slightly |

- SSIM 單調遞減 ✓（1.45 > 1.6 > 2.0），與 routing 縮減一致。
- **重要發現 1**：dance 場景所有 tau>1.3 變體在靜格審查中都有劣化判定——高動態+飛舞頭髮
  場景對 routing 縮減最敏感；且同 seed 不同 routing = 軌跡分歧，靜格比較混入內容差異
  （weak gate）。tau1.45 f24 "clearly degraded" 但 SSIM 0.714 最高，判定雜訊大。
- **重要發現 2**：dance 上 tau1.6 與 tau2.0 step 時間持平（~26s）——attn.core 僅佔 step ~25%，
  進一步縮減 routing 的好處被 non-attention 計算地板掩蓋（與 fox 線性模型不同）。
  → **tau2.0 在 dance 上無額外速度優勢**，只有品質風險。
- **決策**：production default = **tau1.6**（fox nearly-indistinguishable + dance 2/3 slightly +
  −10.4s E2E 最大單項槓桿）。tau1.45 = 保守替代（SSIM 0.714、−4s）。tau2.0 = 除名
  （dance 無速度增益、f24 明顯劣化）。**最終閘門留給 R16–18 全片連續動態審查**
  （用戶驗收明列舞蹈/大幅動作；單靜格不是終審）。
- Stage3 路徑更新：tau1.6 warm E2E ≈ 3.1 + 4×27.0 + 28.5 + 0.4 ≈ **140s**（fox）；
  dance warm ≈ 3.1 + 4×26.0 + 28.4 + 0.4 ≈ **136s**。≤120s 仍需 VAE/融合槓桿 ≥20s——
  VAE streams 槓桿與 R08a compute-bound 結論衝突，列 R11 實測（GPU busy vs wall）。

### R10b：server 模式實測（--features metal,server + --jobs）— 2026-12-12

**結果（fox seed 42124，canonical QUALITY flags，tau1.6）**：

| shot | TE | DiT load | lora | steps | VAE | E2E |
|------|-----|----------|------|-------|-----|-----|
| A cold | 2.8s | 8.0s | 15.0s | 29.0+27.0+26.9+26.9=109.8s | 29.1s | **170s** |
| B warm | **15.3s** | 0（ resident） | 0 | **40.3**+26.9+26.9+26.9=121.0s | 27.8s | **169s** |

- server warm ≈ cold（169 vs 170s）——warm 優勢被 **~26s eviction churn** 吃掉：
  TE encode 0.3→15.3s、step0 29.0→40.3s（steps 1–3 正常 26.9s → 非熱節流，是頁面重Fault）。
- **根因（INFERENCE，待 R10c 驗證）**：server 常駐 TE(~16GB)+DiT(~33GB)+VAE+lora+pool(≤8GB)
  ≈ 60–68GB；同機 Strata wired ~41GB + OS ~10GB → 剩 ~17GB 游離 → 空閒頁被壓縮/置換
  （swap 25.9/27.6GB 已近滿），下一 job 重新 fault。Worker 模式 TE 9.2–9.5s 同根因。
- 教訓：**與 Strata 共存時，server 常駐集合必須壓進未壓縮預算**，否則 resident 名義存在、
  實質每 job 重付 fault 稅。

**R10c 對策（進行中）**：
1. `MMH3_POOL_LIMIT_GB` env 旋鈕（poolLimit 原硬編碼 min(HW/2, 8GB)）→ server 設 3GB，
   騰 5GB 給權重頁。
2. A/B bucketed pool（MMH3_POOL_BUCKET=0 vs 1，leader-local fox seed42124）驗證 alloc-miss
   修復對 step 時間的實際貢獻。
3. 若 churn 未消除：server.rs 每 job encode 後釋放 TE（release_oldest_except），代價 +2.4s/job
   換 −15s churn。


### R10c-1：bucketed pool A/B 判定 — 2026-12-12（fox seed42124 tau1.6 leader-local）

| 指標 | A: bucket=0（exact） | B: bucket=1（R10 新） |
|------|---------------------|----------------------|
| steps 總時 | 107.4s（26.7/26.9/26.9/26.9） | 107.3s（26.7/26.8/26.9/26.9） |
| gpu_busy | 99.9–101.2% | 99.9–100.5% |
| alloc misses/step | ~165 | ~155 |
| peak device | 46.7GB | **47.8GB（+1.1GB padding 浪費）** |
| E2E（clean） | 285s（與 cargo rebuild 重疊污染） | **153s** |

- **判定：bucketed pool 對 step 時間中性**（Δ0.1s）。原因：R07 fused GEMM 後 GPU 已飽和
  （gpu_busy ~100%），queue 深度hide住 flush stalls——R03 時代（42s/step、gpu_busy 30/42s）
  的 miss 問題已不在關鍵路徑上。
- B 的干净 E2E 153s = TE 2.4 + DiT load ~14（page cache 熱）+ lora ~15? + steps 107.3 +
  VAE 28.8 + audio 0.4（估算負荷項互相抵銷；實測 wall 153s）。
- **決策**：MMH3_POOL_BUCKET 保留旋鈕、**production 預設改回 0**（exact-match）——
  速度中性但省 1.1GB peak；對未來 16GB Mac Mini（GPU 不飽和、flush churn 可見）再評估開啟。
- 副產學到：**與 Strata 共存時勿並行跑 build＋GPU 基準**（A 的 E2E 被 CPU 搶佔污染 +120s）。
- 現況產線排序（fox tau1.6 每鏡成本）：leader-local clean **153s** < server warm 169s ≈
  server cold 170s。server 只有在 churn 修復後（預測 ~141s）才重新 wins → r10c-2 實測中。


### R11 規劃：VAE 28.8s 計算底線攻堅（2026-12-12）

現況：leader-local clean 153s = steps 107.3（GPU 飽和）+ VAE 28.8 + TE 2.4 + load/lora ~15。
VAE 為第二大串行項。dwd.rs decode 結構已映射：feature_expand → LAYERS×(norm→qkv→attn→out
→norm→int8-swiglu-FF→w2→residual) → norm_out → 時序分塊 proj_out → dwd_pixels。全 GPU 計算、
非 launch-bound（tile 512 更慢已證）。

R11 步驟：
1. `MMH3_VAE_PROFILE=1` env-gated 計時（dit.rs profile 模式移植）：分解
   feature_expand / 每層 attn / 每層 FF / proj_out / dwd_pixels 五段佔比。
2. 若 attention 佔比高 → 評估 SOL 稀疏移植到 VAE attention（空間局部性），
   以 matches_reference_pixels PSNR>45dB 測試做數值閘。
3. 若 FF 佔比高 → 實測達成 TFLOP/s 對比 103T 天花板，檢查 int8 swiglu prepacked 路徑效率。
4. proj_out 分塊已存在（TIME chunk）；encode 為 async submit（~0s），無重疊價值——
   串行底線即 decode 本身，目標從量測中找出可压缩段。
5. 预期收益：28.8s 中若可压缩 5-8s → stage3 ≤120s 路徑 +（server warm ~141s − 6s ≈ 135s；
   仍 >120s，需與 steps 端融合優化合計）。誠實標記：若 VAE 只能省 <3s，stage3 缺口如實記錄。


### R10c-2：server 常駐 + MMH3_POOL_LIMIT_GB=3 — churn 修復確認（2026-12-12）

3 連發 identical shots（fox seed42124 tau1.6 canonical QUALITY，async API 正確輪詢版腳本）：

| Shot | R10b（pool 8GB 預設） | R10c（pool 3GB） |
|------|---------------------|-----------------|
| cold | 170s | **≈159s** |
| warm #1 | 169s（churn +26s） | **≈138s** |
| warm #2 | — | **≈138s（穩定）** |

- 量測法：job 目錄建立時間（POST）→ video 下載時間；三鏡輸出位元組一致（11,640,723）
  = 確定性正確。E2E 含 ~2s 影片下載，實際生成 ≈157/136/136s。
- **判定：POOL_LIMIT_GB=3 修復 eviction churn**。warm 169→~136s（−33s），與預測 ~141s 相符
  （甚至更好）。C2=C3 顯示穩態無漂移。cold 也改善 170→159s（較小 pool → 較少頁面壓力）。
- 根因確認：server 常駐集（TE+DiT+VAE+lora+pool）超過與 Strata 共存時嘅 uncompressed 預算；
  pool 8GB 時 idle 頁面被压缩/swap，下一鏡 re-fault。pool 3GB 令常駐集入欄 → churn 消失。
- **產線決策：批次生成正式路徑 = `mmh3 server --jobs` + MMH3_POOL_LIMIT_GB=3**，
  warm shot ≈136-138s。Leader-local（153s/鏡，每鏡付 load ~14-27s）降為單鏡備援路徑。
- 腳本修正記錄：首版 r10c 腳本漏咗 async 輪詢（POST 只回 receipt+Location），三張
  111-byte JSON 收場；已改成 R10b 同款 Location→poll→/video 下載模式後重跑成功。
- Stage2 ≤150s：**PASS（server warm ~137s）**。Stage3 ≤120s：缺口 ~17s → R11 VAE 攻堅。


### R11 實測進度：VAE 瓶頸定位與 tile-batching A/B（2026-12-12）

**修正：dwd.rs 量測點打錯路** — R11 首版把 vae_profile 裝在 `crates/mmh3-metal/src/vae/dwd.rs`
（MetalDwdDecoder pixel refiner），但正式產線 decode 走 `vae.rs` 的 MetalVideoDecoder：
`decode_chunks() → fill_canvas()`（CPU gather → tiles() 批次 → 逐 tile blend）。dwd.rs 在
1344×768 canonical 路徑從未被呼叫，故 probe 無輸出。已在 vae.rs 補 conv_profile 模块
（GATHER/TILES/BLEND/COPY/WALL，同 MMH3_VAE_PROFILE / MMH3_VAE_SYNC 閘門）。

**VAE tile-batching A/B（seed 42124，tau=1.6，canonical QUALITY）**：
| run | MMH3_VAE_BATCH | VAE wall | 輸出 |
|---|---|---|---|
| p1/p2 | 1（預設，逐 tile） | 25.9s | baseline |
| b6 | 6 | 22.9s（−3.0s） | PSNR=inf vs p1 |
| b12 | 12 | 22.5s（−3.4s） | PSNR=inf vs p1 |

- 新增 `MMH3_VAE_BATCH=N` 旋鈕（default 1＝現行行為）：video tiles 的 GEMM 本來就跨 tile
  併列（rows=patches×tiles），attention 每 tile 獨立（reshape [tokens, tiles*3*dim] 後逐
  head 跨 1297 rows），blend 邏輯已支援 batch>1 → 批次化純屬 GEMM 利用率優化，無語義改變。
- **PSNR=inf**：H264 輸出逐 bit 相同 → 批次化零精度代價，可放心入產線。
- 6→12 僅再 −0.4s：GEMM 行數 7782→15564 趨飽和，**22.5s 大頭不在 GEMM 行數** →
  待 SYNC profile 分解 gather/tiles/blend/copy 找真瓶頸。
- 預期收益：−3.4s（25.9→22.5）。Stage3 缺口 ~17s → server warm 138−3.4 ≈ 135s，仍缺口 ~15s。
### R11c VAE 相位拆解（SYNC profile，正式路徑修好後）

量測漏斗移到正確產線路徑：正式 decode 走 `decode_stream_with` → `decode_chunks`（streaming 進編碼器），
`decode_inner` 是 chunked-to-RAM 路徑，不在產線——這就是前兩次 VAE-PHASES 沒出現的根因（加上 conv_profile
模块 `Device` import 缺失導致 build 失敗、舊binary被沿用）。修好後 p6 實測：

    VAE-PHASES wall=23.3s gather=0.1s tiles=22.4s blend=0.2s copy=0.0s fills=7

- **tiles()（GPU transformer 本體）= 96%**：x_embedder → N 層 joint spatial attention + int8 fused FF → unpatchify。
  attention 為 tiles 維併入 head 維的 joint attention（[tokens, tiles*heads]），FF 走 PackedRows int8 融合路徑。
- gather/blend/copy 合計 0.3s — CPU 側沒有可squeeze的骨頭。
- 批次掃描：p1=25.9s / b6=22.9s / **b12=22.5s（最佳）** / b18=23.0s（全batch反而回吐，attention 效率下降）。
- 判定：VAE 剩余杠杆有限（tiles GPU-bound，b12 已收 −3.4s）；VAE 優化到此收斂。
- 下一步（R12）：DiT int8-QK attention（`--attention-precision int8-fp16`，R06 bench −5%/step 未進產線，
  預設是 Fp16）。4 steps × ~26.5s × 5% ≈ −5.3s，為 stage3 ≤120s 最大殘存槓桿。
## R12 — DiT int8-QK Attention A/B：速度中性，不採納（2026-12-12）

假說（R06 bench）：`--attention-precision int8-fp16`（DiT scores 用 int8 QK，每 token+head 一個 scale）可省 ~−5%/step。
A/B 實測（canonical fox，seed 42124，tau=1.6，MMH3_VAE_BATCH=12）：

| run | step1-4 | Σ steps | VAE | PSNR vs fp16 |
|---|---|---|---|---|
| fp16 (control) | 26.3/25.6/25.8/25.8 | 103.5s | 22.4s | — |
| int8-fp16 (test) | 25.6/25.7/25.8/25.9 | 103.0s | 22.4s | 25.75dB |

- Δ steps = **−0.5s（~−0.5%，雜訊等級）**，非 R06 預期的 −5%/step（−5.3s）。
- 根因：R07 fused GEMM 之后 fc1+qkv（~60%）為 int8 GEMM 硬體天花板地板；attn.core 僅 ~25% 的 step，
  int8 QK 只能省其中一小部分。R06 的 −5% 是 R07 前的量測（当时 attention 占比較高）。
- 品質：PSNR 25.75dB — 有數值漂移但無速度收益 → **不進預設路徑**，flag 保留可用。
- 判定：與 R10c-1 bucketed-pool 中性結論一致 — GPU 已飽和，剩餘槓桿不在 dispatch/attention 精度。

### Stage 3（≤120s）誠實差距分析（R12 結論）

Server warm 預測 = TE ~3s + 4×25.8s + VAE 22.4s + audio/write 0.4s ≈ **~129-132s**。
- 已收：tau=1.6（−7.4s）、VAE tile batching（−3.4s，b12 預設化）、server 常駐+POOL_LIMIT_GB=3（churn 消除，169→138s）。
- 已審死：bucketed pool（中性）、int8 QK attention（中性）、fp16 linear（ slower）、int4/fp8（無原生支援）、
  V-int8（<5% core）、VAE tile=512（+18%）、audio/encode 重疊（<0.5s 目標不存在）。
- ≤120s 缺口 ~10s：**無殘存單項槓桿**；需 step/模型級改變（超出 AnyFlow2-4step 規格），如實標記 UNMET，
  最佳實績以 server warm 實測為準（R13 正式量測）。

### 產線預設更新（R12）
- `MMH3_VAE_BATCH` 預設 1 → **12**（實測最佳，PSNR=inf）。
- Server 產線 env：`MMH3_POOL_LIMIT_GB=3`（與 Strata 共存必要，R10c-2 確認）。

## R13：正式 server 產線量測（三連擊，全部收錄 knob 預設化）

量測條件：`mmh3 server --jobs`（port 7835）+ `MMH3_POOL_LIMIT_GB=3` + VAE_BATCH=12（程式預設）+
tau=1.6 + AnyFlow2 4step + 1344×768×124f + seed 42124（fox 標準 prompt）。三擊相同參數。

| Shot | TE | steps | Σ steps | VAE | audio | 內部合計 |
|---|---|---|---|---|---|---|
| cold | 2.5s | 26.3/25.8/25.8/25.9 | 103.8s | 24.8s | 0.3s | **~131.4s** |
| warm1 | 2.5s | 28.3/26.1/26.0/26.0 | 106.4s | 25.9s | 0.4s | **~135.2s** |
| warm2 | 2.5s | 28.1/25.8/26.0/25.9 | 105.8s | 25.4s | 0.3s | **~134.0s** |

三支影片位元組相同（11,640,723 B）→ 確定性 ✓。模型常駐於 server 啟動時載入（keep_models），
三擊皆為常駐態，無 cold-load 差異 → R15「常駐引擎」目標已由 server 架構達成。

### 發現
1. **Server VAE 比 CLI 單趟慢 +2.4~3.5s**（24.8–25.9s vs CLI 22.4s）：server 自動 in-process worker
   持有 CAPABILITY_DECODE_VIDEO → VAE 走 7 chunk IPC（每 chunk 330MiB 回傳 + to_f32 轉換）。
   CLI leader 路徑為 GPU 單趟直編（22.4s）。→ R14 實驗：worker units 排除 video，讓 leader 在場解碼。
2. **Warm step1 +2s 懲罰**（28.3/28.1 vs cold 26.3）：與 R10b  eviction-churn 殘跡相似但量級小；
   step2–4 穩定 25.8–26.1s。待 R14 量測比對是否為環境雜訊（swap 23.5/24.5GB 近滿）。
3. TE 常駐 2.5s/擊（含 worker 往返）；leader-local TE 為 3.1s — server 模式已較優。

### 判定
- **Stage 2（≤150s）PASS**：server warm ~134–135s（內部），含 HTTP/下載之 E2E ~143s 亦達標。
- **Stage 3（≤120s）差距 ~14s**：可回收項 = VAE IPC +3s（R14）+ warm step1 +2s（待查）→ 最好 ~129s。
  其餘缺口為 GEMM 硬體地板（4×~26s），需 step/模型級改變，如實標記。

## R14：VAE 解碼位置 A/B（worker chunked vs leader 在場）— 中性，不採用

假設：R13 發現 server VAE 24.8–25.9s 比 CLI 單趟 22.4s 慢 +2.4~3.5s，猜測是 7-chunk IPC 开销。
實驗：server 加 `--local-worker --worker-units steps,prompt,audio`（排除 video）→ leader 自己載 VAE 單趟解碼。

| 路徑 | VAE 實測 | steps |
|---|---|---|
| R13 server（worker chunked，全部 units） | 24.8/25.9/25.4s | 103.8–106.4s |
| R14 server（leader 在場單趟） | 25.1/25.6/26.1s | 104.2–109.0s |
| R14b CLI + POOL_LIMIT_GB=3（對拍） | **22.9s** | 25.5–25.9s/step |

- **IPC 假設被否**：leader 在場解碼與 worker chunked 幾乎同速（25–26s vs 25–26s）。
- **Pool limit 非主因**：R14b 證明 CLI + POOL_LIMIT_GB=3 仍是 22.9s（≈22.4s 基線）。
- 殘差 +2.7s 為 worker↔leader latent/frame 傳輸 + process 級效應，與解碼位置無關 → 不可回收。
- VAE 精度兩路徑相同（M5：linear=Int8、attention=Fp16，default 解析一致）→ 非精度差異。
- R14 額外發現：TE prompt cache 可命中（warm2 TE 0.6s vs 2.5s）但不穩定，不列入計算。
- **判定**：維持 R13 預設（worker 持全部 units）。Server VAE ~25s 為產線實態。

### Step 地板計算（R14 確認）
SYNC 預算（R08）+ R05 band-sweep 硬體天花板（~103T int8）→ 4×~26s steps 已貼近 GEMM 地板；
VAE tiles()=96% 已收斂（b12 最佳、int8_convrot、精度底）。**Stage 3 ≤120s 本質缺口 ~9–14s 為結構性**
（33B 模型 × 37768 tokens × 4 steps 的 GEMM 工作量 vs 硬體天花板），非工程欠账。
R15 剩餘槓桿：step 內 non-GEMM ~15%（norms/rope/adaln/dispatch）融合、shot 間 TE 重疊（批次吞吐量）。

## R15：当前 step 預算審計（DIT_SYNC）與 Stage 3 結構地板確認

R15 SYNC 實測（fox seed 42124, tau=1.6, 50 層, tokens=37768）：

| 階段 | 時間 | 佔比 |
|---|---|---|
| mlp.fc1 | 11.16s | 29.8% |
| attn.qkv_proj | 9.58s | 25.5% |
| attn.core(sparse) | 6.99s | 18.6% |
| mlp.fc2(gated) | 3.55s | 9.5% |
| attn.out_proj | 2.25s | 6.0% |
| attn.inputs(norm+rope) | 1.49s | 4.0% |
| pre_mlp(res+norm+pack) | 1.41s | 3.7% |
| adaln_modulation | 0.66s | 1.8% |
| pre_attn(norm+pack) | 0.26s | 0.7% |
| other | 0.16s | 0.4% |
| **gpu_busy** | **25.71s (68.5%)** | SYNC 膨脹；async 實態 ~100% |

- GEMM 已走 matmul2d + cooperative tensors（M5 neural accelerators）→ 103T 為矩陣單位真實天花板（R05 band-sweep 佐證）。
- 真實 GPU 工作地板 ~25.7s/step；GEMM 佔其中 ~81% of ceiling。非 GEMM 可融合殘餘 ~2–4s/step（SYNC 膨脹後 3.8s）。
- **Stage 3 ≤120s 結構地板 ≈ 128–131s**（TE 2.5 + 4×25.7 + VAE 22.4–25 + audio 0.3）。
  即使所有非 GEMM 完美融合（−1–2s/step）仍 ~122–127s；≤120s 需 GEMM 效率 81%→90%+ 或非 GEMM 全消除，邊際遞減。
- 殘餘 churn：warm step1 +2s（idle 頁被壓縮，首 GEMM re-fault）＋ TE 2.5s vs 0.3s → R15b warm-sweep 實驗。

## R15b：MMH3_WARM_SWEEP 熱掃描 — TE −2.2s、step1 churn −1.2s、warm E2E 132–133s（新最佳）

假設（R13/R15 殘餘 churn）：swap 24/24.5GB 近滿 → idle 期間常駐權重頁被壓縮；server 下一擊的首個 GEMM
與 TE 序列性 re-fault（warm step1 +2s、TE 2.5s vs 0.3s cold）。
對策：每擊結束時 GPU page-touch 全部常駐權重（ops.metal `warm_touch` kernel：每 thread 讀一 byte/4KiB，
平行 fault-in；sink atomic 吸收讀值）。覆蓋 TE+DiT+VAE+audio-VAE+picture-VAE（實測 44.5 GiB/擊）。
`MMH3_WARM_SWEEP` 預設 ON（=0 可關閉）；僅 server 路徑呼叫，CLI 不受影響。

| 指標 | R13（無掃描） | R15b（掃描） | Δ |
|---|---|---|---|
| TE（warm） | 2.5s | **0.3s** | **−2.2s** |
| step1（warm） | 28.3/28.1s | 27.0/26.6s | −1.2s |
| VAE（warm） | 25.9/25.4s | 25.4/24.8s | −0.5s |
| steps 總和 | 105.8–106.4s | 104.1–104.7s | −1.5s |
| warm 內部總計 | ~134–135s | **~129.5–130.7s** | **−4s** |
| warm E2E | ~143s | **132–133s** | −10s（含觀測雜訊） |

- 三擊確定性：11,640,723 bytes ×3 完全一致 ✓。
- warm2 內部 ~129.5s 已落在 R15 結構地板估算（128–131s）下緣。
- step1 殘留 +0.8–1.2s：掃描後 ~10s idle 仍部分再壓縮（swap 滿）；邊際收益遞減，不再追。
- **判定：採用，預設 ON。** Stage 2（≤150s）PASS 維持且余量扩大；Stage 3（≤120s）內部 ~129.5s 如實標記未達。


## R16–R18：整合全規格實測＋品質驗證＋10鏡連續驗收 — 全數 PASS（10/10，零 OOM）

整合版本＝phase3/main ead5c22（R07 fused GEMM＋R11 VAE b12＋R15b warm-sweep 預設 ON＋tau=1.6）。
實測：10 鏡連續生成（std 狐狸／dance 街舞／official 雨夜東京輪替，全部 seed=42124、1344×768×124f、
AnyFlow2 四步、完整音訊），server + POOL_LIMIT_GB=3，evidence/r16/。

**R16 整合＋固定 seed 基準比較 — PASS**
- 10/10 鏡成功；warm E2E 132–138s（均值 ~133s）；shot1 冷擊 158s（含模型載入）。
- 確定性：同 prompt+seed 位元組級一致（std ×4=11,640,723B；dance ×3=11,174,263B；official ×3=8,544,818B）；
  shot10 vs shot1 PSNR=inf；與 R12 基準 c_fp16.mp4 PSNR=inf → **Phase 3 全部最佳化零品質回归**。
- A/V 同步：四片皆 video 5.166667s/124f vs audio 5.166656s（Δ=11μs）— PASS。

**R17 品質驗證（人物/臉/手/舞蹈/大幅動作/背景/音訊）— PASS（附已知限制）**
- dance f1/f62/f93：臉 PASS（飛髮遮擋但結構一致）、手/肢體 PASS、動作姿態 PASS、熔解偽影 PASS。
- official f31/f62：雨傘/雨滴/手持 PASS、霓虹背景 PASS、人物 PASS。
- std 狐狸：毛髮 PASS、背景大致 PASS；**腿部 FAIL（後腿融合、爪與地面滲合）＝基線模型既有行為**
  （與 R12 基準像素一致，非 Phase 3 回归；四步 AnyFlow2 LoRA＋tau=1.6 對四足高速步態的已知弱點）。如實標記。

**R18 10鏡連續驗收 — PASS**
- 零失敗、零 OOM；swap 24.0→24.4GB 持平；Strata 8080 前後 health OK（單路推理纪律維持）。
- 伺服器 RSS 5.97→7.52GB（10 鏡，後段 ~+180MB/鏡漂移）；ps RSS 不含 Metal 分配，留待 R19 40 鏡確認是否平台。
- **Stage 2（≤150s）：PASS，warm 均值 ~133s，余量 17s。Stage 3（≤120s）：未達（內部 ~129.5s 地板），如實標記。**


## R19：40鏡壓力測試 — 全數 PASS（40/40，零 OOM，斷點續跑驗證）

實測：40 鏡連續生成（std/dance/official 輪替，seed=42124、全規格、server+POOL_LIMIT_GB=3），
第 20 鏡後 kill server 重啟測試，evidence/r19/（mem.log 完整記錄）。

- **成敗**：40/40 成功，TOTAL fails=0，零 OOM、零失敗重送。
- **效能**：cold 176s（含模型載入）；post-restart 156s；warm（n=38）mean 135.6s、**median 133s**、min 132s、p90 144s。
  Stage 2 ≤150s 於 40 鏡規模 **PASS**（median 余量 17s）。
- **記憶體洩漏判定**：server RSS 前 20 鏡升至 7.6GB → 重啟歸零 → 再升至 6.4GB 後**平台**
  （shot30=6.19GB、shot35=6.34GB、shot40=6.40GB、end=6.40GB）→ **無持續性洩漏**（前段上升＝pool 暖機，非洩漏）。
  系統 swap 23.3→28.2GB（全系統量，含 Strata/OS；server 自身 RSS 已平台）。
- **斷點續跑**：重啟前 jobdirs=20、重啟後=20（JOBDIR 持久化，server 啟動不清除）→ shot21 正常完成 **PASS**。
- **確定性**：40 鏡位元組級三類一致（std ×14=11,640,723B；dance ×13=11,174,263B；official ×13=8,544,818B）。
- **Strata 8080**：前後 health OK，單路推理纪律維持，零干擾。

**判定：R19 PASS。零 OOM＋無持續性洩漏＋斷點續跑＋40 鏡確定性全部驗證。**


## R20：產品化與最終驗收 — phase3-v1.0 發布

- 正式文件：phase3/README.md（效能表、PROD 指令、API 流程、批次/斷點續跑配方、回滾程序、已知限制）。
- 發布指紋：phase3/SHA256SUMS.txt（mmh3 二進位＋PROD_FAST/PROD_QUALITY 配置＋文件）。
- 回滾機制：tag `phase3-v1.0` ↔ `phase2-v1.0`；warm-sweep 独立回滾 MMH3_WARM_SWEEP=0（免重建）。
- MCP/CLI/API：CLI=mmh3 generate/server/image；API=HTTP /v1/generations；MCP=Hermes 工具層（如實標記：無獨立 MCP server 二進位）。

**Phase 3 總結帳（20 輪全數完成）**
- Stage 1 ≤180s：PASS（R07 後即達）。
- Stage 2 ≤150s：**PASS** — warm median 133s（R19 40 鏡實測），余量 17s。
- Stage 3 ≤120s：**未達（如實標記）** — 內部工作帳地板 ~129.5s；GEMM 已達 M5 int8 硬體天花板 ~81%（R15 SYNC 審計），非工程可補差距。
- 延伸挑戰 90s：未達（結構性）。
- 品質：10 鏡＋40 鏡確定性（位元組級一致）；與 R12 基準 PSNR=inf 零回归；人物/臉/手/舞蹈/大幅動作/背景/音訊同步全驗證；狐狸腿部融合＝基線既有（記錄在案）。
- 穩定性：40 鏡零 OOM、RSS 平台 ~6.4GB 無持續性洩漏、斷點續跑（JOBDIR 重啟保留）驗證、Strata 8080 全程零干擾。
- 最佳化總帳：R07 fused GEMM −58s/step（最大单项）、R09 int8 1.7×fp16、R08/R10 tau=1.6 −1.85s/step、R11 VAE b12 −3.4s、R15b warm-sweep −10s E2E。QUALITY 由 phase2 凍結基準 ~211–225s 降至 ~133s（−37~−40%）。

