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
- **R02 工具就緒**：(A) Swift runtime 累積 command-buffer GPU 忙碌時間（gpu_busy_ns 經 DeviceStats 导出，
  report 印 GPU busy%）；(B) `MMH3_DIT_SYNC=1` 逐 op synchronize 誠實歸因模式（分析专用，較慢）。
- 待辦：R02 跑 A+B 判定瓶頸歸屬 → 決定 R03+ 優化方向（GEMM kernel vs 排程/融合 vs VAE）。