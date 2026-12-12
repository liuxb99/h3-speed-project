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
  Profile run 執行中：1344×768×124f seed 42124 anyflow2 sol（C T3 同款指令）→ evidence/r01/。
- 待辦：以 h3_dit_bench（H3_PROFILE）實測 124f 每 step 內部組成（attention/QKV/MLP/projection/dispatch/sync），建立 per-step 帳本。