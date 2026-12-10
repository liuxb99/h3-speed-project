# Agent C 工作日志（Traditional Chinese）

任務：研究 ODA 實證之 tela AnyFlow2 4-step 技術與 Sol Attention／Sol VAE；評估移植至 h3-metal（C/Metal）或 mmh3（Rust/Metal）後端；產出評估報告＋最小 PoC。

## Round 1 — 研究與證據收集（2026-12-10）

**Actions：**
- 讀 local 證據：h3c `docs/research/tela_port_decision_20261205.md`、`tela_duo_source_audit_20261205.md`、`tela_v041_streaming_audit.md`、`h3_unified_roadmap_20261205.md`、`production_assets_audit_20261205.md`、`docs/design/2026-11-25_h3c_SolH3目標架構.md`。
- 任務登記簿 board（http://100.82.174.58:8091，Bearer token 通過）：HTTP 200，**任務總數 0**，無 anyflow/tela/sol 條目（記錄：board 目前为空）。
- ODA SSH（100.82.174.58）：`Permission denied (publickey,password,keyboard-interactive)` — **不可達**，記錄後改以 local 檔案＋board＋網路為準。
- h3c repo 全 refs 掃描（local＋fork remote）：**無 anyflow-tela-v041 分支**（全 home 目錄 depth-5 git repo 掃描亦零命中）。AnyFlow2 程式碼實際位置＝`~/tools/tela`（sfumato-ai/tela clone）commit `43a1af3`。
- tela@43a1af3 關鍵檔全讀：`native/src/models/common/horizon_basis.h/.cu`（128-basis continuous horizon head：coeffs／segment_integral／blend_basis_kernel／materialize）、`native/src/models/h3/step_head.h`、`native/presets/anyflow2-{t2va,ref2va}.txt`、`docs/cli.md`（官方 knots 表：ref2va `1.0,0.968944,0.905660,0.705882,0.0`；t2va `1.0,0.967742,0.9,0.666667,0.0`；euler／cfg 1.0／shift 12/3；支援 --steps 6/8）。
- 上游查證：NVlabs/AnyFlow（arXiv 2612.05524，DTR 蒸馏）README＋AnyFlow2.0/README；HF `sfumato-ai/AnyFlow2-H3-safetensors`（t2va／ref2va 各 2.78GB bf16 safetensors）；Sol-Engine／Sol-H3／Sol-H3-Spark／H3-Super-Acceleration 專案頁（web_search）。
- mmh3-src（agent-b）關鍵碼：`crates/mmh3-metal/src/dit.rs`（add_lora、split_output_heads＝ComfyUI PDD head bank）、`crates/mmh3-core/src/dit/config.rs`（step_sigmas＋head 長度比插值 blend）、`docs/usage.md`（`--attention dense|sol|vsa|veda`、`--sparse-tau` 1.3）、`docs/metal.md`（Sol-Attn/VSA/Veda 於 Metal 可跑）。
- h3-metal：`h3_cli.c` 有 `steps` 設定指令、`h3_dit_schedule.h` 有 knot/sigma 排程；無 LoRA/basis 基建。
- Strata 8080 前後 health check：`qwen4-35b-a3b-abliterated-ud-iq4_xs-mac` 正常，零變化（PoC 為純 CPU，未觸 Metal heavy gate）。

**Result：** 研究完成；結論見 `agent-c/REPORT.md`。

## Round 2 — 最小 PoC（2026-12-10）

**Actions：**
- 寫 `agent-c/poc_horizon_basis.py`：將 tela@43a1af3 `horizon_basis.cu` 的 coeffs／segment_integral／raw_time 純 Python 移植，用官方 knots（t2va＋ref2va）驗證。
- 結果：**PASS** — 4 步系数和皆 =1.0（partition-of-unity）、全非負、argmax 隨 sigma 下降移動（34→69→105→126）、CPU 計算成本 0.33ms/4步、6-step 變體 sanity 通過。证据：`agent-c/poc_horizon_basis.json`、`RESULTS/c.jsonl`。
- governor `/admit`：heavy(62GB) DENY（committed 133>115）、40GB QUEUE → PoC-2 採低解析度。
- **PoC-2（mmh3 Metal 實跑）**：`mmh3 generate 480×256×39f --steps 2 --attention sol --sparse-start 0 --lora pdmd_2step_rank128`。首次 480×272 被拒（height 需 32 倍數）→ 改 256 成功，**EXIT=0**。TE 20.0s、DiT load 13.2s、step1 5.3s、step2 1.3s、VAE decode 1.7s；產出 `agent-c/poc_mmh3_sol_pdmd.mp4`（ffprobe 驗證 1.625s 有效）。Strata 8080 前後健康、零變化。证据：`agent-c/poc_mmh3.log`、`RESULTS/c.jsonl`。

**Result：** 兩輪 PoC 均完成且 PASS；結論見 `agent-c/REPORT.md`。