# Mac Metal Pose R2 — offline build validation / Mac 離線建置驗證

Validated on Apple Silicon macOS, Cargo 1.100.1. The managed-video check at each checkpoint was `cargo check --locked --offline --jobs 1 --features metal-managed-video -p mmh3`. These are **build and CPU evidence, not Metal run, video, or memory-savings evidence**.

| Stage / 階段 | Exact code commit / 程式提交 | Actual result / 實測 | Lowest raw free during work / 最低實體空閒 |
|---|---|---|---:|
| O1 bounded DiT + regions / 有界 DiT 與串流區域 | `9cc850bf20d50728b071c14a5316c1b833b8e2da` | Managed feature-check exit 0, 65s. Three selected pure `pose_resource_tests` passed (36 filtered); test build 24.93s. | 9.028 GiB check; 11.852 GiB tests |
| Ordinary O2 / 一般陣列 FFN | `8cbc5140b94d7ebc10af519ad81b8b0650abc993` | Managed feature-check exit 0, 65s. | 14.136 GiB |
| Packed O2 / 封裝陣列 FFN | `1bdac926ca807aa40f83d73efaa0836e40e28de4` | Managed feature-check exit 0, 67s. Two selected pure `packed_row_tile_` tests passed (56 filtered); test build 4.18s. | 15.307 GiB |
| T-D after ControlNet / ControlNet 後清理閒置配置 | `57ec83520c8f4b43b0a6df3f347a24bb70e6677a` | Managed feature-check exit 0, 65s. | 15.474 GiB |

The final tested **code tree** is `0f84c3ace4e69f35e20c42b2b27a80de36e9a2a9`. The accumulated swap-out counter did not increase in the sampled build/test windows. These monitored numbers reflect the whole machine during compilation, not H3 GPU memory. Two eligible Strata low-load probe checks were skipped because natural inference was already active; the work finished before the next eligible slots. No synthetic latency or throughput result is reported.

本輪沒有啟動 Metal 推理、載入正式權重或生成影片。O1 仍需驗證 1/2/3 區與常駐推理的一致性；O2 仍需逐位元同等性、Pose 注入及實測效能證據。T-D 僅沿用既有清理 API，在 ControlNet 準備完成後釋放閒置配置；實際回收量尚未驗證。O3 沒有實施取樣期緩衝池擴容，也沒有更動 Strata 或 Director 門檻。Pose 23 GiB 程序上限及既有 36.22 GiB 准入約束維持原狀。

The prior source-only integration report predates these Mac checks. The 23 GiB process cap and existing 36.22 GiB admission constraint are unchanged. O1/O2 numerical parity, Pose injection parity, T-D actual release, and full O3 pool/accounting remain **NOT_VERIFIED**. No deployments or protected service changes were made.

Build-log SHA256: O1 `d6eea944771284139dcfe671e792beebfe5274c18a37c8d4a4d5581d32232c31` and pure tests `0f81d79d3fa4aeecb7e426834d4110eb17c93737d75acaaef3e6ad5e709f833f`; ordinary O2 `15ce0fdb1dfc82e09bdc923b998b1b9c71efb0e058657e83cdb10f52b54cf894`; packed check `7c0a687d157cf9143e7d8ffeca433933ce2a59001e4b7cf9e1709c1934aa1c02` and pure tests `781cadcf99a21b9c42de75c011dac46a0266b21f4649729eb4de025d6b5b5127`; T-D `5df32eb5eda77597fafb64067bb0ab70f82d696cb5c8c9c15d8becce6abea9fb`. Raw machine logs are intentionally excluded.

Rollback is source-only: switch to the preceding tested checkpoint in an isolated worktree, or revert the latest additive research change (T-D `57ec835` → packed `1bdac92` → ordinary O2 `8cbc514` → O1 `9cc850b`). No live service rollback is needed because none was deployed.

Final combined code CPU follow-up: the one newly added ordinary FFN row-plan test `ffn_row_tiles_are_ordered_bounded_and_include_final_row` passed (1/1, 57 filtered, exit 0; test build 4.18s). It verifies ordered coverage up to the last tile and row-index bounds, not GPU parity. 最終整合版新增的一般 FFN 分塊規劃單測 1/1 通過，只驗證列區間與尾段，不代表 Metal 結果一致。 Test-log SHA256 `6ae0b282504981be20ce10d22440a48ed01fb84efabb2b016841031a8261ebc4`.
