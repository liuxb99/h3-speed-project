# Mac Metal Pose R3 — G1/G2 guarded validation / 受控驗證

Published R2 base: `1cc7ee972e70edffed4c3841051df96edaa52f9c`. The latest G2 means **G1 plus the narrow O3 failed-batch owner-accounting correction**, not an expanded pool. The earlier working label G4 referred to the same successful native compile, not a second test.

**Overall PARTIAL; G2 runtime gate NOT_VERIFIED.** 未啟動 Metal 推理或載入模型。現役 Strata 8080、其他五項受保護服務、Director、23 GiB 程序上限及 36.22 GiB 准入門檻皆未修改。

| Gate / 事項 | Actual evidence / 實際證據 |
|---|---|
| **G1 — streamed-weight owner** | **Native build + selected pure CPU PASS.** Exact `bc9abc75d373956ec8b58ecacf7ddb340a2d72fc`, tree `f68bdb3cb3bbbe297b08ace7aa641dcf54f3e54d`. Locked offline managed feature-check exit 0 in 65s. The only executed unit, `transient_pass_ownership_is_taken_once_on_leave_or_drop`, passed 1/1, 58 filtered; test build 4.20s. The source releases the transient logical owner on early pass exit. Queued Metal buffers keep their native owners; full cancel/retry and actual Metal reclamation were not tested. |
| **G2 — combined G1 + narrow O3 owner correction** | **Source accounting reviewed; native compile PASS; runtime gate NOT_VERIFIED.** Separate Swift correction `14d4097ef148014d5a1042b62afaa2bcf87ec353`, tested tree `9ffcc7e399db95b0708fc1ea52b46e13ca26c3c5`. One locked offline managed feature-check exit 0 in 4.19s, with the Swift shim compiled. No applicable existing CPU-only production failure seam was found; no substitute unit or real Metal failure was run. |
| **O2 source audit and other gates** | Existing O2 products/tests are unchanged. Rust source review is separate in `metal-pose-r3-l2-ffn-code-audit.zh-en.md`. Metal fixture, numerical parity, physical backing/error-path behavior, runtime throughput, video and full O3 pool expansion are **NOT_VERIFIED**. |

The G2 change is only in the existing Swift catch after removing an in-flight batch. A successfully completed batch transfers credit to reusable buffers; a failed batch does not. Previously the failed batch's credit stayed in the ledger. Now the catch subtracts `sum(freed.length)` for that batch before unwinding. Later and still-pending batches are unchanged, and the error remains sticky. This is a **logical credit correction**, not a claim that the device has released all corresponding backing, that the pool is consistent under measured real failure, or that capacity grew.

G2 只改 Swift 已有失敗分支：失敗批次離開 in-flight、未轉入可重用清單時，帳本先減去該批次釋出清單的位元組總和；後續批次、錯誤回執與池上限不變。既有純 CPU 路徑無法觸及這個真實 Metal 失敗分支，因此只證明原生編譯通過，不標示實際池帳目或物理釋放通過。

Minimum observed raw physical free: G1 11.027 GiB, G2 15.824 GiB. These are whole-machine compile observations, not allocatable Metal capacity. At the G1 +60s passive check Strata health was HTTP 200; natural inference was active, so no extra inference probe ran. G2 finished before the next 60-second check. Separate post-G2 observation: Strata health HTTP 200 in 0.857ms, four 262,144-context slots, two naturally active; raw free 15.490 GiB, pressure level 1, swap 373.50 MiB and cumulative swap-outs 132563079, unchanged from the sampled baseline. The other five protected services were observed for process presence only, not endpoint health. 未量測 Token/s 或節省幅度。

SHA256 records: G1 check `4f72a0a1d95ba234b44e4b5be6db98b2f049f1c2ae5053dc0020555863a071e6`; G1 unit `7b44023c6a017acb23b891fb7bb2b427fb28f847a178a05015af31dd88e9390b`; G2 check `aa11e3fc103fd2f3acd93128779451dc83c65d9132f38be4827c6a22b9e7733c`; G2 monitor `d29c9ec12785cecf4ddea25d199a5c7c431b9b69d3f16b85e810b70b344917d3`. Raw logs excluded. Research rollback: revert the Swift-only correction `14d4097` to its parent `12fb52c` (G1 plus audit evidence), or return to published R2 in an isolated worktree. Nothing deployed, so no live rollback is needed.
