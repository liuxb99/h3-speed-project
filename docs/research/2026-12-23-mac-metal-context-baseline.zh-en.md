# Mac R3: native Metal empty-context allocation — real on-device evidence

2026-12-23 Taipei, Apple Silicon Mac Studio 128 GiB, source `1e54fa2485f0b41cf2c85bd6e5c0e6ed58ead828`. One existing `mmh3-metal/tests/memory.rs` test, 4 MiB of owned idle array storage, no model/film. Source tree unchanged; subsequent diagnostics use a separate source copy. No production service or configuration modified.

## Results

| Step | Before | After | Verdict |
|---|---:|---:|---|
| Existing pool test (idle buffer with live array retained) | 4,653,056 B | 458,752 B | PASS, idle pool release 4,194,304 B; live array correct; 0.21 s |
| Drop all arrays, synchronize, trim | 458,752 B | 458,752 B | FAIL absolute-zero check; pool 0 |
| Empty context baseline before any arrays | 458,752 B | 458,752 B | Observed nonzero before user buffer allocation |
| Context destruction, read same retained Metal device | 458,752 B | 458,752 B | FAIL absolute-zero check |
| Device initial allocation | — | 65,536 B | observed |
| Command queue initialized | 65,536 B | 458,752 B | observed +393,216 B |
| Library initialized | 458,752 B | 458,752 B | observed no increment |

Original source test binary SHA256 f39f9adf1d49cbb643160b224fbabdb1b99b9b88110f0fa47c6c96142b2337c8. Final diagnostic binary SHA256 5e7cbfd8f560f6da95140ea4b7cdf67e9437317d8873e188fa6b52819a97d715. Real build `cargo test --offline --locked -j1 -p mmh3-metal --test memory --no-run` succeeded; selected test `releasing_idle_pool_does_not_release_live_arrays --nocapture --test-threads=1`. Original test exit 0. Each subsequent added absolute-zero diagnostic exit 101; the assertion was not relaxed. No fake receipt. Last run raw free pages 3,036,367 → 3,036,324 at 16 KiB, pressure 1, Swap 406.56 MiB and swap-out count 132566219 unchanged; Strata HTTP 200. All tested with safe capacity and idle four slots confirmed. No claim the change in system free is caused by one buffer.

Sanitized final raw trace:
```
empty context baseline: Metal=458752->458752; pool=0
Metal: 4653056 -> 458752; released=4194304
all arrays dropped: Metal=458752->458752; pool=0
assertion left == right failed: owned Metal allocation remains after final trim
left: 458752
right: 0
test-only device initial Metal: 65536
test-only queue initialized Metal: 458752
test-only library initialized Metal: 458752
test-only context destroy Metal: 458752->458752
test_exit=101
```
Raw retained log SHA256: original e71793b1bc1837ca6fc1b107854c7e2a1e3b8088071d2e49517ffdde0f4e8580; final 908d2946571b8956b31921baa8521f7d2d4cd578470242fd451d91ae0950db3d. Final test-only Rust file SHA256 c4b0e849debe55246a53ea4a57da0ca2dc4228b18b254971e40b8314e60658d9, diagnostic Swift file 9049ec4eb0877e5bac11f2ac28eaf1ec1b6bdb741a54920ccee3651ad32a320b. To reproduce the diagnostic, in an isolated copy of existing test measure release_idle before allocating arrays, then drop live array, synchronize, trim and assert actual after == 0; record actual device allocation before queue creation, after queue creation, after library initialization and around normal context destructor using the same device. All traces are test-only, not deployed. No additional runtime interface or alternate resource manager.

## Ruling

The fixed nonzero amount emerges before any test arrays; on this device and tiny run, ordinary context initialization accounts for the measured baseline. This is not proof that all video resources are safely released or that the baseline may be deducted. The existing managed video terminal contract demanding absolute zero while device/context remains in-process is genuinely blocked on this fixture. Do not substitute a calculated zero or accept an unobserved release. Continue native teardown investigation with trusted same-run completion and independent resource observation after actual owned child termination. Preserve the exact raw values, existing lease closed-on-uncertainty behavior and 36.22 GiB admission threshold; independent review before any production release criteria change. Installed Director candidate is not live admitted. No real 22-frame or 124-frame Metal Pose video yet.

## 中文

本輪真 Mac 已確認 idle buffer 4 MiB 真正回收，使用中資料仍正確；但空 context 本身已占 448 KiB。裝置初始化 64 KiB、command queue 增加 384 KiB，library 無新增；所有陣列釋放後及同裝置 context 析構後仍為 448 KiB。這是原零配置判定實際失敗，並非記憶體不足；不能減去基線冒充零或以小測替代真影片終態。保留安全閘及租約，下一步核實真正受管子程序終止後的資源證據，再依序實測 22 幀、正式同素材 124 幀。原始圖／素材、模型、編譯產物及私人路徑不提交，現役 Strata 未改動。