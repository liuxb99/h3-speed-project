# Mac managed resident sequence — ACTUAL CPU native build
2026-12-28 Taipei. Exact isolated program `9f62f2c3940241634a39b86276bcc4031dc020c0`; L6 and L2 independently SOURCE_ACCEPT, fence uncertainty cure verified before compile. Prior original managed executable and prior native still research kept unchanged. No GPU, model payload, executable generation invocation, Director enrollment/service/8080 change, or download.

- Stage: `~/AI/mmh3-managed-sequence-native.dg0JPJDL`. Exact 311 Git blobs in both pristine/build-src before and after; canonical manifest SHA256 e18587d7e1ff75088c362aae0d296bf464ae1081242f2748d6cad9b7e2929cba. 16 exact changed blobs selected via connector against prior verified 304-file source. Own APFS-cloned cargo-home/target; 3 copied generated module-cache dirs renamed into isolated evidence, never deleted, manifest SHA3f2c92f291942c82d07cf4f74bddd468c6e034d620597d10ba421dfc1434ad09; original native program and old stage retained.
- Real native Mac build: `cargo build --offline --locked --jobs 1 --release --features metal-managed-video --bin mmh3` rc0, 106.904s. Mach-O 64-bit arm64, 9,547,464 bytes, SHA256 123e898936c3bef5870c0971316caf0da27d64afa127f09406b683c4e5feac79 at `target/release/mmh3`; prior still-only binary SHA0db1ed2a844a008320bb3562d069df6f70eb944e1560cce866944bedc86adf45 unchanged after. Toolchain rust-objcopy debug stripping warning; compiler/link successful, no claim fully stripped.
- Model-free Rust `cargo test --offline --locked --jobs 1 --release -p mmh3-core --lib video_session::tests`: 3 passed, 0 failed, 82 filtered, phase6.136s. Exact 5/1/5 and eleven-job pattern, malformed count/size/order/keys/precision/output controls.
- Model-free native-linked Rust `cargo test --offline --locked --jobs 1 --release --features metal-managed-video --lib managed_video_session::tests`: one fake Drop test passed, 0 failed, 38 filtered (other test targets 0 matched), phase10.561s. Failed fence retains both synthetic owners; successful fence drops both. This is not a real Metal fence-error injection. CLI sequence-argv unit test and CryptoKit SHA known vectors compiled as source where applicable but not exercised under these filters; do not label them actual PASS.
- All three session groups (51925,54062,54199) exact PGID=SID=PID, leader_rc0, group ABSENT/no-live, no TERM. Total124.055s under180s. 292 actual resource samples, minimum OS Free+Inactive58.897537GiB, pressure level always1, swap used4142.75MiB<5120 and swapout135291360 unchanged, protected local health HTTP200, max four owned PIDs, no observed outgroup. Final Free+Inactive82.375488GiB. No runtime model/generator launch. Supervisor exact SHA149e8a3fe4f3294111893b732a77071a711e1bde2f4c43fcf79a0b278edbb454.

Raw retained evidence/ under stage:
|file|SHA256|
|---|---|
|round-receipt.json|c5ef05edb60cd4a97c5fc01f1d09209fdad82425d5c29adceaf9e79d97415254|
|resource.jsonl|2f8b918698707890a15bc282925c268bfd4207c5df97c2cbc1b0d6221a68699c|
|native-build.stdout|e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855|
|native-build.stderr|5e34250ce909c1a804bfa00c16f9b99112c9c3cdb79739ed61f0573285bb8872|
|core-session.stdout|71222c3a2251203df6f843c9b5fc7c03ecd8bdd042f8dc47f0afe5347d29eeaf|
|core-session.stderr|3dd44873bd07933c96ad5456fefd44995f3552d023b0161dc45db0057ae2b902|
|native-fence.stdout|5863ae1336619ada01e57a43584180cdb477f6030e43c5a88affa1c498037463|
|native-fence.stderr|087dba7e7bff462c3036a688f8002bdd1db2fedf57f8d04094da6ac40ceaf66a|

## Current verdict
CPU compile/link and 4 focused model-free cases PASS. Existing protected services untouched. Same-loaded actual GPU video/still/video, physical no-reload, T1 VAE decode equivalence, PNG/MP4 output and real allocator release are NOT_VERIFIED. New immutable executable is NOT_ENROLLED. Existing Director preflight rejects new unregistered identity; exact new binding/lease and private recipe approval needed, no generic launch or alternate engine. See earlier source-only `MAC-MANAGED-SEQUENCE-DIRECTOR-ADMISSION-20261228.md`. No deployment. 
