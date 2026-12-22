# Mac managed video release binary — 2026-12-22

- Source branch: `research/mac-pose-defer-videotoolbox`; source HEAD at build time: `ff48c8a`.
- Offline single-job build: `CARGO_TARGET_DIR=/Users/cyliu99/AI/h3-phase3/mm3-target CARGO_BUILD_JOBS=1 cargo build --offline --release --features metal-managed-video --bin mmh3` — PASS, 26.69 seconds.
- Executable: `/Users/cyliu99/AI/h3-phase3/mm3-target/release/mmh3` (8.7 MB); SHA256: `b50f6522b30b348f2ecc26878b71c21815ab563d4660fb81c4fcb3eb95061ea0`.
- Offline single-job unit test: `cargo test --offline --features metal-managed-video --bin mmh3 video_receipt` — 3 PASS, 0 FAIL.
- Binary negative control: `mmh3 image` returned exit 1 and refused with `managed Metal video mode requires one-shot Director receipt generation`; no GPU video generated.
- Strata 8080 health HTTP 200; strict-free approximately 43.7 GiB after build; swap 1150.06 MiB stable.
- **Not an admission to generate**: binary is not enrolled with the live Director resource journal and no real GPU lease, phase budget or Strata supervisor has been validated. Do not run `generate` until those independent gates are proven. Build output is local, not a deployed production binary.
