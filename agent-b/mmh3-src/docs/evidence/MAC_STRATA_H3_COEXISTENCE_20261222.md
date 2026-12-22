# Mac 128 GiB Strata + H3 coexistence — read-only evidence, 2026-12-22

Status: **BLOCKED_SAFETY / NOT_VERIFIED**. This is an evidence checkpoint, **not** authorization to run H3, reduce the hard gate, or restart Strata.

## Direct measurements
- Strata PID 53686, `vmmap -summary`: **physical footprint 35.7 GiB**, lifetime peak **39.4 GiB**; graphics IOAccelerator resident 25.9 GiB; mapped-file resident 21.1 GiB; process RSS about 54 GiB. The mapped-file resident, graphics, RSS and physical footprint are different accounting views and **must not be added**.
- Mac has 128 GiB RAM. `meminfo --summary` observed cached files roughly 45–62 GiB, free roughly 3.8–5.7 GiB; these fluctuate with live activity. Cached files/inactive pages are **not guaranteed strict-free capacity**.
- `vm.swapusage` used 1150.06 MiB in consecutive samples; cumulative `vm_stat` swapouts stayed 132563079 in sampled interval. This only proves no observed growth in that interval, not a full-workload safety bound.
- `curl http://127.0.0.1:8080/` returned HTTP 200; no service stopped, no GPU work or model load initiated.

## Existing native guard, not to weaken
- `src/metal.rs`: `pose_headroom_bytes(23, 4_531_220_608)` = 23 GiB H3 budget + 4,531,220,608 checkpoint bytes + 1 GiB pool + 8 GiB guard = about **36.22 GiB strict free**. This is a conservative admission floor, **not a measured peak**.
- `src/metal_pose_admission.rs`: dynamic veto uses strict free, swap used/out, compressor, physical footprint and Metal diagnostics. It is opt-in research-only and **not proof** of end-to-end production coverage.
- `pose_resource_guard` still requires existing external governor/lease and Strata monitoring. Never use `GATE_BYPASSED`, forced cache purge, artificial cache credit, or changed expectations to claim PASS.

## Durable acceptance contract
1. Keep existing Strata 8080, four slots and existing context unchanged; preserve health/latency and never kill/restart it for H3.
2. In existing Director/mmh3 native paths, establish a **per-phase upper bound** for host staging, Metal non-pool allocations, in-flight command buffers, ControlNet, TE, DiT and VAE; only credit deallocation after GPU fence plus independently observed release.
3. Before any non-interruptible stage, require measured strict-free >= worst-case additional demand + external concurrent growth + guard; reject unknown/stale metrics. File cache, inactive, RSS and Metal recommendation are not free credit.
4. Preserve the current 36.22 GiB hard admission floor until a separate reviewed change has actual phase peak, interruption/rollback and adversarial load evidence. No production switch on this research branch.
5. After gated authorization, run **512x288 / 24 fps / 22 frames** R77 Pose through existing native Director lease; require playable MP4, actual Pose injection, Strata health and stable swapout, then test restart persistence. Input MP4 is not generated output.

Next action: inspect existing native phase ledger and ownership/fence paths, then implement minimal bounded-lifetime fixes with regression tests in an isolated branch. **No H3 GPU generation performed here.**

## 2026-12-22 live Mac free-memory recheck (no H3 generation)
- With live R21 Qwen4exp Strata `strata-native` PID 57757 running, `vm_stat` reported physical free 44.481 GiB, then three sequential samples 44.385 / 44.400 / 44.409 GiB (16 KiB pages; free pages only). These samples exceed the existing 36.220 GiB strict-free floor **at measurement time only**.
- `footprint 57757` reported ~30 GB process physical footprint, including ~26 GB IOAccelerator dirty and ~3288 MB large malloc; this is a separate view and must not be added to RSS or counted as H3 free credit. `memory_pressure -Q` reported system-wide free percentage 64%; this is NOT the strict-free metric.
- Strata `/health` was loaded/healthy, swap used 1150.06 MiB; no live restart, forced purge, memory reservation, H3 Metal allocation or MP4 run occurred.
- Admission remains **NOT_VERIFIED / BLOCKED_SAFETY** pending contemporaneous Director lease, governor, Strata supervisor, local phase guards and worst-case concurrent growth checks. A transient free-memory reading is not an H3 launch authorization. No thresholds changed.

## 2026-12-22 Director native video lease deployment gap
- Inspected the existing `AI-Movies-go` native `cmd/director-run/native_video_lease.go`: the enrolled native video executable SHA, protected resource lease journal, canonical resource binding, private receipts root and backend accepted/terminal GPU-release evidence are required. This mechanism is already implemented; do not build a second lease system.
- Executed `go test ./internal/workbench -run 'TestResourceLease|Test.*Lease' -count=1`: PASS; `go test ./cmd/director-run -run 'TestNativeVideo' -count=1 -v`: PASS, including completed, failed-clean, crash, mismatched receipt, outstanding Metal allocation, timeout, signal and process restart.
- The inspected interactive Mac shell had `DIRECTOR_NATIVE_VIDEO_JOURNAL`, `DIRECTOR_NATIVE_VIDEO_RESOURCE`, `DIRECTOR_NATIVE_VIDEO_EXE`, `DIRECTOR_NATIVE_VIDEO_EXE_SHA256`, `DIRECTOR_NATIVE_VIDEO_RECEIPTS` all UNSET; no provisioned journal was found within the inspected Director application-support subtree. **This does not prove other processes have no enrollment**, but the inspected environment cannot authorize a live video run.
- The running Director process is an older runtime binary; tests on a separate source tree do not establish that the live controller implements this contract. No production process was restarted or modified. Before launch, verify the real controller/worker binary, securely enroll an existing protected journal and SHA-pinned backend, verify independent governor/Strata monitoring and current strict-free + phase guards, then execute through existing Director native dispatch. Do not manually invoke the backend or bypass a missing lease.
- Strict free was ~44.18 GiB during inspection, above the 36.22 GiB local floor; this remains insufficient alone for admission. H3 status **BLOCKED_SAFETY / NOT_VERIFIED**.
