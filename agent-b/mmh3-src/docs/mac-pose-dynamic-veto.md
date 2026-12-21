# Opt-in Mac Pose dynamic veto

`MMH3_METAL_POSE_DYNAMIC_VETO=1` adds a local **veto**, not a new way to admit a job. The existing Metal Pose checks, external exclusive lease and Strata health/rate checks remain mandatory. No product service uses the flag by default. This mode is for one isolated CLI process, not multiple jobs in the same process.

- Native Darwin telemetry: checked VM revision, independent physical bytes (free excluding speculative, file-backed, anonymous, wired and physical compressor), cumulative swap-out **pages**, sysctl swap-used **bytes** and pressure level, process RSS and physical footprint, task-ledger lifetime footprint high-water mark. Required missing readings fail closed. No cache/reclaim credit is applied.
- The existing phase sweeps expose Metal current allocation before/after fenced idle-pool release, device recommendation (not capacity), and that context's actual tracked allocation peak. Do not add those values to OS footprint or treat them as a whole-machine total. Epoch milliseconds and process ID timestamp local observations. Existing supervisor owns same-window Strata health/natural throughput; lack of those metrics here is explicit.
- At checked boundaries reject non-normal pressure, any increased swap usage or changed/reset swap-out counter, compressor growth >256 MiB, footprint growth above the explicit opt-in process budget (including old lifetime high water, intentionally conservative), or strict physical free after reserving the previous boundary decline <8 GiB. These are additional vetoes, not a guaranteed estimate of next-stage allocations. No mid-kernel abort, future reclaim guarantee, or replacement of the original gate.
- CPU unit tests cover normal versus adverse observations and unchanged hard-gate denial with low or unreadable physical free. No real model, Metal device construction by the tests, load test, video generation, or coexistence acceptance is claimed. For first real use, require the existing exclusive supervisor and original hard gate, capture exact phase/step and independent external telemetry for one authorized isolated short clip, then inspect actual playable MP4 and stop. Reclaim capacity, real peak and Strata coexistence remain **NOT_VERIFIED**.

## Baseline-only configuration
This branch is based on public 351903e, whose runtime sources are identical
to the baseline used for the 22-frame Pose preparation. It does not include
the VAE after-encode trim insertion, RGB borrow, grouped canvas, or bounded
DiT candidates. The additional after-audio observation never obtains a
Metal device or trims a pool. The pre-existing phase trims remain common to
baseline and candidates because the original Pose hard guard requires them.

Use the exact same supervision and asset manifest in both arms; candidate
differences are separate baseline-relative commits. The sole permitted
bounded-DiT A/B difference is the bounded-DiT loader flag, with identical
common-code binary and all other candidate flags off (if implemented as an
independent candidate on this base). Do not compare branch combinations that
silently bring in the VAE trim. Match cold process/startup conditions and
compare independent timestamps, process footprint, allocation peaks, health,
swap/pressure, output frames and quality. A scheduling/lease or hard-gate
rejection is not an accepted run. Persist actual exit status and known input
hashes; a missing hash or incomplete local governor permission blocks the run.
