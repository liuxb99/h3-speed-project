# 2026-12-28 bounded own-group STOP diagnosis and model-free proof

Actual Mac build HOLD from prior 6d258e6e. Raw resource line t1798437832.199 shows pressure-free percentage 90→89, final sample .207 and post .213, rc−15. Supervisor's broad exception overwrote TIME_OR_RESOURCE with OWNERSHIP_OR_WAIT; no 5s elapsed, not a wait timeout. Exact exception stage/type absent in old receipt and cannot be reconstructed; own group later observed absent. Prior original STOP unchanged. Percentage is telemetry, not actual OS pressure-level evidence; no new compile without actual required OS/owner/service admission, no threshold relaxation, no undocumented workaround for permissions.

New source helper 95e0acf0f1f9210d99836d63c80e6e0fad14d1a6, initial test cfаcf0a3 model-free actual group absent/no-live but test's nested Python signal wait timed out, parent rc1 and stack. Old evidence receipt9ad40931222dbd83db470905e11a7fe4e5d7047b2a45d09844131af6c788f4fe preserved. Corrected test-only commit63fd6559 (helper unchanged): handler sets flag, normal poll/reap, requires rc143.

Actual corrected Cloud tiny owned-only process test (no GPU/model/other services) 0.314s rc0, scratch /workspace/scratch/bab1476dd5ce/mmh3-owned-clean.ADpwLnHT:
- Normal owned leader pid/pgid/sid10, rc0, no signal, group ABSENT/no-live, PASS.
- Synthetic RESOURCE owned leader pid/pgid/sid11 and child12 also PGID/SID11, one TERM, leader rc143, trigger RESOURCE preserved as HOLD, no exception, group ABSENT/no-live. No later signal. stderr0 bytes.
- receipt f2234fb31875ccf663fb50040d0ecc7ec3b4cd9940ddd3337125ef36c2907d14
- stdout 6a03a6f588b13916374c959f0fac8d2588ee642785cea42f1496da1d4469dbb9
- exact source SHA256 f243b34b005815a316d4479f7726dfc0b334889e1ae0455875dd8d5e333aebc0 / d63a4ce6457787f35557d8ad206f6a7e8bcd71edfcf8744d16dfc0c2b4533013
- native Mac test initial attempted isolated command could not create process due transport disconnected (no new group). Cloud proof not Mac compiler admission or process escape detection.

Independent source review accepted bounded tiny helper only; future compiler actual must prove legitimate resource authority, full process/session descendant scope and final sample. No repeated native compile, no decision to relax actual pressure, memory, swapout or owner gates.
