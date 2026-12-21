# Metal Pose stream-region comparison candidate

On the isolated single-shot Pose CLI with `MMH3_METAL_POSE_BOUNDED_DIT=1`, set
`MMH3_METAL_POSE_DIT_REGIONS=1|2|3`. Unset preserves the one-region candidate.
Outside bounded Pose the new setting has no effect. Resource gates, scheduling
math, tensors and adapter application are unchanged.

The existing reader and pass queues already support prefetch. One layout region
can be busy with GPU work, a second can hold the next read, and a third can be
queued ahead. These are a capacity bound, not evidence of GPU overlap. No unit
is kept permanently, and resident projections, adapters and activation buffers
are outside that bound. For a 1.079 GiB maximum aligned FL2VA region, the theoretical
region capacities alone are approximately 1.079/2.158/3.237 GiB. A different
checkpoint requires its own header-based calculation.

Offline Metal-feature check PASS; CPU tests 2/2 PASS. A tiny actual uncached reader
covered four rounds for each cap, matched the existing loader's tensor payload
bytes, used exactly the configured number of backing regions and rejected invalid
configurations. Queue-answer waits are diagnostics for the individual toy runs;
they did not use the same number of jobs and cannot rank performance. Real Metal
overlap, full-movie memory, quality, speed and MP4 generation are NOT_VERIFIED.
