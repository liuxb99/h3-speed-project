# Metal Pose: after-encode-trim research candidate

CPU guard tests 2/2: strict headroom and separate checkpoint and RGB constraints intact. Idle-pool release is only on a completed Pose VAE encode, never a cache hit.

Offline Cargo Metal-feature check: PASS. GPU execution, end-to-end memory, throughput, MP4 and visual equivalence: NOT_VERIFIED. No runtime deployment. Existing resource guards are unchanged.
