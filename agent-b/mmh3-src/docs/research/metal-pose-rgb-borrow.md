# Metal Pose: rgb-borrow research candidate

CPU exact 1/1: typed F32 upload retains the original little-endian bytes and uses the original backing allocation. One CPU RGB staging copy is removed.

Offline Cargo Metal-feature check: PASS. GPU execution, end-to-end memory, throughput, MP4 and visual equivalence: NOT_VERIFIED. No runtime deployment. Existing resource guards are unchanged.
