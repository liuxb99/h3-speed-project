# Mac Metal Pose R2: optional O2 source experiment

This branch adds the independently reviewed normal-array FFN row path to the frozen O1 source/evidence checkpoint `a4cd84d110776c40b64de032aee8cd23a672d1d7`. Amended patch provenance: local review `fd8d1a01c6f8ffc1a57ad3e9544aeacb2343a9ca`, patch SHA256 `75867d9ba1d7507dcf0f466bdcdb3a1b8012b66a5856ee933e6b02787a071aa8`. The only product file changed is `crates/mmh3-metal/src/dit.rs`.

- `MMH3_METAL_FFN_CHUNK_ROWS` is optional. Unset, or a bound at least the actual row extent, uses the original ordinary-array projection. Smaller positive values tile the eligible normal-array DiT or active ControlNet projection.
- Configuration is consulted only where a normal-array path can use it: non-fused main DiT or an active ControlNet branch. The check follows the existing fused classifier and therefore does not guarantee pre-settle rejection of invalid configuration.
- Fused INT8 prepacked main DiT and text-refiner paths are unchanged. O2 is **PARTIAL**: it does not chunk fused main DiT. No O3 pool setting is added; existing buffer accounting and allocation lifecycle are unchanged.
- Source integration and Git whitespace checks passed. Rust/Cargo, Metal tiny-fixture parity, pose injection parity, live process memory, timings, and video output on this exact checkpoint are **NOT_VERIFIED**. Required locked dependencies are absent from the inspected Debian cache; the Metal crate intentionally does not compile its implementation on Linux. No native work or deployment was performed.

The 23 GiB Pose cap, existing hard gate, phase observer and Director/terminal receipt implementation remain byte-identical to O1. This is a separate experiment, not a deployable release.
