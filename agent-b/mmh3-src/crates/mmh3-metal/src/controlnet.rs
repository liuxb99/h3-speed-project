//! Metal primitives for the pruned H3 ControlNet. These do not enable a production Pose path.
use crate::{Error, Result, ops::Array};
use mmh3_core::{
    dit::{config::DitConfig, latent::patchify_video},
    safetensors::SafeTensors, tensor::Tensor,
    controlnet::{PrunedControlNet, receives_skip},
    dit::layout::{Segment, SegmentKind},
};

/// Floating-point input projection from an actual, previously probed checkpoint, limited to the
/// plain (non-inpaint) VAE latent columns. This type does not own the large control blocks.
pub struct ControlInputProjection {
    weight: Array,
    pub bias: Array,
    video_channels: usize,
}

impl ControlInputProjection {
    pub fn load(device: &crate::Device, file: &SafeTensors, dit: &DitConfig) -> Result<Self> {
        PrunedControlNet::probe(file, dit)?;
        let read = |name| {
            file.get(name)
                .ok_or_else(|| format!("missing {name}"))
                .and_then(|info| Tensor::load(file, info))
        };
        let matrix = read("control_proj_in.weight")?;
        let bias = read("control_proj_in.bias")?;
        let features = dit.video_patch_features();
        let full_features = matrix.shape[1];
        let video_columns = matrix
            .data
            .chunks_exact(full_features)
            .flat_map(|row| row[..features].iter().copied())
            .collect::<Vec<_>>();
        if video_columns.iter().chain(&bias.data).any(|v| !v.is_finite()) {
            return Err(Error::new("nonfinite ControlNet input projection".into()));
        }
        Ok(Self {
            weight: Array::from_f32(device, dit.hidden, features, &video_columns)?,
            bias: Array::from_f32(device, 1, dit.hidden, &bias.data)?,
            video_channels: dit.video_channels,
        })
    }

    /// Project a finite VAE latent matching the DiT target grid. Never reinterpret an arbitrary
    /// flat cache blob as a latent or silently truncate odd spatial dimensions.
    pub fn encode(&self, latent: &Tensor, target: [usize; 4]) -> Result<Array> {
        let [channels, frames, h, w] = target;
        let count = target.iter().try_fold(1usize, |acc, &n| acc.checked_mul(n));
        if latent.shape != target || channels != self.video_channels || frames == 0
            || h == 0 || w == 0 || h % 2 != 0 || w % 2 != 0
            || count != Some(latent.data.len()) || latent.data.iter().any(|v| !v.is_finite())
        {
            return Err(Error::new("ControlNet latent does not match finite [C,T,H,W] target".into()));
        }
        let rows = patchify_video(latent);
        let cols = channels * 4;
        Array::from_f32(self.weight.device(), rows.len() / cols, cols, &rows)?
            .linear(&self.weight)?.add(&self.bias)
    }
}

/// Loaded checkpoint header, projected Pose input and small shared projections. Large blocks
/// are read with the existing packed weight loader; at most one is live per step.
pub struct PreparedControl {
    pub(crate) config: DitConfig,
    pub(crate) header: PrunedControlNet,
    file: SafeTensors,
    pub(crate) projected: Array,
    pub(crate) input_bias: Array,
    pub(crate) before_weight: Array,
    pub(crate) before_bias: Array,
    pub(crate) target: [usize; 4],
    strength: f32,
    start: f32,
    end: f32,
    block_bytes_limit: usize,
}

impl PreparedControl {
    /// `block_bytes_limit` is a caller-approved limit for streamable checkpoint bytes, not a
    /// promise of system memory headroom. The caller must also reserve branch activations and
    /// the existing DiT safety budget before invoking this experimental path.
    pub fn load(
        file: SafeTensors, dit: &DitConfig, latent: &Tensor, target: [usize; 4],
        schedule: [f32; 3], block_bytes_limit: usize,
    ) -> Result<Self> {
        let [strength, start, end] = schedule;
        if !strength.is_finite() || strength < 0.0 || !(0.0..=1.0).contains(&start)
            || !(start..=1.0).contains(&end) {
            return Err(Error::new("invalid ControlNet schedule".into()));
        }
        let header = PrunedControlNet::probe(&file, dit)?;
        for n in 0..header.layers.len() {
            let prefix = format!("control_blocks.{n}.");
            let bytes = file.tensors().iter().filter(|info| info.name.starts_with(&prefix))
                .try_fold(0usize, |sum, info| sum.checked_add(info.byte_count()));
            if bytes.is_none_or(|n| n > block_bytes_limit) {
                return Err(Error::new(format!("ControlNet block {n} exceeds approved checkpoint byte budget")));
            }
        }
        let device = crate::Device::shared()?;
        let input = ControlInputProjection::load(&device, &file, dit)?;
        let projected = input.encode(latent, target)?;
        let load = |name, rows, cols| -> Result<Array> {
            let info = file.get(name).ok_or_else(|| Error::new(format!("missing {name}")))?;
            let values = Tensor::load(&file, info)?;
            if values.data.iter().any(|v| !v.is_finite()) {
                return Err(Error::new(format!("nonfinite {name}")));
            }
            Array::from_f32(&device, rows, cols, &values.data)
        };
        let before_weight = load("control_blocks.0.before_proj.weight", dit.hidden, dit.hidden)?;
        let before_bias = load("control_blocks.0.before_proj.bias", 1, dit.hidden)?;
        Ok(Self {
            config: dit.clone(), header, file, projected, input_bias: input.bias,
            before_weight, before_bias, target, strength, start, end, block_bytes_limit,
        })
    }

    pub(crate) fn strength_at(&self, sigma: f32, shift: f32) -> f32 {
        use mmh3_core::dit::timestep::time_shift_sigma;
        let hi = time_shift_sigma(1. - self.start, 1., shift);
        let lo = time_shift_sigma(1. - self.end, 1., shift);
        if sigma >= lo - 1e-5 && sigma <= hi + 1e-5 { self.strength } else { 0.0 }
    }

    pub(crate) fn load_block(&self, index: usize) -> Result<crate::model::Weights> {
        let prefix = format!("control_blocks.{index}.");
        crate::model::Weights::load_selected_uncached(
            &self.file, &prefix, |name| !name.starts_with("before_proj."), self.block_bytes_limit,
        )
    }
}

fn check_layout(hidden: &Array, segments: &[Segment]) -> Result<()> {
    let mut last = 0;
    for segment in segments {
        if segment.start != last || segment.end <= segment.start || segment.end > hidden.rows {
            return Err(Error::new("ControlNet requires contiguous packed tokens".into()));
        }
        last = segment.end;
    }
    if last != hidden.rows {
        return Err(Error::new("ControlNet token layout does not cover hidden rows".into()));
    }
    Ok(())
}

/// Form the ControlNet branch's initial hidden, following TELA controlnet::begin. `projected_video`
/// contains already-projected 2×2 patch tokens, including the input projection bias.
/// No position reordering is performed: all arrays use the same packed row order as `hidden`.
pub fn begin(
    hidden: &Array, segments: &[Segment], projected_video: &Array, input_bias: &Array,
    before_weight: &Array, before_bias: &Array,
) -> Result<Array> {
    check_layout(hidden, segments)?;
    let h = hidden.cols;
    if input_bias.shape() != [1, h] || before_bias.shape() != [1, h] || before_weight.shape() != [h, h]
        || segments.iter().filter(|segment| segment.kind == SegmentKind::Video).count() != 1 {
        return Err(Error::new("incompatible ControlNet branch inputs".into()));
    }
    let parts = segments.iter().map(|segment| {
        let rows = segment.len();
        match segment.kind {
            SegmentKind::Video if projected_video.shape() == [rows, h] => Ok(projected_video.clone()),
            SegmentKind::Video => Err(Error::new("ControlNet video projection shape mismatch".into())),
            SegmentKind::KeyframeVideo(_) | SegmentKind::ReferenceVideo(_) => {
                Array::zeros(hidden.device(), rows, h)?.add(input_bias)
            }
            _ => hidden.slice(segment.start, rows, 0, h),
        }
    }).collect::<Result<Vec<_>>>()?;
    let branch = Array::concat(&parts, false)?.linear(before_weight)?.add(before_bias)?;
    hidden.add(&branch)
}

/// Add the output projection of a ControlNet block to an already-computed base DiT block.
/// Audio segments are copied unchanged. TELA's normal path also applies ControlNet to text and
/// image/reference rows; restricting it to generation rows would change baseline semantics.
pub fn add_projected_skip(
    hidden: &Array, projected_skip: &Array, bias: &Array, segments: &[Segment], strength: f32,
) -> Result<Array> {
    check_layout(hidden, segments)?;
    if projected_skip.shape() != hidden.shape() || bias.shape() != [1, hidden.cols]
        || !strength.is_finite() {
        return Err(Error::new("invalid ControlNet skip inputs".into()));
    }
    if strength == 0.0 {
        return Ok(hidden.clone());
    }
    if std::env::var("MMH3_METAL_POSE_TILED_SKIP").as_deref() == Ok("1") {
        return add_projected_skip_tiled(hidden, projected_skip, bias, segments, strength);
    }
    let parts = segments.iter().map(|segment| {
        let base = hidden.slice(segment.start, segment.len(), 0, hidden.cols)?;
        if !receives_skip(segment.kind) {
            return Ok(base);
        }
        let skip = projected_skip.slice(segment.start, segment.len(), 0, hidden.cols)?;
        base.add(&skip.add(bias)?.unary(0, strength)?)
    }).collect::<Result<Vec<_>>>()?;
    Array::concat(&parts, false)
}

/// Bound all five tile-sized arrays requested along the ordinary floating-point path
/// (base slice, skip slice, bias add, scale, final add). Device bucket padding and
/// already-resident full-sized tensors are not included in this scratch estimate.
const SKIP_TILE_SCRATCH: usize = 32 * 1024 * 1024;
const SKIP_TILE_ARRAYS: usize = 5;

fn skip_tiles(segments: &[Segment], width: usize) -> Result<Vec<(usize, usize, bool)>> {
    let row_scratch = width.checked_mul(std::mem::size_of::<f32>() * SKIP_TILE_ARRAYS)
        .filter(|&bytes| bytes > 0 && bytes <= SKIP_TILE_SCRATCH)
        .ok_or_else(|| Error::new("ControlNet skip tile width cannot fit one row".into()))?;
    let rows_per_tile = SKIP_TILE_SCRATCH / row_scratch;
    let mut plan = Vec::new();
    for segment in segments {
        let mut row = segment.start;
        while row < segment.end {
            let rows = (segment.end - row).min(rows_per_tile);
            plan.push((row, rows, receives_skip(segment.kind)));
            row += rows;
        }
    }
    Ok(plan)
}

fn add_projected_skip_tiled(
    hidden: &Array, projected_skip: &Array, bias: &Array, segments: &[Segment], strength: f32,
) -> Result<Array> {
    let tiles = skip_tiles(segments, hidden.cols)?;
    let mut output = Array::empty(hidden.device(), hidden.rows, hidden.cols)?;
    for (start, rows, apply) in tiles {
        {
            let base = hidden.slice(start, rows, 0, hidden.cols)?;
            if apply {
                let skip = projected_skip.slice(start, rows, 0, hidden.cols)?;
                let updated = base.add(&skip.add(bias)?.unary(0, strength)?)?;
                updated.copy_rows_into(&mut output, start)?;
            } else {
                base.copy_rows_into(&mut output, start)?;
            }
        }
        // Complete the copy before another tile. Retired buffers may be reused by the
        // existing pool; queued tiles cannot silently multiply the live scratch regions.
        hidden.device().synchronize()?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn tiled_skip_covers_every_row_with_bounded_scratch_and_respects_audio() {
        let segments = [
            Segment { kind: SegmentKind::Text, start: 0, end: 2 },
            Segment { kind: SegmentKind::Audio, start: 2, end: 402 },
            Segment { kind: SegmentKind::Video, start: 402, end: 12432 },
        ];
        let width = 5376;
        let mut last = 0;
        let mut applied = 0;
        for (start, rows, apply) in skip_tiles(&segments, width).unwrap() {
            assert_eq!(start, last);
            assert!(rows * width * 4 * SKIP_TILE_ARRAYS <= SKIP_TILE_SCRATCH);
            assert_eq!(apply, !(2..402).contains(&start));
            if apply { applied += rows; }
            last += rows;
        }
        assert_eq!(last, 12432);
        assert_eq!(applied, 12032);
        assert!(skip_tiles(&segments, 0).is_err());
        assert!(skip_tiles(&segments, usize::MAX).is_err());
    }

    /// Explicitly selected real files only. No DiT forward, no VAE or full control blocks.
    #[test]
    #[ignore = "requires existing matching control/DiT checkpoints and isolated Metal budget"]
    fn real_checkpoint_input_projection_within_small_budget() {
        let chosen = |name| {
            let path = std::env::var_os(name).expect("pass a verified fixture path");
            SafeTensors::open(std::path::Path::new(&path)).unwrap()
        };
        let dit = DitConfig::of(&chosen("MMH3_PROBE_DIT"), "").unwrap();
        let file = chosen("MMH3_PROBE_CONTROLNET");
        let header = PrunedControlNet::probe(&file, &dit).unwrap();
        let bytes = |name| file.get(name).unwrap().byte_count();
        let selected_file_bytes = bytes("control_proj_in.weight") + bytes("control_proj_in.bias");
        assert!(selected_file_bytes <= 5 * 1024 * 1024, "not a small projection fixture");
        let [rss_before, phys_before, swap_before, pressure_before] = crate::host_memory();
        assert_eq!(pressure_before, Some(1));
        assert!(swap_before.is_some_and(|swap| swap < 25 * (1 << 30)));
        let free = crate::physical_free_bytes();
        assert!(
            free.is_some_and(|free| free >= 24 * (1 << 30)),
            "BLOCKED_SAFETY before any Metal device or weight payload: physical_free_bytes={free:?}, required=25769803776"
        );
        crate::set_allocation_limit(64 * 1024 * 1024);
        let device = Device::shared().unwrap();
        let (metal_before, _, _) = device.release_idle().unwrap();
        let projection = ControlInputProjection::load(&device, &file, &dit).unwrap();
        let shape = [dit.video_channels, 1, 2, 2];
        let pixels = Tensor::new(shape.to_vec(), vec![0.; dit.video_patch_features()]);
        let actual = projection.encode(&pixels, shape).unwrap().to_f32().unwrap();
        let expected = projection.bias.to_f32().unwrap();
        assert_eq!(actual, expected);
        assert!(actual.iter().all(|v| v.is_finite()));
        let metal_peak_total = device.stats().peak_allocated_bytes;
        let [rss_after, phys_after, swap_after, pressure_after] = crate::host_memory();
        assert_eq!(pressure_after, Some(1));
        drop(projection);
        let (_, idle_released, metal_after) = device.release_idle().unwrap();
        crate::set_allocation_limit(0);
        println!(
            "ControlNet true projection input bytes={selected_file_bytes}; layers={};              RSS {rss_before:?}->{rss_after:?}; physical {phys_before:?}->{phys_after:?};              Metal before={metal_before} peak_total={metal_peak_total} retained={metal_after} released={idle_released};              swap {swap_before:?}->{swap_after:?}; pressure {pressure_before:?}->{pressure_after:?}",
            header.layers.len(),
        );
    }

    #[test]
    fn two_native_projections_use_the_same_packed_rows() {
        let d = Device::new().unwrap();
        let segments = [
            SegmentKind::Text, SegmentKind::KeyframeVideo(0), SegmentKind::KeyframeAudio(0),
            SegmentKind::ReferenceVideo(0), SegmentKind::ReferenceAudio(0), SegmentKind::Audio,
            SegmentKind::Video,
        ].into_iter().enumerate().map(|(i, kind)| Segment { kind, start: i, end: i + 1 }).collect::<Vec<_>>();
        let hidden = Array::from_f32(&d, 7, 2, &[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,11.,12.,13.,14.]).unwrap();
        let video = Array::from_f32(&d, 1, 2, &[20.,30.]).unwrap();
        let input_bias = Array::from_f32(&d, 1, 2, &[10.,20.]).unwrap();
        let weight = Array::from_f32(&d, 2, 2, &[1.,0.,0.,2.]).unwrap();
        let bias = Array::from_f32(&d, 1, 2, &[1.,2.]).unwrap();
        let branch = begin(&hidden, &segments, &video, &input_bias, &weight, &bias).unwrap();
        assert_eq!(branch.to_f32().unwrap(), [3.,8.,14.,46.,11.,20.,18.,50.,19.,32.,23.,38.,34.,76.]);
        let skip = branch.linear(&weight).unwrap();
        let result = add_projected_skip(&hidden, &skip, &bias, &segments, 0.5).unwrap();
        assert_eq!(result.to_f32().unwrap(), [3.,11.,10.5,51.,5.,6.,16.5,59.,9.,10.,11.,12.,30.5,91.]);
        let tiled = add_projected_skip_tiled(&hidden, &skip, &bias, &segments, 0.5).unwrap();
        assert_eq!(tiled.to_f32().unwrap(), result.to_f32().unwrap());
        assert_eq!(add_projected_skip(&hidden, &skip, &bias, &segments, 0.).unwrap().to_f32().unwrap(), hidden.to_f32().unwrap());
        assert!(add_projected_skip(&hidden, &skip, &bias, &segments[1..], 0.5).is_err());
    }
}
