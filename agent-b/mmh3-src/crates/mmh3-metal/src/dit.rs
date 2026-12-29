//! DiT on Metal, with dense or block-sparse attention, including the shared keyframe and reference
//! token layouts.
use crate::{
    AttentionPrecision, Device, Error, Result,
    model::Weights,
    ops::{Array, PackedRows, RowMap, attends_in_half, copy_row_bytes, Finish},
    shard::ShardContext,
    sparse::SparsePass,
    streaming::{Pass, Stream, fits},
    vae::dwd::DwdFeatures,
    veda::{VedaPass, VedaWeights},
};
use mmh3_core::{
    dit::{
        config::DitConfig,
        inputs::DitInputs,
        latent::{pack_audio, patchify_video, unpack_audio, unpatchify_video},
        layout::{PackedLayout, SegmentKind},
        sparse::{SparseMethod, SparseSinks},
        timestep::StepTimesteps,
        veda::VedaPredictor,
        vsa::VsaPlan,
    },
    safetensors::{SafeTensors, TensorInfo},
    shard::{ExchangeError, Region, VelocityRows, regions as shard_regions},
    streaming::{Arrangement, Files, Unit, give_up_order},
    tensor::Tensor,
};
use std::cell::RefCell;
use std::time::Instant;

/// Environment-gated per-operation timing (`MMH3_DIT_PROFILE=1`). Atomic counters accumulate over
/// the block loop; `report` prints one line per `forward_inner` call (one denoise step) and
/// `reset` clears them so the next step starts fresh. Off by default: zero cost when unset.
mod profile {
    use crate::{Error, Result};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    pub static ADALN: AtomicU64 = AtomicU64::new(0);
    pub static PRE_ATTN: AtomicU64 = AtomicU64::new(0);
    pub static ATT_QKV: AtomicU64 = AtomicU64::new(0);
    pub static ATT_INPUTS: AtomicU64 = AtomicU64::new(0);
    pub static ATT_CORE: AtomicU64 = AtomicU64::new(0);
    pub static ATT_OUT: AtomicU64 = AtomicU64::new(0);
    pub static PRE_MLP: AtomicU64 = AtomicU64::new(0);
    pub static MLP_FC1: AtomicU64 = AtomicU64::new(0);
    pub static MLP_FC2: AtomicU64 = AtomicU64::new(0);
    pub static STEP_WALL: AtomicU64 = AtomicU64::new(0);

    pub fn enabled() -> bool {
        sync_enabled() || std::env::var_os("MMH3_DIT_PROFILE").is_some()
    }

    /// `MMH3_DIT_SYNC=1` serialises every measured op with a full device sync, so the
    /// per-op wall clock becomes an honest attribution instead of "wherever the async
    /// Metal queue happened to block". Runs get slower; this mode is for analysis only.
    pub fn sync_enabled() -> bool {
        std::env::var_os("MMH3_DIT_SYNC").is_some()
    }

    pub fn measure_synced<T>(
        device: &crate::Device,
        slot: &AtomicU64,
        body: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if !enabled() {
            return body();
        }
        if !sync_enabled() {
            return measure(slot, body);
        }
        // Sync mode: include the GPU drain inside the measured op, so the per-op wall
        // clock is the honest cost of that op (CPU encode + its GPU execution) instead
        // of leaking the wait into the unaccounted bucket.
        let start = Instant::now();
        let value = body()?;
        device.synchronize()?;
        slot.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(value)
    }

    pub fn measure<T>(slot: &AtomicU64, body: impl FnOnce() -> Result<T>) -> Result<T> {
        if !enabled() {
            return body();
        }
        let start = Instant::now();
        let value = body();
        slot.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        value
    }

    pub fn reset() {
        for slot in [
            &ADALN,
            &PRE_ATTN,
            &ATT_QKV,
            &ATT_INPUTS,
            &ATT_CORE,
            &ATT_OUT,
            &PRE_MLP,
            &MLP_FC1,
            &MLP_FC2,
            &STEP_WALL,
        ] {
            slot.store(0, Ordering::Relaxed);
        }
    }

    pub fn report(
        layers: usize,
        tokens: usize,
        gpu_busy_s: f64,
        st: &crate::DeviceStats,
    ) {
        let read = |slot: &AtomicU64| slot.load(Ordering::Relaxed) as f64 / 1e9;
        let total = read(&STEP_WALL);
        let parts = [
            ("adaln_modulation", read(&ADALN)),
            ("pre_attn(norm+pack)", read(&PRE_ATTN)),
            ("attn.qkv_proj", read(&ATT_QKV)),
            ("attn.inputs(norm+rope)", read(&ATT_INPUTS)),
            ("attn.core(sparse/dense)", read(&ATT_CORE)),
            ("attn.out_proj", read(&ATT_OUT)),
            ("pre_mlp(res+norm+pack)", read(&PRE_MLP)),
            ("mlp.fc1", read(&MLP_FC1)),
            ("mlp.fc2(gated)", read(&MLP_FC2)),
        ];
        let accounted: f64 = parts.iter().map(|(_, value)| *value).sum();
        let per_layer = layers.max(1) as f64;
        eprintln!("MMH3-DIT-PROFILE tokens={tokens} layers={layers} blocks_phase={total:.2}s");
        for (name, seconds) in parts {
            let share = if total > 0.0 { seconds / total * 100.0 } else { 0.0 };
            eprintln!(
                "  {name:<26} {seconds:7.2}s {share:5.1}%  per-layer {:.1}ms",
                seconds / per_layer * 1e3
            );
        }
        eprintln!(
            "  {:<26} {:7.2}s (stream setup/final projection/unaccounted)",
            "other",
            (total - accounted).max(0.0)
        );
        if gpu_busy_s > 0.0 {
            let util = if total > 0.0 { gpu_busy_s / total * 100.0 } else { 0.0 };
            eprintln!(
                "  {:<26} {:7.2}s {util:5.1}%  (GPU-side busy for this step; <100% => CPU/sync/queue gaps)",
                "gpu_busy(command buffers)",
                gpu_busy_s
            );
        }
        eprintln!(
            "  {:<26} {} cdb / {} allocs / {} reuses / peak {:.1} GB (device, cumulative)",
            "device",
            st.command_buffers,
            st.buffer_allocations,
            st.buffer_reuses,
            st.peak_allocated_bytes as f64 / 1e9
        );
    }

    #[allow(dead_code)]
    fn unused(_: &Error) {}
}

/// A transport's failure in this backend's terms, since a block reports one error type.
fn shard_error(error: ExchangeError) -> Error {
    Error::new(error.0)
}

/// The DiT's blocks, the refiner's first and then the main ones, are its units, which a Mac without
/// the room for all of them reads on the way. The refiner's go first, since they run only for a new
/// prompt.
pub struct MetalDit {
    weights: Weights,
    config: DitConfig,
    time_table: Tensor,
    inv_freq: Vec<f32>,
    /// The blocks read on the way, when some are.
    stream: Option<RefCell<Stream>>,
    /// Veda's predictor, which `--attention veda` needs.
    veda: Option<VedaWeights>,
    /// The sigmas a run samples on, which decide the output heads of a DiT with one per step.
    sample_sigmas: Vec<f32>,
}

/// The block-sparse attention of one block.
#[derive(Clone, Copy)]
enum BlockSparse<'a> {
    Pass(&'a SparsePass),
    /// Veda, with the block's index.
    Veda(&'a VedaPass<'a>, usize),
}

/// Refined prompt states retained on the GPU for an entire sampling run.
/// Borrowing the model prevents changing adapters while these states are in use.
pub struct PreparedText<'a> {
    model: &'a MetalDit,
    source: &'a Tensor,
    text: Array,
}

impl PreparedText<'_> {
    /// Sampling path: block captures are optional; text states are not read back.
    pub fn forward(
        &self,
        inputs: &DitInputs,
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    ) -> Result<DitOutput> {
        self.check_context(inputs)?;
        let (output, _) = self
            .model
            .forward_inner(inputs, capture, sparse, &self.text, None, false, None)?;
        Ok(output)
    }

    /// Experimental dense native ControlNet path. No sparse/sharded/ref-cache equivalence is
    /// assumed. The projected clip can be reused across steps, but block states never are.
    pub fn forward_controlled(
        &self,
        inputs: &DitInputs,
        control: &crate::controlnet::PreparedControl,
    ) -> Result<DitOutput> {
        self.check_context(inputs)?;
        let (output, _) = self.model
            .forward_inner(inputs, &[], None, &self.text, None, false, Some(control))?;
        Ok(output)
    }

    /// The final pi-H3 step returns the audio velocity and the refiner's video features.
    pub fn forward_dwd(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    ) -> Result<(DitOutput, DwdFeatures)> {
        self.check_context(inputs)?;
        let (output, features) =
            self.model
                .forward_inner(inputs, &[], sparse, &self.text, None, true, None)?;
        Ok((output, features.expect("a DWD step returns video features")))
    }

    fn check_context(&self, inputs: &DitInputs) -> Result<()> {
        if inputs.context != *self.source {
            return Err(Error::new(
                "prepared text does not match the context".into(),
            ));
        }
        Ok(())
    }
}

pub struct DitOutput {
    pub text_states: Vec<f32>,
    pub blocks: Vec<(usize, Vec<f32>)>,
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    /// The mean fraction of key blocks Sol-Attn routed exactly, or of the video tile pairs Veda
    /// kept, over the blocks, when either ran.
    pub routed_fraction: Option<f64>,
}

impl MetalDit {
    /// R15b: page-touch the DiT weights so they stay hot between server jobs.
    pub fn warm_touch(&self) -> Result<usize> {
        self.weights.warm_touch()
    }
    /// Loads the whole DiT, or fails as out of memory when it does not fit in the GPU's share,
    /// which Metal would fill past by paging rather than refuse.
    pub fn load(file: &SafeTensors, prefix: &str) -> Result<Self> {
        let bytes = file
            .tensors()
            .iter()
            .filter(|info| info.name.starts_with(prefix))
            .map(|info| info.byte_count())
            .sum();
        if !fits(bytes)? {
            return Err(Error::out_of_memory(format!(
                "the DiT's {bytes} bytes do not fit in the GPU's share of memory"
            )));
        }
        let config = DitConfig::of(file, prefix)?;
        Self::from_weights(Weights::load(file, prefix)?, config, None)
    }

    /// `load`, or, without the room for the whole DiT, a DiT that reads its blocks on the way and
    /// keeps back what fits once it knows the shape of its first call.
    pub fn load_fitting(file: &SafeTensors, prefix: &str) -> Result<Self> {
        match Self::load(file, prefix) {
            Err(error) if error.is_out_of_memory() => {}
            result => return result,
        }
        let config = DitConfig::of(file, prefix)?;
        let mut files = Files::default();
        let mut units: Vec<Unit> = (0..config.refiner_layers)
            .map(|layer| crate::streaming::unit(&format!("token_refiner.blocks.{layer}")))
            .chain(
                (0..config.layers).map(|layer| crate::streaming::unit(&format!("blocks.{layer}"))),
            )
            .collect();
        for info in file.tensors() {
            let Some(name) = info.name.strip_prefix(prefix) else {
                continue;
            };
            if name.ends_with(".comfy_quant") || name.ends_with(".comfy_attention.config") {
                continue;
            }
            if let Some(unit) = Self::unit_index(&config, name) {
                units[unit].insert(
                    name,
                    info.dtype,
                    info.shape.clone(),
                    vec![files.piece(file, info)],
                    Arrangement::Contiguous,
                );
            }
        }
        let weights = Weights::load_leaving(
            file,
            prefix,
            |_| true,
            |name| Self::unit_index(&config, name).is_some(),
        )?;
        let refiner = config.refiner_layers;
        let give_up = (0..refiner)
            .chain(
                give_up_order(config.layers)
                    .into_iter()
                    .map(|layer| refiner + layer),
            )
            .collect();
        let stream = Stream::new("DiT blocks", files, units, give_up);
        Self::from_weights(weights, config, Some(stream))
    }

    fn from_weights(
        mut weights: Weights,
        config: DitConfig,
        stream: Option<Stream>,
    ) -> Result<Self> {
        Self::split_output_heads(&config, &mut weights)?;
        let time_table = weights.host("adaln_t_table")?;
        let inv_freq = weights.host("rope.inv_freq")?.data;
        Ok(Self {
            weights,
            config,
            time_table,
            inv_freq,
            stream: stream.map(RefCell::new),
            veda: None,
            sample_sigmas: Vec::new(),
        })
    }

    /// Splits a `final_layer.video_out` or `final_layer.audio_out` that stacks one head per
    /// sampling step into `final_layer.{stem}.{head}`, the layer a step at that head's sigma
    /// projects through, in FP32. The stack is a head bank: the first head whole and every later
    /// one as its offset from the first.
    fn split_output_heads(config: &DitConfig, weights: &mut Weights) -> Result<()> {
        for (stem, heads) in [
            ("final_layer.video_out", config.step_sigmas.len()),
            ("final_layer.audio_out", config.audio_step_sigmas.len()),
        ] {
            if heads < 2 {
                continue;
            }
            for suffix in ["weight", "bias"] {
                let name = format!("{stem}.{suffix}");
                if !weights.contains(&name) {
                    continue;
                }
                let stacked = weights.host(&name)?;
                weights.remove(&name);
                let each = stacked.data.len() / heads;
                let mut shape = stacked.shape.clone();
                shape[0] /= heads;
                let first = &stacked.data[..each];
                for head in 0..heads {
                    let rows = &stacked.data[head * each..(head + 1) * each];
                    let values: Vec<f32> = match head {
                        0 => rows.to_vec(),
                        _ => rows
                            .iter()
                            .zip(first)
                            .map(|(offset, base)| base + offset)
                            .collect(),
                    };
                    weights.insert_f32(&format!("{stem}.{head}.{suffix}"), shape.clone(), &values)?;
                }
            }
        }
        Ok(())
    }

    /// Refuses a patch's output-head tensor that is not a whole bank of heads when the DiT has one
    /// per step, on either stream. The bank is split once it is read, so `replace` finds no tensor
    /// to compare.
    fn check_output_heads(&self, name: &str, info: &TensorInfo) -> Result<()> {
        for (stem, heads) in [
            ("final_layer.video_out", self.config.step_sigmas.len()),
            (
                "final_layer.audio_out",
                self.config.audio_step_sigmas.len(),
            ),
        ] {
            let Some(suffix @ ("weight" | "bias")) = name.strip_prefix(&format!("{stem}.")) else {
                continue;
            };
            if heads < 2 {
                continue;
            }
            // A base checkpoint carries its heads unsplit until this patch stacks them, so fall
            // back to the whole tensor's rows when there is no per-head tensor yet.
            let mut shape = self
                .weights
                .shape(&format!("{stem}.0.{suffix}"))
                .or_else(|_| self.weights.shape(&format!("{stem}.{suffix}")))?;
            shape[0] *= heads;
            if info.shape != shape {
                return Err(Error::new(format!(
                    "{name} in the patch is not a bank of {heads} output heads"
                )));
            }
        }
        Ok(())
    }

    /// Takes the sigmas a run samples on, ending at 0. A DiT with an output head per step blends
    /// the heads each step spans, as `DitConfig::step_heads` says.
    pub fn set_sample_sigmas(&mut self, sigmas: &[f32]) {
        self.sample_sigmas = sigmas.to_vec();
    }

    /// Tiles a checkpoint's single output head into one layer per step, for schedules that
    /// distill one head per step without shipping a stacked bank. A patch may still replace
    /// either the single head or a whole bank afterwards.
    fn tile_output_heads(config: &DitConfig, weights: &mut Weights) -> Result<()> {
        for (stem, heads) in [
            ("final_layer.video_out", config.step_sigmas.len()),
            ("final_layer.audio_out", config.audio_step_sigmas.len()),
        ] {
            if heads < 2 {
                continue;
            }
            for suffix in ["weight", "bias"] {
                let name = format!("{stem}.{suffix}");
                if !weights.contains(&name) || weights.contains(&format!("{stem}.0.{suffix}")) {
                    continue;
                }
                let single = weights.host(&name)?;
                weights.remove(&name);
                let shape = single.shape.clone();
                for head in 0..heads {
                    weights.insert_f32(
                        &format!("{stem}.{head}.{suffix}"),
                        shape.clone(),
                        &single.data,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Sets the sigmas the output heads of each stream were distilled for, so that a patch's head
    /// bank splits into one layer per step and a step projects through the head of its sigma.
    pub fn set_head_sigmas(&mut self, video: Vec<f32>, audio: Vec<f32>) -> Result<()> {
        self.config.step_sigmas = video;
        self.config.audio_step_sigmas = audio;
        Self::tile_output_heads(&self.config, &mut self.weights)
    }

    /// The video output layers of a step at `sigma`, each with its weight.
    fn video_outputs(&self, sigma: f32) -> Vec<(String, f32)> {
        match self.config.step_sigmas.is_empty() {
            true => vec![("final_layer.video_out".to_owned(), 1.0)],
            false => self
                .config
                .step_heads(&self.sample_sigmas, sigma)
                .into_iter()
                .map(|(head, weight)| (format!("final_layer.video_out.{head}"), weight))
                .collect(),
        }
    }

    /// The audio output layers of a step at `sigma`, each with its weight, selected on the audio
    /// grid the audio heads were distilled for.
    fn audio_outputs(&self, sigma: f32) -> Vec<(String, f32)> {
        match self.config.audio_step_sigmas.is_empty() {
            true => vec![("final_layer.audio_out".to_owned(), 1.0)],
            false => self
                .config
                .step_heads_on(&self.config.audio_step_sigmas, &self.sample_sigmas, sigma)
                .into_iter()
                .map(|(head, weight)| (format!("final_layer.audio_out.{head}"), weight))
                .collect(),
        }
    }

    /// Takes Veda's predictor, which picks the tiles of `--attention veda`.
    pub fn set_veda_predictor(&mut self, predictor: &VedaPredictor) -> Result<()> {
        let c = &self.config;
        if predictor.layers != c.layers
            || predictor.heads != c.heads
            || predictor.head_dim != c.head_dim
        {
            return Err(Error::new(format!(
                "the Veda predictor scores {} blocks of {} heads of {}, and the DiT has {} of {} of {}",
                predictor.layers,
                predictor.heads,
                predictor.head_dim,
                c.layers,
                c.heads,
                c.head_dim
            )));
        }
        self.veda = Some(VedaWeights::new(self.device(), predictor)?);
        Ok(())
    }

    /// The unit a tensor belongs to.
    fn unit_index(config: &DitConfig, name: &str) -> Option<usize> {
        let block = |rest: &str| rest.split_once('.')?.0.parse::<usize>().ok();
        if let Some(rest) = name.strip_prefix("token_refiner.blocks.") {
            block(rest).filter(|&layer| layer < config.refiner_layers)
        } else if let Some(rest) = name.strip_prefix("blocks.") {
            block(rest)
                .filter(|&layer| layer < config.layers)
                .map(|layer| config.refiner_layers + layer)
        } else {
            None
        }
    }

    /// Memory a call over `tokens` rows computes in: FP32 rows of the residual, the attention and
    /// the MLP, several of each alive at once, and the FP16 copies of the query, key and value
    /// that attention on the matrix units reads.
    fn work_bytes(&self, tokens: usize) -> usize {
        let c = &self.config;
        tokens * (c.hidden * 32 + c.inner() * 30 + c.ffn * 16)
    }

    /// Select the precision of attention over the DiT's heads.
    pub fn set_attention_precision(&mut self, precision: crate::AttentionPrecision) -> Result<()> {
        self.weights.set_attention_precision(precision)
    }

    /// Select computation for INT8 ConvRot layers before preparing the prompt.
    pub fn set_linear_precision(&mut self, precision: crate::LinearPrecision) -> Result<()> {
        if matches!(
            precision,
            crate::LinearPrecision::Fp16 | crate::LinearPrecision::Int8
        ) && !self.device().supports_tensor_ops()
        {
            return Err(crate::Error::new(
                "low-precision Metal products require macOS 26 and Apple silicon".into(),
            ));
        }

        self.weights.linear_precision = precision;
        Ok(())
    }

    pub fn config(&self) -> &DitConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.weights.device
    }

    pub fn has_vsa_gates(&self) -> bool {
        self.weights
            .contains("blocks.0.attn.to_gate_compress.weight")
    }

    /// Adds the LoRA layers of `file` as adapters. Its other tensors replace the checkpoint's of
    /// the same name, or add new ones, as they are, whatever the strength: that is a patch, such as
    /// FastH3's, which brings the VSA gates. Returns the number of layers with an adapter and of
    /// tensors replaced or added.
    pub fn add_lora(&mut self, file: &SafeTensors, strength: f32) -> Result<usize> {
        const PREFIX: &str = "diffusion_model.";
        let mut replaced = 0;
        for info in file.tensors() {
            // A DWD adapter shares a checkpoint with its pixel refiner, loaded after sampling.
            if info.name.starts_with(mmh3_core::dwd::PREFIX) {
                continue;
            }
            let Some(name) = info.name.strip_prefix(PREFIX) else {
                return Err(Error::new(format!("unsupported LoRA tensor {}", info.name)));
            };
            if [".lora_A.weight", ".lora_B.weight", ".alpha"]
                .iter()
                .any(|suffix| name.ends_with(suffix))
            {
                continue;
            }
            self.check_output_heads(name, info)?;
            match (&mut self.stream, Self::unit_index(&self.config, name)) {
                (Some(stream), Some(unit)) => {
                    self.weights.replace_absent(name, info)?;
                    stream
                        .get_mut()
                        .insert(&self.weights, unit, name, file, info);
                }
                _ => self.weights.replace(name, file, info)?,
            }
            replaced += 1;
        }
        if replaced > 0 {
            self.time_table = self.weights.host("adaln_t_table")?;
            Self::split_output_heads(&self.config, &mut self.weights)?;
        }
        let added = self.weights.add_lora(file, strength)? + replaced;
        if added == 0 {
            return Err(Error::new("no LoRA layers or tensors found".into()));
        }
        Ok(added)
    }

    /// A block's attention, block-sparse with `sparse`. `project` is a layer of the block's own
    /// applied to the block's input, which is either rows as they are or rows already packed for
    /// its products.
    fn attention(
        &self,
        project: &dyn Fn(&str) -> Result<Array>,
        prefix: &str,
        angles: Option<&Array>,
        sparse: Option<BlockSparse>,
    ) -> Result<Array> {
        self.attention_with(&self.weights, project, None, 0, prefix, angles, sparse)
    }

    fn attention_with(
        &self, weights: &Weights, project: &dyn Fn(&str) -> Result<Array>,
        project_rows: Option<&dyn Fn(&str, usize, usize) -> Result<Array>>,
        total_rows: usize, prefix: &str, angles: Option<&Array>, sparse: Option<BlockSparse>,
    ) -> Result<Array> {
        let name = |suffix: &str| if prefix.is_empty() { suffix.to_owned() } else { format!("{prefix}.{suffix}") };
        let c = &self.config;
        // Slab the projection when the caller can project a row range of the packed rows: the
        // query, key and value products are then built one slab at a time, the slab's keys and
        // values are copied into whole buffers, and every slab attends the whole. Only the
        // FP16 matrix-unit attention can take a slab's queries against the whole's keys, so this
        // path needs the INT8 precision that slab path runs.
        if std::env::var_os("MMH3_DEBUG_RESERVE").is_some() && project_rows.is_some() {
            eprintln!(
                "SLABCHECK prefix={prefix} sparse={} half={} prec={:?} dim={} total_rows={total_rows}",
                sparse.is_some(),
                attends_in_half(self.device(), weights.attention_precision, c.head_dim),
                weights.attention_precision,
                c.head_dim
            );
        }
        if std::env::var_os("MMH3_POSE_NO_SLAB").is_none()
            && project_rows.is_some()
            && sparse.is_none()
        {
            let half = attends_in_half(self.device(), weights.attention_precision, c.head_dim);
            if half && c.head_dim == 128 {
                let attended = self.attention_slabs(
                    weights,
                    project_rows.unwrap(),
                    &name,
                    angles,
                    total_rows,
                )?;
                return Ok(attended);
            }
        }
        let qkv =
            profile::measure_synced(self.device(), &profile::ATT_QKV, || project(&name("attn.qkv_proj")))?;
        let norm = |name: &str| -> Result<Array> {
            let name = if prefix.is_empty() { format!("attn.{name}_norm") } else { format!("{prefix}.attn.{name}_norm") };
            if weights.contains(&format!("{name}.bias")) {
                return Err(Error::new(format!("{name}: expected an RMS norm")));
            }
            weights.vector(&format!("{name}.weight"))
        };
        let half = attends_in_half(self.device(), weights.attention_precision, c.head_dim);
        let inputs = profile::measure_synced(self.device(), &profile::ATT_INPUTS, || {
            qkv.attention_inputs(
                c.heads,
                (&norm("q")?, &norm("k")?),
                c.norm_eps,
                angles,
                half,
                false,
                half && weights.attention_precision == AttentionPrecision::Int8
                    && c.head_dim == 128,
            )
        })?;
        let attended = profile::measure_synced(self.device(), &profile::ATT_CORE, || match sparse {
            Some(BlockSparse::Pass(sparse)) => {
                let gate = name("attn.to_gate_compress");
                let gate = (sparse.is_vsa() && weights.contains(&format!("{gate}.weight")))
                    .then(|| project(&gate))
                    .transpose()?;
                sparse.attend(&inputs, gate.as_ref())
            }
            Some(BlockSparse::Veda(veda, layer)) => veda.attend(&inputs, layer),
            None => inputs.attend(),
        })?;
        profile::measure_synced(self.device(), &profile::ATT_OUT, || {
            weights
                .linear(&attended, &name("attn.out_proj"))
        })
    }

    /// Attention with the qkv product built one row slab at a time: each slab's keys and
    /// values are copied into whole buffers, then every slab's queries attend the whole and
    /// the out projection is accumulated into one array. At most one slab's query, key and
    /// value buffers live at a time, so the product never holds more than a slab's outputs
    /// and the whole's keys and values are the only full-size buffers.
    fn attention_slabs(
        &self,
        weights: &Weights,
        project_rows: &dyn Fn(&str, usize, usize) -> Result<Array>,
        name: &dyn Fn(&str) -> String,
        angles: Option<&Array>,
        total_rows: usize,
    ) -> Result<Array> {
        let c = &self.config;
        let device = self.device();
        let inner = c.heads * c.head_dim;
        let slab = std::env::var("MMH3_POSE_SLAB_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512)
            .clamp(1, total_rows);
        // Drain the native pool first: idle pooled buffers count against the limit and
        // otherwise fill the headroom the sampling slabs need.
        let _ = device.release_idle();
        let norm = |suffix: &str| -> Result<Array> {
            let n = name(&format!("attn.{suffix}_norm"));
            if weights.contains(&format!("{n}.bias")) {
                return Err(Error::new(format!("{n}: expected an RMS norm")));
            }
            weights.vector(&format!("{n}.weight"))
        };
        // Pass 1: build each slab's keys and values into whole buffers.
        let key_full = device.alloc(total_rows * inner * 2, None)?;
        let value_full = device.alloc(total_rows * inner * 2, None)?;
        let mut start = 0;
        while start < total_rows {
            let count = slab.min(total_rows - start);
            let qkv = project_rows(&name("attn.qkv_proj"), start, count)?;
            let slab_angles = angles
                .map(|a| a.slice(start, count, 0, a.cols))
                .transpose()?;
            let inputs = qkv.attention_inputs(
                c.heads,
                (&norm("q")?, &norm("k")?),
                c.norm_eps,
                slab_angles.as_ref(),
                true,
                false,
                false,
            )?;
            copy_row_bytes(device, &inputs.key, &key_full, inner * 2, 0, start, count)?;
            copy_row_bytes(device, &inputs.value, &value_full, inner * 2, 0, start, count)?;
            start += count;
        }
        // Pass 2: attend each slab's queries against the full keys and values, range by
        // range (at most 4096 rows), joining each range into the whole as it is made.
        let mut whole = Array::empty(device, total_rows, c.hidden)?;
        let mut start = 0;
        while start < total_rows {
            let end = (start + std::env::var("MMH3_POSE_RANGE_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4096)
                .max(1)
                .min(total_rows - start)).min(total_rows);
            let mut range = Array::empty(device, end - start, c.hidden)?;
            let mut s = start;
            while s < end {
                let count = slab.min(end - s);
                let qkv = project_rows(&name("attn.qkv_proj"), s, count)?;
                let slab_angles = angles
                    .map(|a| a.slice(s, count, 0, a.cols))
                    .transpose()?;
                let inputs = qkv.attention_inputs(
                    c.heads,
                    (&norm("q")?, &norm("k")?),
                    c.norm_eps,
                    slab_angles.as_ref(),
                    true,
                    false,
                    false,
                )?;
                let attended =
                    inputs.attend_half_with_key_value(&key_full, &value_full, total_rows)?;
                let projected = weights.linear(&attended, &name("attn.out_proj"))?;
                copy_row_bytes(
                    device,
                    &projected.buffer,
                    &range.buffer,
                    c.hidden * 4,
                    0,
                    s - start,
                    count,
                )?;
                s += count;
            }
            copy_row_bytes(
                device,
                &range.buffer,
                &whole.buffer,
                c.hidden * 4,
                0,
                start,
                end - start,
            )?;
            start = end;
        }
        Ok(whole)
    }

    /// The MLP of one block with the fc1 product built one row slab at a time: each slab's
    /// fc1 output is SwiGLU-rotated into the fc2 product and accumulated into one delta
    /// array, so the product never holds more than a slab's expanded rows.
    fn mlp_slabs(
        &self,
        w: &Weights,
        packed: &PackedRows,
        normed: Option<&Array>,
        fc1: &str,
        fc2: &str,
        total_rows: usize,
    ) -> Result<Array> {
        let c = &self.config;
        let device = self.device();
        let slab = std::env::var("MMH3_POSE_SLAB_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256)
            .clamp(1, total_rows);
        let _ = device.release_idle();
        // Build the delta range by range and join each range as it is made, so the
        // peak holds one range beside the packed rows rather than every range at once.
        let mut delta = Array::empty(device, total_rows, c.hidden)?;
        let mut start = 0;
        while start < total_rows {
            let end = (start + std::env::var("MMH3_POSE_RANGE_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4096)
                .max(1)
                .min(total_rows - start)).min(total_rows);
            let mut range = Array::empty(device, end - start, c.hidden)?;
            let mut s = start;
            while s < end {
                let count = slab.min(end - s);
                let expanded = w.linear_prepacked_rows(packed, normed, fc1, s, count)?;
                let w2 = w.weight(&format!("{fc2}.weight"))?;
                let bias = format!("{fc2}.bias");
                let bias = if w.contains(&bias) {
                    Some(w.vector(&bias)?)
                } else {
                    None
                };
                let scales = w.vector(&format!("{fc2}.weight_scale"))?;
                let out = expanded.swiglu_rotate_linear_int8(
                    &w2.buffer,
                    w2.shape[0],
                    w.linear_precision,
                    Finish {
                        scales: Some(&scales),
                        bias: bias.as_ref(),
                        ..Finish::default()
                    },
                )?;
                copy_row_bytes(
                    device,
                    &out.buffer,
                    &range.buffer,
                    c.hidden * 4,
                    0,
                    s - start,
                    count,
                )?;
                s += count;
            }
            copy_row_bytes(
                device,
                &range.buffer,
                &delta.buffer,
                c.hidden * 4,
                0,
                start,
                end - start,
            )?;
            start = end;
        }
        Ok(delta)
    }

    /// The MLP of one block from its normed rows, with the fc1 product built one row slab at a
    /// time: each slab's fc1 output is SwiGLU-rotated into the fc2 product and accumulated
    /// into one delta array.
    fn mlp_slabs_from_norm(
        &self,
        w: &Weights,
        norm: &Array,
        fc1: &str,
        fc2: &str,
        total_rows: usize,
    ) -> Result<Array> {
        let c = &self.config;
        let device = self.device();
        let slab = std::env::var("MMH3_POSE_SLAB_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(128)
            .clamp(1, total_rows);
        let _ = device.release_idle();
        // Build the delta range by range and join each range as it is made, so the
        // peak holds one range beside the norm rather than every range at once.
        let mut delta = Array::empty(device, total_rows, c.hidden)?;
        let mut start = 0;
        while start < total_rows {
            let end = (start + std::env::var("MMH3_POSE_RANGE_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4096)
                .max(1)
                .min(total_rows - start)).min(total_rows);
            let mut range = Array::empty(device, end - start, c.hidden)?;
            let mut s = start;
            while s < end {
                let count = slab.min(end - s);
                let expanded = w.linear(&norm.slice(s, count, 0, norm.cols)?, fc1)?;
                let w2 = w.weight(&format!("{fc2}.weight"))?;
                let bias = format!("{fc2}.bias");
                let bias = if w.contains(&bias) {
                    Some(w.vector(&bias)?)
                } else {
                    None
                };
                let scales = w.vector(&format!("{fc2}.weight_scale"))?;
                let out = expanded.swiglu_rotate_linear_int8(
                    &w2.buffer,
                    w2.shape[0],
                    w.linear_precision,
                    Finish {
                        scales: Some(&scales),
                        bias: bias.as_ref(),
                        ..Finish::default()
                    },
                )?;
                copy_row_bytes(
                    device,
                    &out.buffer,
                    &range.buffer,
                    c.hidden * 4,
                    0,
                    s - start,
                    count,
                )?;
                s += count;
            }
            copy_row_bytes(
                device,
                &range.buffer,
                &delta.buffer,
                c.hidden * 4,
                0,
                start,
                end - start,
            )?;
            start = end;
        }
        Ok(delta)
    }

    /// This rank's heads of a block's attention inputs, projected from the rotated INT8 rows the
    /// exchange delivered rather than from the FP32 a whole block would have had. The rows are
    /// every token's: a rank attends its own heads over the whole sequence, which is what the
    /// exchange is for.
    pub fn project_exchanged_inputs(
        &self,
        prefix: &str,
        input: &crate::shard::Memory,
        scales: &Array,
        tokens: usize,
        own_heads: std::ops::Range<usize>,
    ) -> Result<Array> {
        let c = &self.config;
        // The three tensors sit side by side in the projection's outputs, so this rank's heads are
        // three runs of rows rather than one. Taking them here is what `pack` used to do after the
        // whole product had been computed and all but these thrown away.
        let whole = c.heads * c.head_dim;
        let keep: Vec<_> = (0..3)
            .map(|tensor| {
                tensor * whole + own_heads.start * c.head_dim
                    ..tensor * whole + own_heads.end * c.head_dim
            })
            .collect();
        self.weights.linear_quantized(
            input.buffer(),
            scales,
            tokens,
            &format!("{prefix}.attn.qkv_proj"),
            &keep,
        )
    }

    /// One rank's share of a block's attention.
    ///
    /// A rank carries its own run of the sequence through everything else in a block, but a query
    /// has to see every key. So the rows are exchanged as the INT8 layers consume them, this rank
    /// projects the whole sequence for its own heads alone, attends them, and the shares come back
    /// to the rows it carries. `normalized` is this rank's rows, as the block's first
    /// normalization leaves them.
    pub fn sharded_attention(
        &self,
        normalized: &Array,
        prefix: &str,
        angles: Option<&Array>,
        context: &mut ShardContext,
    ) -> Result<Array> {
        let c = &self.config;
        let shard = context.shard.clone();
        let tokens: usize = shard.tokens.iter().map(|rows| rows.len()).sum();
        let (rows, own) = (shard.own_tokens(), shard.own_heads());
        let own_inner = own.len() * c.head_dim;
        if normalized.shape() != [rows.len(), c.hidden] {
            return Err(Error::new(format!(
                "this rank carries {:?}, not [{}, {}]",
                normalized.shape(),
                rows.len(),
                c.hidden
            )));
        }

        // NOTE: every region a peer writes into has to exist before the barrier that carries the
        // write, since a transport has nowhere to put what arrives for a region that was never
        // made. That is why a rank makes them all up front rather than as it reaches them.
        for (region, bytes) in shard_regions(&shard, tokens, c.hidden, false) {
            // This rank keeps its attention inputs in its own arrays and Metal has no VSA gate.
            // Nothing outside writes to either, so neither is made.
            if !matches!(region, Region::Inputs | Region::Gate) {
                context
                    .exchange
                    .region(region, bytes)
                    .map_err(shard_error)?;
            }
        }

        // This rank's rows go where its peers can read them, quantized as the projections take
        // them, which is an eighth of the bytes the projections would produce.
        let started = Instant::now();
        let input = context
            .exchange
            .region(Region::Normalized, tokens * c.hidden)
            .map_err(shard_error)?;
        let scales = context
            .exchange
            .region(Region::Scales, tokens * 4)
            .map_err(shard_error)?;
        let mine = input.write_quantized(rows.start * c.hidden, normalized)?;
        scales.write_f32(rows.start * 4, &mine)?;
        context
            .exchange
            .publish(
                Region::Normalized,
                rows.start * c.hidden,
                rows.len() * c.hidden,
            )
            .map_err(shard_error)?;
        context
            .exchange
            .publish(Region::Scales, rows.start * 4, rows.len() * 4)
            .map_err(shard_error)?;
        // NOTE: this backend queues its work and answers before the device has done it, so a span
        // measured without waiting is charged to whichever later call happens to read a buffer
        // back. The waits below are what make the four numbers mean what they say. They add no
        // work, since every one of them is a wait the step would take anyway.
        self.weights.device.synchronize()?;
        context.timing.gather += started.elapsed();

        self.exchange_rows(context, &rows)?;

        // Every token, this rank's heads. The projection runs over the whole sequence because the
        // attention that follows does.
        let started = Instant::now();
        let qkv = self.project_exchanged_inputs(
            prefix,
            &input,
            &scales.read_f32(0, tokens, 1)?,
            tokens,
            own.clone(),
        )?;
        let part = |offset: usize, name: &str| -> Result<Array> {
            let x = qkv
                .slice(0, tokens, offset, own_inner)?
                .reshape(tokens * own.len(), c.head_dim)?;
            let x = self
                .weights
                .norm(&x, &format!("{prefix}.attn.{name}_norm"), c.norm_eps)?
                .reshape(tokens, own_inner)?;
            match angles {
                Some(angles) => x.rope(own.len(), angles),
                None => Ok(x),
            }
        };
        let (q, k) = (part(0, "q")?, part(own_inner, "k")?);
        let v = qkv.slice(0, tokens, 2 * own_inner, own_inner)?;
        let attended = q.attention_at(
            &k,
            &v,
            own.len(),
            own.len(),
            false,
            self.weights.attention_precision,
        )?;
        self.weights.device.synchronize()?;
        context.timing.attend += started.elapsed();

        // Back to "my tokens, every head". A rank's own share is scattered straight into place and
        // the peers' shares land beside it.
        let whole = Array::zeros(&self.weights.device, rows.len(), c.inner())?;
        self.exchange_attended(context, &rows, &attended, &whole)?;
        self.weights
            .linear(&whole, &format!("{prefix}.attn.out_proj"))
    }

    /// Pushes this rank's rows of a block's input to every peer and waits for theirs.
    fn exchange_rows(
        &self,
        context: &mut ShardContext,
        rows: &std::ops::Range<usize>,
    ) -> Result<()> {
        let hidden = self.config.hidden;
        let shard = context.shard.clone();
        let started = Instant::now();
        for peer in 0..shard.ranks() {
            if peer == shard.rank {
                continue;
            }
            for (region, width) in [(Region::Normalized, hidden), (Region::Scales, 4)] {
                context
                    .exchange
                    .write(
                        peer,
                        region,
                        rows.start * width,
                        region,
                        rows.start * width,
                        rows.len() * width,
                    )
                    .map_err(shard_error)?;
            }
        }
        context.timing.read += started.elapsed();

        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();

        let started = Instant::now();
        for peer in 0..shard.ranks() {
            if peer == shard.rank {
                continue;
            }
            let taken = shard.tokens[peer].clone();
            for (region, width) in [(Region::Normalized, hidden), (Region::Scales, 4)] {
                context
                    .exchange
                    .receive(region, taken.start * width, taken.len() * width)
                    .map_err(shard_error)?;
            }
        }
        self.weights.device.synchronize()?;
        context.timing.read += started.elapsed();

        // Nothing may be overwritten until every rank has read it.
        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();
        Ok(())
    }

    /// Turns "every token, my heads" back into "my tokens, every head".
    fn exchange_attended(
        &self,
        context: &mut ShardContext,
        rows: &std::ops::Range<usize>,
        attended: &Array,
        whole: &Array,
    ) -> Result<()> {
        let c = &self.config;
        let shard = context.shard.clone();
        let tokens: usize = shard.tokens.iter().map(|taken| taken.len()).sum();
        let own = shard.own_heads();
        let own_inner = own.len() * c.head_dim;

        let started = Instant::now();
        let mine = context
            .exchange
            .region(Region::Attended, tokens * own_inner * 2)
            .map_err(shard_error)?;
        mine.write_bf16(0, attended)?;
        self.weights.device.synchronize()?;
        context.timing.gather += started.elapsed();

        let started = Instant::now();
        for peer in 0..shard.ranks() {
            if peer == shard.rank {
                continue;
            }
            let taken = shard.tokens[peer].clone();
            context
                .exchange
                .publish(
                    Region::Attended,
                    taken.start * own_inner * 2,
                    taken.len() * own_inner * 2,
                )
                .map_err(shard_error)?;
            context
                .exchange
                .write(
                    peer,
                    Region::Attended,
                    taken.start * own_inner * 2,
                    Region::Received(shard.rank),
                    0,
                    taken.len() * own_inner * 2,
                )
                .map_err(shard_error)?;
        }
        context.timing.read += started.elapsed();

        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();

        let started = Instant::now();
        for peer in 0..shard.ranks() {
            let span = shard.heads[peer].clone();
            let inner = span.len() * c.head_dim;
            let part = if peer == shard.rank {
                // NOTE: this rank's own rows never cross a wire, so they are taken from the array
                // as they are. Reading them back out of the region would put them through the
                // bf16 the exchange carries for nothing, and on a backend whose blocks run in
                // FP32 that rounding compounds: one block loses about 1%, fifty lose most of the
                // answer. Only what a peer sends is worth that.
                attended.slice(rows.start, rows.len(), 0, own_inner)?
            } else {
                let from = context
                    .exchange
                    .region(Region::Received(peer), rows.len() * inner * 2)
                    .map_err(shard_error)?;
                context
                    .exchange
                    .receive(Region::Received(peer), 0, rows.len() * inner * 2)
                    .map_err(shard_error)?;
                from.read_bf16(0, rows.len(), inner)?
            };
            crate::shard::unpack(&part, whole, c.heads, span, c.head_dim)?;
        }
        self.weights.device.synchronize()?;
        context.timing.gather += started.elapsed();

        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();
        Ok(())
    }

    fn mlp(&self, x: &Array, prefix: &str) -> Result<Array> {
        self.weights.linear_gated(
            &self.weights.linear(x, &format!("{prefix}.mlp.fc1"))?,
            &format!("{prefix}.mlp.fc2"),
        )
    }

    pub fn prepare_text<'a>(&'a self, context: &'a Tensor) -> Result<PreparedText<'a>> {
        let c = &self.config;
        let w = &self.weights;
        if context.shape.len() != 2 || context.shape[0] == 0 || context.shape[1] != c.text_dim {
            return Err(Error::new("context does not match the model".into()));
        }

        let uploaded = Array::from_f32(&w.device, context.shape[0], c.text_dim, &context.data)?;
        let mut text = w.linear(&uploaded, "condition_proj")?;
        let mut stream = self.stream.as_ref().map(RefCell::borrow_mut);
        let mut pass = stream
            .as_mut()
            .map(|stream| stream.pass(w, 0..c.refiner_layers))
            .transpose()?;
        for layer in 0..c.refiner_layers {
            let p = format!("token_refiner.blocks.{layer}");
            if let Some(pass) = &mut pass {
                pass.enter(layer)?;
            }
            let normed = w.norm(&text, &format!("{p}.norm1"), c.norm_eps)?;
            text = text.add(&self.attention(&|name| w.linear(&normed, name), &p, None, None)?)?;
            text = text.add(&self.mlp(&w.norm(&text, &format!("{p}.norm2"), c.norm_eps)?, &p)?)?;
            if let Some(pass) = &mut pass {
                pass.leave(layer);
            }
        }
        drop(pass);

        text = w.norm(&text, "token_refiner.final_norm", c.norm_eps)?;
        Ok(PreparedText {
            model: self,
            source: context,
            text,
        })
    }

    pub fn forward(
        &self,
        inputs: &DitInputs,
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    ) -> Result<DitOutput> {
        let prepared = self.prepare_text(&inputs.context)?;
        let (mut output, _) =
            self.forward_inner(inputs, capture, sparse, &prepared.text, None, false, None)?;
        output.text_states = prepared.text.to_f32()?;
        Ok(output)
    }

    /// One rank's share of a step. It carries the rows the shard gives it through every block and
    /// answers with the part of each segment those rows cover, still patchified and packed as the
    /// final projections leave it, since the rows of one rank cannot be unpatchified on their own.
    /// A leader puts the parts together; one rank's part is the whole.
    pub fn forward_shard(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        context: &mut ShardContext,
    ) -> Result<VelocityRows> {
        let prepared = self.prepare_text(&inputs.context)?;
        let rows = context.shard.own_tokens();
        let (out, _) =
            self.forward_inner(inputs, &[], sparse, &prepared.text, Some(context), false, None)?;
        Ok(VelocityRows {
            rows,
            video: out.video,
            audio: out.audio,
        })
    }

    /// Puts the parts of a shared-out step back together, which only the rank that answers to the
    /// caller needs to do. It runs on the config alone, so mmh3-core holds it and this is where a
    /// backend's own output type goes round it.
    pub fn assemble_velocity(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        parts: &[VelocityRows],
    ) -> Result<DitOutput> {
        let velocity = mmh3_core::shard::assemble_velocity(&self.config, inputs, sparse, parts)
            .map_err(|error| Error::new(error.0))?;
        Ok(DitOutput {
            text_states: Vec::new(),
            blocks: Vec::new(),
            video: velocity.video,
            audio: velocity.audio,
            routed_fraction: None,
        })
    }

    fn forward_inner(
        &self,
        inputs: &DitInputs,
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        text: &Array,
        mut shard: Option<&mut ShardContext>,
        dwd: bool,
        control: Option<&crate::controlnet::PreparedControl>,
    ) -> Result<(DitOutput, Option<DwdFeatures>)> {
        let c = &self.config;
        let profiling = profile::enabled();
        let gpu0 = if profiling {
            self.device().stats().gpu_busy_ns
        } else {
            0
        };
        let step_start = Instant::now();
        if inputs.context.shape.len() != 2
            || inputs.context.shape[1] != c.text_dim
            || inputs.video.shape.len() != 4
            || inputs.video.shape[0] != c.video_channels
            || inputs.video.shape[2..]
                .iter()
                .any(|&n| n == 0 || n % 2 != 0)
            || inputs.video.shape[1] == 0
            || inputs.audio.shape.len() != 3
            || inputs.audio.shape[0] != c.audio_channels
            || inputs.audio.shape[1] != 2
            // A DiT without audio layers takes no audio frames, and one with them some.
            || (inputs.audio.shape[2] == 0) == c.has_audio()
            || !inputs.sigma.is_finite()
            || !(0.0..=1.0).contains(&inputs.sigma)
        {
            return Err(Error::new("DiT inputs do not match the model".into()));
        }

        let w = &self.weights;
        let width = c.hidden;
        if let Some(control) = control {
            if control.config != *c || control.target.as_slice() != inputs.video.shape
                || sparse.is_some() || shard.is_some() || dwd
            {
                return Err(Error::new("ControlNet requires matching local dense DiT and latent".into()));
            }
        }
        let active_control = control.and_then(|control| {
            let strength = control.strength_at(inputs.sigma, inputs.shift_video);
            (strength != 0.).then_some((control, strength))
        });
        if dwd
            && (width != mmh3_core::dwd::INPUT
                || w.shape("dwd_norm_out.linear.weight")? != [2 * width, c.adaln_rank]
                || w.shape("dwd_norm_out.linear.bias")? != [2 * width])
        {
            return Err(Error::new("DWD AdaLN does not match the DiT".into()));
        }
        let d = &w.device;
        let upload = |values: &[f32], cols| Array::from_f32(d, values.len() / cols, cols, values);
        let layout = PackedLayout::for_inputs(inputs);
        let method = sparse
            .filter(|settings| layout.len() >= settings.min_tokens)
            .map(|settings| settings.method);
        // A single rank that carries every token and every head is the leader-local case: every key a
        // routed query needs is local, so the step can take the same local path an unshared run does.
        // Only a genuinely split share must attend densely through the exchange protocol.
        let single_rank_complete = shard.as_ref().is_some_and(|context| {
            let s = &context.shard;
            s.ranks() == 1
                && s.tokens.iter().map(|rows| rows.len()).sum::<usize>() == layout.len()
                && s.heads.iter().map(|heads| heads.len()).sum::<usize>() == c.heads
        });
        if method.is_some() && shard.is_some() && !single_rank_complete {
            return Err(Error::new(
                "a share of a step on Metal attends densely".into(),
            ));
        }
        // VSA runs the blocks on the sequence with the video in cube order.
        let plan =
            matches!(method, Some(SparseMethod::Vsa { .. })).then(|| VsaPlan::for_layout(&layout));
        if dwd && (plan.is_some() || shard.is_some()) {
            return Err(Error::new(
                "DWD requires local video rows in canvas order".into(),
            ));
        }
        let sparse = match (method, &plan) {
            (Some(SparseMethod::Sol { tau }), _) => Some(SparsePass::sol(
                d,
                layout.len(),
                c.heads,
                tau,
                SparseSinks::for_layout(&layout),
            )?),
            (Some(SparseMethod::Vsa { sparsity }), Some(plan)) => Some(SparsePass::vsa(
                d,
                plan,
                c.heads,
                plan.kept_video_tiles(sparsity),
            )?),
            _ => None,
        };
        let veda = match method {
            Some(SparseMethod::Veda {
                sparsity,
                reference_sparsity,
            }) => {
                let weights = self.veda.as_ref().ok_or_else(|| {
                    Error::new(
                        "Veda attention needs a predictor, which the DiT does not have".into(),
                    )
                })?;
                Some(VedaPass::new(
                    weights,
                    &layout,
                    sparsity,
                    reference_sparsity,
                )?)
            }
            _ => None,
        };
        let block_sparse = |layer: usize| {
            sparse
                .as_ref()
                .map(BlockSparse::Pass)
                .or(veda.as_ref().map(|veda| BlockSparse::Veda(veda, layer)))
        };
        let video_rows = layout.segment(SegmentKind::Video);
        // The rows this rank carries. Without a shard that is every row, and nothing below knows
        // the difference.
        let carried = match &shard {
            Some(context) => {
                let shard = &context.shard;
                let tokens = layout.len();
                if shard.tokens.iter().map(|rows| rows.len()).sum::<usize>() != tokens
                    || shard.heads.iter().map(|heads| heads.len()).sum::<usize>() != c.heads
                {
                    return Err(Error::new("a shard that does not cover the step".into()));
                }
                if !capture.is_empty() {
                    return Err(Error::new("a sharded step cannot capture blocks".into()));
                }
                // A rank exchanges the quantized block input, which only an INT8 projection has.
                if let Some(layer) = (0..c.layers).find(|layer| {
                    !self
                        .weights
                        .is_int8(&format!("blocks.{layer}.attn.qkv_proj"))
                }) {
                    return Err(Error::new(format!(
                        "a sharded step needs INT8 attention projections, and block {layer} has none"
                    )));
                }
                let rows = shard.own_tokens();
                // The text rows are refined once, at the front of the sequence, so they fall to
                // the first rank that carries anything. That is rank 0 while every rank takes a
                // share, and is not once a rank keeps its number and stops taking one.
                let first = shard.tokens.iter().position(|taken| !taken.is_empty());
                if !rows.is_empty()
                    && Some(shard.rank) != first
                    && rows.start < layout.segment(SegmentKind::Text).end
                {
                    return Err(Error::new(
                        "the text rows must fall to the first rank that carries any".into(),
                    ));
                }
                rows
            }
            None => 0..layout.len(),
        };
        let timesteps = StepTimesteps::for_layout(
            &layout,
            inputs.sigma,
            inputs.shift_video,
            inputs.shift_audio,
        );
        let rows = RowMap::new(d, &layout.modulation_rows(&timesteps)[carried.clone()])?;
        let mut parts = Vec::new();

        for segment in &layout.segments {
            // The audio rows of a DiT without audio layers.
            if segment.is_empty() {
                continue;
            }
            let (latent, video) = match segment.kind {
                SegmentKind::Text => {
                    parts.push(text.clone());
                    continue;
                }

                SegmentKind::Video => (&inputs.video, true),
                SegmentKind::Audio => (&inputs.audio, false),
                SegmentKind::KeyframeVideo(i) => {
                    (inputs.keyframes[i].video.as_ref().unwrap(), true)
                }

                SegmentKind::KeyframeAudio(i) => {
                    (inputs.keyframes[i].audio.as_ref().unwrap(), false)
                }

                SegmentKind::ReferenceVideo(i) => (inputs.references[i].video().unwrap(), true),
                SegmentKind::ReferenceAudio(i) => (inputs.references[i].audio().unwrap(), false),
            };

            let (values, features, name) = if video {
                (
                    patchify_video(latent),
                    c.video_patch_features(),
                    "video_patch_proj",
                )
            } else {
                (pack_audio(latent), c.audio_channels, "audio_patch_proj")
            };
            let values = match &plan {
                Some(plan) if segment.kind == SegmentKind::Video => {
                    plan.reorder_video(&values, features)
                }
                _ => values,
            };

            parts.push(w.linear(&upload(&values, features)?, name)?);
        }

        let mut hidden = Array::concat(&parts, false)?;
        drop(parts);
        if carried.len() != hidden.shape()[0] {
            hidden = hidden.slice(carried.start, carried.len(), 0, width)?;
        }
        let time = upload(&timesteps.time_embedding(&self.time_table), c.adaln_rank)?;
        let mut angles = layout.rope_angles(&self.inv_freq);
        if let Some(plan) = &plan {
            let width = c.rope_dims() / 2;
            let video = video_rows.start * width..video_rows.end * width;
            let reordered = plan.reorder_video(&angles[video.clone()], width);
            angles[video].copy_from_slice(&reordered);
        }
        let angles = upload(&angles, c.rope_dims() / 2)?;
        let modulation = |name: &str, chunks: usize| -> Result<Array> {
            // The table has one row per timestep. Projections concatenate each modality's chunks.
            let a = w.linear(&time, name)?;
            let values = a.len();
            a.reshape(values / (chunks * width), chunks * width)
        };

        let segments = layout.segments.iter().copied().filter(|s| !s.is_empty()).collect::<Vec<_>>();
        let mut branch = active_control.map(|(control, _)| {
            crate::controlnet::begin(&hidden, &segments, &control.projected,
                &control.input_bias, &control.before_weight, &control.before_bias)
        }).transpose()?;
        let mut stream = self.stream.as_ref().map(RefCell::borrow_mut);
        if let Some(stream) = &mut stream {
            stream.settle(w, self.work_bytes(layout.len()))?;
        }
        let refiner = c.refiner_layers;
        let mut pass: Option<Pass> = stream
            .as_mut()
            .map(|stream| stream.pass(w, (0..c.layers).map(|layer| refiner + layer)))
            .transpose()?;
        let mut blocks = Vec::new();
        // One pass takes the residual's update, the norm and the packing of the next product's
        // input, for INT8 projections after RMS norms of rows that fit in registers. A single-rank
        // complete share carries every row, so it takes this same local path.
        let fused = (shard.is_none() || single_rank_complete)
            && PackedRows::fit(width, w.linear_precision)
            && (0..c.layers).all(|layer| {
                let p = format!("blocks.{layer}");
                w.is_int8(&format!("{p}.attn.qkv_proj"))
                    && w.is_int8(&format!("{p}.mlp.fc1"))
                    && !w.contains(&format!("{p}.norm1.bias"))
                    && !w.contains(&format!("{p}.norm2.bias"))
            });
        if std::env::var_os("MMH3_DEBUG_RESERVE").is_some() {
            let bad: Vec<String> = (0..c.layers)
                .filter(|&layer| {
                    let p = format!("blocks.{layer}");
                    !(w.is_int8(&format!("{p}.attn.qkv_proj"))
                        && w.is_int8(&format!("{p}.mlp.fc1"))
                        && !w.contains(&format!("{p}.norm1.bias"))
                        && !w.contains(&format!("{p}.norm2.bias")))
                })
                .map(|layer| layer.to_string())
                .collect();
            eprintln!(
                "FUSED fit={} linear_precision={:?} shard={} bad_layers={bad:?}",
                PackedRows::fit(width, w.linear_precision),
                w.linear_precision,
                shard.is_some()
            );
        }
        let mut pending: Option<(Array, Array)> = None;
        let mut control_injections = 0usize;
        let mut control_wall = std::time::Duration::ZERO;
        for layer in 0..c.layers {
            let p = format!("blocks.{layer}");
            if let Some(pass) = &mut pass {
                pass.enter(refiner + layer)?;
            }
            let m = profile::measure_synced(self.device(), &profile::ADALN, || {
                modulation(&format!("{p}.adaln_proj.linear"), 6)
            })?;
            if fused {
                let keep = |parts: &[&str]| {
                    parts
                        .iter()
                        .any(|part| w.adapter_reads_rows(&format!("{p}.{part}")))
                };
                let (updated, normed, packed) = profile::measure_synced(self.device(), &profile::PRE_ATTN, || {
                    let norm1 = w.vector(&format!("{p}.norm1.weight"))?;
                    hidden.add_norm_pack(
                        pending.as_ref().map(|(delta, gates)| (delta, gates, 5)),
                        &norm1,
                        c.norm_eps,
                        (&m, &rows, 0, 1),
                        w.linear_precision,
                        keep(&["attn.qkv_proj", "attn.to_gate_compress"]),
                    )
                })?;
                if let Some(updated) = updated {
                    hidden = updated;
                }
                // Slab the qkv product: the product then holds one slab's outputs at a
                // time instead of the whole's, and adapters read the slab's normed rows.
                let attended = self.attention_with(
                    &self.weights,
                    &|name: &str| w.linear_prepacked(&packed, normed.as_ref(), name),
                    Some(&|name: &str, start: usize, count: usize| {
                        w.linear_prepacked_rows(&packed, normed.as_ref(), name, start, count)
                    }),
                    packed.row_count(),
                    &p,
                    Some(&angles),
                    block_sparse(layer),
                )?;
                let (updated, normed, packed) = profile::measure_synced(self.device(), &profile::PRE_MLP, || {
                    let norm2 = w.vector(&format!("{p}.norm2.weight"))?;
                    hidden.add_norm_pack(
                        Some((&attended, &m, 2)),
                        &norm2,
                        c.norm_eps,
                        (&m, &rows, 3, 4),
                        w.linear_precision,
                        keep(&["mlp.fc1"]),
                    )
                })?;
                hidden = updated.expect("a pass given a delta updates the residual");
                let slab_mlp = std::env::var_os("MMH3_POSE_NO_SLAB").is_none()
                    && w.is_int8(&format!("{p}.mlp.fc2"))
                    && w.linear_precision == crate::LinearPrecision::Int8;
                let delta = if slab_mlp {
                    self.mlp_slabs(
                        w,
                        &packed,
                        normed.as_ref(),
                        &format!("{p}.mlp.fc1"),
                        &format!("{p}.mlp.fc2"),
                        packed.row_count(),
                    )?
                } else {
                    let expanded = profile::measure_synced(self.device(), &profile::MLP_FC1, || {
                        w.linear_prepacked(&packed, normed.as_ref(), &format!("{p}.mlp.fc1"))
                    })?;
                    profile::measure_synced(self.device(), &profile::MLP_FC2, || {
                        w.linear_gated(&expanded, &format!("{p}.mlp.fc2"))
                    })?
                };
                pending = Some((delta, m));
            } else {
                let norm = profile::measure_synced(self.device(), &profile::PRE_ATTN, || {
                    w.norm_modulate(&hidden, &format!("{p}.norm1"), c.norm_eps, (&m, &rows), 0, 1)
                })?;
                let attended = match &mut shard {
                    Some(context) => self.sharded_attention(&norm, &p, Some(&angles), context)?,
                    None => self.attention(
                        &|name| w.linear(&norm, name),
                        &p,
                        Some(&angles),
                        block_sparse(layer),
                    )?,
                };
                let (updated, norm) = profile::measure_synced(self.device(), &profile::PRE_MLP, || {
                    let updated = hidden.add_gated(&attended, &m, &rows, 2)?;
                    let norm = w.norm_modulate(
                        &updated,
                        &format!("{p}.norm2"),
                        c.norm_eps,
                        (&m, &rows),
                        3,
                        4,
                    )?;
                    Ok((updated, norm))
                })?;
                hidden = updated;
                let mlp_out = profile::measure_synced(self.device(), &profile::MLP_FC1, || self.mlp(&norm, &p))?;
                hidden = hidden.add_gated(&mlp_out, &m, &rows, 5)?;
            }
            if let Some(pass) = &mut pass {
                pass.leave(refiner + layer);
            }

            if let Some((control, strength)) = active_control {
                if let Ok(index) = control.header.layers.binary_search(&layer) {
                    let control_start = Instant::now();
                    if let Some((delta, gates)) = pending.take() {
                        hidden = hidden.add_gated(&delta, &gates, &rows, 5)?;
                    }
                    let mut cw = control.load_block(index)?;
                    cw.linear_precision = self.weights.linear_precision;
                    cw.attention_precision = self.weights.attention_precision;
                    let current = branch.take().ok_or_else(|| Error::new("missing ControlNet branch".into()))?;
                    let m = cw.linear(&time, "adaln_proj.linear")?;
                    let m = m.reshape(m.len() / (6 * width), 6 * width)?;
                    let norm = cw.norm_modulate(&current, "norm1", c.norm_eps, (&m, &rows), 0, 1)?;
                    let attended = self.attention_with(
                        &cw,
                        &|name| cw.linear(&norm, name),
                        Some(&|name: &str, start: usize, count: usize| {
                            cw.linear(&norm.slice(start, count, 0, norm.cols)?, name)
                        }),
                        norm.rows,
                        "",
                        Some(&angles),
                        None,
                    )?;
                    let current = current.add_gated(&attended, &m, &rows, 2)?;
                    let norm = cw.norm_modulate(&current, "norm2", c.norm_eps, (&m, &rows), 3, 4)?;
                    let mlp = if std::env::var_os("MMH3_POSE_NO_SLAB").is_none()
                        && cw.is_int8("mlp.fc2")
                        && cw.linear_precision == crate::LinearPrecision::Int8
                    {
                        self.mlp_slabs_from_norm(&cw, &norm, "mlp.fc1", "mlp.fc2", norm.rows)?
                    } else {
                        let expanded = cw.linear(&norm, "mlp.fc1")?;
                        cw.linear_gated(&expanded, "mlp.fc2")?
                    };
                    let current = current.add_gated(&mlp, &m, &rows, 5)?;
                    // The normal projection includes the after_proj bias.
                    let skip = cw.linear(&current, "after_proj")?;
                    let zero_bias = Array::zeros(d, 1, width)?;
                    hidden = crate::controlnet::add_projected_skip(&hidden, &skip, &zero_bias, &segments, strength)?;
                    branch = Some(current);
                    // Drain before advancing to the next streamed branch block, analogous to a one-slot stream.
                    d.synchronize()?;
                    control_injections += 1;
                    control_wall += control_start.elapsed();
                }
            }

            if capture.contains(&layer) {
                if let Some((delta, gates)) = pending.take() {
                    hidden = hidden.add_gated(&delta, &gates, &rows, 5)?;
                }
                let mut states = hidden.to_f32()?;
                if let Some(plan) = &plan {
                    let video = video_rows.start * width..video_rows.end * width;
                    let restored = plan.restore_video(&states[video.clone()], width);
                    states[video].copy_from_slice(&restored);
                }
                blocks.push((layer, states));
            }
        }

        if active_control.is_some() {
            eprintln!("Metal Pose sigma={:.6} injected_layers={} streamed_block_ms={:.2}", inputs.sigma, control_injections, control_wall.as_secs_f64() * 1e3);
        }
        if profiling {
            // Drain the async queue so this step's GPU-busy delta is complete and the
            // wall clock honestly includes work that was still in flight at step end.
            let _ = self.device().synchronize();
            profile::STEP_WALL.store(
                step_start.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            let st = self.device().stats();
            let gpu_busy_s = (st.gpu_busy_ns.saturating_sub(gpu0)) as f64 / 1e9;
            profile::report(c.layers, layout.len(), gpu_busy_s, &st);
            profile::reset();
        }

        if let Some((delta, gates)) = pending.take() {
            hidden = hidden.add_gated(&delta, &gates, &rows, 5)?;
        }

        let features = if dwd {
            let time = time
                .slice(timesteps.video, 1, 0, c.adaln_rank)?
                .unary(1, 1.0)?;
            let table = w.linear(&time, "dwd_norm_out.linear")?;
            let target = hidden.slice(video_rows.start, video_rows.len(), 0, width)?;
            let scale = Array::from_f32(d, 1, width, &vec![1.0; width])?;
            let rows = RowMap::new(d, &vec![0; video_rows.len()])?;
            let values = target
                .norm(&scale, 1e-5, true)?
                .modulate(&table, &rows, 1, 0)?;
            let shape = &inputs.video.shape;
            Some(DwdFeatures {
                values,
                grid: [shape[1], shape[2] / 2, shape[3] / 2],
            })
        } else {
            None
        };

        let m = modulation("final_layer.adaln_proj.linear", 2)?;
        let project = |kind, name: &str| -> Result<Vec<f32>> {
            let s = layout.segment(kind);
            let (first, last) = (s.start.max(carried.start), s.end.min(carried.end));
            if first >= last {
                return Ok(Vec::new());
            }

            let x = w.norm(
                &hidden.slice(first - carried.start, last - first, 0, width)?,
                "final_layer.norm",
                c.norm_eps,
            )?;
            let m = m.slice(timesteps.index_of(kind), 1, 0, 2 * width)?;
            let rows = RowMap::new(d, &vec![0; x.shape()[0]])?;
            w.linear(&x.modulate(&m, &rows, 0, 1)?, name)?.to_f32()
        };

        let mut video = Vec::new();
        if features.is_none() {
            for (layer, weight) in self.video_outputs(inputs.sigma) {
                let projected = project(SegmentKind::Video, &layer)?;
                match video.is_empty() {
                    true if weight == 1.0 => video = projected,
                    true => video = projected.iter().map(|value| weight * value).collect(),
                    false => {
                        for (sum, value) in video.iter_mut().zip(projected) {
                            *sum += weight * value;
                        }
                    }
                }
            }
            if let Some(plan) = &plan {
                video = plan.restore_video(&video, c.video_patch_features());
            }
            if shard.is_none() {
                video = unpatchify_video(&video, &inputs.video.shape)
                    .into_iter()
                    .map(|v| -v)
                    .collect();
            }
        }
        let mut audio = Vec::new();
        for (layer, weight) in self.audio_outputs(inputs.sigma) {
            let projected = project(SegmentKind::Audio, &layer)?;
            match audio.is_empty() {
                true if weight == 1.0 => audio = projected,
                true => audio = projected.iter().map(|value| weight * value).collect(),
                false => {
                    for (sum, value) in audio.iter_mut().zip(projected) {
                        *sum += weight * value;
                    }
                }
            }
        }
        // The rows of one rank cannot be unpatchified on their own, so a share answers with the
        // parts as the projections left them and a leader puts them together.
        //
        // NOTE: a share is NOT negated. A whole step answers with the velocity, which is the
        // negated projection, but `assemble_velocity` negates what the parts carry once it has
        // gathered them. Negating here as well would send this rank's rows the wrong way, and a
        // rank driven away from the data looks like a rank that never moved.
        let audio = if shard.is_some() {
            audio
        } else {
            unpack_audio(&audio, &inputs.audio.shape)
                .into_iter()
                .map(|v| -v)
                .collect()
        };
        Ok((
            DitOutput {
                text_states: Vec::new(),
                blocks,
                video,
                audio,
                routed_fraction: match &veda {
                    Some(veda) => veda.kept_fraction()?,
                    None => sparse
                        .as_ref()
                        .map(SparsePass::routed_fraction)
                        .transpose()?
                        .flatten(),
                },
            },
            features,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::WholeExchange;
    use mmh3_core::shard::Shard;
    use std::path::Path;

    /// The real checkpoint, with the turbo LoRA on it when `with_lora`, or nothing when the models
    /// are not here or the GPU's share of memory cannot hold the whole DiT, as on a 24 GB Mac.
    /// The tiny fixture cannot stand in: ConvRot wants a multiple of 256 features and its weights
    /// are FP32 rather than INT8, so it fails the sharded path on both counts.
    fn checkpoint(with_lora: bool) -> Option<MetalDit> {
        let models = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
        let path = models.join("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors");
        if !path.exists() {
            eprintln!("no checkpoint at {}, skipping", path.display());
            return None;
        }

        let started = std::time::Instant::now();
        let mut dit = match MetalDit::load(&SafeTensors::open(&path).unwrap(), "") {
            Ok(dit) => dit,
            Err(error) if error.is_out_of_memory() => {
                eprintln!("{error}, skipping");
                return None;
            }
            Err(error) => panic!("{error}"),
        };
        eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());

        // The turbo LoRA is in every real run here, so a rank that cannot take an adapted layer
        // cannot take a share of a real step.
        let lora =
            models.join("loras/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors");
        if with_lora && lora.exists() {
            let added = dit
                .add_lora(&SafeTensors::open(&lora).unwrap(), 1.0)
                .unwrap();
            eprintln!("{added} adapted layers");
        }
        Some(dit)
    }

    /// The one layer an exchanged input reaches, with an adapter on it, against the same layer
    /// given the rows a block would have had. This is where the adapted path can be checked
    /// honestly: one layer, with no fifty blocks of amplification behind it.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn an_exchanged_input_projects_to_what_the_block_would_have() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();
        let (c, device) = (dit.config.clone(), dit.weights.device.clone());
        let tokens = 8;
        let x = Array::from_f32(
            &device,
            tokens,
            c.hidden,
            &(0..tokens * c.hidden)
                .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let name = "blocks.0.attn.qkv_proj";
        let here = dit.weights.linear(&x, name).unwrap().to_f32().unwrap();

        let mut exchange = crate::shard::WholeExchange::new(&device);
        use mmh3_core::shard::Exchange as _;
        let region = exchange
            .region(Region::Normalized, tokens * c.hidden)
            .unwrap();
        let scales = region.write_quantized(0, &x).unwrap();
        let there = dit
            .weights
            .linear_quantized(region.buffer(), &scales, tokens, name, &[])
            .unwrap()
            .to_f32()
            .unwrap();

        let largest = here.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = there
            .iter()
            .zip(here.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        eprintln!(
            "qkv_proj: worst {worst:.6} of {largest:.6}, {:.4}%",
            100.0 * worst / largest
        );
        assert!(
            worst <= largest * 1e-5,
            "worst {worst} of a largest of {largest}"
        );
    }

    /// The smallest latent the layout accepts, to keep a fifty-block step short.
    fn sample_inputs(c: &DitConfig) -> DitInputs {
        let ramp = |count: usize, step: usize, modulus: usize| -> Vec<f32> {
            (0..count)
                .map(|i| ((i * step) % modulus) as f32 / modulus as f32 - 0.5)
                .collect()
        };
        let video_shape = vec![c.video_channels, 1, 2, 2];
        let audio_shape = vec![c.audio_channels, 2, 4];
        DitInputs {
            video: Tensor::new(
                video_shape.clone(),
                ramp(video_shape.iter().product(), 31, 251),
            ),
            audio: Tensor::new(
                audio_shape.clone(),
                ramp(audio_shape.iter().product(), 17, 173),
            ),
            context: Tensor::new(vec![8, c.text_dim], ramp(8 * c.text_dim, 11, 97)),
            context_modalities: Vec::new(),
            keyframes: Vec::new(),
            references: Vec::new(),
            sigma: 0.5,
            shift_video: 6.0,
            shift_audio: 3.0,
        }
    }

    /// How far apart two ordinary steps land when their inputs differ by a part in a million.
    /// This is here to stop anyone, including me, reading a whole step's output as a check on a
    /// path: at this sensitivity such a comparison measures the model and not the code. It asserts
    /// that the sensitivity is large, so if the model ever stops behaving this way, the reasoning
    /// the test beside it rests on stops being true and this says so.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn sensitivity_makes_a_whole_step_useless_as_a_comparison() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();
        let c = dit.config.clone();
        let inputs = sample_inputs(&c);
        let first = dit.forward(&inputs, &[], None).unwrap();
        let largest = first.video.iter().fold(0.0f32, |m, v| m.max(v.abs()));

        let moved = |nudge: f32| -> f32 {
            let mut inputs = sample_inputs(&c);
            inputs.video.data[0] += nudge * inputs.video.data[0].abs().max(1e-3);
            let second = dit.forward(&inputs, &[], None).unwrap();
            second
                .video
                .iter()
                .zip(first.video.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()))
        };

        let (small, large) = (moved(1e-6), moved(1e-4));
        eprintln!(
            "of a largest of {largest:.6}: a part in a million moves {small:.6} ({:.2}%), a \
             hundred times that moves {large:.6} ({:.2}%)",
            100.0 * small / largest,
            100.0 * large / largest
        );
        assert!(
            small > largest * 0.1,
            "a part in a million no longer moves the output, so a whole step may be a fair \
             comparison after all: {small} of {largest}"
        );
        // NOTE: the discriminating check. A model that were merely ill-conditioned would answer a
        // nudge a hundred times larger with a response a hundred times larger. This one saturates,
        // because what moves is discrete: one INT8 value crosses a rounding edge and fifty blocks
        // later most of the velocity has changed, and crossing it by more changes no more. Without
        // this the test would read as "the model is delicate", which is the wrong lesson and would
        // send the next person looking for conditioning rather than for a boundary.
        assert!(
            large < small * 10.0,
            "the response scales with the nudge, so this is conditioning and not a boundary: \
             {small} against {large}"
        );
    }

    /// Two ranks against one, which is the first time the branches a single rank never enters do
    /// anything: the writes to a peer, the `Received(peer)` regions, and the offsets each rank
    /// addresses the others' rows by.
    ///
    /// NOTE: one thread runs one rank at a time, so a rank reaching a barrier cannot wait for one
    /// that has not been called yet. The sweep is run twice and the second is read: everything
    /// here depends only on the rows the ranks publish, which are fixed, so the second sweep sees
    /// what two machines would have seen at the first. What this cannot show is a transport that
    /// would deadlock, since nothing here ever waits.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn two_ranks_attend_a_block_as_one_rank_does() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();

        let (c, device) = (dit.config.clone(), dit.weights.device.clone());
        let tokens = 64;
        let x = Array::from_f32(
            &device,
            tokens,
            c.hidden,
            &(0..tokens * c.hidden)
                .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let mut one = crate::shard::WholeExchange::new(&device);
        let mut alone = ShardContext {
            shard: Shard::even(0, 1, tokens, c.heads, 1),
            exchange: &mut one,
            timing: Default::default(),
        };
        let whole = dit
            .sharded_attention(&x, "blocks.0", None, &mut alone)
            .unwrap()
            .to_f32()
            .unwrap();

        let shards: Vec<Shard> = (0..2)
            .map(|r| Shard::even(r, 2, tokens, c.heads, 1))
            .collect();
        let mut exchanges = crate::shard::PairExchange::pair(&device, 2);
        let mut parts = vec![Vec::new(), Vec::new()];
        // Driven until it stops moving rather than a fixed number of times. How many sweeps it
        // takes is a property of the order one thread happens to call the ranks in, not of the
        // code under test, and a number here would be one nobody could justify. Three is what it
        // takes today; the assertion is that it settles at all.
        let mut sweeps = 0;
        loop {
            let previous = parts.clone();
            for rank in 0..2 {
                let rows = shards[rank].own_tokens();
                let mine = x.slice(rows.start, rows.len(), 0, c.hidden).unwrap();
                let mut context = ShardContext {
                    shard: shards[rank].clone(),
                    exchange: &mut exchanges[rank],
                    timing: Default::default(),
                };
                parts[rank] = dit
                    .sharded_attention(&mine, "blocks.0", None, &mut context)
                    .unwrap()
                    .to_f32()
                    .unwrap();
            }
            sweeps += 1;
            if sweeps > 1 && parts == previous {
                break;
            }
            assert!(sweeps < 8, "the ranks never settled");
        }
        eprintln!("settled after {sweeps} sweeps");

        let together: Vec<f32> = parts.concat();
        assert_eq!(together.len(), whole.len());
        let largest = whole.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for rank in 0..2 {
            let rows = shards[rank].own_tokens();
            let want = &whole[rows.start * c.hidden..rows.end * c.hidden];
            let found = &parts[rank];
            let bad = found
                .iter()
                .zip(want.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            eprintln!(
                "rank {rank}: worst {bad:.6} of {largest:.6}, {:.3}%",
                100.0 * bad / largest
            );
        }
        let worst = together
            .iter()
            .zip(whole.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        eprintln!(
            "two ranks against one: worst {worst:.6} of {largest:.6}, {:.3}%",
            100.0 * worst / largest
        );
        // Two ranks put each other's shares through the bf16 the exchange carries them in, where
        // one rank keeps its own in FP32. That rounding is the whole of the difference.
        assert!(
            worst <= largest * 0.02,
            "worst {worst} of a largest of {largest}"
        );
    }

    /// The gather, the order and the sign, with no model behind them. The tiny fixture serves
    /// here where it cannot serve the sharded step, because assembling reads the config and the
    /// layout and never touches a weight.
    #[test]
    fn assembling_parts_rebuilds_a_whole_step() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let dit = MetalDit::load(&file, "weight.").unwrap();
        let c = dit.config.clone();
        let inputs = sample_inputs(&c);
        let layout = PackedLayout::for_inputs(&inputs);
        let (video, audio) = (
            layout.segment(SegmentKind::Video),
            layout.segment(SegmentKind::Audio),
        );
        let (video_width, audio_width) = (c.video_patch_features(), c.audio_channels);

        // A projection nobody computed, but one every row of which is distinguishable, so a row
        // put in the wrong place shows up as a wrong value rather than as a plausible one.
        let whole_video: Vec<f32> = (0..video.len() * video_width)
            .map(|i| i as f32 + 0.5)
            .collect();
        let whole_audio: Vec<f32> = (0..audio.len() * audio_width)
            .map(|i| -(i as f32) - 0.25)
            .collect();
        let slice = |whole: &[f32],
                     segment: &mmh3_core::dit::layout::Segment,
                     width,
                     rows: &std::ops::Range<usize>| {
            let first = segment.start.max(rows.start);
            let last = segment.end.min(rows.end);
            if first >= last {
                return Vec::new();
            }
            whole[(first - segment.start) * width..(last - segment.start) * width].to_vec()
        };
        let part = |rows: std::ops::Range<usize>| VelocityRows {
            video: slice(&whole_video, &video, video_width, &rows),
            audio: slice(&whole_audio, &audio, audio_width, &rows),
            rows,
        };

        // Cut anywhere, hand them over in any order: the answer is the whole step negated once.
        let tokens = layout.len();
        let cut = tokens / 3;
        let out = dit
            .assemble_velocity(&inputs, None, &[part(cut..tokens), part(0..cut)])
            .unwrap();
        let want_video: Vec<f32> = unpatchify_video(&whole_video, &inputs.video.shape)
            .into_iter()
            .map(|v| -v)
            .collect();
        let want_audio: Vec<f32> = unpack_audio(&whole_audio, &inputs.audio.shape)
            .into_iter()
            .map(|v| -v)
            .collect();
        assert_eq!(out.video, want_video, "video");
        assert_eq!(out.audio, want_audio, "audio");

        // A gap is refused rather than assembled as zeros, which would read as a patch of the
        // picture that simply did not diffuse.
        assert!(
            dit.assemble_velocity(&inputs, None, &[part(0..cut)])
                .is_err(),
            "parts that cover only part of the sequence should be refused"
        );
        // So is a part whose values do not match the rows it claims.
        let mut short = part(0..tokens);
        short.video.pop();
        assert!(
            dit.assemble_velocity(&inputs, None, &[short]).is_err(),
            "a part of the wrong length should be refused"
        );
    }

    /// The text is refined once and lives at the front, so the rank that carries the front of the
    /// sequence is the one that may hold it. That is rank 0 while every rank takes a share, and
    /// stops being rank 0 the moment a rank keeps its number and takes none — which is what a
    /// leader that orchestrates rather than computes does.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn the_text_rows_fall_to_the_first_rank_that_carries_any() {
        let Some(dit) = checkpoint(false) else {
            return;
        };
        let c = dit.config.clone();
        let inputs = sample_inputs(&c);
        let tokens = PackedLayout::for_inputs(&inputs).len();
        let text = PackedLayout::for_inputs(&inputs).segment(SegmentKind::Text);
        let cut = |ranks: Vec<std::ops::Range<usize>>, rank: usize| Shard {
            rank,
            tokens: ranks,
            heads: (0..2)
                .map(|r| r * c.heads / 2..(r + 1) * c.heads / 2)
                .collect(),
        };
        let run = |shard: &Shard| {
            let device = dit.weights.device.clone();
            let mut exchange = crate::shard::WholeExchange::new(&device);
            let mut context = ShardContext {
                shard: shard.clone(),
                exchange: &mut exchange,
                timing: Default::default(),
            };
            dit.forward_shard(&inputs, None, &mut context)
                .err()
                .map(|error| error.message)
        };

        // NOTE: these shards are refused for other reasons too — one exchange cannot serve two
        // ranks — so what is asserted is whether THIS rule fired, not whether the step ran.
        const REFUSED: &str = "the text rows must fall to the first rank that carries any";
        let refused_for_text = |shard: &Shard| run(shard).as_deref() == Some(REFUSED);

        // Two ranks, both carrying. The text is at the front, so it is rank 0's alone.
        assert!(
            !refused_for_text(&cut(vec![0..text.end + 1, text.end + 1..tokens], 1)),
            "rank 1 starts past the text and should not be refused for holding it"
        );
        assert!(
            refused_for_text(&cut(vec![0..1, 1..tokens], 1)),
            "rank 1 reaching into the text should be refused"
        );

        // A rank that keeps its number and carries nothing. The front moves to rank 1, and rank 1
        // holding the text becomes correct rather than an error.
        assert!(
            !refused_for_text(&cut(vec![0..0, 0..tokens], 1)),
            "rank 1 is the first rank that carries anything, so the text is its own"
        );
        // And rank 0 is no longer privileged by its number: carrying nothing, it carries no text.
        assert!(
            !refused_for_text(&cut(vec![0..0, 0..tokens], 0)),
            "a rank with no rows holds no text rows"
        );
    }

    /// A whole step through the sharded path, one rank sharing with nobody, against the same step
    /// through the ordinary one. This is every block rather than one, so it is where a mistake in
    /// the rows a rank carries or in the tables sliced to them would show, which attending a
    /// single block cannot see.
    ///
    /// NOTE: no adapter here, and that is not laziness. Without one the two paths are the same
    /// arithmetic on the same bytes and this is an equality, which is the strongest thing it could
    /// be. With one they differ by the INT8 the exchange carries a block's input in, and
    /// `sensitivity_makes_a_whole_step_useless_as_a_comparison` beside this shows that a
    /// difference that small does not stay small. A threshold here would measure the model and not
    /// the code. What the adapted path is worth is asserted where it can be, one layer at a time.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn one_rank_runs_a_whole_step_as_a_whole_one_does() {
        let Some(mut dit) = checkpoint(false) else {
            return;
        };
        // The exchange carries a block's input as INT8. A step that is not shared runs its
        // activations at whatever road it is on, so only the INT8 road is the same arithmetic.
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();

        let c = dit.config.clone();
        let inputs = sample_inputs(&c);

        let whole = dit.forward(&inputs, &[], None).unwrap();
        let tokens = PackedLayout::for_inputs(&inputs).len();
        let mut exchange = crate::shard::WholeExchange::new(&dit.weights.device);
        let mut context = ShardContext {
            shard: Shard::even(0, 1, tokens, c.heads, 1),
            exchange: &mut exchange,
            timing: Default::default(),
        };
        let part = dit.forward_shard(&inputs, None, &mut context).unwrap();
        assert_eq!(part.rows, 0..tokens, "one rank carries the whole sequence");

        // NOTE: assembled by the function a leader assembles with, not by a copy of it written
        // here. A test that spells out the convention itself agrees with whatever the code says,
        // which is how a negated share passed this comparison for a day.
        let assembled = dit.assemble_velocity(&inputs, None, &[part]).unwrap();

        for (name, found, want) in [
            ("video", &assembled.video, &whole.video),
            ("audio", &assembled.audio, &whole.audio),
        ] {
            assert_eq!(found.len(), want.len(), "{name} length");
            let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = found
                .iter()
                .zip(want.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            eprintln!(
                "{name}: worst {worst:.6} of {largest:.6}, {:.3}%",
                100.0 * worst / largest.max(f32::MIN_POSITIVE)
            );
            assert_eq!(worst, 0.0, "{name}: {worst} of a largest of {largest}");
        }
    }

    /// The narrow projection has to agree with taking the whole one apart, because that is what it
    /// replaced. A rank reading the wrong rows of the weight would still produce numbers of the
    /// right shape, and only a comparison against the old answer says they are the right ones.
    #[test]
    fn a_rank_projects_the_heads_it_attends_and_no_others() {
        let Some(dit) = checkpoint(false) else {
            return;
        };
        let c = dit.config.clone();
        let device = dit.weights.device.clone();
        let tokens = 64;
        let values: Vec<f32> = (0..tokens * c.hidden)
            .map(|i| ((i * 29) % 197) as f32 / 197.0 - 0.5)
            .collect();
        let x = Array::from_f32(&device, tokens, c.hidden, &values).unwrap();
        let input = crate::shard::Memory::zeroed(&device, tokens * c.hidden).unwrap();
        let scales = input.write_quantized(0, &x).unwrap();

        let whole = dit
            .weights
            .linear_quantized(
                input.buffer(),
                &scales,
                tokens,
                "blocks.0.attn.qkv_proj",
                &[],
            )
            .unwrap();

        for own in [0..1, 3..7, 0..c.heads] {
            let want = crate::shard::pack(&whole, 3, c.heads, own.clone(), c.head_dim)
                .unwrap()
                .to_f32()
                .unwrap();
            let got = dit
                .project_exchanged_inputs("blocks.0", &input, &scales, tokens, own.clone())
                .unwrap()
                .to_f32()
                .unwrap();

            assert_eq!(got.len(), want.len(), "heads {own:?}");
            let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(want.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                worst <= largest * 1e-5,
                "heads {own:?}: off by {worst} against {largest}"
            );
        }
    }

    /// One rank sharing a step with nobody has to come out as a block that never went near a
    /// shard. It is not an equality: the exchange carries a block's attention output in bf16 and
    /// an ordinary block keeps it in FP32, so the two differ by that rounding and nothing else.
    ///
    /// The tiny fixture cannot reach this path — ConvRot wants a multiple of 256 features and its
    /// weights are FP32, not INT8 — so this runs against a real checkpoint when one is there.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn one_rank_attends_a_block_as_a_whole_one_does() {
        let Some(dit) = checkpoint(true) else {
            return;
        };

        let (c, device) = (dit.config.clone(), dit.weights.device.clone());
        let tokens = 64;
        let values: Vec<f32> = (0..tokens * c.hidden)
            .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
            .collect();
        let x = Array::from_f32(&device, tokens, c.hidden, &values).unwrap();

        let whole = dit
            .attention(&|name| dit.weights.linear(&x, name), "blocks.0", None, None)
            .unwrap()
            .to_f32()
            .unwrap();
        let mut exchange = WholeExchange::new(&device);
        let mut context = ShardContext {
            shard: Shard::even(0, 1, tokens, c.heads, 1),
            exchange: &mut exchange,
            timing: Default::default(),
        };
        let shared = dit
            .sharded_attention(&x, "blocks.0", None, &mut context)
            .unwrap()
            .to_f32()
            .unwrap();

        assert_eq!(shared.len(), whole.len());
        let largest = whole.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let mut worst = 0.0f32;
        for (index, (&found, &want)) in shared.iter().zip(whole.iter()).enumerate() {
            let error = (found - want).abs();
            worst = worst.max(error);
            assert!(
                error <= largest * 0.02,
                "value {index}: {found} against {want}, largest {largest}"
            );
        }
        eprintln!(
            "worst {worst:.6} against a largest of {largest:.6}, {:.3}%",
            100.0 * worst / largest
        );
    }
}
