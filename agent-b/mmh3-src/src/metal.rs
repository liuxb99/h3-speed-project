//! Application-level selection and validation of the Metal backend.
#[path = "metal_pose_admission.rs"]
mod pose_admission;

use crate::{
    cli::{option_float, option_number},
    models::{model_file, option_path},
};
use mmh3_core::dit::sampler::Schedule;
use mmh3_core::dit::veda::{VEDA_PREDICTOR_FILE, VedaPredictor};
use mmh3_core::safetensors::SafeTensors;
use mmh3_metal::{AttentionPrecision, LinearPrecision, dit::MetalDit};
use std::{collections::HashMap, error::Error, path::Path};

/// Reject what this machine cannot do when it runs the steps itself.
///
/// A run that hands every step to a worker never reaches here, so this backend can coordinate one
/// that asks for what only another backend runs. What a rank of this backend refuses it refuses
/// for itself, when the session opens, and says so there.
pub fn validate_step_options(options: &HashMap<&str, &str>) -> Result<(), Box<dyn Error>> {
    if let Some(value) = options.get("lora-mode")
        && *value != "adapter"
    {
        return Err(format!(
            "Metal runs --lora-mode adapter, not {value}. Hand every step to a worker with --worker, or drop it"
        )
        .into());
    }

    if let Some(value) = options.get("attention-precision")
        && !["fp32", "fp16", "int8-fp16"].contains(value)
    {
        return Err(format!(
            "Metal runs --attention-precision fp32, fp16 or int8-fp16, not {value}. Hand every step to a worker with --worker, or drop it"
        )
        .into());
    }

    if let Some(value) = options.get("linear-precision")
        && !["fp32", "fp16", "int8", "mps-fp16"].contains(value)
    {
        return Err(format!(
            "Metal supports --linear-precision fp32, fp16, int8 or mps-fp16, not {value}"
        )
        .into());
    }

    Ok(())
}

/// Whether this Mac's GPU has the matrix units the defaults run on: the tensor operations of
/// macOS 26, the Neural Accelerators on an M5 or later.
fn has_tensor_ops() -> bool {
    mmh3_metal::Device::shared().is_ok_and(|device| device.supports_tensor_ops())
}

/// The default of `--linear-precision`: INT8 activations on the matrix units, as CUDA runs them,
/// and FP16 through MPS on a Mac without them.
pub fn default_linear_precision() -> LinearPrecision {
    if has_tensor_ops() {
        LinearPrecision::Int8
    } else {
        LinearPrecision::MpsFp16
    }
}

/// The default of `--attention-precision`: FP16 on the matrix units, FP32 on a Mac without them.
pub fn default_attention_precision() -> AttentionPrecision {
    if has_tensor_ops() {
        AttentionPrecision::Fp16
    } else {
        AttentionPrecision::Fp32
    }
}

/// `--attention-precision`, FP16 on the matrix units by default and FP32 on a Mac without them.
pub fn attention_precision(
    options: &HashMap<&str, &str>,
) -> Result<AttentionPrecision, Box<dyn Error>> {
    Ok(match options.get("attention-precision").copied() {
        Some("fp32") => AttentionPrecision::Fp32,
        Some("fp16") => AttentionPrecision::Fp16,
        Some("int8-fp16") => AttentionPrecision::Int8,
        Some(value) => {
            return Err(format!(
                "Metal runs --attention-precision fp32, fp16 or int8-fp16, not {value}"
            )
            .into());
        }
        None => default_attention_precision(),
    })
}

/// `--linear-precision`, INT8 on the matrix units by default and FP16 through MPS on a Mac without
/// them.
pub fn linear_precision(options: &HashMap<&str, &str>) -> Result<LinearPrecision, Box<dyn Error>> {
    Ok(match options.get("linear-precision").copied() {
        Some("fp32") => LinearPrecision::Fp32,
        Some("fp16") => LinearPrecision::Fp16,
        Some("int8") => LinearPrecision::Int8,
        Some("mps-fp16") => LinearPrecision::MpsFp16,
        Some(value) => {
            return Err(format!(
                "Metal supports --linear-precision fp32, fp16, int8 or mps-fp16, not {value}"
            )
            .into());
        }
        None => default_linear_precision(),
    })
}

pub fn load_dit(
    options: &HashMap<&str, &str>,
    name: &str,
    default_file: &str,
) -> Result<MetalDit, Box<dyn Error>> {
    validate_step_options(options)?;
    let path = option_path(options, name, default_file)?;
    let started = std::time::Instant::now();
    let bounded = pose_bounded_dit(
        options,
        env_is("MMH3_METAL_POSE_BOUNDED_DIT", "1"),
        crate::generation::keeps_models(),
    )?;
    let regions = pose_dit_regions(bounded, std::env::var("MMH3_METAL_POSE_DIT_REGIONS").ok().as_deref())?;
    let mut dit = {
        let file = SafeTensors::open(Path::new(&path))?;
        if bounded {
            MetalDit::load_streaming(&file, "")?
        } else {
            MetalDit::load_fitting(&file, "")?
        }
    };
    let precision = linear_precision(options)?;

    dit.set_linear_precision(precision)?;
    let attention = attention_precision(options)?;
    dit.set_attention_precision(attention)?;
    println!("Metal DiT INT8-weight products: {precision:?}, attention: {attention:?}");
    // AnyFlow2's head bank is materialized per step at the sigmas it was distilled on, so inject
    // the grid before the patch's bank splits, which `add_lora` does on the config's sigmas.
    if options.get("schedule").copied() == Some("anyflow2") {
        let steps = option_number(options, "steps", 4)?;
        if steps != 4 {
            return Err(format!(
                "--schedule anyflow2 runs 4 steps, not {steps}. Drop --steps or leave it at 4"
            )
            .into());
        }
        let shift_video = option_float(options, "shift-video", 12.0)?;
        let shift_audio = option_float(options, "shift-audio", 3.0)?;
        if shift_video != 12.0 || shift_audio != 3.0 {
            return Err(format!(
                "anyflow2's head bank is materialized at shift 12/3, not {shift_video}/{shift_audio}"
            )
            .into());
        }
        let schedule = Schedule::anyflow2(shift_video, shift_audio);
        let video_sigmas = schedule.video[..steps].to_vec();
        let audio_sigmas = schedule.audio[..steps].to_vec();
        dit.set_head_sigmas(video_sigmas.clone(), audio_sigmas.clone())?;
        println!(
            "anyflow2: {} video heads at {:?}, {} audio heads at {:?}",
            steps, video_sigmas, steps, audio_sigmas
        );
    }
    // NOTE: a patch is a LoRA file whose other tensors replace or add checkpoint tensors, and it
    // applies as adapters at full strength.
    if let Some(patch) = model_file(options, "patch", &["patches", "loras"])? {
        let count = dit.add_lora(&SafeTensors::open(Path::new(&patch))?, 1.0)?;
        println!("applied {patch} to {count} layers and tensors");
    }
    if options.get("attention") == Some(&"veda") {
        let path = option_path(options, "veda-predictor", VEDA_PREDICTOR_FILE)?;
        let predictor = VedaPredictor::open(Path::new(&path))?;
        dit.set_veda_predictor(&predictor)?;
        println!(
            "loaded the Veda predictor {path}, trained to keep {} of the video tiles",
            predictor.keep_ratio
        );
    }
    if let Some(path) = model_file(options, "lora", &["loras"])? {
        let file = SafeTensors::open(Path::new(&path))?;
        let strength = option_float(options, "lora-strength", 1.0)?;
        let count = if bounded {
            dit.add_lora_uncached(&file, strength)?
        } else {
            dit.add_lora(&file, strength)?
        };
        println!("added {count} LoRA adapters from {path}");
    }

    if bounded {
        dit.bound_streaming_weights(regions)?;
    }

    println!(
        "loaded {path} on {} in {:.1} s",
        dit.device().name(),
        started.elapsed().as_secs_f64()
    );
    Ok(dit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(pairs: &[(&'static str, &'static str)]) -> HashMap<&'static str, &'static str> {
        pairs.iter().copied().collect()
    }

    /// What only a step's machine runs is refused by the machine that runs the step.
    #[test]
    fn a_step_refuses_what_it_cannot_run() {
        for (option, value) in [("attention-precision", "int8-fp8"), ("lora-mode", "merge")] {
            let options = options(&[(option, value)]);
            assert!(
                validate_step_options(&options).is_err(),
                "--{option} {value} must be refused by the machine that runs the step"
            );
        }
    }

    /// A command with no worker refuses a precision without sending its user to one.
    #[test]
    fn a_run_without_workers_refuses_without_pointing_at_one() {
        let refusals = [
            attention_precision(&options(&[("attention-precision", "bf16")])).map(|_| ()),
            linear_precision(&options(&[("linear-precision", "nvfp4")])).map(|_| ()),
        ];
        for refusal in refusals {
            let error = refusal.unwrap_err().to_string();
            assert!(!error.contains("--worker"), "refused with {error:?}");
        }
    }

    /// Sol-Attn, VSA and the patches that bring VSA's gates run here.
    #[test]
    fn a_step_may_attend_sparsely_and_take_a_patch() {
        for (option, value) in [
            ("attention", "sol"),
            ("attention", "vsa"),
            ("sparse-tau", "1.3"),
            ("sparse-start", "0"),
            ("vsa-sparsity", "0.9"),
            ("patch", "some.safetensors"),
            ("attention-precision", "int8-fp16"),
        ] {
            let options = options(&[(option, value)]);
            assert!(
                validate_step_options(&options).is_ok(),
                "--{option} {value} runs on Metal"
            );
        }
    }
}

/// Single-shot CLI only, opt-in. Drop old phase scratch; external host admission still applies.
pub(crate) fn phase_memory(stage: &str) -> Result<(), Box<dyn Error>> {
    if !matches!(std::env::var("MMH3_METAL_TRIM_PHASES").as_deref(), Ok("1")) {
        return Ok(());
    }
    let [rss, footprint, swap, pressure] = mmh3_metal::host_memory();
    pose_admission::check(stage, None, None)?;
    let (metal_before, released, metal_after) = mmh3_metal::Device::shared()?.release_idle()?;
    let [rss_after, footprint_after, swap_after, pressure_after] = mmh3_metal::host_memory();
    if std::env::var("MMH3_METAL_POSE_DYNAMIC_VETO").as_deref() == Ok("1") {
        let (_, recommended) = mmh3_metal::memory_info()?;
        pose_admission::check(stage, None, Some((metal_before, metal_after, u64::try_from(recommended)?, mmh3_metal::Device::shared()?.stats().peak_allocated_bytes)))?;
    }
    eprintln!(
        "metal phase={stage} rss_bytes={rss:?}->{rss_after:?} physical_footprint_bytes={footprint:?}->{footprint_after:?} \
         metal_alloc_bytes={metal_before}->{metal_after} idle_released_bytes={released} \
         swap_used_bytes={swap:?}->{swap_after:?} pressure_level={pressure:?}->{pressure_after:?}"
    );
    Ok(())
}

pub(crate) fn observe_pose_boundary(stage: &str) -> Result<(), Box<dyn Error>> {
    pose_admission::check(stage, None, None)
}

// Only the guarded, single-shot native Pose CLI may take this experimental loader.
fn pose_bounded_dit(
    options: &HashMap<&str, &str>,
    enabled: bool,
    keeps_models: bool,
) -> Result<bool, Box<dyn Error>> {
    if !enabled || !options.contains_key("pose-control") {
        return Ok(false);
    }
    if keeps_models
        || !options.contains_key("out")
        || !options.contains_key("pose-controlnet")
        || !matches!(options.get("attention").copied(), Some("dense" | "sol"))
        || ["worker", "local-worker", "devices", "dwd", "draft-steps"]
            .into_iter().any(|key| options.contains_key(key))
    {
        return Err("bounded DiT requires an isolated dense or SOL single-shot Metal Pose CLI".into());
    }
    Ok(true)
}

fn pose_dit_regions(bounded: bool, requested: Option<&str>) -> Result<usize, Box<dyn Error>> {
    if !bounded {
        return Ok(1);
    }
    match requested {
        None | Some("1") => Ok(1),
        Some("2") => Ok(2),
        Some("3") => Ok(3),
        _ => Err("MMH3_METAL_POSE_DIT_REGIONS must be 1, 2 or 3".into()),
    }
}

const GIB: u64 = 1 << 30;
const POSE_MAX_PROCESS_BUDGET_GIB: f32 = 23.0; // matches the prior isolated R81 cap
const POSE_GUARD_BYTES: u64 = 8 * GIB;

fn env_is(name: &str, value: &str) -> bool {
    std::env::var(name).as_deref() == Ok(value)
}

/// Guard the research path before any model or VAE load. This is an additional local veto;
/// the existing resource governor, single Metal lease, and ongoing Strata supervisor still apply.
#[allow(dead_code)] // Called by the isolated Pose CLI, not by existing render recipes.
pub(crate) fn pose_resource_guard(
    options: &HashMap<&str, &str>,
    checkpoint_bytes: u64,
) -> Result<(), Box<dyn Error>> {
    if !env_is("MMH3_METAL_POSE_RESEARCH", "1")
        || !env_is("MMH3_METAL_BOUNDED_TE", "1")
        || !env_is("MMH3_METAL_TRIM_PHASES", "1")
        || !env_is("MMH3_POOL_LIMIT_GB", "1")
    {
        return Err("Metal Pose is isolated research; requires explicit research, bounded TE, phase trim and 1 GiB pool".into());
    }
    pose_check_buffer_budgets(options)?;
    let budget_gib = option_float(options, "vram-budget", 0.0)?;
    let required = pose_headroom_bytes(budget_gib, checkpoint_bytes)?;
    let free = mmh3_metal::physical_free_bytes();
    let [_, _, swap, pressure] = mmh3_metal::host_memory();
    pose_check_snapshot(required, free, swap, pressure)?;
    pose_admission::check("hard_gate_passed", Some((f64::from(budget_gib) * GIB as f64).ceil() as u64), None)?;
    eprintln!("Metal Pose local veto passed: required_free_bytes={required}; external governor, lease and Strata monitor still required");
    Ok(())
}

#[cfg(feature = "metal-managed-release-check")]
#[doc(hidden)]
pub fn managed_release_check_guard() -> Result<(), Box<dyn Error>> {
    // Reuse the full reviewed video veto even though this fixed test loads no checkpoint.
    let options = HashMap::from([("vram-budget", "23"), ("pose-rgb-budget-mib", "1664"),
        ("pose-block-budget-mib", "1536")]);
    pose_resource_guard(&options, 4_531_220_608)
}

fn pose_check_buffer_budgets(options: &HashMap<&str, &str>) -> Result<(), Box<dyn Error>> {
    for (name, maximum) in [("pose-rgb-budget-mib", 1664), ("pose-block-budget-mib", 1536)] {
        let value = option_number(options, name, 0)?;
        if value == 0 || value > maximum {
            return Err(format!("Metal Pose requires an explicit positive --{name} <={maximum} MiB").into());
        }
    }
    Ok(())
}

fn pose_headroom_bytes(budget_gib: f32, checkpoint_bytes: u64) -> Result<u64, Box<dyn Error>> {
    if !budget_gib.is_finite() || budget_gib <= 0.0 || budget_gib > POSE_MAX_PROCESS_BUDGET_GIB
        || checkpoint_bytes == 0
    {
        return Err("Metal Pose requires an explicit positive --vram-budget <=23 GiB and nonempty control checkpoint".into());
    }
    // Parent process cap excludes reusable Metal allocations and some host-side memory.
    // Charge the whole checkpoint again for staging/cache cover, the 1 GiB pool separately,
    // and keep 8 GiB physical margin. This is an admission floor, not a proven pipeline peak.
    let budget_bytes = (f64::from(budget_gib) * GIB as f64).ceil() as u64;
    Ok(budget_bytes.checked_add(checkpoint_bytes)
        .and_then(|combined| combined.checked_add(GIB + POSE_GUARD_BYTES))
        .ok_or("Metal Pose envelope overflow")?)
}

fn pose_check_snapshot(
    required: u64,
    physical_free: Option<u64>,
    swap_used: Option<u64>,
    pressure: Option<u64>,
) -> Result<(), Box<dyn Error>> {
    match (physical_free, swap_used, pressure) {
        (Some(free), Some(swap), Some(1)) if free >= required && swap < 25 * GIB => Ok(()),
        _ => Err(format!(
            "Metal Pose BLOCKED_SAFETY: physical_free_bytes={physical_free:?}, required={required}, swap_used_bytes={swap_used:?}, pressure_level={pressure:?}"
        ).into()),
    }
}

#[cfg(test)]
mod pose_resource_tests {
    use super::*;

    #[test]
    fn bounded_dit_is_only_opt_in_for_the_single_shot_pose_cli() {
        assert_eq!(pose_dit_regions(true, None).unwrap(), 1);
        assert_eq!(pose_dit_regions(true, Some("2")).unwrap(), 2);
        assert_eq!(pose_dit_regions(true, Some("3")).unwrap(), 3);
        assert!(pose_dit_regions(true, Some("4")).is_err());
        assert_eq!(pose_dit_regions(false, Some("3")).unwrap(), 1);
        let mut opts = HashMap::from([("pose-control", "pose"), ("pose-controlnet", "weights"),
            ("out", "new.mp4"), ("attention", "dense")]);
        assert!(!pose_bounded_dit(&opts, false, false).unwrap());
        assert!(pose_bounded_dit(&opts, true, false).unwrap());
        assert!(pose_bounded_dit(&opts, true, true).is_err());
        opts.insert("attention", "sol");
        assert!(pose_bounded_dit(&opts, true, false).unwrap());
        opts.insert("attention", "vsa");
        assert!(pose_bounded_dit(&opts, true, false).is_err());
        opts.insert("attention", "sol");
        opts.insert("worker", "localhost");
        assert!(pose_bounded_dit(&opts, true, false).is_err());
        opts.remove("pose-control");
        assert!(!pose_bounded_dit(&opts, true, false).unwrap());
    }

    #[test]
    fn raw_rgb_and_control_block_are_bounded_separately() {
        let mut options = HashMap::from([
            ("pose-rgb-budget-mib", "512"),
            ("pose-block-budget-mib", "768"),
        ]);
        assert!(pose_check_buffer_budgets(&options).is_ok());
        options.insert("pose-rgb-budget-mib", "1665");
        assert!(pose_check_buffer_budgets(&options).is_err());
        options.remove("pose-rgb-budget-mib");
        assert!(pose_check_buffer_budgets(&options).is_err());
    }

    #[test]
    fn budget_has_staging_pool_and_strict_physical_headroom() {
        let required = pose_headroom_bytes(23.0, 4_531_220_608).unwrap();
        assert_eq!(required, 32 * GIB + 4_531_220_608);
        assert!(pose_check_snapshot(required, Some(required), Some(24 * GIB), Some(1)).is_ok());
        assert!(pose_check_snapshot(required, Some(required - 1), Some(24 * GIB), Some(1)).is_err());
        assert!(pose_check_snapshot(required, Some(required), Some(25 * GIB), Some(1)).is_err());
        assert!(pose_check_snapshot(required, Some(required), Some(24 * GIB), Some(2)).is_err());
        assert!(pose_check_snapshot(required, Some(required), Some(24 * GIB), None).is_err());
        assert!(pose_headroom_bytes(f32::NAN, 1).is_err());
        assert!(pose_headroom_bytes(24.0, 1).is_err());
        assert!(pose_headroom_bytes(0.0, 1).is_err());
        assert!(pose_headroom_bytes(23.0, u64::MAX).is_err());
    }
}
