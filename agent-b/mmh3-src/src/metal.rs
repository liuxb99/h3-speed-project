//! Application-level selection and validation of the Metal backend.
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
    let mut dit = MetalDit::load_fitting(&SafeTensors::open(Path::new(&path))?, "")?;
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
        let count = dit.add_lora(
            &SafeTensors::open(Path::new(&path))?,
            option_float(options, "lora-strength", 1.0)?,
        )?;
        println!("added {count} LoRA adapters from {path}");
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
    let (metal_before, released, metal_after) = mmh3_metal::Device::shared()?.release_idle()?;
    let [rss_after, footprint_after, swap_after, pressure_after] = mmh3_metal::host_memory();
    eprintln!(
        "metal phase={stage} rss_bytes={rss:?}->{rss_after:?} physical_footprint_bytes={footprint:?}->{footprint_after:?} \
         metal_alloc_bytes={metal_before}->{metal_after} idle_released_bytes={released} \
         swap_used_bytes={swap:?}->{swap_after:?} pressure_level={pressure:?}->{pressure_after:?}"
    );
    Ok(())
}
