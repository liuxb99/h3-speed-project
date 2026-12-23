//! Sampling shared by `mmh3 generate` and `mmh3-tools latent`: the generation settings, the
//! prompt's text states and the DiT's steps from the seed's noise, with the keyframes of
//! first and last frame generation or the reference pictures of reference to video generation.

use crate::audio::load_audio;
use crate::cli::{option_float, option_number, option_values};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::load_dit;
#[cfg(feature = "cuda")]
use crate::models::save_algorithm_cache;
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::{AUDIO_VAE_FILE, video_vae_path};
use crate::models::{DIT_FILE, REFERENCE_DIT_FILE, sparse_attention};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::{TEXT_ENCODER_FILE, option_path};
use crate::pictures::load_picture;
use crate::video::{ReferenceClip, block_seconds};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::video::{block_frames, load_clip};
use mmh3_core::dit::sampler::{Sampler, Schedule};
use mmh3_core::dit::sparse::{SparseAttention, SparseMethod};
use mmh3_core::generation::{CANVAS_MULTIPLE, GenerationShape};
use mmh3_core::safetensors::SafeTensors;
use mmh3_core::tensor::Tensor;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

/// The options that choose what is sampled and with which models.
pub const OPTIONS: &[&str] = &[
    "prompt",
    "prompt-file",
    "context",
    "prepared-reference-context",
    "prepared-reference-input",
    "prepared-reference-sha256",
    "prepared-reference-latent",
    "prepared-reference-latent-sha256",
    "prepared-reference-vae-sha256",
    "models",
    "width",
    "height",
    "frames",
    "first-frame",
    "last-frame",
    "reference",
    "reference-audio",
    "reference-video",
    "steps",
    "schedule",
    "sampler",
    "draft-steps",
    "latent-upscaler",
    "seed",
    "shift-video",
    "shift-audio",
    "dit",
    "text-encoder",
    "video-vae",
    "audio-vae",
    "patch",
    "dwd",
    "lora",
    "lora-strength",
    "lora-mode",
    "worker",
    "worker-units",
    "token",
    "attention",
    "attention-precision",
    "linear-precision",
    "sparse-tau",
    "sparse-start",
    "vsa-sparsity",
    "veda-predictor",
    "veda-sparsity",
    "veda-reference-sparsity",
    "vram-budget",
    "devices",
];

/// The options that stand alone, taking nothing after them.
pub const FLAGS: &[&str] = &["local-worker", "consistent"];

/// Whether this process keeps its models between the runs it leads, which a server does and a
/// command does not. A process that keeps them lends its cards through the worker in it even when
/// a run could have taken every step on one card by itself, since the worker is what holds models
/// between runs.
static KEEPS_MODELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keeps the models of the runs this process leads loaded between them.
pub fn keep_models() {
    KEEPS_MODELS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this process keeps its models between runs.
pub fn keeps_models() -> bool {
    KEEPS_MODELS.load(std::sync::atomic::Ordering::Relaxed)
}

// Isolated same-thread sweep only. The public server's resident table and
// production model-loading policy remain untouched. All inputs/LoRA strength
// in a group are fixed by the CLI wrapper; only pose strength/output changes.
#[cfg(feature="metal")]
thread_local! {
    static POSE_SWEEP_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static POSE_SWEEP_DIT: std::cell::RefCell<Option<crate::resident::Dit>> = const { std::cell::RefCell::new(None) };
}

#[cfg(feature="metal")]
pub(crate) struct PoseSweepGuard;
#[cfg(feature="metal")]
impl PoseSweepGuard {
    pub(crate) fn begin() -> Result<Self, Box<dyn Error>> {
        if POSE_SWEEP_ACTIVE.with(|a|a.replace(true)) {
            return Err("nested native pose sweep refused".into());
        }
        Ok(Self)
    }
}
#[cfg(feature="metal")]
impl Drop for PoseSweepGuard {
    fn drop(&mut self) {
        POSE_SWEEP_DIT.with(|s|drop(s.borrow_mut().take()));
        POSE_SWEEP_ACTIVE.with(|a|a.set(false));
    }
}
#[cfg(feature="metal")]
fn pose_sweep_active()->bool { POSE_SWEEP_ACTIVE.with(|a|a.get()) }

#[cfg(all(test,feature="metal"))]
#[test]
fn isolated_pose_sweep_scope_is_non_nested_and_releases_on_drop() {
    assert!(!pose_sweep_active());
    let guard=PoseSweepGuard::begin().unwrap();
    assert!(pose_sweep_active());
    assert!(PoseSweepGuard::begin().is_err());
    drop(guard);
    assert!(!pose_sweep_active());
    assert!(POSE_SWEEP_DIT.with(|s|s.borrow().is_none()));
}

/// A machine this run may borrow, and what it may be asked for.
pub struct Machine {
    pub address: String,
    /// The capabilities this run will ask it for, which is every one it serves unless
    /// `--worker-units` named fewer.
    pub units: u32,
}

/// A machine of the run and the units it may be asked for, with no address for the worker in this
/// process, which starts only once the run has been checked.
type PlannedMachine = (Option<String>, u32);

/// Every unit there is, for a machine that was named with no units of its own.
fn every_unit() -> u32 {
    use mmh3_core::worker::{
        CAPABILITY_DECODE_AUDIO, CAPABILITY_DECODE_VIDEO, CAPABILITY_DIT_SHARD,
        CAPABILITY_ENCODE_TEXT,
    };

    CAPABILITY_DIT_SHARD
        | CAPABILITY_ENCODE_TEXT
        | CAPABILITY_DECODE_VIDEO
        | CAPABILITY_DECODE_AUDIO
}

/// The units of one `--worker-units`, as the capabilities a worker announces.
fn units(text: &str) -> Result<u32, Box<dyn Error>> {
    use mmh3_core::worker::{
        CAPABILITY_DECODE_AUDIO, CAPABILITY_DECODE_VIDEO, CAPABILITY_DIT_SHARD,
        CAPABILITY_ENCODE_TEXT,
    };

    text.split(',')
        .try_fold(0, |units, unit| -> Result<u32, Box<dyn Error>> {
            Ok(units
                | match unit.trim() {
                    "steps" => CAPABILITY_DIT_SHARD,
                    "prompt" => CAPABILITY_ENCODE_TEXT,
                    "video" => CAPABILITY_DECODE_VIDEO,
                    "audio" => CAPABILITY_DECODE_AUDIO,
                    other => {
                        return Err(format!(
                            "--worker-units takes steps, prompt, video or audio, not {other}"
                        )
                        .into());
                    }
                })
        })
}

/// How far the generation running here has got, and how long its last step took.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub step: usize,
    pub steps: usize,
    pub seconds: f64,
}

/// What the run here has reached. There is one device and so one run at a time, which is what
/// makes one of these enough to say where it is.
static PROGRESS: std::sync::Mutex<Option<Progress>> = std::sync::Mutex::new(None);

/// Where the generation running here has got to, or None before one has taken a step.
pub fn progress() -> Option<Progress> {
    *PROGRESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Says what the run here has reached.
pub fn reached(progress: Progress) {
    *PROGRESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(progress);
}

/// Forgets where the run before this one had got to, so that a run is not reported at a step it
/// has not taken.
pub fn starting() {
    *PROGRESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

/// The seed of the noise keyframes and reference pictures sample from the video VAE's posterior,
/// as the reference pipeline fixes it.
#[cfg(any(feature = "cuda", feature = "metal"))]
const KEYFRAME_POSTERIOR_SEED: u64 = 42;
/// Mixed into the seed for the noise of keyframes and reference pictures, which comes from its own
/// stream so that a seed keeps the target noise it has without them.
#[cfg(any(feature = "cuda", feature = "metal"))]
const KEYFRAME_NOISE_STREAM: u64 = 0x6b65_7966_7261_6d65;
/// The most reference pictures the official pipeline takes.
const MAX_REFERENCE_PICTURES: usize = 9;
/// The most reference sounds the official pipeline takes.
const MAX_REFERENCE_SOUNDS: usize = 3;
/// The most reference clips the official pipeline takes.
const MAX_REFERENCE_CLIPS: usize = 3;
/// Mixed into the seed for the noise of reference clips, so that they take their own stream.
#[cfg(any(feature = "cuda", feature = "metal"))]
const CLIP_NOISE_STREAM: u64 = 0x636c_6970_6e6f_6973;

/// A picture that a frame of the generation starts from or reaches, fitted to the canvas.
pub struct KeyframePicture {
    pub frame_index: usize,
    pub picture: mmh3_core::picture::Picture,
}

pub struct Settings {
    pub shape: GenerationShape,
    /// The first frame, then the last frame, when given.
    pub keyframes: Vec<KeyframePicture>,
    /// Pictures of `--reference` in their order, each scaled to its size for the DiT.
    pub references: Vec<mmh3_core::picture::Picture>,
    /// Waveforms of `--reference-audio` in their order, `[2, samples]` at the audio VAE's rate.
    pub sounds: Vec<Tensor>,
    /// Clips of `--reference-video` in their order, each on its own canvas with its soundtrack.
    pub clips: Vec<ReferenceClip>,
    pub schedule: Schedule,
    pub sampler: Sampler,
    /// The first steps, run on a canvas of half the width and height before the predicted clean
    /// latent is enlarged and noised again to the next sigma.
    pub draft_steps: usize,
    pub steps: usize,
    pub seed: u64,
    pub shift_video: f32,
    pub shift_audio: f32,
    /// The machines this run borrows, in the order their ranks are numbered in: the `--worker`s and
    /// the `--local-worker` in the order given, or this machine's cards alone through the worker in
    /// this process for a run that names none. Empty for a run that takes every step on one card
    /// by itself.
    pub workers: Vec<Machine>,
    /// The shared secret of `--token`, empty when there is none.
    pub token: String,
}

impl Settings {
    /// The same as `workers_for`, for a caller that keeps the addresses.
    pub fn workers_owned(&self, unit: u32) -> Vec<String> {
        self.workers_for(unit)
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    /// The machines this run may ask for `unit`, in the order they were given.
    pub fn workers_for(&self, unit: u32) -> Vec<&str> {
        self.workers
            .iter()
            .filter(|machine| machine.units & unit != 0)
            .map(|machine| machine.address.as_str())
            .collect()
    }

    /// The machines of the run, with the units each may be asked for.
    ///
    /// A run that names a `--worker` hands its work out, and this machine is the leader and nothing
    /// else unless `--local-worker` lends it too: a leader reads no model, and a machine with no
    /// GPU can lead. A run that names none computes here, on every card `--devices` names, and
    /// needs a worker only when there is more than one card to share a step among, or when this
    /// process keeps its models between runs, as a server does.
    ///
    /// The worker in this process is not started here. Its address is `None`, and `parse_then`
    /// starts it once everything else about the run has been checked.
    fn machines(
        options: &HashMap<&str, &str>,
        arguments: &[String],
    ) -> Result<(Vec<PlannedMachine>, Vec<usize>), Box<dyn Error>> {
        let borrowed = crate::cli::borrowed(arguments)?;
        let lent = borrowed
            .iter()
            .filter(|machine| machine.address.is_none())
            .count();
        let named = borrowed.len() > lent;
        if lent > 1 {
            return Err(
                "--local-worker lends this machine once, with the cards --devices names, so give \
                 it once"
                    .into(),
            );
        }
        if named && lent == 0 && options.contains_key("devices") {
            return Err(
                "--devices names the cards this machine lends, which a run with --worker \
                        lends only with --local-worker"
                    .into(),
            );
        }
        let cards = Self::cards(options)?;
        if options.contains_key("dwd") {
            if cards.len() != 1 || !borrowed.is_empty() {
                return Err(
                    "--dwd requires one local CUDA or Metal device and no worker options".into(),
                );
            }
            return Ok((Vec::new(), cards));
        }
        if cards.is_empty() && lent == 1 {
            return Err(
                "this build runs nothing of its own, so it has no --local-worker to give".into(),
            );
        }
        let mut machines = Vec::new();
        // A run that has one card and nothing else to hand work to takes every step on that card
        // itself, which needs no worker unless this process keeps its models between runs.
        let alone = !named && lent == 0;
        if alone && (cards.len() > 1 || KEEPS_MODELS.load(std::sync::atomic::Ordering::Relaxed)) {
            machines.push((None, every_unit()));
        }
        for borrowed in borrowed {
            let units = match borrowed.units {
                Some(text) => units(text)?,
                None => every_unit(),
            };
            machines.push((borrowed.address.map(str::to_owned), units));
        }
        Ok((machines, cards))
    }

    /// The cards of this machine `--devices` names, every card when it names none.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn cards(options: &HashMap<&str, &str>) -> Result<Vec<usize>, Box<dyn Error>> {
        crate::resident::cards(options)
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    fn cards(options: &HashMap<&str, &str>) -> Result<Vec<usize>, Box<dyn Error>> {
        match options.get("devices") {
            None => Ok(Vec::new()),
            Some(_) => Err("this build has no device of its own for --devices to name".into()),
        }
    }

    /// The address of the worker in this process that lends `cards` to the runs it leads.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn worker_here(
        options: &HashMap<&str, &str>,
        token: &str,
        cards: &[usize],
    ) -> Result<String, Box<dyn Error>> {
        let models = crate::models::models_directory(options).ok_or(
            "this machine's cards need a models directory, from --models DIR or MMH3_MODELS",
        )?;
        crate::worker::worker_here(&models, token, cards)
            .ok_or_else(|| "no worker could start on this machine".into())
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    fn worker_here(
        _options: &HashMap<&str, &str>,
        _token: &str,
        _cards: &[usize],
    ) -> Result<String, Box<dyn Error>> {
        Err("this build runs nothing of its own".into())
    }

    /// Checks the options that say which machines compute and how much of this one they may use,
    /// without starting a worker or reading a model, so that a server refuses them when it starts
    /// rather than when the first request reaches them.
    pub fn check_machines(
        options: &HashMap<&str, &str>,
        arguments: &[String],
    ) -> Result<(), Box<dyn Error>> {
        Self::machines(options, arguments)?;
        if option_float(options, "vram-budget", 0.0)? < 0.0 {
            return Err("--vram-budget must not be negative".into());
        }
        if let Some(path) = options.get("token") {
            std::fs::read_to_string(path).map_err(|error| format!("--token {path}: {error}"))?;
        }
        Ok(())
    }

    /// The canvas, step schedule, seed and schedule shifts of the options, with their defaults.
    /// `arguments` gives the repeated `--reference` and `--worker` options.
    pub fn parse(
        options: &HashMap<&str, &str>,
        arguments: &[String],
    ) -> Result<Self, Box<dyn Error>> {
        Self::parse_then(options, arguments, |_| Ok(())).map(|(settings, ())| settings)
    }

    /// `parse`, running `before_lending` on the settings before this machine's cards are lent to a
    /// worker in this process. A caller with more to check, such as where the video goes, checks it
    /// there, so that a run it refuses starts no worker and needs no models directory.
    pub fn parse_then<T>(
        options: &HashMap<&str, &str>,
        arguments: &[String],
        before_lending: impl FnOnce(&Self) -> Result<T, Box<dyn Error>>,
    ) -> Result<(Self, T), Box<dyn Error>> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        crate::resident::take_budget(options)?;
        crate::worker::set_consistent(options.contains_key("consistent"));
        let token = match options.get("token") {
            Some(path) => std::fs::read_to_string(path)?.trim().to_owned(),
            None => String::new(),
        };
        let (machines, cards) = Self::machines(options, arguments)?;
        // Whatever this run computes on this thread goes to the first card it was given: every
        // step of a run alone on one card, and beside the cards lent through the worker in this
        // process, the canvases the decode puts together and the room it makes for them.
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if let Some(&card) = cards.first() {
            crate::resident::bind_device(card)?;
        }
        #[cfg(feature = "metal")]
        {
            // A run with no worker to hand a step to runs every one here, so what this machine
            // cannot run it can refuse now rather than after encoding a prompt. A run that means
            // to hand them out is judged by `load_dit`, which is reached only if it ends up
            // running them here after all.
            if machines
                .iter()
                .all(|(_, units)| units & mmh3_core::worker::CAPABILITY_DIT_SHARD == 0)
            {
                crate::metal::validate_step_options(options)?;
            }
        }
        let shift_video = option_float(options, "shift-video", 12.0)?;
        let shift_audio = option_float(options, "shift-audio", 3.0)?;
        let schedule = match options.get("schedule").copied().unwrap_or("uniform") {
            "uniform" => {
                let steps = option_number(options, "steps", 20)?;
                if steps == 0 {
                    return Err("--steps must be at least 1".into());
                }
                Schedule::uniform(steps, shift_video, shift_audio)
            }
            "lightx2v4" => {
                if option_number(options, "steps", 4)? != 4
                    || shift_video != 12.0 || shift_audio != 3.0
                    || options.get("sampler").copied() != Some("res_multistep")
                    || !options.contains_key("lora")
                    || !options.contains_key("pose-control")
                    || std::env::var("MMH3_METAL_POSE_RESEARCH").as_deref()!=Ok("1")
                    || ["worker","local-worker","devices","dwd","draft-steps"].iter().any(|k|options.contains_key(k))
                {
                    return Err("lightx2v4 requires isolated four-step RES, shifts 12/3 and compatible LoRA".into());
                }
                Schedule::uniform(4, shift_video, shift_audio)
            }
            "pika6" => {
                if option_number(options, "steps", 6)? != 6
                    || shift_video != 12.0 || shift_audio != 3.0
                    || options.get("sampler").copied() != Some("renoise")
                    || !options.contains_key("lora")
                {
                    return Err("pika6 requires six steps, shifts 12/3, explicit renoise and a compatible Pika LoRA".into());
                }
                Schedule::pika6(shift_video, shift_audio)
            }
            "taomate" => {
                if options.contains_key("steps") {
                    return Err("--schedule taomate always runs 3 steps, leave out --steps".into());
                }
                Schedule::taomate(shift_video, shift_audio)
            }
            "pih3" => {
                let steps = option_number(options, "steps", 2)?;
                Schedule::pi_h3(steps, shift_video, shift_audio)
                    .ok_or("--schedule pih3 needs --steps 2 or 4")?
            }
            "anyflow2" => {
                let steps = option_number(options, "steps", 4)?;
                if steps != 4 {
                    return Err("--schedule anyflow2 always runs 4 steps, leave out --steps".into());
                }
                Schedule::anyflow2(shift_video, shift_audio)
            }
            other => {
                return Err(
                    format!("--schedule must be uniform, lightx2v4, pika6, taomate, pih3 or anyflow2, not {other}").into(),
                );
            }
        };
        let sampler = match options.get("sampler").copied().unwrap_or("euler") {
            "euler" => Sampler::Euler,
            "renoise" => Sampler::Renoise,
            "res_multistep" if options.get("schedule").copied()==Some("lightx2v4") => Sampler::ResMultistep,
            other => return Err(format!("--sampler must be euler, renoise or isolated lightx2v4 res_multistep, not {other}").into()),
        };
        let pictures: Vec<(bool, mmh3_core::picture::Picture)> =
            [("first-frame", true), ("last-frame", false)]
                .into_iter()
                .filter_map(|(name, first)| {
                    options
                        .get(name)
                        .map(|path| load_picture(Path::new(path)).map(|picture| (first, picture)))
                })
                .collect::<Result<_, _>>()?;
        let references = option_values(arguments, "reference");
        if references.len() > MAX_REFERENCE_PICTURES {
            return Err(
                format!("pass at most {MAX_REFERENCE_PICTURES} --reference pictures").into(),
            );
        }
        let files = option_values(arguments, "reference-audio");
        if files.len() > MAX_REFERENCE_SOUNDS {
            return Err(
                format!("pass at most {MAX_REFERENCE_SOUNDS} --reference-audio files").into(),
            );
        }
        let sounds = files
            .into_iter()
            .map(|path| load_audio(Path::new(path)))
            .collect::<Result<Vec<_>, _>>()?;
        let files = option_values(arguments, "reference-video");
        if files.len() > MAX_REFERENCE_CLIPS {
            return Err(
                format!("pass at most {MAX_REFERENCE_CLIPS} --reference-video files").into(),
            );
        }
        let references = references
            .into_iter()
            .map(|path| load_picture(Path::new(path)))
            .collect::<Result<Vec<_>, _>>()?;
        if !pictures.is_empty() && !(references.is_empty() && sounds.is_empty() && files.is_empty())
        {
            return Err(
                "--reference, --reference-audio and --reference-video cannot be combined with --first-frame or --last-frame"
                    .into(),
            );
        }
        // Without a canvas size, the first keyframe gives the aspect ratio.
        let (width, height) = match (
            pictures.first(),
            options.contains_key("width") || options.contains_key("height"),
        ) {
            (Some((_, picture)), false) => {
                mmh3_core::picture::canvas_for(picture.width, picture.height)
            }
            _ => (
                option_number(options, "width", 1344)?,
                option_number(options, "height", 768)?,
            ),
        };
        let shape = GenerationShape::new(width, height, option_number(options, "frames", 124)?)?;
        // A clip is never longer than the video it is a reference for.
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let clips = files
            .into_iter()
            .map(|path| load_clip(Path::new(path), shape.frames))
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let clips: Vec<ReferenceClip> = Vec::new();
        // The first picture stretches to the canvas and the other covers it, as the reference
        // pipeline fits them.
        let keyframes = pictures
            .into_iter()
            .enumerate()
            .map(|(index, (first, picture))| KeyframePicture {
                frame_index: if first { 0 } else { shape.frames - 1 },
                picture: picture.fit(width, height, index == 0),
            })
            .collect();
        // Each reference keeps its aspect ratio, stretched to its size on the 32-pixel grid.
        let references = references
            .into_iter()
            .map(|picture| {
                let (reference_width, reference_height) = mmh3_core::picture::reference_size(
                    picture.width,
                    picture.height,
                    width,
                    height,
                );
                picture.resize(reference_width, reference_height)
            })
            .collect();
        let mut settings = Settings {
            shape,
            keyframes,
            references,
            sounds,
            clips,
            steps: schedule.steps(),
            schedule,
            sampler,
            draft_steps: option_number(options, "draft-steps", 0)?,
            seed: option_number(options, "seed", 0)? as u64,
            shift_video,
            shift_audio,
            workers: Vec::new(),
            token,
        };
        if options.contains_key("latent-upscaler") {
            if settings.draft_steps == 0 {
                return Err("--latent-upscaler enlarges the draft of --draft-steps".into());
            }
            crate::models::model_file(options, "latent-upscaler", &["latent_upscale_models"])?;
        }
        if settings.draft_steps > 0 {
            if settings.draft_steps >= settings.steps {
                return Err("--draft-steps must leave at least one step at full size".into());
            }
            if !(width / 2).is_multiple_of(CANVAS_MULTIPLE)
                || !(height / 2).is_multiple_of(CANVAS_MULTIPLE)
            {
                return Err(format!(
                    "--draft-steps needs a width and height of multiples of {}",
                    2 * CANVAS_MULTIPLE
                )
                .into());
            }
            if !(settings.keyframes.is_empty()
                && settings.references.is_empty()
                && settings.sounds.is_empty()
                && settings.clips.is_empty())
            {
                return Err("--draft-steps cannot be combined with keyframes or references".into());
            }
        }
        let checked = before_lending(&settings)?;
        settings.workers = machines
            .into_iter()
            .map(|(address, units)| {
                let address = match address {
                    Some(address) => address,
                    None => Self::worker_here(options, &settings.token, &cards)?,
                };
                Ok(Machine { address, units })
            })
            .collect::<Result<_, Box<dyn Error>>>()?;
        Ok((settings, checked))
    }
}

#[cfg(feature = "cuda")]
use mmh3_cuda::vae::dwd::DwdFeatures;
#[cfg(feature = "metal")]
use mmh3_metal::vae::dwd::DwdFeatures;

pub(crate) enum SampledVideo {
    Latent(Tensor),
    #[cfg(any(feature = "cuda", feature = "metal"))]
    Dwd(DwdFeatures),
}

/// Samples the final video and audio latents for the latent tool and the CPU leader.
pub fn sample(
    options: &HashMap<&str, &str>,
    settings: &Settings,
) -> Result<(Tensor, Tensor), Box<dyn Error>> {
    if options.contains_key("dwd") {
        return Err("--dwd is for mmh3 generate".into());
    }
    match sample_video(options, settings)? {
        (SampledVideo::Latent(video), audio) => Ok((video, audio)),
        #[cfg(any(feature = "cuda", feature = "metal"))]
        (SampledVideo::Dwd(_), _) => unreachable!("a latent run cannot request DWD"),
    }
}

/// Experimental CLI only. Keep out of the production server's option whitelist.
#[cfg(feature = "metal")]
pub(crate) const POSE_OPTIONS: &[&str] = &[
    "pose-control", "pose-controlnet", "pose-strength", "pose-start", "pose-end",
    "pose-rgb-budget-mib", "pose-block-budget-mib", "pose-cache-dir",
];

#[cfg(feature = "metal")]
struct PoseRequest<'a> {
    video: &'a Path,
    checkpoint: &'a Path,
    schedule: [f32; 3],
    rgb_budget: usize,
    block_budget: usize,
    checkpoint_bytes: u64,
}

#[cfg(feature = "metal")]
impl<'a> PoseRequest<'a> {
    fn parse(options: &HashMap<&str, &'a str>) -> Result<Option<Self>, Box<dyn Error>> {
        if !POSE_OPTIONS.iter().any(|name| options.contains_key(name)) {
            return Ok(None);
        }
        let required = |name| options.get(name).copied().ok_or_else(|| format!("--{name} is required for experimental Pose"));
        let video = Path::new(required("pose-control")?);
        let checkpoint = Path::new(required("pose-controlnet")?);
        if !matches!(options.get("attention").copied(), Some("dense" | "sol"))
            || ["worker", "local-worker", "devices", "dwd", "draft-steps"].into_iter().any(|name| options.contains_key(name))
        {
            return Err("experimental Metal Pose requires explicit --attention dense or sol, no workers, DWD or draft steps".into());
        }
        let time = [option_float(options, "pose-strength", 1.0)?, option_float(options, "pose-start", 0.0)?, option_float(options, "pose-end", 1.0)?];
        let [strength, start, end] = time;
        if !strength.is_finite() || strength < 0. || !(0.0..=1.0).contains(&start)
            || !(start..=1.0).contains(&end) {
            return Err("Pose requires a nonnegative finite strength and 0 <= start <= end <= 1".into());
        }
        let budget = |name, max| -> Result<usize, Box<dyn Error>> {
            let mib = required(name)?.parse::<usize>()?;
            if mib == 0 || mib > max { return Err(format!("--{name} must be in [1, {max}] MiB").into()); }
            Ok(mib * (1 << 20))
        };
        let rgb_budget = budget("pose-rgb-budget-mib", 1664)?;
        let block_budget = budget("pose-block-budget-mib", 1536)?;
        let file = std::fs::metadata(checkpoint)?;
        if !file.is_file() || file.len() == 0 || !std::fs::metadata(video)?.is_file() {
            return Err("Pose needs existing regular video and ControlNet files".into());
        }
        Ok(Some(Self { video, checkpoint, schedule: time, rgb_budget, block_budget, checkpoint_bytes: file.len() }))
    }

    fn guard(&self, options: &HashMap<&str, &str>) -> Result<(), Box<dyn Error>> {
        crate::metal::pose_resource_guard(options, self.checkpoint_bytes)
    }

    // Zero is the A/B negative control: apply the same resource gate and
    // streaming choice but never encode, project, or inject the Pose video.
    fn active(&self) -> bool {
        self.schedule[0] > 0.0
    }
}

#[cfg(feature = "metal")]
pub(crate) fn guard_pose_cli(options: &HashMap<&str, &str>) -> Result<(), Box<dyn Error>> {
    if let Some(pose) = PoseRequest::parse(options)? {
        pose.guard(options)?;
    }
    Ok(())
}

#[cfg(feature = "metal")]
struct PoseFileFingerprint {
    path: std::path::PathBuf,
    meta: std::fs::Metadata,
    hash: String,
}

#[cfg(feature = "metal")]
impl PoseFileFingerprint {
    fn new(path: &Path) -> Result<Self, Box<dyn Error>> {
        // The cache owns no mutable staged model refs; reject symbolic links and device inputs.
        let path = std::fs::canonicalize(path)?;
        let file = std::fs::File::open(&path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() == 0 {
            return Err("Pose cache source must be a nonempty regular file".into());
        }
        let hash = mmh3_input_videotoolbox::sha256_file(&file)?;
        let out = Self { path, meta, hash };
        out.check()?;
        Ok(out)
    }

    fn check(&self) -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::MetadataExt;
        let now = std::fs::symlink_metadata(&self.path)?;
        let identity = |file: &std::fs::Metadata| (
            file.dev(), file.ino(), file.size(), file.mtime(), file.mtime_nsec(), file.ctime(), file.ctime_nsec(),
        );
        if !now.is_file() || identity(&now) != identity(&self.meta) {
            return Err("Pose cache input changed while it was being fingerprinted or used".into());
        }
        Ok(())
    }
}

#[cfg(feature = "metal")]
fn publish_pose_cache(
    directory: &Path,
    target: &Path,
    key: &mmh3_core::controlnet::MetalPoseCacheKey,
    latent: &Tensor,
) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::DirBuilderExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static TEMP: AtomicUsize = AtomicUsize::new(0);
    let staging = directory.join(format!(".pose-{}-{}", std::process::id(), TEMP.fetch_add(1, Ordering::Relaxed)));
    std::fs::DirBuilder::new().mode(0o700).create(&staging)?;
    let temp = staging.join("latent.safetensors");
    let result = (|| -> Result<(), Box<dyn Error>> {
        key.write_temporary(&temp, latent)?;
        match std::fs::hard_link(&temp, target) {
            Ok(()) => {},
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                // Never replace a completed run. Verify the existing entry in case another
                // allowed producer published the same immutable source first.
                key.read(&SafeTensors::open(target)?)?;
            }
            Err(error) => return Err(error.into()),
        }
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(&staging);
    result?;
    cleanup?;
    Ok(())
}

#[cfg(feature = "metal")]
fn encode_pose(
    request: &PoseRequest<'_>, options: &HashMap<&str, &str>, shape: GenerationShape,
) -> Result<Tensor, Box<dyn Error>> {
    use mmh3_core::generation::FPS;
    use mmh3_metal::video_encoder::{DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, MetalVideoEncoder, Temporal, encode_control_canvas};
    request.guard(options)?;
    let started = std::time::Instant::now();
    let vae_path = video_vae_path(options)?;
    let cache = options.get("pose-cache-dir").map(|directory| -> Result<_, Box<dyn Error>> {
        let directory = Path::new(directory).canonicalize()?;
        if !directory.is_dir() { return Err("Pose cache parent must be an existing directory".into()); }
        let pose = PoseFileFingerprint::new(request.video)?;
        let vae = PoseFileFingerprint::new(Path::new(&vae_path))?;
        let grid = shape.video_latent_shape().try_into().map_err(|_| "invalid Pose latent grid")?;
        let key = mmh3_core::controlnet::MetalPoseCacheKey::new(
            &pose.hash, &vae.hash, [shape.frames, shape.height, shape.width, FPS], grid,
        )?;
        let target = directory.join(format!("{}.safetensors", key.cache_key()));
        Ok((directory, pose, vae, key, target))
    }).transpose()?;
    if let Some((_, pose, vae, key, target)) = &cache {
        match std::fs::symlink_metadata(target) {
            Ok(meta) => {
                if !meta.is_file() { return Err("Pose cache entry must be a regular file".into()); }
                let hit = key.read(&SafeTensors::open(target)?)?;
                pose.check()?;
                vae.check()?;
                println!("experimental Metal Pose: cache_hit=true, elapsed_ms={:.2}, grid={:?}", started.elapsed().as_secs_f64() * 1e3, hit.shape);
                return Ok(hit);
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(error.into()),
        }
    }
    request.guard(options)?;
    let fingerprint_ms = started.elapsed().as_secs_f64() * 1e3;
    let (pose_path, model_path) = cache.as_ref().map_or((request.video, Path::new(&vae_path)),
        |(_, pose, vae, _, _)| (pose.path.as_path(), vae.path.as_path()));
    let decode_start = std::time::Instant::now();
    let clip = crate::video::load_control_canvas(pose_path, shape.frames, shape.height, shape.width, FPS, request.rgb_budget)?;
    let decoded_ms = decode_start.elapsed().as_secs_f64() * 1e3;
    let encode_start = std::time::Instant::now();
    let vae_file = SafeTensors::open(model_path)?;
    let encoder = MetalVideoEncoder::load(&vae_file, Temporal::Clip, DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP_MIN)?;
    let latent = encode_control_canvas(&encoder, &clip)?;
    drop(clip);
    drop(encoder);
    let encode_ms = encode_start.elapsed().as_secs_f64() * 1e3;
    // A successful cache hit returns above without allocating a Pose VAE. Only drain
    // reusable encode scratch after the encoder is gone; the latent is a host tensor.
    // The existing Pose guard is evaluated again before loading PreparedControl.
    crate::metal::phase_memory("after_pose_encode")?;
    if let Some((directory, pose, vae, key, target)) = &cache {
        pose.check()?;
        vae.check()?;
        publish_pose_cache(directory, target, key, &latent)?;
    }
    println!("experimental Metal Pose: cache_hit=false, fingerprint_ms={fingerprint_ms:.2}, decode_ms={decoded_ms:.2}, vae_ms={encode_ms:.2}, total_ms={:.2}, grid={:?}", started.elapsed().as_secs_f64() * 1e3, latent.shape);
    Ok(latent)
}

/// Encodes the prompt and samples audio and either video latents or final DWD features.
pub(crate) fn sample_video(
    options: &HashMap<&str, &str>,
    settings: &Settings,
) -> Result<(SampledVideo, Tensor), Box<dyn Error>> {
    use mmh3_core::dit::inputs::{DitInputs, Keyframe, Reference};
    use mmh3_core::dit::sampler::{euler_step, renoise_step};
    use mmh3_core::generation::FPS;
    use mmh3_core::random::NormalSampler;
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference, VisionGrid};
    #[cfg(feature = "cuda")]
    use mmh3_cuda::text_encoder::CudaTextEncoder as TextEncoder;
    #[cfg(feature = "metal")]
    use mmh3_metal::text_encoder::MetalTextEncoder as TextEncoder;
    use std::time::Instant;

    let prompt = match (options.get("prompt"), options.get("prompt-file")) {
        (Some(prompt), None) => Some((*prompt).to_owned()),
        (None, Some(path)) => Some(std::fs::read_to_string(path)?),
        (None, None) => None,
        _ => return Err("pass either --prompt or --prompt-file".into()),
    };
    // The prompt holds the keyframes or the references, whichever the settings have.
    let pictures: Vec<Tensor> = settings
        .keyframes
        .iter()
        .map(|keyframe| &keyframe.picture)
        .chain(&settings.references)
        .map(|picture| picture.to_tensor())
        .collect();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let clip_blocks: Vec<Vec<Tensor>> = settings
        .clips
        .iter()
        .map(|clip| block_frames(&clip.frames, FPS))
        .collect();

    // The pictures come first, then the clips with their soundtracks, then the standalone
    // sounds, the order of the official presentation.
    let mut prompt_references: Vec<PromptReference> = pictures
        .iter()
        .map(|picture| {
            PromptReference::Picture(VisionGrid::for_picture(picture.shape[0], picture.shape[1]))
        })
        .collect();
    for clip in &settings.clips {
        if clip.sound.is_some() {
            prompt_references.push(PromptReference::Sound);
        }
        prompt_references.push(PromptReference::Clip {
            grid: VisionGrid::for_picture(clip.frames.shape[1], clip.frames.shape[2]),
            timestamps: block_seconds(clip.frames.shape[0], FPS),
        });
    }
    prompt_references.extend(settings.sounds.iter().map(|_| PromptReference::Sound));

    // Which DiT a run uses is the settings' business and not the prompt's, so the workers can be
    // told to read it, and this machine can read its own, while the prompt is still encoding.
    let has_references = !(settings.references.is_empty()
        && settings.sounds.is_empty()
        && settings.clips.is_empty());
    let dwd = options.contains_key("dwd");
    if dwd
        && (has_references
            || settings.draft_steps > 0
            || settings.sampler != Sampler::Euler
            || options.get("schedule") != Some(&"pih3")
            || options.get("attention") == Some(&"vsa"))
    {
        return Err(
            "--dwd needs the pi-H3 Euler schedule and FL2VA, with no draft steps or VSA".into(),
        );
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let mut video_features = None;
    let dit_file = if has_references {
        REFERENCE_DIT_FILE
    } else {
        DIT_FILE
    };
    // A prompt of plain text goes to a worker, which reads nothing ahead for it.
    let prompt_on_worker =
        prompt.is_some() && options.get("context").is_none() && prompt_references.is_empty();
    #[allow(unused_mut)]
    let (mut prepared_workers, encoding_slots) =
        prepare_workers(settings, options, dit_file, prompt_on_worker);

    let prepared_keys=["prepared-reference-context","prepared-reference-input","prepared-reference-sha256"];
    let prepared_count=prepared_keys.iter().filter(|&&k|options.contains_key(k)).count();
    if prepared_count!=0 {
        if prepared_count!=3 || options.contains_key("context") || prompt.is_none()
            || settings.references.len()!=1 || !settings.keyframes.is_empty()
            || !settings.clips.is_empty() || !settings.sounds.is_empty() || keeps_models()
            || std::env::var("MMH3_METAL_POSE_RESEARCH").as_deref()!=Ok("1")
        || !prepared_reference_canvas(option_number(options,"width",0)?, option_number(options,"height",0)?, option_number(options,"frames",0)?)
        || !options.contains_key("out")
        {return Err("prepared reference context requires exact single reference/prompt and isolated measured preview".into());}
        #[cfg(not(feature="metal"))]
        return Err("prepared reference context is a local Metal preview research path".into());
    }

    let encode_context = || -> Result<(Tensor, Vec<mmh3_core::dit::timestep::Modality>), String> {
        #[allow(unused_mut)]
        let mut context_modalities = Vec::new();
        #[cfg(feature="metal")]
        if prepared_count==3{
            let (context,modalities)=load_prepared_reference_context(prompt.as_deref().unwrap(),&settings.references[0],
                Path::new(options["prepared-reference-input"]),Path::new(options["prepared-reference-context"]),
                options["prepared-reference-sha256"]).map_err(|e|e.to_string())?;
            println!("verified prepared native INT8 reference context {} exact tokens, modalities reconstructed",context.shape[0]);
            return Ok((context,modalities));
        }

        let encode = || -> Result<Tensor, Box<dyn Error>> {
            Ok(match (prompt, options.get("context")) {
                (Some(prompt), None) => {
                    let started = Instant::now();
                    // A worker that holds the text encoder spares this machine 27 GB and the load, but only
                    // for a prompt of plain text: pictures and clips still go through the vision tower here.
                    if prompt_references.is_empty()
                        && let Some(context) =
                            encode_on_worker(settings, &Tokenizer::h3().encode(&prompt))?
                    {
                        println!(
                            "encoded {} prompt tokens on a worker in {:.1} s",
                            context.shape[0],
                            started.elapsed().as_secs_f64()
                        );
                        context
                    } else {
                        // The prompt is the one thing a machine that runs no block still cannot do
                        // for itself, so a build with no backend asks for a worker by name.
                        #[cfg(not(any(feature = "cuda", feature = "metal")))]
                        return Err(
                            "this build encodes no prompt of its own: name a worker that \
                                    holds the text encoder with --worker"
                                .into(),
                        );
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        let path = option_path(options, "text-encoder", TEXT_ENCODER_FILE)?;
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        let file = SafeTensors::open(Path::new(&path))?;
                        #[cfg(feature = "metal")]
                        let mut encoder = if matches!(std::env::var("MMH3_METAL_BOUNDED_TE").as_deref(), Ok("1")) {
                            TextEncoder::load_bounded(&file)?
                        } else {
                            TextEncoder::load_fitting(&file)?
                        };
                        #[cfg(feature = "cuda")]
                        let encoder = TextEncoder::load_fitting(&file)?;
                        #[cfg(feature = "metal")]
                        encoder.set_precision(
                            crate::metal::default_linear_precision(),
                            crate::metal::attention_precision(options)?,
                        )?;
                        // One prompt reads every layer once, so a Mac that streams the encoder
                        // keeps none of its layers back.
                        #[cfg(feature = "metal")]
                        encoder.read_once();
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        let context = if prompt_references.is_empty() {
                            let ids = Tokenizer::h3().encode(&prompt);
                            encoder.encode(&ids, &[])?.context
                        } else {
                            {
                                use mmh3_core::vision::vision_prompt;
                                #[cfg(feature = "cuda")]
                                use mmh3_cuda::vision::CudaVisionEncoder as VisionEncoder;
                                #[cfg(feature = "metal")]
                                use mmh3_metal::vision::MetalVisionEncoder as VisionEncoder;

                                // One embedding per vision block: the pictures, then the pairs of every clip.
                                // The tower is gone before the prompt encodes, since a Mac that streams
                                // the text encoder keeps back what the free memory allows.
                                let embeddings = if pictures.is_empty() && clip_blocks.is_empty() {
                                    Vec::new()
                                } else {
                                    #[allow(unused_mut)]
                                    let mut vision = VisionEncoder::load(&file)?;
                                    #[cfg(feature = "metal")]
                                    vision.set_precision(
                                        crate::metal::default_linear_precision(),
                                        crate::metal::attention_precision(options)?,
                                    )?;
                                    let mut embeddings = pictures
                                        .iter()
                                        .map(|picture| vision.encode(picture))
                                        .collect::<Result<Vec<_>, _>>()?;
                                    for blocks in &clip_blocks {
                                        for pair in blocks.chunks(2) {
                                            embeddings
                                                .push(vision.encode_frames(&pair[0], &pair[1])?);
                                        }
                                    }
                                    embeddings
                                };
                                let prompt =
                                    vision_prompt(&Tokenizer::h3(), &prompt, &prompt_references);
                                context_modalities = prompt.modalities.clone();
                                encoder.encode_prompt(&prompt, &embeddings, &[])?.context
                            }
                        };
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        println!(
                            "encoded {} prompt tokens with {} pictures, {} clips and {} sounds in {:.1} s",
                            context.shape[0],
                            pictures.len(),
                            settings.clips.len(),
                            settings.sounds.len(),
                            started.elapsed().as_secs_f64()
                        );
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        context
                    }
                }
                (None, Some(path)) => {
                    let file = SafeTensors::open(Path::new(path))?;
                    let mut context = Tensor::load(
                        &file,
                        file.get("context")
                            .ok_or("the context file has no context tensor")?,
                    )?;
                    if context.shape.len() == 3 && context.shape[0] == 1 {
                        context.shape.remove(0);
                    }
                    context
                }
                _ => return Err("pass a prompt or --context, not both".into()),
            })
        };
        let context = encode().map_err(|error| error.to_string())?;
        Ok((context, context_modalities))
    };
    // A run that hands every step to its workers needs the DiT's shape and none of the weights
    // behind it. Opening a checkpoint maps the file, so this costs the header pages and nothing.
    let (config, gated) = dit_shape(options, dit_file)?;
    #[cfg(feature = "metal")]
    let pose_request = PoseRequest::parse(options)?;
    #[cfg(feature = "metal")]
    if let Some(pose) = &pose_request {
        pose.guard(options)?;
        let file = SafeTensors::open(pose.checkpoint)?;
        mmh3_core::controlnet::PrunedControlNet::probe(&file, &config)?;
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let hands_out = !prepared_workers.is_empty();
    // The prompt is encoded before the DiT is read, so the text encoder is gone by the time the
    // DiT arrives and the device holds one checkpoint at a time. The pictures, clips and sounds
    // encode in between, so that a DiT that does not fit keeps back what they leave free.
    let (context, context_modalities) =
        encode_context().map_err(|error| -> Box<dyn Error> { error.into() })?;
    #[cfg(feature = "metal")]
    if options.contains_key("out") {
        crate::metal::phase_memory("after_text")?;
    }
    if options.contains_key("context") && !prompt_references.is_empty() {
        return Err("keyframes and references need a prompt, not --context".into());
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let latents = {
        #[cfg(feature="metal")]
        if ["prepared-reference-latent","prepared-reference-latent-sha256","prepared-reference-vae-sha256"].iter().any(|k|options.contains_key(k)){
            if prepared_count!=3 || settings.seed!=43 || settings.references.len()!=1 || !settings.keyframes.is_empty(){
                return Err("prepared reference latent requires exact verified context and measured seed43".into());
            }
            vec![load_prepared_reference_latent(options)?]
        } else {
            encode_pictures(options, settings.seed, &pictures)?
        }
        #[cfg(not(feature="metal"))]
        {encode_pictures(options,settings.seed,&pictures)?}
    };
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let latents: Vec<Tensor> = Vec::new();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let clip_latents = encode_clips(options, settings.seed, &settings.clips)?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let clip_latents: Vec<Tensor> = Vec::new();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let sound_latents = encode_sounds(options, &settings.sounds)?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let sound_latents: Vec<Tensor> = Vec::new();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let soundtrack_latents = encode_sounds(
        options,
        &settings
            .clips
            .iter()
            .filter_map(|clip| clip.sound.clone())
            .collect::<Vec<_>>(),
    )?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let soundtrack_latents: Vec<Tensor> = Vec::new();
    #[cfg(feature="metal")]
    if std::env::var("MMH3_METAL_MEASURED_22F").as_deref()==Ok("1") {
        // The reference VAE has returned only its small latent. Fence/release
        // its idle GPU scratch before admission of the independent Pose encoder.
        crate::metal::phase_memory("after_reference_media")?;
    }
    #[cfg(feature = "metal")]
    let pose_latent = pose_request.as_ref().filter(|request| request.active())
        .map(|request| encode_pose(request, options, settings.shape)).transpose()?;
    #[cfg(feature = "metal")]
    let pose_control = pose_request.as_ref().zip(pose_latent.as_ref()).map(|(request, latent)| -> Result<_, Box<dyn Error>> {
        request.guard(options)?;
        let target = settings.shape.video_latent_shape().try_into().map_err(|_| "invalid video latent shape")?;
        Ok(mmh3_metal::controlnet::PreparedControl::load(
            SafeTensors::open(request.checkpoint)?, &config, latent, target, request.schedule, request.block_budget,
        )?)
    }).transpose()?;
    #[cfg(feature = "metal")]
    {
        drop(pose_latent);
        if pose_control.is_some() {
            // Fence ControlNet preparation and discard idle upload/projection scratch
            // before DiT loads. PreparedControl still owns its live inputs.
            crate::metal::phase_memory("after_controlnet_load")?;
        }
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let mut dit_key: Option<crate::resident::DitKey> = None;
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let mut dit = match hands_out {
        true => None,
        false => {
            let (loaded, key) = taken_dit(options, dit_file)?;
            dit_key = key;
            Some(loaded)
        }
    };
    // A build with no backend never holds a DiT. `Infallible` says so in the type: there is no
    // value this could be, which is what makes every arm that would use one unreachable here.
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let _dit: Option<std::convert::Infallible> = None;

    let (keyframes, references) = if !has_references {
        let keyframes = settings
            .keyframes
            .iter()
            .zip(latents)
            .map(|(keyframe, latent)| Keyframe {
                frame_index: keyframe.frame_index,
                video: Some(latent),
                audio: None,
            })
            .collect();
        (keyframes, Vec::new())
    } else {
        // The DiT takes the references in the order the prompt introduces them.
        let mut soundtracks = soundtrack_latents.into_iter();
        let references = latents
            .into_iter()
            .map(Reference::Picture)
            .chain(
                settings
                    .clips
                    .iter()
                    .zip(clip_latents)
                    .map(|(clip, video)| Reference::Video {
                        video,
                        audio: clip.sound.as_ref().and_then(|_| soundtracks.next()),
                    }),
            )
            .chain(sound_latents.into_iter().map(Reference::Audio))
            .collect();
        (Vec::new(), references)
    };
    // NOTE: the video noise is drawn before the audio noise, the order of the official pipeline.
    let shape = &settings.shape;
    let mut noise = NormalSampler::new(settings.seed);
    let (full_video_shape, audio_shape) = (shape.video_latent_shape(), shape.audio_latent_shape());
    let video_shape = if settings.draft_steps > 0 {
        let mut draft = full_video_shape.clone();
        draft[2] /= 2;
        draft[3] /= 2;
        draft
    } else {
        full_video_shape.clone()
    };
    let mut video = Tensor::new(
        video_shape.clone(),
        noise.samples(video_shape.iter().product()),
    );
    let mut audio = Tensor::new(
        audio_shape.clone(),
        noise.samples(audio_shape.iter().product()),
    );
    let (steps, seed) = (settings.steps, settings.seed);
    println!(
        "{}×{}, {} frames ({:.2} s), {} text tokens, {steps} steps, seed {seed}",
        shape.width,
        shape.height,
        shape.frames,
        shape.frames as f64 / FPS as f64,
        context.shape[0]
    );

    let sparse = sparse_attention(options, gated)?;
    let schedule = &settings.schedule;
    let mut res_video=mmh3_core::dit::sampler::ResMultistepState::default();
    let mut res_audio=mmh3_core::dit::sampler::ResMultistepState::default();
    prepare_after_prompt(&mut prepared_workers, &encoding_slots, options, dit_file);
    // A run with draft steps opens one session for them and another for the steps at full size,
    // since a session holds one shape. The connections to the workers carry over between them.
    let draft_steps = settings.draft_steps;
    let phases = (draft_steps > 0)
        .then_some(0..draft_steps)
        .into_iter()
        .chain(std::iter::once(draft_steps..steps));
    let mut workers = prepared_workers;
    for phase in phases {
        // Draft steps fall short of the length below which Sol-Attn stays dense, which keeps a
        // small canvas exact. Their layout is redrawn at full size, so they go sparse anyway.
        let sparse = match sparse {
            Some(sparse) if phase.end <= settings.draft_steps => Some(SparseAttention {
                min_tokens: 0,
                ..sparse
            }),
            sparse => sparse,
        };
        // A machine that can take a share of every step, and a run whose shape one can be cut out
        // of.
        let mut target = shard_target(
            settings,
            options,
            &config,
            sparse.as_ref(),
            &context,
            &context_modalities,
            &video,
            &audio,
            &keyframes,
            &references,
            std::mem::take(&mut workers),
        );
        let mut sharing = match &mut target {
            Some(target) => {
                match crate::worker::Coordinator::open(
                    &mut target.workers,
                    &target.open,
                    &target.payload,
                ) {
                    Ok(coordinator) => Some(Sharing::With(Box::new(coordinator))),
                    Err(error) => {
                        eprintln!("warning: opening a shared run: {error}");
                        None
                    }
                }
            }
            None => None,
        };
        // A run that meant to hand every step out and could not takes the steps itself, which is
        // the fallback everything else a worker does already has. Under a process that keeps its
        // models the DiT a worker's session kept comes out of the table instead of the disk.
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if dit.is_none() && !matches!(sharing, Some(Sharing::With(_))) {
            let (loaded, key) = taken_dit(options, dit_file)?;
            dit_key = key;
            dit = Some(loaded);
        }
        #[cfg(feature = "metal")]
        let prepared = match &dit {
            Some(dit) => Some(dit.prepare_text(&context)?),
            None => None,
        };
        for step in phase {
            let started = Instant::now();
            let inputs = DitInputs {
                video: video.clone(),
                audio: audio.clone(),
                context: context.clone(),
                context_modalities: context_modalities.clone(),
                keyframes: keyframes.clone(),
                references: references.clone(),
                sigma: schedule.video[step],
                shift_video: settings.shift_video,
                shift_audio: settings.shift_audio,
            };
            let step_sparse = sparse.filter(|settings| settings.applies_to_step(step, steps));
            // The velocity of this step and, where a whole one ran here, what Sol-Attn routed.
            let (velocity, routed): (mmh3_core::shard::Velocity, Option<f64>) = match &mut sharing {
                // Every rank runs the same step over its own rows, and the exchanges inside the
                // blocks keep the attention whole. A rank that fails takes the run with it: there
                // is no halfway through a step to fall back from.
                Some(Sharing::With(coordinator)) => {
                    let velocity = crate::worker::step_shard(
                        coordinator,
                        &config,
                        &inputs,
                        step_sparse.as_ref(),
                        step,
                    )?;
                    (velocity, None)
                }
                // A run that shares a step with nobody takes the whole one, which on Metal goes
                // through the text this run refined once rather than through the DiT directly.
                None => {
                    #[cfg(not(any(feature = "cuda", feature = "metal")))]
                    {
                        return Err(
                            "this build runs no step of its own: name a worker with --worker"
                                .into(),
                        );
                    }
                    #[cfg(any(feature = "cuda", feature = "metal"))]
                    {
                        #[cfg(feature = "cuda")]
                        let outputs = {
                            let dit = dit
                                .as_ref()
                                .ok_or("a step to take here and no DiT to take it")?;
                            if dwd && step + 1 == steps {
                                let (outputs, features) =
                                    dit.forward_dwd(&inputs, step_sparse.as_ref())?;
                                video_features = Some(features);
                                outputs
                            } else {
                                dit.forward(&inputs, &[], step_sparse.as_ref())?
                            }
                        };
                        #[cfg(feature = "metal")]
                        let outputs = {
                            let prepared = prepared
                                .as_ref()
                                .ok_or("a step to take here and no DiT to take it")?;
                            if let Some(pose) = &pose_request {
                                pose.guard(options)?;
                            }
                            if dwd && step + 1 == steps {
                                let (outputs, features) =
                                    prepared.forward_dwd(&inputs, step_sparse.as_ref())?;
                                video_features = Some(features);
                                outputs
                            } else if let Some(control) = &pose_control {
                                prepared.forward_controlled_sparse(&inputs, control, step_sparse.as_ref())?
                            } else {
                                prepared.forward(&inputs, &[], step_sparse.as_ref())?
                            }
                        };
                        (whole_velocity(&outputs), outputs.routed_fraction)
                    }
                }
            };
            // NOTE: the fresh noise of the re-noise rule continues the stream of the initial noise,
            // video before audio. The last step lands on the clean latent, which the Euler step
            // reaches too, so it draws no noise.
            // The enlargement after the last draft step says its own time, so the step leaves it out.
            let mut enlarging = 0.0;
            if step + 1 == settings.draft_steps {
                // The clean latent the draft predicts, enlarged to the full canvas and noised to
                // the next sigma, starts the steps at full size.
                let (sigma, sigma_next) = (schedule.video[step], schedule.video[step + 1]);
                for (value, &slope) in video.data.iter_mut().zip(&velocity.video) {
                    *value -= sigma * slope;
                }
                let enlarged = Instant::now();
                video = enlarge_draft(options, &video, full_video_shape[2], full_video_shape[3])?;
                enlarging = enlarged.elapsed().as_secs_f64();
                let fresh = noise.samples(video.data.len());
                for (value, fresh) in video.data.iter_mut().zip(fresh) {
                    *value = (1.0 - sigma_next) * *value + sigma_next * fresh;
                }
                let (sigma, sigma_next) = (schedule.audio[step], schedule.audio[step + 1]);
                if settings.sampler == Sampler::Renoise {
                    let fresh = noise.samples(audio.data.len());
                    renoise_step(&mut audio.data, &velocity.audio, &fresh, sigma, sigma_next);
                } else {
                    euler_step(&mut audio.data, &velocity.audio, sigma, sigma_next);
                }
            } else if settings.sampler == Sampler::ResMultistep {
                res_video.step(&mut video.data, &velocity.video, schedule.video[step],schedule.video[step+1])?;
                res_audio.step(&mut audio.data, &velocity.audio, schedule.audio[step],schedule.audio[step+1])?;
            } else if settings.sampler == Sampler::Renoise && step + 1 < steps {
                let fresh = noise.samples(video.data.len());
                renoise_step(
                    &mut video.data,
                    &velocity.video,
                    &fresh,
                    schedule.video[step],
                    schedule.video[step + 1],
                );
                let fresh = noise.samples(audio.data.len());
                renoise_step(
                    &mut audio.data,
                    &velocity.audio,
                    &fresh,
                    schedule.audio[step],
                    schedule.audio[step + 1],
                );
            } else {
                // DWD replaces the last video velocity with features for its pixel refiner.
                if !velocity.video.is_empty() {
                    euler_step(
                        &mut video.data,
                        &velocity.video,
                        schedule.video[step],
                        schedule.video[step + 1],
                    );
                }
                euler_step(
                    &mut audio.data,
                    &velocity.audio,
                    schedule.audio[step],
                    schedule.audio[step + 1],
                );
            }
            let routing = routed.map_or(String::new(), |fraction| {
                match step_sparse.map(|s| s.method) {
                    Some(SparseMethod::Veda { .. }) => {
                        format!(", Veda kept {:.1}% of the video tiles", 100.0 * fraction)
                    }
                    _ => format!(", Sol-Attn routed {:.1}%", 100.0 * fraction),
                }
            });
            let draft = if step < settings.draft_steps {
                " (draft)"
            } else {
                ""
            };
            let seconds = started.elapsed().as_secs_f64() - enlarging;
            println!(
                "step {}/{steps}{draft} at sigma {:.4} in {seconds:.1} s{routing}",
                step + 1,
                schedule.video[step],
            );
            reached(Progress {
                step: step + 1,
                steps,
                seconds,
            });
        }
        // The session closes before its connections go on to the next phase's.
        drop(sharing);
        if let Some(target) = target {
            workers = target.workers;
        }
    }
    #[cfg(feature = "cuda")]
    save_algorithm_cache();
    // A process that keeps its models puts the DiT back into the table of its device, so that the
    // request after this one runs its steps on the weights, the patches and the GPU buffers that
    // are already on the device instead of reading the checkpoint again.
    #[cfg(feature="metal")]
    if pose_sweep_active() {
        if dit_key.is_some() { return Err("pose sweep must own isolated bounded DiT".into()); }
        if let Some(model)=dit.take() {
            model.device().synchronize()?;
            POSE_SWEEP_DIT.with(|s|*s.borrow_mut()=Some(model));
            eprintln!("native_pose_sweep_retained_bounded_dit=true");
        }
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    if let (Some(dit), Some(key)) = (dit.take(), dit_key.take()) {
        crate::resident::Table::new(crate::resident::current_device())
            .borrow()
            .keep_dit(key, dit);
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    if let Some(features) = video_features {
        return Ok((SampledVideo::Dwd(features), audio));
    }
    Ok((SampledVideo::Latent(video), audio))
}

/// The clean latent of the last draft step at `height × width`: through the latent upscaler of
/// `--latent-upscaler`, and bilinearly without one.
pub fn enlarge_draft(
    options: &HashMap<&str, &str>,
    latent: &Tensor,
    height: usize,
    width: usize,
) -> Result<Tensor, Box<dyn Error>> {
    #[cfg(feature = "cuda")]
    use mmh3_cuda::latent_upscaler::CudaLatentUpscaler as LatentUpscaler;
    #[cfg(feature = "metal")]
    use mmh3_metal::latent_upscaler::MetalLatentUpscaler as LatentUpscaler;

    #[cfg(any(feature = "cuda", feature = "metal"))]
    if let Some(path) =
        crate::models::model_file(options, "latent-upscaler", &["latent_upscale_models"])?
    {
        if !LatentUpscaler::supported() {
            return Err("this GPU cannot run the latent upscaler".into());
        }
        let path = Path::new(&path);
        let started = std::time::Instant::now();
        // A process that keeps its models keeps the upscaler with them, in the table of the device
        // this run computes on.
        let enlarged = if KEEPS_MODELS.load(std::sync::atomic::Ordering::Relaxed) {
            let key = crate::worker::digest(&SafeTensors::open(path)?);
            crate::resident::Table::new(crate::resident::current_device())
                .with_room(|models| Ok(models.latent_upscaler(path, key)?.upscale(latent)?))?
        } else {
            LatentUpscaler::load(&SafeTensors::open(path)?)?.upscale(latent)?
        };
        println!(
            "enlarged the draft with the latent upscaler in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        return Ok(enlarged);
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    if options.contains_key("latent-upscaler") {
        return Err("this build runs no latent upscaler".into());
    }
    println!("enlarged the draft bilinearly");
    Ok(mmh3_core::dit::latent::resize_video(latent, height, width))
}

/// Asks the first worker that holds the text encoder, or returns `None` so the caller encodes here.
/// A worker that fails is reported and skipped: a generation never depends on one.
///
/// Nothing in this is a backend's. It asked on one of them only because the client it uses was
/// that backend's once, and a machine with the smaller memory is the one that most wants the text
/// encoder to load somewhere else.
fn encode_on_worker(settings: &Settings, ids: &[u32]) -> Result<Option<Tensor>, Box<dyn Error>> {
    use crate::worker::{TEXT_ENCODER_ROLE as ROLE, Worker};
    use mmh3_core::worker::CAPABILITY_ENCODE_TEXT;

    for address in settings.workers_for(CAPABILITY_ENCODE_TEXT) {
        let mut worker = match Worker::connect(address, &settings.token) {
            Ok(worker) => worker,
            // A machine that cannot be reached at all offered nothing, so the next one is asked.
            Err(error) => {
                eprintln!("warning: worker {address}: {error}");
                continue;
            }
        };
        if !worker.serves(CAPABILITY_ENCODE_TEXT) || worker.checkpoint(ROLE).is_none() {
            continue;
        }
        return worker
            .encode_text(ROLE, ids)
            .map(Some)
            .map_err(|error| format!("the prompt on {address}: {error}").into());
    }
    Ok(None)
}

/// The posterior means of the reference sounds, `[latent channels, stereo channels, frames]` each.
/// They take no condition noise, as the reference pipeline leaves reference audio clean.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_sounds(
    options: &HashMap<&str, &str>,
    sounds: &[Tensor],
) -> Result<Vec<Tensor>, Box<dyn Error>> {
    use mmh3_core::audio::LATENT_RATE;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::audio_encoder::CudaAudioEncoder as AudioEncoder;
    #[cfg(feature = "metal")]
    use mmh3_metal::audio_encoder::MetalAudioEncoder as AudioEncoder;
    use std::time::Instant;

    if sounds.is_empty() {
        return Ok(Vec::new());
    }
    let started = Instant::now();
    let path = option_path(options, "audio-vae", AUDIO_VAE_FILE)?;
    let encoder = AudioEncoder::load(&SafeTensors::open(Path::new(&path))?, "")?;
    let latents = sounds
        .iter()
        .map(|waveform| encoder.encode(waveform))
        .collect::<Result<Vec<Tensor>, _>>()?;
    let frames: usize = latents.iter().map(|latent| latent.shape[2]).sum();
    println!(
        "encoded {} sounds, {:.2} s of audio, in {:.1} s",
        latents.len(),
        frames as f64 / LATENT_RATE as f64,
        started.elapsed().as_secs_f64()
    );
    Ok(latents)
}

/// The latents of the reference clips, sampled from the video VAE's posterior and mixed with the
/// condition noise, as the reference pictures are.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_clips(
    options: &HashMap<&str, &str>,
    seed: u64,
    clips: &[ReferenceClip],
) -> Result<Vec<Tensor>, Box<dyn Error>> {
    use mmh3_core::dit::timestep::VIDEO_CONDITION_TIMESTEP;
    use mmh3_core::random::NormalSampler;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::video_encoder::{
        CudaVideoEncoder as VideoEncoder, DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, Temporal,
    };
    #[cfg(feature = "metal")]
    use mmh3_metal::video_encoder::{
        DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, MetalVideoEncoder as VideoEncoder, Temporal,
    };
    use std::time::Instant;

    if clips.is_empty() {
        return Ok(Vec::new());
    }
    let started = Instant::now();
    let path = video_vae_path(options)?;
    let encoder = VideoEncoder::load(
        &SafeTensors::open(Path::new(&path))?,
        Temporal::Clip,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_OVERLAP_MIN,
    )?;
    let mut noise = NormalSampler::new(seed ^ KEYFRAME_NOISE_STREAM ^ CLIP_NOISE_STREAM);
    let latents = clips
        .iter()
        .map(|clip| {
            let posterior = encoder.encode_clip(&clip.frames)?;
            let count = posterior.mean.data.len();
            let mut latent = posterior
                .sampled_latent(&NormalSampler::new(KEYFRAME_POSTERIOR_SEED).samples(count));
            for (value, noise) in latent.data.iter_mut().zip(noise.samples(count)) {
                *value =
                    VIDEO_CONDITION_TIMESTEP * *value + (1.0 - VIDEO_CONDITION_TIMESTEP) * noise;
            }
            Ok(latent)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let frames: usize = clips.iter().map(|clip| clip.frames.shape[0]).sum();
    println!(
        "encoded {} clips, {frames} frames, with {path} in {:.1} s",
        latents.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(latents)
}

/// The latents of keyframes or reference pictures as the DiT sees them: a sample of the video VAE's
/// posterior for each picture with 0.1% of noise mixed in.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_pictures(
    options: &HashMap<&str, &str>,
    seed: u64,
    pictures: &[Tensor],
) -> Result<Vec<Tensor>, Box<dyn Error>> {
    use mmh3_core::dit::timestep::VIDEO_CONDITION_TIMESTEP;
    use mmh3_core::random::NormalSampler;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::video_encoder::{
        CudaVideoEncoder as VideoEncoder, DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, Temporal,
    };
    #[cfg(feature = "metal")]
    use mmh3_metal::video_encoder::{
        DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, MetalVideoEncoder as VideoEncoder, Temporal,
    };
    use std::time::Instant;

    if pictures.is_empty() {
        return Ok(Vec::new());
    }
    let started = Instant::now();
    let path = video_vae_path(options)?;
    let encoder = VideoEncoder::load(
        &SafeTensors::open(Path::new(&path))?,
        Temporal::Frame,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_OVERLAP_MIN,
    )?;
    let mut noise = NormalSampler::new(seed ^ KEYFRAME_NOISE_STREAM);
    let latents = pictures
        .iter()
        .map(|picture| {
            let posterior = encoder.encode_picture(picture)?;
            let count = posterior.mean.data.len();
            let mut latent = posterior
                .sampled_latent(&NormalSampler::new(KEYFRAME_POSTERIOR_SEED).samples(count));
            for (value, noise) in latent.data.iter_mut().zip(noise.samples(count)) {
                *value =
                    VIDEO_CONDITION_TIMESTEP * *value + (1.0 - VIDEO_CONDITION_TIMESTEP) * noise;
            }
            Ok(latent)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    println!(
        "encoded {} pictures with {path} in {:.1} s",
        latents.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(latents)
}

/// The velocity a whole step answered with, in the words a shared one answers in, so that the
/// step loop reads one thing whichever way the step was taken.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn whole_velocity(outputs: &crate::worker::DitStep) -> mmh3_core::shard::Velocity {
    mmh3_core::shard::Velocity {
        video: outputs.video.clone(),
        audio: outputs.audio.clone(),
    }
}

/// The DiT's shape and whether it carries VSA gates, from the checkpoint headers alone. A patch
/// may add the gates, so the patch's header is read beside the DiT's: the shape a leader hands out
/// has to be the shape its workers will load, adapters and all.
fn dit_shape(
    options: &HashMap<&str, &str>,
    dit_file: &str,
) -> Result<(mmh3_core::dit::config::DitConfig, bool), Box<dyn Error>> {
    use mmh3_core::dit::config::DitConfig;
    use mmh3_core::safetensors::SafeTensors;

    let path = crate::models::option_path(options, "dit", dit_file)?;
    let file = SafeTensors::open(std::path::Path::new(&path))?;
    let config = DitConfig::of(&file, "").map_err(|error| format!("reading {path}: {error}"))?;
    let mut gated = DitConfig::gated(&file, "");
    for name in ["patch", "lora"] {
        if let Some(path) = crate::models::model_file(options, name, &["patches", "loras"])?
            && let Ok(file) = SafeTensors::open(std::path::Path::new(&path))
        {
            // A patch names the DiT's tensors under the prefix the backends strip as they apply
            // one, so its gates are only there.
            gated = gated || DitConfig::gated(&file, "diffusion_model.");
        }
    }
    Ok((config, gated))
}

/// A worker that will take a share of every step, ready to open. Held apart from the exchange
/// because the exchange borrows it for the whole run.
struct ShardTarget {
    workers: Vec<crate::worker::Worker>,
    open: Vec<mmh3_core::worker::OpenSession>,
    payload: Vec<u8>,
}

/// Connects to the workers a shared-out run would use and names the DiT it will share, so that
/// they read it while this machine still has a prompt to encode. The connections are the ones the
/// session opens on, since what a worker reads early is only there for the connection it came on.
///
/// The card that encodes the prompt, when `prompt_on_worker` says a worker does, is not told, for
/// any slot on it. Its reads take turns, so the DiT read ahead would only hold the prompt up, and
/// on a card without the room for both it would be let go for the text encoder and read again for
/// the steps. Those slots come back as indices, for `prepare_after_prompt`.
fn prepare_workers(
    settings: &Settings,
    options: &HashMap<&str, &str>,
    dit_file: &str,
    prompt_on_worker: bool,
) -> (Vec<crate::worker::Worker>, Vec<usize>) {
    use crate::worker::{TEXT_ENCODER_ROLE, Worker};
    use mmh3_core::worker::{CAPABILITY_DIT_SHARD, CAPABILITY_ENCODE_TEXT};

    let ranks = settings.workers_for(CAPABILITY_DIT_SHARD);
    if ranks.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let Some(checkpoint) = dit_checkpoint(options, dit_file) else {
        return (Vec::new(), Vec::new());
    };
    // The machine `encode_on_worker` asks first, which is the one that encodes.
    let encoder = prompt_on_worker
        .then(|| {
            settings
                .workers_for(CAPABILITY_ENCODE_TEXT)
                .first()
                .copied()
        })
        .flatten();
    // A connection per card, since each card of a worker is a rank of its own.
    let mut workers = Vec::new();
    let mut encoding = Vec::new();
    for address in ranks {
        let cards = match Worker::connect_every_card(address, &settings.token) {
            Ok(cards) => cards,
            Err(error) => {
                eprintln!("warning: worker {address}: {error}");
                continue;
            }
        };
        // The first slot is the one `encode_on_worker` asks, and every slot on its card shares its
        // turns at reading.
        let encoding_card = cards.first().map(|worker| worker.welcome.card);
        for mut worker in cards {
            if !worker.serves(CAPABILITY_DIT_SHARD) {
                continue;
            }
            let encodes = encoder == Some(address)
                && Some(worker.welcome.card) == encoding_card
                && worker.serves(CAPABILITY_ENCODE_TEXT)
                && worker.checkpoint(TEXT_ENCODER_ROLE).is_some();
            if encodes {
                encoding.push(workers.len());
                workers.push(worker);
                continue;
            }
            if let Err(error) = worker.prepare(&checkpoint) {
                eprintln!("warning: worker {}: {error}", worker.name());
                continue;
            }
            workers.push(worker);
        }
    }
    (workers, encoding)
}

/// The DiT a run shares, as the workers name it.
fn dit_checkpoint(
    options: &HashMap<&str, &str>,
    dit_file: &str,
) -> Option<mmh3_core::worker::Checkpoint> {
    let path = crate::models::option_path(options, "dit", dit_file).ok()?;
    match mmh3_core::safetensors::SafeTensors::open(std::path::Path::new(&path)) {
        Ok(file) => Some(mmh3_core::worker::Checkpoint {
            role: "dit.h3".to_owned(),
            digest: crate::worker::digest(&file),
        }),
        Err(error) => {
            eprintln!("warning: reading {path}: {error}");
            None
        }
    }
}

/// Tells the slots on the card that encoded the prompt to read the DiT, now that the prompt is
/// done. A slot whose process has another card that read it ahead copies it from that card, and
/// this waits for the copy, since the other card's session would otherwise take its DiT out of
/// reach first. Any other slot reads it as its session opens.
fn prepare_after_prompt(
    workers: &mut [crate::worker::Worker],
    encoding: &[usize],
    options: &HashMap<&str, &str>,
    dit_file: &str,
) {
    if encoding.is_empty() {
        return;
    }
    let Some(checkpoint) = dit_checkpoint(options, dit_file) else {
        return;
    };
    for &index in encoding {
        let (process, card) = (workers[index].welcome.process, workers[index].welcome.card);
        let read_ahead = workers.iter().enumerate().any(|(other, worker)| {
            !encoding.contains(&other)
                && worker.welcome.process == process
                && worker.welcome.card != card
        });
        if !read_ahead {
            continue;
        }
        let worker = &mut workers[index];
        if let Err(error) = worker
            .prepare(&checkpoint)
            .and_then(|()| worker.ping().map(drop))
        {
            eprintln!("warning: worker {}: {error}", worker.name());
        }
    }
}

/// The first worker that can take a share of the DiT, or `None` to keep the whole step here.
#[allow(clippy::too_many_arguments)]
fn shard_target(
    settings: &Settings,
    options: &HashMap<&str, &str>,
    config: &mmh3_core::dit::config::DitConfig,
    sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    context: &Tensor,
    context_modalities: &[mmh3_core::dit::timestep::Modality],
    video: &Tensor,
    audio: &Tensor,
    keyframes: &[mmh3_core::dit::inputs::Keyframe],
    references: &[mmh3_core::dit::inputs::Reference],
    workers: Vec<crate::worker::Worker>,
) -> Option<ShardTarget> {
    use crate::worker::{digest, session_conditions, session_payload};
    use mmh3_core::dit::inputs::DitInputs;
    use mmh3_core::dit::layout::PackedLayout;
    use mmh3_core::shard::Shard;
    use mmh3_core::worker::{CAPABILITY_DIT_SHARD, Checkpoint, OpenSession};

    // A machine that only encodes the prompt and decodes some chunks is worth 9% of a run, which
    // is not worth a second machine. Sharing every step is worth 35%, so a machine named with no
    // units of its own takes a rank as well.
    if settings.workers_for(CAPABILITY_DIT_SHARD).is_empty() {
        // Nobody may be asked for a step, so every one of them runs here.
        return None;
    }
    if sparse.is_some_and(|sparse| matches!(sparse.method, SparseMethod::Veda { .. })) {
        eprintln!("note: Veda runs every step on this machine, since workers do not run it yet");
        return None;
    }
    let file = if references.is_empty() {
        crate::models::DIT_FILE
    } else {
        crate::models::REFERENCE_DIT_FILE
    };
    let path = crate::models::option_path(options, "dit", file).ok()?;
    // The LoRAs and patches this run added, in the order `load_dit` adds them. A worker that
    // cannot find one refuses the session rather than running a different DiT.
    let adapters = match session_adapters(options) {
        Ok(adapters) => adapters,
        Err(error) => {
            eprintln!("warning: naming the adapters for a worker: {error}");
            return None;
        }
    };
    let file = mmh3_core::safetensors::SafeTensors::open(std::path::Path::new(&path)).ok()?;
    let checkpoint = Checkpoint {
        role: "dit.h3".to_owned(),
        digest: digest(&file),
    };
    drop(file);

    // The workers `prepare_workers` reached, which are already reading this DiT.
    let mut workers = workers;
    // What each rank says it can do. This machine is not one of them: it hands the work out and
    // puts the answers together, and runs no block of its own.
    let mut measured: Vec<Option<mmh3_core::worker::Speed>> =
        workers.iter().map(|worker| worker.speed()).collect();
    // A machine that says nothing cannot be given a share in proportion to it. Where some
    // measured and some did not, the ones that did not take no share of a step rather than an
    // equal one on no evidence: a share too large for a machine holds every other rank at every
    // barrier of every block. They are still asked for a prompt and for chunks. Where none
    // measured, which is a cluster whose backend cannot measure itself, the shares stay even,
    // since machines that all say nothing are most likely alike.
    if measured.iter().any(Option::is_some) && measured.iter().any(Option::is_none) {
        let refused: Vec<String> = workers
            .iter()
            .filter(|worker| worker.speed().is_none())
            .map(crate::worker::Worker::name)
            .collect();
        if !refused.is_empty() {
            println!(
                "{} takes no share of a step, since it measures nothing to cut one by",
                refused.join(", ")
            );
        }
        let mut keep = measured.iter().map(Option::is_some).collect::<Vec<bool>>();
        keep.reverse();
        workers.retain(|_| keep.pop().unwrap_or(false));
        measured.retain(Option::is_some);
    }
    if workers.is_empty() {
        println!("no worker can take a share of a step, so the DiT stays here");
        return None;
    }
    // A rank that cannot be filled is one the run does without: the ranks are what the machines
    // that answered add up to, not what the arguments named.
    let ranks = workers.len();
    let inputs = DitInputs {
        video: video.clone(),
        audio: audio.clone(),
        context: context.clone(),
        context_modalities: context_modalities.to_vec(),
        keyframes: keyframes.to_vec(),
        references: references.to_vec(),
        sigma: 1.0,
        shift_video: settings.shift_video,
        shift_audio: settings.shift_audio,
    };
    let tokens = PackedLayout::for_inputs(&inputs).len();
    let shape = |dimensions: &[usize]| -> Vec<u32> {
        dimensions.iter().map(|value| *value as u32).collect()
    };
    // A block is two kinds of work and a machine is not equally good at both. The projections
    // and the MLP follow a rank's tokens, and attention follows its heads, since a rank attends
    // its own heads over the whole sequence however few tokens it carries. So the two axes are
    // cut by their own measurements. A machine that measured no attention is priced by its
    // product on both, which is what every cut did before.
    let products: Vec<f64> = measured
        .iter()
        .map(|speed| speed.map_or(1.0, |speed| speed.gemm_tops as f64))
        .collect();
    let attentions: Vec<f64> = measured
        .iter()
        .zip(&products)
        .map(
            |(speed, product)| match speed.map(|speed| speed.attention_tops as f64) {
                Some(attention) if attention > 0.0 => attention,
                _ => *product,
            },
        )
        .collect();
    let shard = if measured.iter().all(Option::is_some) && ranks > 0 {
        let say = |what: &str, weights: &[f64]| {
            format!(
                "{what} {}",
                weights
                    .iter()
                    .map(|weight| format!("{weight:.0}"))
                    .collect::<Vec<String>>()
                    .join(", ")
            )
        };
        println!(
            "the shares follow what the machines measured: {}, {} TOPS",
            say("tokens by", &products),
            say("heads by", &attentions)
        );
        Shard::weighted(0, &products, &attentions, tokens, config.heads, 1)
    } else {
        println!("every machine takes the same share, since none of them measures itself");
        Shard::even(0, ranks, tokens, config.heads, 1)
    };
    let spans: Vec<mmh3_core::worker::ShardSpan> = shard
        .tokens
        .iter()
        .zip(&shard.heads)
        .map(|(tokens, heads)| mmh3_core::worker::ShardSpan {
            tokens: [tokens.start as u32, tokens.end as u32],
            heads: [heads.start as u32, heads.end as u32],
        })
        .collect();
    // The ranks that answer from one process find each other by the run and trade through their
    // cards, so every rank is told the process of every other.
    let run = crate::worker::random_id();
    let processes: Vec<u64> = workers
        .iter()
        .map(|worker| worker.welcome.process)
        .collect();
    let open = |rank: usize| -> Option<OpenSession> {
        Some(OpenSession {
            checkpoint: checkpoint.clone(),
            ranks: ranks as u32,
            rank: rank as u32,
            video_shape: shape(&video.shape).try_into().ok()?,
            audio_shape: shape(&audio.shape).try_into().ok()?,
            context_shape: shape(&context.shape).try_into().ok()?,
            shift_video: settings.shift_video,
            shift_audio: settings.shift_audio,
            steps: settings.steps as u32,
            sparse: crate::worker::sparse_settings(sparse),
            conditions: session_conditions(keyframes, references),
            adapters: adapters.clone(),
            shard: spans.clone(),
            precision: attention_precision(options),
            run,
            processes: processes.clone(),
        })
    };
    let open: Option<Vec<OpenSession>> = (0..ranks).map(open).collect();
    let open = open?;
    println!(
        "{} takes every step, {tokens} tokens split {ranks} ways",
        workers
            .iter()
            .map(crate::worker::Worker::name)
            .collect::<Vec<_>>()
            .join(", ")
    );
    Some(ShardTarget {
        workers,
        open,
        payload: session_payload(context, context_modalities, keyframes, references),
    })
}

/// The DiT a run on this machine computes with. Under a process that keeps its models it comes out
/// of the table of models already on the device, so that a request after the first runs its steps
/// on the weights, the patches and the GPU buffers of the request before it instead of reading the
/// checkpoint again. Everywhere else — and wherever a kept DiT is not the one this run asks for, a
/// Veda predictor would have to go into it, or NVFP4 weights would stay in it — it is read from
/// the disk as before. The key the run puts it back under comes back with it, if there is one.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn taken_dit(
    options: &HashMap<&str, &str>,
    dit_file: &str,
) -> Result<(crate::resident::Dit, Option<crate::resident::DitKey>), Box<dyn Error>> {
    let plain = || load_dit(options, "dit", dit_file);
    #[cfg(feature="metal")]
    if pose_sweep_active() {
        if let Some(dit)=POSE_SWEEP_DIT.with(|s|s.borrow_mut().take()) {
            eprintln!("native_pose_sweep_reused_bounded_dit_and_lora=true");
            return Ok((dit,None));
        }
        return Ok((plain()?,None));
    }

    if !keeps_models()
        // Veda's predictor is a part of a DiT that a load sets, and the session of a worker never
        // carries one.
        || options.get("attention") == Some(&"veda")
    {
        return Ok((plain()?, None));
    }
    #[cfg(feature = "cuda")]
    if options
        .get("linear-precision")
        .is_some_and(|precision| *precision != "int8")
    {
        // A kept DiT runs INT8 linear layers, since other precisions would stay in it for the
        // runs after this one.
        return Ok((plain()?, None));
    }
    #[cfg(feature = "metal")]
    crate::metal::validate_step_options(options)?;
    // `dit_file` is the default name; the run's actual checkpoint comes from `--dit` or the
    // models directory, exactly as `load_dit` resolves it.
    let path = option_path(options, "dit", dit_file)?;
    let file = SafeTensors::open(Path::new(&path))?;
    let (key, adapters) = crate::image::dit_key(&file, options)?;
    let mut table = crate::resident::Table::new(crate::resident::current_device());
    let mut models = table.borrow();
    // Adapters only ever add, so a kept DiT whose adapters begin this run's takes the rest.
    let (mut dit, applied) = match models.take_dit() {
        Some((kept, dit)) if key.builds_on(&kept) => {
            println!(
                "reusing the DiT kept in the table, {} of its {} adapters already applied",
                kept.adapters.len(),
                adapters.len()
            );
            (dit, kept.adapters.len())
        }
        other => {
            drop(other);
            let started = std::time::Instant::now();
            let dit = models.read_fitting(
                || crate::resident::Dit::load(&file, ""),
                || crate::resident::Dit::load_fitting(&file, ""),
            )?;
            println!(
                "loaded {path} in {:.1} s",
                started.elapsed().as_secs_f64()
            );
            (dit, 0)
        }
    };
    for (adapter_path, adapter) in &adapters[applied..] {
        let started = std::time::Instant::now();
        let layers = crate::worker::add_adapter(
            &mut dit,
            &SafeTensors::open(Path::new(adapter_path))?,
            adapter,
        )?;
        println!(
            "added {adapter_path} to {layers} layers at strength {} in {:.1} s",
            adapter.strength,
            started.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "cuda")]
    {
        use mmh3_cuda::attention::AttentionPrecision;
        dit.set_attention_precision(
            match options.get("attention-precision").copied().unwrap_or("bf16") {
                "bf16" => AttentionPrecision::Bf16,
                "int8-fp8" => AttentionPrecision::Int8Fp8,
                other => {
                    return Err(format!(
                        "--attention-precision must be bf16 or int8-fp8, not {other}"
                    )
                    .into())
                }
            },
        );
    }
    #[cfg(feature = "metal")]
    {
        dit.set_linear_precision(crate::metal::linear_precision(options)?)?;
        dit.set_attention_precision(crate::metal::attention_precision(options)?)?;
    }
    Ok((dit, Some(key)))
}

/// The LoRAs and patches of `--patch` and `--lora`, as a session names them: by the digest of the
/// file, since the machines name the files differently.
fn session_adapters(
    options: &HashMap<&str, &str>,
) -> Result<Vec<mmh3_core::worker::Adapter>, Box<dyn Error>> {
    use crate::models::model_file;
    use mmh3_core::worker::Adapter;

    let mut adapters = Vec::new();
    // A patch applies as adapters at full strength, before the LoRA.
    let wanted = [
        (
            model_file(options, "patch", &["patches", "loras"])?,
            1.0,
            "adapter",
        ),
        (
            model_file(options, "lora", &["loras"])?,
            option_float(options, "lora-strength", 1.0)?,
            options.get("lora-mode").copied().unwrap_or("adapter"),
        ),
    ];
    for (path, strength, mode) in wanted {
        let Some(path) = path else {
            continue;
        };
        adapters.push(Adapter {
            digest: crate::worker::digest(&SafeTensors::open(Path::new(&path))?),
            strength,
            mode: if mode == "merge" {
                Adapter::MERGE
            } else {
                Adapter::ADAPTER
            },
        });
    }
    Ok(adapters)
}

/// How a step is shared out. There is one way now: every step goes to the workers, and this
/// machine puts the parts back together.
enum Sharing<'a> {
    With(Box<crate::worker::Coordinator<'a>>),
}

/// How a session says this run attends, which only one backend offers a choice about. It comes
/// from the option rather than from a loaded DiT, since a leader that hands every step out has
/// none to ask.
#[cfg(feature = "cuda")]
fn attention_precision(options: &HashMap<&str, &str>) -> u8 {
    match options.get("attention-precision").copied() {
        Some("int8-fp8") => 1,
        _ => 0,
    }
}

#[cfg(not(feature = "cuda"))]
fn attention_precision(_options: &HashMap<&str, &str>) -> u8 {
    0
}

#[cfg(all(test, feature = "metal"))]
#[test]
fn pose_cache_hash_tracks_bytes_and_refuses_modified_input() {
    let staging = tempfile::tempdir().unwrap();
    let source = staging.path().join("pose");
    std::fs::write(&source, b"abc").unwrap();
    let a = PoseFileFingerprint::new(&source).unwrap();
    assert_eq!(a.hash, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    a.check().unwrap();
    std::fs::write(&source, b"abd").unwrap();
    assert!(a.check().is_err());
    let b = PoseFileFingerprint::new(&source).unwrap();
    assert_ne!(a.hash, b.hash);
}

#[cfg(all(test, feature = "metal"))]
#[test]
fn pose_cache_publication_is_non_overwriting() {
    let staging = tempfile::tempdir().unwrap();
    let target = staging.path().join("pose.safetensors");
    let dims = [1, 2, 2, 2];
    let key = mmh3_core::controlnet::MetalPoseCacheKey::new(
        &"a".repeat(64), &"b".repeat(64), [5, 32, 32, 24], dims,
    ).unwrap();
    let first = Tensor::new(dims.to_vec(), vec![1.; 8]);
    let second = Tensor::new(dims.to_vec(), vec![2.; 8]);
    publish_pose_cache(staging.path(), &target, &key, &first).unwrap();
    publish_pose_cache(staging.path(), &target, &key, &second).unwrap();
    assert_eq!(key.read(&SafeTensors::open(&target).unwrap()).unwrap(), first);
    assert_eq!(std::fs::read_dir(staging.path()).unwrap().count(), 1);
}

#[cfg(all(test, feature = "metal"))]
#[test]
fn pose_local_attention_policy_accepts_only_dense_or_sol() {
    // Only parser policy: an existing regular file suffices for metadata.
    // No model/Metal initialization is called by PoseRequest::parse.
    let opts = |attention: &'static str| HashMap::from([
        ("attention", attention), ("pose-control", "Cargo.toml"),
        ("pose-controlnet", "Cargo.toml"), ("pose-rgb-budget-mib", "96"),
        ("pose-block-budget-mib", "768"),
    ]);
    assert!(PoseRequest::parse(&opts("dense")).unwrap().is_some());
    assert!(PoseRequest::parse(&opts("sol")).unwrap().is_some());
    let mut zero = opts("sol");
    zero.insert("pose-strength", "0");
    assert!(!PoseRequest::parse(&zero).unwrap().unwrap().active());
    zero.insert("pose-strength", "1");
    assert!(PoseRequest::parse(&zero).unwrap().unwrap().active());
    zero.insert("pose-strength", "-1");
    assert!(PoseRequest::parse(&zero).is_err());
    for rejected in ["vsa", "veda", ""] {
        assert!(PoseRequest::parse(&opts(rejected)).is_err());
    }
    let mut worker = opts("sol");
    worker.insert("worker", "unused");
    assert!(PoseRequest::parse(&worker).is_err());
    let mut no_attention = opts("sol");
    no_attention.remove("attention");
    assert!(PoseRequest::parse(&no_attention).is_err());
}

#[cfg(feature="metal")]
fn load_prepared_reference_latent(options:&HashMap<&str,&str>)->Result<Tensor,Box<dyn Error>>{
    use std::io::{Read,Seek,SeekFrom};
    use std::os::unix::fs::MetadataExt;
    let get=|k|options.get(k).copied().ok_or_else(||format!("missing {k}"));
    let vae=video_vae_path(options)?;
    let fingerprint=PoseFileFingerprint::new(Path::new(&vae))?;
    if !fingerprint.hash.eq_ignore_ascii_case(get("prepared-reference-vae-sha256")?){
        return Err("prepared reference latent VAE digest mismatch".into());
    }
    let mut f=std::fs::File::open(get("prepared-reference-latent")?)?;
    let before=f.metadata()?;
    const SIZE:usize=24*34*8*4;
    if before.len()!=SIZE as u64 || !mmh3_input_videotoolbox::sha256_file(&f)?.eq_ignore_ascii_case(get("prepared-reference-latent-sha256")?){
        return Err("prepared reference latent digest or shape mismatch".into());
    }
    f.seek(SeekFrom::Start(0))?;let mut bytes=Vec::new();f.read_to_end(&mut bytes)?;
    let after=f.metadata()?;fingerprint.check()?;
    if before.ino()!=after.ino() || before.len()!=after.len() || before.mtime()!=after.mtime() || before.mtime_nsec()!=after.mtime_nsec() || bytes.len()!=SIZE{
        return Err("prepared latent changed during read".into());
    }
    let data:Vec<_>=bytes.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
    if data.iter().any(|v|!v.is_finite()){return Err("prepared latent is nonfinite".into());}
    println!("verified prepared reference VAE latent [24,1,34,8], original seed43");
    Ok(Tensor::new(vec![24,1,34,8],data))
}

// Both exact 22-frame canvases are explicit isolated research cases.
// The handoff still reconstructs the reference RGB, tokens, positions and
// modalities and checks SHA; only matching reference geometry may reuse it.
fn prepared_reference_canvas(w: usize,h: usize,f: usize)->bool {
    f==22 && matches!((w,h),(512,288)|(1344,768))
}

#[cfg(test)]
#[test]
fn hd22_reference_canvas_preserves_measured_reference_geometry() {
    use mmh3_core::picture::reference_size;
    assert_eq!(reference_size(144,534,512,288),reference_size(144,534,1344,768));
    assert_eq!(reference_size(144,534,1344,768),(128,544));
    assert!(prepared_reference_canvas(1344,768,22));
    assert!(!prepared_reference_canvas(1344,768,124));
    assert!(!prepared_reference_canvas(960,544,22));
}

/// Verified local handoff from the already encoded text phase. The serialized token ids,
/// rotary positions, resized RGB and context digest must all match; existing generic
/// --context-with-reference rejection remains unchanged. This helper does not manufacture
/// vision conditioning or infer modalities from untrusted context shape.
#[cfg(feature="metal")]
fn load_prepared_reference_context(prompt:&str,picture:&mmh3_core::picture::Picture,input:&Path,context:&Path,expected_sha:&str)
    ->Result<(Tensor,Vec<mmh3_core::dit::timestep::Modality>),Box<dyn Error>> {
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference,VisionGrid,vision_prompt};
    use std::io::{Read,Seek,SeekFrom};
    use std::os::unix::fs::MetadataExt;
    let (rw,rh)=(picture.width,picture.height);
    if (rw,rh)!=(128,544){return Err("prepared preview context requires measured 128x544 reference".into());}
    let grid=VisionGrid::for_picture(rh,rw);
    let tokens=vision_prompt(&Tokenizer::h3(),prompt,&[PromptReference::Picture(grid)]);
    if tokens.ids.len()!=421 || tokens.picture_starts.len()!=1{
        return Err("prepared preview context requires measured 421-token prompt".into());
    }
    let mut evidence=Vec::new();
    for v in [421u32,rw as u32,rh as u32,grid.width as u32,grid.height as u32,tokens.picture_starts[0]as u32,(tokens.picture_starts[0]+grid.tokens())as u32] {
        evidence.extend_from_slice(&v.to_le_bytes());
    }
    for id in &tokens.ids{evidence.extend_from_slice(&id.to_le_bytes());}
    for axis in 0..3{for p in &tokens.positions{evidence.extend_from_slice(&(p[axis]as f32).to_le_bytes());}}
    evidence.extend_from_slice(&picture.pixels);
    if std::fs::metadata(input)?.len()!=evidence.len()as u64 || std::fs::read(input)?!=evidence{
        return Err("prepared reference input differs from exact tokens, positions or RGB".into());
    }
    let mut f=std::fs::File::open(context)?;
    let before=f.metadata()?;
    if before.len()!=421*5120*4 || expected_sha.len()!=64 || !expected_sha.bytes().all(|b|b.is_ascii_hexdigit()){
        return Err("invalid prepared context length or digest".into());
    }
    let sha=mmh3_input_videotoolbox::sha256_file(&f)?;
    if !sha.eq_ignore_ascii_case(expected_sha){return Err("prepared context SHA256 mismatch".into());}
    f.seek(SeekFrom::Start(0))?;
    let mut bytes=Vec::new();f.read_to_end(&mut bytes)?;
    let after=f.metadata()?;
    if before.ino()!=after.ino() || before.len()!=after.len() || before.mtime()!=after.mtime() || before.mtime_nsec()!=after.mtime_nsec() || bytes.len()!=421*5120*4{
        return Err("prepared context changed during read".into());
    }
    let data:Vec<_>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect();
    if data.iter().any(|v|!v.is_finite()){return Err("prepared context contains nonfinite values".into());}
    Ok((Tensor::new(vec![421,5120],data),tokens.modalities))
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "exact local input and context from independently verified INT8 trace"]
fn native_prepared_reference_context_checks_exact_input_and_digest(){
    let picture=load_picture(Path::new(&std::env::var("MMH3_NVFP4_TEST_REF").unwrap())).unwrap().resize(128,544);
    let prompt=std::fs::read_to_string(std::env::var("MMH3_NVFP4_TEST_PROMPT").unwrap()).unwrap();
    let input=std::env::var("MMH3_PREPARED_INPUT").unwrap();
    let context=std::env::var("MMH3_PREPARED_CONTEXT").unwrap();
    let sha=std::env::var("MMH3_PREPARED_SHA").unwrap();
    let (tensor,modalities)=load_prepared_reference_context(&prompt,&picture,Path::new(&input),Path::new(&context),&sha).unwrap();
    assert_eq!(tensor.shape,[421,5120]);assert_eq!(modalities.len(),421);
    assert!(load_prepared_reference_context("different prompt",&picture,Path::new(&input),Path::new(&context),&sha).is_err());
    let mut changed=picture.clone();changed.pixels[0]^=1;
    assert!(load_prepared_reference_context(&prompt,&changed,Path::new(&input),Path::new(&context),&sha).is_err());
    assert!(load_prepared_reference_context(&prompt,&picture,Path::new(&input),Path::new(&context),&"0".repeat(64)).is_err());
    println!("exact 421 token reference handoff, wrong RGB/token/digest rejected");
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "CPU-only oracle input export; does not test Metal quality"]
fn native_reference_encoder_oracle_input_only() {
    use mmh3_core::picture::reference_size;
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference, VisionGrid, vision_prompt};
    let ref_path=std::env::var("MMH3_NVFP4_TEST_REF").unwrap();
    let prompt=std::fs::read_to_string(std::env::var("MMH3_NVFP4_TEST_PROMPT").unwrap()).unwrap();
    let picture=load_picture(Path::new(&ref_path)).unwrap();
    let (rw,rh)=reference_size(picture.width,picture.height,512,288);
    let resized=picture.resize(rw,rh);
    let prompt=vision_prompt(&Tokenizer::h3(),&prompt,&[PromptReference::Picture(VisionGrid::for_picture(rh,rw))]);
    assert_eq!(prompt.ids.len(),421,"reference preprocessing differs from A baseline");
    {
        let path=std::env::var_os("MMH3_NVFP4_ORACLE_INPUT").expect("explicit output path");
        use std::io::Write;
        let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();
        let grid=VisionGrid::for_picture(rh,rw);
        assert_eq!(prompt.picture_starts.len(),1);
        for v in [421u32,rw as u32,rh as u32,grid.width as u32,grid.height as u32,prompt.picture_starts[0] as u32,(prompt.picture_starts[0]+grid.tokens()) as u32] { f.write_all(&v.to_le_bytes()).unwrap(); }
        for id in &prompt.ids {f.write_all(&id.to_le_bytes()).unwrap();}
        for axis in 0..3 {for p in &prompt.positions {f.write_all(&(p[axis] as f32).to_le_bytes()).unwrap();}}
        f.write_all(&resized.pixels).unwrap(); f.sync_all().unwrap();
        println!("oracle_input tokens=421 resized={rw}x{rh} vision_span={}..{}",prompt.picture_starts[0],prompt.picture_starts[0]+grid.tokens());
    }
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "existing operator-supplied same-model checkpoints, prompt and reference; full native encoder only"]
fn native_reference_encoder_nvfp4_vs_int8() {
    use mmh3_core::picture::reference_size;
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference, VisionGrid, vision_prompt};
    use mmh3_metal::{text_encoder::MetalTextEncoder,vision::MetalVisionEncoder,LinearPrecision,AttentionPrecision};
    let paths=[std::env::var("MMH3_NVFP4_TEST_INT8").unwrap(),std::env::var("MMH3_NVFP4_TEST_CHECKPOINT").unwrap()];
    let ref_path=std::env::var("MMH3_NVFP4_TEST_REF").unwrap();
    let prompt=std::fs::read_to_string(std::env::var("MMH3_NVFP4_TEST_PROMPT").unwrap()).unwrap();
    let picture=load_picture(Path::new(&ref_path)).unwrap();
    let (rw,rh)=reference_size(picture.width,picture.height,512,288);
    let resized=picture.resize(rw,rh);
    let picture=resized.to_tensor();
    let prompt=vision_prompt(&Tokenizer::h3(),&prompt,&[PromptReference::Picture(VisionGrid::for_picture(rh,rw))]);
    assert_eq!(prompt.ids.len(),421,"reference preprocessing differs from A baseline");
    assert_eq!(std::env::var("MMH3_METAL_TEXT_PHASE_PROBE").as_deref(),Ok("1"));
    mmh3_metal::set_allocation_limit(4usize<<30);
    let mut reference_values=Vec::new();let mut contexts=Vec::new();let mut layer_values=Vec::new();
    for (tier,path) in paths.iter().enumerate() {
        let start=std::time::Instant::now();
        let file=SafeTensors::open(Path::new(path)).unwrap();
        let mut text=MetalTextEncoder::load_bounded(&file).unwrap();
        text.read_once(); text.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();
        let dev=mmh3_metal::Device::shared().unwrap();
        let ref_embeddings={
            let vision_start=std::time::Instant::now();
            let mut v=MetalVisionEncoder::load(&file).unwrap();
            v.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();
            let emb=v.encode(&picture).unwrap();
            let mut values=vec![emb.merged.to_f32().unwrap()];
            for deep in &emb.deepstack {values.push(deep.to_f32().unwrap());}
            assert!(values.iter().flatten().all(|v|v.is_finite()));
            reference_values.push(values);
            println!("tier={tier} visual_tokens={} vision_ms={} peak_metal={}",emb.tokens,vision_start.elapsed().as_millis(),dev.stats().peak_allocated_bytes);
            emb
        };
        let released=dev.release_idle().unwrap();
        println!("tier={tier} vision_owner_dropped idle_pool_receipt={released:?}");
        assert_eq!(mmh3_metal::host_memory()[3],Some(1),"memory pressure not normal after vision encoding");
        let blocks=std::env::var("MMH3_NVFP4_TEST_LAST_LAYER_INT8").ok().map(|v|v.parse::<usize>().unwrap()).unwrap_or(0);
        let captures=[0,9,19,29,39,40,41,42,43,44,45,46,47,48,49];
        let encoding=if tier==1 && blocks!=0 {
            let last_file=SafeTensors::open(Path::new(&paths[0])).unwrap();
            let mut last=MetalTextEncoder::load_bounded(&last_file).unwrap();
            last.read_once();last.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();
            println!("mixed_precision=INT8_final_blocks={blocks}");
            text.encode_prompt_with_final_layer(&prompt,&[ref_embeddings],&captures,&last,blocks).unwrap()
        }else{text.encode_prompt(&prompt,&[ref_embeddings],&captures).unwrap()};
        layer_values.push(encoding.layers);
        let context=encoding.context;
        assert_eq!(context.shape,[421,5120]);assert!(context.data.iter().all(|v|v.is_finite()));
        if let Some(dir)=std::env::var_os("MMH3_NVFP4_ORACLE_DIR") {
            use std::io::Write;
            let path=Path::new(&dir).join(if tier==0 {"mac-int8.f32"} else {"mac-nvfp4.f32"});
            let mut f=std::io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap());
            for v in &context.data {f.write_all(&v.to_le_bytes()).unwrap();} f.flush().unwrap();
            let source=std::fs::read(Path::new(&dir).join(if tier==0 {"oda-int8.bf16"} else {"oda-nvfp4.bf16"})).unwrap();
            assert_eq!(source.len(),421*5120*2);
            let oda:Vec<f32>=source.chunks_exact(2).map(|b|f32::from_bits((u16::from_le_bytes([b[0],b[1]]) as u32)<<16)).collect();
            let cos=|a:&[f32],b:&[f32]|{let(mut xy,mut xx,mut yy)=(0f64,0f64,0f64);for(&x,&y)in a.iter().zip(b){let(x,y)=(x as f64,y as f64);xy+=x*y;xx+=x*x;yy+=y*y;}xy/(xx*yy).sqrt()};
            let mut rows:Vec<_>=context.data.chunks_exact(5120).zip(oda.chunks_exact(5120)).enumerate().map(|(i,(a,b))|(i,cos(a,b))).collect();
            println!("crossplatform tier={tier} global={:.8} token18={:.8} token81={:.8}",cos(&context.data,&oda),rows[18].1,rows[81].1);rows.sort_by(|a,b|a.1.total_cmp(&b.1));println!("crossplatform tier={tier} worst={:?}",&rows[..5]);
        }
        contexts.push(context.data);
        drop(text); drop(file);
        let released=dev.release_idle().unwrap();
        let [_,fp,swap,pressure]=mmh3_metal::host_memory();
        println!("tier={tier} complete_tokens=421 elapsed_ms={} receipt={released:?} peak={} footprint={fp:?} swap={swap:?} pressure={pressure:?}",start.elapsed().as_millis(),dev.stats().peak_allocated_bytes);
    }
    let cosine=|a:&[f32],b:&[f32]|{assert_eq!(a.len(),b.len());let(mut xy,mut xx,mut yy)=(0f64,0f64,0f64);for(&x,&y)in a.iter().zip(b){let(x,y)=(x as f64,y as f64);xy+=x*y;xx+=x*x;yy+=y*y;}xy/(xx*yy).sqrt()};
    assert_eq!(reference_values[0].len(),reference_values[1].len());
    for(i,(a,b)) in reference_values[0].iter().zip(&reference_values[1]).enumerate(){let c=cosine(a,b);println!("visual_output={i} cosine={c:.8}");assert!(c>0.995,"visual parity below gate");}
    let global=cosine(&contexts[0],&contexts[1]);
    let mut per_token:Vec<_>=contexts[0].chunks_exact(5120).zip(contexts[1].chunks_exact(5120)).enumerate().map(|(index,(a,b))| (index,cosine(a,b),a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt(),b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt())).collect();
    per_token.sort_by(|a,b|a.1.total_cmp(&b.1));
    let min=per_token[0].1;
    for &(i,c,n0,n1) in per_token.iter().take(5){println!("worst_token index={i} id={} position={:?} modality={:?} cosine={c:.6} norm_int8={n0:.6} norm_nvfp4={n1:.6}",prompt.ids[i],prompt.positions[i],prompt.modalities.get(i));}
    for ((l0,a),(l1,b)) in layer_values[0].iter().zip(&layer_values[1]){
        assert_eq!(l0,l1);
        let min=a.data.chunks_exact(5120).zip(b.data.chunks_exact(5120)).map(|(a,b)|cosine(a,b)).fold(1.0f64,f64::min);
        println!("layer_comparison={l0} global_cosine={:.6} min_token={min:.6} token81={:.6}",cosine(&a.data,&b.data),cosine(&a.data[81*5120..82*5120],&b.data[81*5120..82*5120]));
    }
    println!("full text+reference context cosine={global:.6} minimum_per_token={min:.6}");
    assert!(global>0.98 && min>0.95,"end-to-end context parity gate failed");
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "existing same-model BF16 checkpoint; streams one block at a time, compares saved contexts"]
fn native_reference_encoder_bf16_oracle() {
    use mmh3_core::picture::reference_size;
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference, VisionGrid, vision_prompt};
    use mmh3_metal::{text_encoder::MetalTextEncoder,vision::MetalVisionEncoder,LinearPrecision,AttentionPrecision};
    let checkpoint=std::env::var("MMH3_NVFP4_BF16_CHECKPOINT").unwrap();
    let ref_path=std::env::var("MMH3_NVFP4_TEST_REF").unwrap();
    let prompt=std::fs::read_to_string(std::env::var("MMH3_NVFP4_TEST_PROMPT").unwrap()).unwrap();
    let picture=load_picture(Path::new(&ref_path)).unwrap();
    let (rw,rh)=reference_size(picture.width,picture.height,512,288);
    let picture=picture.resize(rw,rh).to_tensor();
    let prompt=vision_prompt(&Tokenizer::h3(),&prompt,&[PromptReference::Picture(VisionGrid::for_picture(rh,rw))]);
    assert_eq!(prompt.ids.len(),421);
    assert_eq!(std::env::var("MMH3_METAL_TEXT_PHASE_PROBE").as_deref(),Ok("1"));
    mmh3_metal::set_allocation_limit(4usize<<30);
    let start=std::time::Instant::now();
    let file=SafeTensors::open(Path::new(&checkpoint)).unwrap();
    assert_eq!(file.get("model.layers.0.self_attn.q_proj.weight").unwrap().dtype,mmh3_core::safetensors::DType::BF16);
    let mut text=MetalTextEncoder::load_bounded(&file).unwrap();
    text.read_once();text.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();
    let dev=mmh3_metal::Device::shared().unwrap();
    let reference={let mut v=MetalVisionEncoder::load(&file).unwrap();v.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();v.encode(&picture).unwrap()};
    dev.release_idle().unwrap();
    assert_eq!(mmh3_metal::host_memory()[3],Some(1));
    let out=text.encode_prompt(&prompt,&[reference],&[]).unwrap().context;
    assert_eq!(out.shape,[421,5120]);assert!(out.data.iter().all(|v|v.is_finite()));
    drop(text);drop(file);let receipt=dev.release_idle().unwrap();
    println!("bf16_oracle elapsed_ms={} peak={} receipt={receipt:?}",start.elapsed().as_millis(),dev.stats().peak_allocated_bytes);
    let path=std::env::var_os("MMH3_NVFP4_ORACLE_DIR").unwrap();
    let cosine=|a:&[f32],b:&[f32]|{let(mut xy,mut xx,mut yy)=(0f64,0f64,0f64);for(&x,&y)in a.iter().zip(b){let(x,y)=(x as f64,y as f64);xy+=x*y;xx+=x*x;yy+=y*y;}xy/(xx*yy).sqrt()};
    for name in ["mac-int8.f32","mac-nvfp4.f32"] {
        let bytes=std::fs::read(Path::new(&path).join(name)).unwrap();assert_eq!(bytes.len(),out.data.len()*4);
        let values:Vec<_>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut rows:Vec<_>=out.data.chunks_exact(5120).zip(values.chunks_exact(5120)).enumerate().map(|(i,(a,b))|(i,cosine(a,b))).collect();
        println!("bf16_vs={name} global={:.8} token18={:.8} token81={:.8}",cosine(&out.data,&values),rows[18].1,rows[81].1);rows.sort_by(|a,b|a.1.total_cmp(&b.1));println!("bf16_vs={name} min_rows={:?}",&rows[..5]);
    }
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "existing checkpoints and same exact private 421-token input; explicit bounded trace or same-input block replay"]
fn native_reference_encoder_trace() {
    use mmh3_core::picture::reference_size;
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference, VisionGrid, vision_prompt};
    use mmh3_core::tensor::Tensor;
    use mmh3_metal::{text_encoder::MetalTextEncoder,vision::MetalVisionEncoder,LinearPrecision,AttentionPrecision};
    use std::io::Write;
    let checkpoint=std::env::var("MMH3_TEXT_TRACE_CHECKPOINT").unwrap();
    let ref_path=std::env::var("MMH3_NVFP4_TEST_REF").unwrap();
    let prompt=std::fs::read_to_string(std::env::var("MMH3_NVFP4_TEST_PROMPT").unwrap()).unwrap();
    let picture=load_picture(Path::new(&ref_path)).unwrap();
    let (rw,rh)=reference_size(picture.width,picture.height,512,288);
    let picture=picture.resize(rw,rh).to_tensor();
    let prompt=vision_prompt(&Tokenizer::h3(),&prompt,&[PromptReference::Picture(VisionGrid::for_picture(rh,rw))]);
    assert_eq!(prompt.ids.len(),421);
    assert_eq!(std::env::var("MMH3_METAL_TEXT_PHASE_PROBE").as_deref(),Ok("1"));
    mmh3_metal::set_allocation_limit(4usize<<30);
    let start=std::time::Instant::now();
    let file=SafeTensors::open(Path::new(&checkpoint)).unwrap();
    let mut text=MetalTextEncoder::load_bounded(&file).unwrap();
    text.read_once();text.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();
    let dev=mmh3_metal::Device::shared().unwrap();
    let [_,_,swap0,pressure0]=mmh3_metal::host_memory();let outs0=mmh3_metal::vm_counters()[5];
    assert_eq!(pressure0,Some(1));
    let replay=std::env::var_os("MMH3_TEXT_TRACE_REPLAY_INPUT");
    let output=if let Some(path)=replay {
        let layer=std::env::var("MMH3_TEXT_TRACE_REPLAY_LAYER").unwrap().parse::<usize>().unwrap();
        let bytes=std::fs::read(path).unwrap();assert_eq!(bytes.len(),421*5120*4);
        let data=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        assert!(data.iter().all(|v|v.is_finite()));
        let input=Tensor::new(vec![421,5120],data);
        println!("text trace same-input block replay layer={layer}");
        text.trace_text_block(&input,&prompt.positions,layer).unwrap()
    } else {
        let reference={let mut v=MetalVisionEncoder::load(&file).unwrap();v.set_precision(LinearPrecision::Int8,AttentionPrecision::Fp16).unwrap();v.encode(&picture).unwrap()};
        dev.release_idle().unwrap();
        assert_eq!(mmh3_metal::host_memory()[3],Some(1));
        text.encode_prompt(&prompt,&[reference],&[]).unwrap().context
    };
    assert_eq!(output.shape,[421,5120]);assert!(output.data.iter().all(|v|v.is_finite()));
    let dir=std::env::var_os("MMH3_METAL_TEXT_TRACE_DIR").unwrap();
    let mut f=std::io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&dir).join("final-context.f32")).unwrap());
    for v in output.data{f.write_all(&v.to_le_bytes()).unwrap();}f.flush().unwrap();
    drop(text);drop(file);let receipt=dev.release_idle().unwrap();
    let [_,fp,swap,pressure]=mmh3_metal::host_memory();let outs=mmh3_metal::vm_counters()[5];
    println!("text_trace complete elapsed_ms={} peak={} receipt={receipt:?} footprint={fp:?} swap={swap:?} pressure={pressure:?} swapouts={outs:?}",start.elapsed().as_millis(),dev.stats().peak_allocated_bytes);
    assert!(matches!((pressure,swap,swap0,outs,outs0),(Some(1),Some(s),Some(s0),Some(o),Some(o0)) if s.saturating_sub(s0)<=512*(1<<20)&&o.saturating_sub(o0)<=16384));
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "CPU-only comparison of two explicit local trace directories; no model load"]
fn native_reference_trace_compare() {
    use std::collections::BTreeMap;
    let one=std::env::var_os("MMH3_TRACE_COMPARE_REFERENCE").unwrap();
    let two=std::env::var_os("MMH3_TRACE_COMPARE_CANDIDATE").unwrap();
    let files=|dir:&std::ffi::OsStr| {
        std::fs::read_dir(dir).unwrap().map(|p|p.unwrap()).filter(|p|p.file_type().unwrap().is_file()).filter_map(|p|{
            let name=p.file_name().into_string().ok()?;
            if !name.ends_with(".f32"){return None;}
            Some((name,p.path()))
        }).collect::<BTreeMap<_,_>>()
    };
    let refs=files(&one);let candidates=files(&two);
    let mut compared=0;
    for (name,from) in refs{
        let Some(to)=candidates.get(&name) else{continue;};
        let a=std::fs::read(from).unwrap();let b=std::fs::read(to).unwrap();
        assert_eq!(a.len(),b.len(),"{name}");assert!(a.len()>0 && a.len()%4==0);
        let(mut xx,mut yy,mut xy,mut err,mut max)=(0f64,0f64,0f64,0f64,0f64);
        for (x,y) in a.chunks_exact(4).zip(b.chunks_exact(4)){
            let(x,y)=(f32::from_le_bytes(x.try_into().unwrap())as f64,f32::from_le_bytes(y.try_into().unwrap())as f64);
            assert!(x.is_finite()&&y.is_finite(),"{name}");let delta=x-y;
            xx+=x*x;yy+=y*y;xy+=x*y;err+=delta*delta;max=max.max(delta.abs());
        }
        let cos=if xx>0.&&yy>0.{Some(xy/(xx*yy).sqrt())}else{None};
        let rel=if xx>0.{Some((err/xx).sqrt())}else{None};
        println!("same_name_trace={name} cosine={cos:?} relative_l2={rel:?} max_abs={max:.8} values={}",a.len()/4);
        compared+=1;
    }
    assert!(compared>0,"no comparable traces");
    println!("trace_records_compared={compared}; name/shape match only; layout equivalence and numerical quality require separate verification");
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "CPU-only native RMSNorm independent check on actual existing gamma bytes and captured row"]
fn native_reference_norm_oracle() {
    use mmh3_core::{direct_file::DirectFile,numeric::bf16_to_f32,safetensors::{SafeTensors,DType}};
    let root=std::env::var_os("MMH3_TRACE_NORM_ROOT").unwrap();
    let root=Path::new(&root);
    let base=std::env::var("MMH3_NVFP4_BF16_CHECKPOINT").unwrap();
    let packed=std::env::var("MMH3_NVFP4_TEST_CHECKPOINT").unwrap();
    let read_row=|dir:&str,stage:&str|{
        let bytes=std::fs::read(root.join(dir).join(format!("L48.{stage}.r81.5120.f32"))).unwrap();
        assert_eq!(bytes.len(),5120*4);
        bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())as f64).collect::<Vec<_>>()
    };
    for (norm,stage,input) in [("input_layernorm","input_norm","input"),("post_attention_layernorm","post_norm","after_attention")] {
        let mut gammas=Vec::new();
        for (path,dir) in [(&base,"bf16-slab-replay"),(&packed,"nvfp4-replay")] {
            let file=SafeTensors::open(Path::new(path)).unwrap();
            let reader=DirectFile::open_buffered(Path::new(path)).unwrap();assert!(reader.has_cache_bypass());
            let name=format!("model.layers.48.{norm}.weight");
            let info=file.get(&name).unwrap();assert_eq!(info.dtype,DType::BF16);assert_eq!(info.shape,[5120]);
            let mut raw=vec![0;info.byte_count()];
            assert_eq!(reader.read_at(file.file_offset(info),&mut raw).unwrap(),raw.len());
            let gamma:Vec<_>=raw.chunks_exact(2).map(|v|bf16_to_f32(u16::from_le_bytes(v.try_into().unwrap()))as f64).collect();
            let x=read_row(dir,input);let observed=read_row(dir,stage);
            let rms=(x.iter().map(|x|x*x).sum::<f64>()/x.len()as f64+1e-6).sqrt();
            let expected:Vec<_>=x.iter().zip(&gamma).map(|(&x,&g)|x*g/rms).collect();
            let norm=expected.iter().map(|x|x*x).sum::<f64>();
            let err=expected.iter().zip(&observed).map(|(&a,&b)|(a-b).powi(2)).sum::<f64>();
            let max=expected.iter().zip(&observed).map(|(&a,&b)|(a-b).abs()).fold(0f64,f64::max);
            let rel=(err/norm).sqrt();
            println!("actual_cpu_rmsnorm {dir} {stage} relative_l2={rel:.10} max_abs={max:.10}");
            assert!(rel<1e-6,"Metal norm differs from same weight/input CPU reference");
            gammas.push(gamma);
        }
        let a=&gammas[0];let b=&gammas[1];let xx=a.iter().map(|x|x*x).sum::<f64>();let yy=b.iter().map(|x|x*x).sum::<f64>();
        let xy=a.iter().zip(b).map(|(&a,&b)|a*b).sum::<f64>();
        let err=a.iter().zip(b).map(|(&a,&b)|(a-b).powi(2)).sum::<f64>();
        println!("actual_weight_gamma {norm} cosine={:.9} relative_l2={:.9}",xy/(xx*yy).sqrt(),(err/xx).sqrt());
    }
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "real existing video VAE and ODA same reference; only the 22-frame pipeline reference latent phase, no generation"]
fn native_22f_reference_video_vae_phase() {
    use mmh3_core::picture::reference_size;
    let path=std::env::var("MMH3_NVFP4_TEST_REF").unwrap();
    let picture=load_picture(Path::new(&path)).unwrap();
    let (rw,rh)=reference_size(picture.width,picture.height,512,288);
    assert_eq!((rw,rh),(128,544));
    let input=picture.resize(rw,rh).to_tensor();
    let model=std::env::var("MMH3_TEST_VIDEO_VAE").unwrap();
    let prepared_out=std::env::var_os("MMH3_TEST_PREPARED_REF_LATENT");
    let fingerprint=if prepared_out.is_some(){Some(PoseFileFingerprint::new(Path::new(&model)).unwrap())}else{None};
    let options=std::collections::HashMap::from([("video-vae",model.as_str())]);
    mmh3_metal::set_allocation_limit(4usize<<30);
    let [_,_,swap0,pressure0]=mmh3_metal::host_memory();let outs0=mmh3_metal::vm_counters()[5];
    assert_eq!(pressure0,Some(1));
    let started=std::time::Instant::now();
    let result=encode_pictures(&options,43,&[input]).unwrap();
    assert_eq!(result.len(),1);
    assert!(result[0].data.iter().all(|v|v.is_finite()));
    if let Some(path)=prepared_out{
        use std::io::Write;
        assert_eq!(result[0].shape,[24,1,34,8]);
        let mut file=std::io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap());
        for &v in &result[0].data{file.write_all(&v.to_le_bytes()).unwrap();}
        file.flush().unwrap();drop(file);
        let fingerprint=fingerprint.as_ref().unwrap();fingerprint.check().unwrap();
        println!("prepared_reference_latent_sha={} vae_sha={}",mmh3_input_videotoolbox::sha256_file(&std::fs::File::open(path).unwrap()).unwrap(),fingerprint.hash);
    }

    let device=mmh3_metal::Device::shared().unwrap();
    let receipt=device.release_idle().unwrap();
    let [_,fp,swap,pressure]=mmh3_metal::host_memory();let outs=mmh3_metal::vm_counters()[5];
    println!("reference_vae_phase shape={:?} elapsed_ms={} peak={} release={receipt:?} footprint={fp:?} swap={swap:?} pressure={pressure:?} outs={outs:?}",result[0].shape,started.elapsed().as_millis(),device.stats().peak_allocated_bytes);
    assert!(matches!((pressure,swap,swap0,outs,outs0),(Some(1),Some(s),Some(s0),Some(o),Some(o0)) if s.saturating_sub(s0)<=512*(1<<20)&&o.saturating_sub(o0)<=16384));
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "low-resource native allocation proof; actual touched buffers, 128 MiB increments, no cache purge or model load"]
fn native_measured_preview_capacity_probe() {
    use mmh3_metal::{Device,ops::Array};
    const GIB:usize=1<<30;
    const STEP:usize=128<<20;
    mmh3_metal::set_allocation_limit(4*GIB);
    let dev=Device::shared().unwrap();
    let [_,fp0,swap0,p0]=mmh3_metal::host_memory();
    let [free0,cache0,_,_,comp0,outs0]=mmh3_metal::vm_counters();
    assert_eq!(p0,Some(1));
    let fp0=fp0.unwrap();let swap0=swap0.unwrap();let comp0=comp0.unwrap();let outs0=outs0.unwrap();
    let mut touched=Vec::new();
    println!("measured_probe_start free={free0:?} cache={cache0:?} footprint={fp0} swap={swap0} outs={outs0}");
    // The next quantum plus a 256 MiB margin must already exist as real free pages.
    // Never equate file-backed bytes with available capacity.
    let check=||{
        let [_,fp,swap,p]=mmh3_metal::host_memory();
        let [free,cache,_,_,comp,outs]=mmh3_metal::vm_counters();
        let valid=matches!((free,fp,swap,p,comp,outs),
            (Some(f),Some(fp),Some(s),Some(1),Some(c),Some(o))
            if f >= (STEP+(256<<20)) as u64 && fp.saturating_sub(fp0)<=4*GIB as u64
            && s<=swap0 && o==outs0 && c.saturating_sub(comp0)<=256<<20);
        (valid,free,cache,fp,p,swap,outs)
    };
    for step in 0..28 {
        let (ok,free,cache,fp,pressure,swap,outs)=check();
        if !ok {drop(touched);dev.synchronize().unwrap();let receipt=dev.release_idle().unwrap();
            panic!("measured probe stopped before step={step}, free={free:?} cache={cache:?} fp={fp:?} pressure={pressure:?} swap={swap:?} outs={outs:?} release={receipt:?}");}
        // fill_zero is an actual Metal dispatch and touches the entire buffer.
        let a=Array::zeros(&dev,STEP/(4*4096),4096).unwrap();dev.synchronize().unwrap();touched.push(a);
        let (ok,free,cache,fp,pressure,swap,outs)=check();
        println!("measured_probe step={} held_bytes={} free={free:?} cache={cache:?} footprint={fp:?} pressure={pressure:?} swap={swap:?} outs={outs:?} metal_peak={}",step+1,(step+1)*STEP,dev.stats().peak_allocated_bytes);
        if !ok {drop(touched);dev.synchronize().unwrap();let receipt=dev.release_idle().unwrap();panic!("measured probe stopped after step={} release={receipt:?}",step+1);}
    }
    let peak_fp=mmh3_metal::host_memory()[1].unwrap();
    drop(touched);dev.synchronize().unwrap();let receipt=dev.release_idle().unwrap();
    let (ok,free,cache,fp,pressure,swap,outs)=check();
    println!("measured_probe_release held_bytes={} actual_footprint_delta={} receipt={receipt:?} free={free:?} cache={cache:?} footprint={fp:?} pressure={pressure:?} swap={swap:?} outs={outs:?}",28*STEP,peak_fp.saturating_sub(fp0));
    assert!(ok,"post-release resource change was adverse");
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "native existing 22f control VAE stage only; uses original verified pose-cache key and writer, no DiT"]
fn native_22f_pose_precache() {
    use mmh3_core::{generation::{GenerationShape,FPS},controlnet::MetalPoseCacheKey};
    use mmh3_metal::video_encoder::{MetalVideoEncoder,Temporal,DEFAULT_TILE_SIZE,DEFAULT_TILE_OVERLAP_MIN,encode_control_canvas};
    let pose=PoseFileFingerprint::new(Path::new(&std::env::var("MMH3_TEST_POSE_VIDEO").unwrap())).unwrap();
    let vae=PoseFileFingerprint::new(Path::new(&std::env::var("MMH3_TEST_VIDEO_VAE").unwrap())).unwrap();
    let dir=std::path::PathBuf::from(std::env::var_os("MMH3_TEST_POSE_CACHE").unwrap()).canonicalize().unwrap();
    assert!(dir.is_dir());
    let shape=GenerationShape::new(512,288,22).unwrap();
    let grid=shape.video_latent_shape().try_into().unwrap();
    let key=MetalPoseCacheKey::new(&pose.hash,&vae.hash,[shape.frames,shape.height,shape.width,FPS],grid).unwrap();
    let target=dir.join(format!("{}.safetensors",key.cache_key()));
    assert!(!target.exists());
    mmh3_metal::set_allocation_limit(4usize<<30);
    let [_,_,swap0,p0]=mmh3_metal::host_memory();let outs0=mmh3_metal::vm_counters()[5];assert_eq!(p0,Some(1));
    let started=std::time::Instant::now();
    let clip=crate::video::load_control_canvas(&pose.path,shape.frames,shape.height,shape.width,FPS,96<<20).unwrap();
    let file=SafeTensors::open(&vae.path).unwrap();
    let encoder=MetalVideoEncoder::load(&file,Temporal::Clip,DEFAULT_TILE_SIZE,DEFAULT_TILE_OVERLAP_MIN).unwrap();
    let latent=encode_control_canvas(&encoder,&clip).unwrap();
    drop(clip);drop(encoder);drop(file);
    let dev=mmh3_metal::Device::shared().unwrap();let receipt=dev.release_idle().unwrap();
    let [_,fp,swap,pressure]=mmh3_metal::host_memory();let outs=mmh3_metal::vm_counters()[5];
    assert!(matches!((pressure,swap,swap0,outs,outs0),(Some(1),Some(s),Some(s0),Some(o),Some(o0)) if s.saturating_sub(s0)<=512*(1<<20)&&o.saturating_sub(o0)<=16384));
    pose.check().unwrap();vae.check().unwrap();
    publish_pose_cache(&dir,&target,&key,&latent).unwrap();
    let read=key.read(&SafeTensors::open(&target).unwrap()).unwrap();
    assert_eq!(latent.shape,read.shape);assert_eq!(latent.data,read.data);
    println!("native_pose_precache elapsed_ms={} peak={} release={receipt:?} footprint={fp:?} swapout={outs:?} latent={:?}",started.elapsed().as_millis(),dev.stats().peak_allocated_bytes,read.shape);
}

#[cfg(all(test,feature="metal"))]
#[test]
#[ignore = "existing verified 2.6GB VAE hash memory test, no GPU/model load"]
fn native_vae_fingerprint_memory_receipt(){
    let path=std::env::var("MMH3_TEST_VIDEO_VAE").unwrap();
    let before=mmh3_metal::host_memory()[1].unwrap();
    let started=std::time::Instant::now();
    let fingerprint=PoseFileFingerprint::new(Path::new(&path)).unwrap();
    let after=mmh3_metal::host_memory()[1].unwrap();let peak=mmh3_metal::footprint_peak_bytes().unwrap();
    assert_eq!(fingerprint.hash,std::env::var("MMH3_TEST_VAE_SHA").unwrap());
    println!("uncached VAE fingerprint sha={} elapsed_ms={} footprint={before}->{after} lifetime_peak={peak}",fingerprint.hash,started.elapsed().as_millis());
    assert!(after.saturating_sub(before)<64*(1<<20),"fingerprint retains more than 64 MiB");
}
