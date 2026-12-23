//! Text-to-video generation with a synchronized soundtrack, written to a file.
//!
//! The command and the server both arrive here with the same arguments, since a form field and a
//! command-line option stand for the same thing and turning one into the other is all the server
//! does with them. What they generate is therefore the same run.

use crate::cli::{parse_options, split_ffmpeg_arguments};
#[cfg(not(any(feature = "cuda", feature = "metal")))]
use crate::generation::sample;
use crate::generation::{FLAGS, OPTIONS, Settings};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::{AUDIO_VAE_FILE, option_path, video_vae_path};
#[cfg(any(feature = "cuda", feature = "metal"))]
use mmh3_core::safetensors::SafeTensors;
#[cfg(any(feature = "cuda", not(feature = "metal")))]
use mmh3_core::worker::CAPABILITY_DECODE_AUDIO;
use mmh3_core::worker::CAPABILITY_DECODE_VIDEO;
use std::error::Error;
use std::path::Path;

/// Generates video and audio, then passes the decoded media to the selected output backend.
/// `usage` is what an argument this does not understand is answered with.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub fn run(arguments: &[String], usage: &'static str) -> Result<(), Box<dyn Error>> {
    #[cfg(feature="metal")]
    if let Ok(group)=std::env::var("MMH3_METAL_POSE_STRENGTH_GROUP") {
        return run_pose_strength_group(arguments,usage,&group);
    }
    run_single(arguments,usage)
}

#[cfg(feature="metal")]
fn run_pose_strength_group(arguments: &[String], usage: &'static str, group: &str) -> Result<(),Box<dyn Error>> {
    let env_one=|k|std::env::var(k).as_deref()==Ok("1");
    if !env_one("MMH3_METAL_POSE_RESEARCH") || !env_one("MMH3_METAL_POSE_DYNAMIC_VETO")
        || !env_one("MMH3_METAL_PHASE_ADMISSION") || !env_one("MMH3_METAL_POSE_BOUNDED_DIT")
        || crate::generation::keeps_models() || std::env::var_os("MMH3_DIRECTOR_RECEIPT_DIR").is_some()
    { return Err("native pose sweep requires explicit isolated bounded dynamic research".into()); }
    let arg_index=|key:&str|->Result<usize,Box<dyn Error>> {
        let found:Vec<_>=arguments.iter().enumerate().filter(|(_,a)|a.as_str()==key).map(|(i,_)|i+1).collect();
        if found.len()!=1 || found[0]>=arguments.len() { return Err(format!("pose sweep needs one {key} value").into()); }
        Ok(found[0])
    };
    for (k,expected) in [("--width","1344"),("--height","768"),("--frames","22"),("--pose-strength","1"),("--vram-budget","23")] {
        if arguments[arg_index(k)?]!=expected {return Err(format!("pose sweep requires {k} {expected}").into());}
    }
    let _=arg_index("--lora-strength")?;
    use std::os::unix::fs::MetadataExt;
    let identity=|path:&Path|->Result<(u64,u64,u64,i64,i64),Box<dyn Error>>{
        let m=std::fs::metadata(path)?;
        if !m.is_file() {return Err("pose sweep source is not a regular file".into());}
        Ok((m.dev(),m.ino(),m.len(),m.mtime(),m.mtime_nsec()))
    };
    let mut input_identities=Vec::new();
    for k in ["--dit","--lora","--reference","--prompt-file","--pose-control","--pose-controlnet","--video-vae","--text-encoder","--audio-vae"] {
        let p=std::fs::canonicalize(&arguments[arg_index(k)?])?;
        let id=identity(&p)?;
        input_identities.push((p,id));
    }
    let check_inputs=||->Result<(),Box<dyn Error>>{
        for (p,id) in &input_identities {
            if identity(p)?!=*id {return Err("pose sweep source identity changed".into());}
        }
        Ok(())
    };
    let out_index=arg_index("--out")?;
    let pose_index=arg_index("--pose-strength")?;
    let stem=Path::new(&arguments[out_index]);
    let base=stem.file_stem().and_then(|s|s.to_str()).ok_or("invalid pose sweep output name")?;
    let parent=stem.parent().ok_or("invalid pose sweep output directory")?;
    if stem.exists() {return Err("pose sweep base file already exists".into());}
    let strengths:Vec<(&str,&str)>=match group {
        "all"=>vec![("0.8","08"),("1.0","10"),("1.2","12")],
        "edges"=>vec![("0.8","08"),("1.2","12")],
        _=>return Err("pose strength group must be all or edges".into()),
    };
    let paths:Vec<_>=strengths.iter().map(|(_,suffix)|parent.join(format!("{base}-pose{suffix}.mp4"))).collect();
    if paths.iter().any(|p|p.exists()) {return Err("pose sweep output already exists".into());}
    let guard=crate::generation::PoseSweepGuard::begin()?;
    for ((strength,_),path) in strengths.into_iter().zip(paths) {
        check_inputs()?;
        let mut args=arguments.to_vec();
        args[out_index]=path.to_str().ok_or("non-UTF8 output")?.into();
        args[pose_index]=strength.into();
        eprintln!("native_pose_sweep_member pose_strength={strength} out={}",path.display());
        run_single(&args,usage)?;
    }
    check_inputs()?;
    drop(guard);
    // Commands have completed; release only this process's idle pool.
    crate::metal::phase_memory("after_pose_sweep")?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn run_single(arguments: &[String], usage: &'static str) -> Result<(), Box<dyn Error>> {

    use crate::generation::{SampledVideo, sample_video};
    use mmh3_core::generation::FPS;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::audio_vae::{CudaAudioDecoder as AudioDecoder, SAMPLE_RATE};
    #[cfg(feature = "cuda")]
    use mmh3_cuda::vae::dwd::CudaDwdDecoder as DwdDecoder;
    #[cfg(feature = "metal")]
    use mmh3_metal::audio_vae::{MetalAudioDecoder as AudioDecoder, SAMPLE_RATE};
    #[cfg(feature = "metal")]
    use mmh3_metal::vae::dwd::MetalDwdDecoder as DwdDecoder;
    use mmh3_output::MediaSpec;
    use std::time::Instant;

    let (arguments, ffmpeg_arguments) = split_ffmpeg_arguments(arguments);
    #[cfg(feature = "metal")]
    let allowed = &[OPTIONS, &["out", "audio-vae"], crate::generation::POSE_OPTIONS].concat();
    #[cfg(feature = "cuda")]
    let allowed = &[OPTIONS, &["out", "audio-vae"]].concat();
    let mut options = parse_options(
        arguments,
        allowed,
        FLAGS,
        usage,
    )?;
    #[cfg(feature = "cuda")]
    {
        mmh3_cuda::check_device()?;
        // Before the models load, which takes seconds a run that cannot compute would waste.
        if options.get("linear-precision").copied() == Some("nvfp4") {
            mmh3_cuda::nvfp4::check_supported()?;
        }
        crate::models::load_algorithm_cache();
    }
    #[cfg(feature = "metal")]
    crate::generation::guard_pose_cli(&options)?;
    let dwd_path = crate::models::model_file(&options, "dwd", &["patches", "loras"])?;
    let dwd_file = if let Some(path) = dwd_path.as_deref() {
        if options.contains_key("patch") {
            return Err("--dwd already applies the adapter as a patch".into());
        }
        let file = SafeTensors::open(Path::new(path))?;
        if file
            .get("diffusion_model.dwd_norm_out.linear.weight")
            .is_none()
        {
            return Err("--dwd needs an adapter converted with tools/models/pih3_patch.py".into());
        }
        DwdDecoder::validate(&file)?;
        options.insert("patch", path);
        Some(file)
    } else {
        None
    };
    let video_path = Path::new(options.get("out").ok_or(usage)?).to_path_buf();
    // Where the video goes is checked before this machine's cards are lent, so that a run that
    // could not write it starts no worker.
    let (settings, (output, deferred_spec)) = Settings::parse_then(&options, arguments, |settings| {
        let spec = MediaSpec {
            width: settings.shape.width,
            height: settings.shape.height,
            frames: settings.shape.frames,
            fps: FPS,
            sample_rate: SAMPLE_RATE,
            channels: 2,
        };
        #[cfg(feature = "metal")]
        if defer_pose_videotoolbox(
            std::env::var("MMH3_METAL_POSE_DEFER_VT").as_deref() == Ok("1"),
            options.contains_key("pose-control"),
            ffmpeg_arguments.is_some(),
            &video_path,
        ) {
            use mmh3_output::mp4::AudioEncoder;
            mmh3_output::mp4::validate(&spec, &video_path)?;
            mmh3_output::AacOutput.validate(&spec)?;
            return Ok((None, Some(spec)));
        }
        Ok((Some(crate::output::prepare(ffmpeg_arguments, spec, &video_path)?), None))
    })?;
    #[cfg(feature = "metal")]
    crate::metal::phase_memory("before_sample")?;
    let (video, audio) = sample_video(&options, &settings)?;
    #[cfg(feature = "metal")]
    crate::metal::phase_memory("after_sample")?;

    // The audio goes to a worker on a connection of its own, since a worker finishes its share of
    // the video before this machine finishes blending its own and is idle until then.
    #[cfg(feature = "cuda")]
    let remote_audio = crate::worker::RemoteAudio::start(
        settings.workers_owned(CAPABILITY_DECODE_AUDIO),
        settings.token.clone(),
        crate::worker::AUDIO_VAE_ROLE,
        &audio,
    );

    #[cfg(feature = "metal")]
    crate::generation::guard_pose_cli(&options)?;
    let mut output = match (output, deferred_spec) {
        (Some(output), None) => output,
        (None, Some(spec)) => crate::output::prepare(ffmpeg_arguments, spec, &video_path)?,
        _ => return Err("invalid video output state".into()),
    };
    match video {
        SampledVideo::Latent(video) => decode_video(&options, &settings, &video, &mut output)?,
        SampledVideo::Dwd(features) => {
            let started = Instant::now();
            let file = dwd_file.as_ref().expect("DWD output uses a DWD adapter");
            #[cfg(feature = "cuda")]
            {
                let frames =
                    crate::resident::with_room(|| Ok(DwdDecoder::load(file)?.decode(&features)?))?;
                output.write_cuda_video(&frames)?;
            }
            #[cfg(feature = "metal")]
            {
                let linear = crate::metal::linear_precision(&options)?;
                let attention = crate::metal::attention_precision(&options)?;
                let frames = crate::resident::with_room(|| {
                    Ok(DwdDecoder::load(file, linear, attention)?.decode(&features)?)
                })?;
                output.write_metal_video(&frames)?;
            }
            println!(
                "refined and submitted the video with DWD in {:.1} s",
                started.elapsed().as_secs_f64()
            );
            #[cfg(feature = "cuda")]
            crate::models::save_algorithm_cache();
        }
    }
    #[cfg(feature = "metal")]
    crate::metal::phase_memory("after_video")?;
    let started = Instant::now();
    #[cfg(feature = "cuda")]
    let remote_waveform = remote_audio.take()?;
    #[cfg(not(feature = "cuda"))]
    let remote_waveform: Option<mmh3_core::tensor::Tensor> = None;
    let waveform = match remote_waveform {
        Some(waveform) => {
            println!(
                "took the audio from a worker in {:.1} s",
                started.elapsed().as_secs_f64()
            );
            waveform
        }
        None => {
            let path = option_path(&options, "audio-vae", AUDIO_VAE_FILE)?;
            let waveform =
                AudioDecoder::load(&SafeTensors::open(Path::new(&path))?, "")?.decode(&audio)?;
            println!(
                "decoded the audio in {:.1} s",
                started.elapsed().as_secs_f64()
            );
            waveform
        }
    };
    let started = Instant::now();
    #[cfg(feature = "metal")]
    crate::metal::observe_pose_boundary("after_audio")?;
    output.write_audio(waveform)?;
    output.finish()?;
    println!(
        "wrote {} in {:.1} s",
        video_path.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn decode_video(
    options: &std::collections::HashMap<&str, &str>,
    settings: &Settings,
    video: &mmh3_core::tensor::Tensor,
    output: &mut crate::output::PreparedOutput,
) -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "cuda")]
    use mmh3_cuda::vae::{
        CudaVideoDecoder as VideoDecoder, DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE,
    };
    #[cfg(feature = "metal")]
    use mmh3_metal::vae::{
        DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, MetalVideoDecoder as VideoDecoder,
    };
    use std::time::Instant;

    let started = Instant::now();
    let path = video_vae_path(options)?;
    let file = SafeTensors::open(Path::new(&path))?;
    // A run with workers hands every chunk out and only puts the canvases together, so it reads
    // the weights that made them only if one never arrives.
    let chunks_out = settings.workers_for(CAPABILITY_DECODE_VIDEO);
    // R08: the VAE's spatial tiling is a knob. At the default 256 a 1344×768 canvas cuts into
    // eighteen tiles per chunk, each a separate launch plus overlap-edge blending; larger tiles
    // cut both. Validated by to_assemble/load (multiple of 16, above the overlap); anything out
    // of range or malformed falls back to the default.
    let tile_size = std::env::var("MMH3_VAE_TILE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&t| t.is_multiple_of(16) && (256..=2048).contains(&t))
        .unwrap_or(DEFAULT_TILE_SIZE);
    #[allow(unused_mut)]
    let mut decoder = match chunks_out.is_empty() {
        true => VideoDecoder::load(&file, "", tile_size, DEFAULT_TILE_OVERLAP_MIN)?,
        false => VideoDecoder::to_assemble(&file, "", tile_size, DEFAULT_TILE_OVERLAP_MIN)?,
    };
    #[cfg(feature = "metal")]
    decoder.set_precision(
        crate::metal::default_linear_precision(),
        crate::metal::attention_precision(options)?,
    )?;
    // Chunks of the decode go to whichever machines answer, and this one walks the rest while
    // they work. A chunk that does not come back is decoded here.
    let mut remote = crate::worker::RemoteCanvases::start(
        crate::worker::connect_all(&chunks_out, &settings.token),
        crate::worker::VIDEO_VAE_ROLE,
        video,
        decoder.plan(video)?.chunks,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_OVERLAP_MIN,
    );
    if !remote.chunks().is_empty() {
        println!("chunks {:?} decode elsewhere", remote.chunks());
    }
    #[cfg(feature = "cuda")]
    {
        // The card this machine lends a worker of its own holds its models, and the decode makes
        // room beside them. A canvas it took is one the workers do not send twice, so trying again
        // asks them for those chunks once more.
        let mut again: Option<crate::worker::RemoteCanvases> = None;
        let mut taken = Vec::new();
        let decoded = crate::resident::with_room(|| {
            let decoded = decoder.decode_device_with(video, &mut |chunk| {
                let canvas = match again.as_mut() {
                    Some(again) if again.chunks().contains(&chunk) => again.take(chunk)?,
                    _ => remote.take(chunk)?,
                };
                if canvas.is_some() && !taken.contains(&chunk) {
                    taken.push(chunk);
                }
                Ok(canvas)
            });
            if matches!(&decoded, Err(error) if error.is_out_of_memory()) && !taken.is_empty() {
                again = Some(crate::worker::RemoteCanvases::start_for(
                    crate::worker::connect_all(&chunks_out, &settings.token),
                    crate::worker::VIDEO_VAE_ROLE,
                    video,
                    taken.clone(),
                    DEFAULT_TILE_SIZE,
                    DEFAULT_TILE_OVERLAP_MIN,
                ));
            }
            Ok(decoded?)
        })?;
        drop(decoder);
        output.write_cuda_video(&decoded)?;
        // The sampling saved what it chose, and the decode has chosen for shapes of its own since.
        crate::models::save_algorithm_cache();
    }
    #[cfg(feature = "metal")]
    if output.streams_metal_video() {
        decoder.decode_stream_with(video, &mut |chunk| remote.take(chunk), |frames| {
            output
                .write_metal_video_chunk(frames)
                .map_err(|e| mmh3_metal::Error::new(e.to_string()))
        })?;
        drop(decoder);
    } else {
        let decoded = decoder.decode_device_with(video, &mut |chunk| remote.take(chunk))?;
        drop(decoder);
        output.write_metal_video(&decoded)?;
    }
    println!(
        "decoded and submitted the video with {path} in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The same generation on a machine with no device of its own: the prompt, the steps, the decode
/// and the soundtrack all happen on the workers, and this process holds the plan and the file.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub fn run(arguments: &[String], usage: &'static str) -> Result<(), Box<dyn Error>> {
    use crate::worker::{AUDIO_VAE_ROLE, RemoteAudio, VIDEO_VAE_ROLE, decode_whole_on_worker};
    use mmh3_core::audio::SAMPLE_RATE;
    use mmh3_core::generation::FPS;
    use mmh3_output::MediaSpec;
    use std::time::Instant;

    let (arguments, ffmpeg_arguments) = split_ffmpeg_arguments(arguments);
    let options = parse_options(
        arguments,
        &[OPTIONS, &["out", "audio-vae"]].concat(),
        FLAGS,
        usage,
    )?;
    let video_path = Path::new(options.get("out").ok_or(usage)?).to_path_buf();
    let settings = Settings::parse(&options, arguments)?;
    if settings.workers.is_empty() {
        return Err("this build runs nothing of its own: name a worker with --worker".into());
    }
    let spec = MediaSpec {
        width: settings.shape.width,
        height: settings.shape.height,
        frames: settings.shape.frames,
        fps: FPS,
        sample_rate: SAMPLE_RATE,
        channels: 2,
    };
    let mut output = crate::output::prepare(ffmpeg_arguments, spec, &video_path)?;
    let (video, audio) = sample(&options, &settings)?;

    // The audio goes on a connection of its own while the video decodes, as it does anywhere else.
    let remote_audio = RemoteAudio::start(
        settings.workers_owned(CAPABILITY_DECODE_AUDIO),
        settings.token.clone(),
        AUDIO_VAE_ROLE,
        &audio,
    );

    let started = Instant::now();
    let frames = decode_whole_on_worker(
        &settings.workers_owned(CAPABILITY_DECODE_VIDEO),
        &settings.token,
        VIDEO_VAE_ROLE,
        &video,
    )
    .ok_or("no worker decoded the video: name one that holds the video VAE with --worker")?;
    println!(
        "took {} frames from a worker in {:.1} s",
        frames.frames,
        started.elapsed().as_secs_f64()
    );
    output.write_host_video(frames)?;

    let started = Instant::now();
    let waveform = remote_audio
        .take()?
        .ok_or("no worker decoded the audio: name one that holds the audio VAE with --worker")?;
    println!(
        "took the audio from a worker in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    output.write_audio(waveform)?;
    output.finish()?;
    println!(
        "wrote {} in {:.1} s",
        video_path.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(feature = "metal")]
fn defer_pose_videotoolbox(enabled: bool, pose: bool, ffmpeg: bool, output: &Path) -> bool {
    enabled && pose && !ffmpeg
        && output.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("mp4"))
}

#[cfg(all(feature = "metal", test))]
#[test]
fn defer_pose_videotoolbox_is_opt_in_and_native_mp4_only() {
    assert!(defer_pose_videotoolbox(true, true, false, Path::new("test.MP4")));
    assert!(!defer_pose_videotoolbox(false, true, false, Path::new("test.mp4")));
    assert!(!defer_pose_videotoolbox(true, false, false, Path::new("test.mp4")));
    assert!(!defer_pose_videotoolbox(true, true, true, Path::new("test.mp4")));
    assert!(!defer_pose_videotoolbox(true, true, false, Path::new("test.webm")));
}
