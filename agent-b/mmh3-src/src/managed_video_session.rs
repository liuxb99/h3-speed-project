//! Explicit local one-process managed session. Caller must already have
//! the enrolled Director lease. No server, worker, external command,
//! alternate checkpoint, lazy/retry model load or arbitrary argument list.
use crate::{resident::{Models,DitKey},video_still::ResidentVideoBinding};
use mmh3_core::{generation::{FPS,VideoTaskMode},json::quote,safetensors::SafeTensors,
    tokenizer::Tokenizer,video_session::{self,CheckpointPin,VideoSession}};
use mmh3_metal::{LinearPrecision,AttentionPrecision,dit::MetalDit,
    vae::{MetalVideoDecoder,DEFAULT_TILE_SIZE,DEFAULT_TILE_OVERLAP_MIN},
    text_encoder::MetalTextEncoder,audio_vae::{MetalAudioDecoder,SAMPLE_RATE}};
use std::{error::Error,fs::{self,File,OpenOptions,DirBuilder},io::{Read,Write},
    os::unix::fs::{MetadataExt,DirBuilderExt,OpenOptionsExt},path::{Path,PathBuf}};
type Result<T>=std::result::Result<T,Box<dyn Error>>;
const MAX_ARTIFACT:u64=256*1024*1024;

// A failed fence is not completion. Do not run dependent owner destructors.
fn retain_on_unknown<T>(owner:T,gate:Result<()>)->Result<T>{
    match gate {Ok(())=>Ok(owner),Err(e)=>{std::mem::forget(owner);Err(e)}}
}

#[derive(Clone,Copy,PartialEq,Eq)]
struct Stamp {dev:u64,ino:u64,len:u64,mtime:i64,mtime_ns:i64,ctime:i64,ctime_ns:i64}
fn stamp(path:&Path)->Result<Stamp>{
    let m=fs::metadata(path)?;
    if !m.is_file(){return Err("checkpoint is not regular".into());}
    Ok(Stamp{dev:m.dev(),ino:m.ino(),len:m.len(),mtime:m.mtime(),mtime_ns:m.mtime_nsec(),
        ctime:m.ctime(),ctime_ns:m.ctime_nsec()})
}
struct HeldPin<'a>{pin:&'a CheckpointPin,stamp:Stamp,file:SafeTensors}
impl HeldPin<'_>{
    fn unchanged(&self)->Result<()>{
        if stamp(&self.pin.path)?!=self.stamp{return Err("checkpoint changed during verified native load".into());}
        Ok(())
    }
}
fn hold(pin:&CheckpointPin)->Result<HeldPin<'_>>{
    let before=stamp(&pin.path)?;
    if before.len!=pin.bytes{return Err("checkpoint size mismatch".into());}
    let file=SafeTensors::open(&pin.path)?;
    if file.file_size() as u64!=pin.bytes || mmh3_metal::sha256_bytes(file.raw_bytes())?!=pin.sha256 {
        return Err("checkpoint raw SHA mismatch".into());
    }
    let held=HeldPin{pin,stamp:before,file};held.unchanged()?;Ok(held)
}

/// Parser + native raw manifest pin; no model/device at this boundary.
pub fn read_manifest(path:&Path,want:&str)->Result<VideoSession>{
    if !video_session::sha256_text(want) || !path.is_absolute(){return Err("absolute manifest and exact SHA required".into());}
    let mut raw=Vec::new();
    File::open(path)?.take((video_session::MAX_MANIFEST+1) as u64).read_to_end(&mut raw)?;
    if raw.len()>video_session::MAX_MANIFEST || mmh3_metal::sha256_bytes(&raw)?!=want {
        return Err("manifest raw SHA/size mismatch".into());
    }
    Ok(video_session::parse(&raw)?)
}
fn noexist(p:&Path)->bool{matches!(fs::symlink_metadata(p),Err(ref e) if e.kind()==std::io::ErrorKind::NotFound)}
fn cancelled(root:&Path)->bool{!noexist(&root.join("cancel"))}
fn publish_receipt(path:&Path,text:&str)->Result<()> {
    let mut f=OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
    f.write_all(text.as_bytes())?;f.sync_all()?;
    File::open(path.parent().ok_or("receipt parent")?)?.sync_all()?;Ok(())
}
fn artifact(path:&Path)->Result<(u64,String)>{
    let before=stamp(path)?;
    if before.len==0 || before.len>MAX_ARTIFACT{return Err("invalid artifact size".into());}
    let mut raw=Vec::new();
    File::open(path)?.take(MAX_ARTIFACT+1).read_to_end(&mut raw)?;
    if raw.len() as u64!=before.len || stamp(path)?!=before{return Err("artifact changed during receipt".into());}
    Ok((before.len,mmh3_metal::sha256_bytes(&raw)?))
}
fn stage_dir(root:&Path,id:&str)->Result<PathBuf>{
    let p=root.join(format!(".{id}.stage"));
    DirBuilder::new().mode(0o700).create(&p)?;Ok(p)
}
fn seal_output(staged:&Path,dest:&Path)->Result<(u64,String)>{
    let expected=artifact(staged)?;
    fs::hard_link(staged,dest)?; // no-replace, same private directory/filesystem
    if artifact(dest)?!=expected{return Err("published artifact verification failed".into());}
    File::open(dest.parent().ok_or("output parent")?)?.sync_all()?;
    Ok(expected)
}

/// Runs one explicit sequence inside the existing native managed executable.
/// The Director parent owns approval and the durable lease. No standalone
/// command entry here; the managed receipt wrapper is the only activation.
pub fn run(s:&VideoSession,root:&Path,manifest_sha:&str)->Result<()>{
    if !video_session::sha256_text(manifest_sha){return Err("manifest SHA receipt required".into());}
    let meta=fs::symlink_metadata(root)?;
    if !root.is_absolute()||!meta.is_dir()||meta.mode()&0o077!=0 {
        return Err("existing private session directory required".into());
    }
    for j in &s.jobs {
        if !noexist(&root.join(&j.output))||!noexist(&root.join(format!("{}.receipt.json",j.id)))||
            !noexist(&root.join(format!(".{}.stage",j.id))) {
            return Err("session output or receipt already exists".into());
        }
    }
    if cancelled(root){return Err("session cancelled before model load".into());}
    // Allocation budget is process-local; independent Director/OS/GPU
    // admission remains mandatory and must cover all components.
    mmh3_metal::set_allocation_limit((s.vram_budget_gib<<30) as usize);
    let precision=(LinearPrecision::Int8,AttentionPrecision::Fp16);
    // One fixed prompt in v1: existing native encoder and tokenizer, one
    // initial load, no external model/API. Release this own TE only after
    // obtaining the exact context; no repeated per-job text checkpoint load.
    let context={
        let text=hold(&s.text_encoder)?;
        let mut encoder=MetalTextEncoder::load_fitting(&text.file)?;
        encoder.set_precision(precision.0,precision.1)?;
        encoder.read_once();
        let ids=Tokenizer::h3().encode(&s.prompt);
        let encoded=encoder.encode(&ids,&[]);
        let fenced=mmh3_metal::existing_device().ok_or("missing existing text device")
            .and_then(|d|d.synchronize().map_err(|_|"text encoder fence failed"));
        if let Err(e)=fenced {
            std::mem::forget(encoder);
            return Err(e.into());
        }
        let context=encoded?.context;
        text.unchanged()?;
        context
    };
    if let Some(device)=mmh3_metal::existing_device(){device.synchronize()?;}
    if cancelled(root){return Err("session cancelled after text encoder".into());}
    // The same exact video DiT and video VAE are loaded once and moved into
    // the existing private resident owner table. No fallback/streamed core.
    let dit_file=hold(&s.dit)?;
    let mut dit=MetalDit::load(&dit_file.file,"")?;
    dit.set_linear_precision(precision.0)?;
    dit.set_attention_precision(precision.1)?;
    dit_file.unchanged()?;
    let dit_key=DitKey{checkpoint:crate::worker::digest(&dit_file.file),adapters:vec![]};
    dit_file.unchanged()?;
    let vae_file=hold(&s.video_vae)?;
    let mut decoder=MetalVideoDecoder::load(&vae_file.file,"",DEFAULT_TILE_SIZE,DEFAULT_TILE_OVERLAP_MIN)?;
    decoder.set_precision(precision.0,precision.1)?;
    vae_file.unchanged()?;
    let decoder_key=(crate::worker::digest(&vae_file.file),DEFAULT_TILE_SIZE,DEFAULT_TILE_OVERLAP_MIN);
    vae_file.unchanged()?;
    let binding=ResidentVideoBinding{dit_key,decoder_key,
        dit_path:s.dit.path.clone(),dit_bytes:s.dit.bytes as usize,
        decoder_path:s.video_vae.path.clone(),decoder_bytes:s.video_vae.bytes as usize,
        dit_precision:precision,decoder_precision:precision};
    let mut owner=Models::new_managed_video_sequence_owner(dit,decoder,&binding)?;
    let mut pair=owner.take_verified_video_still_pair(binding)?;
    let audio_file=hold(&s.audio_vae)?;
    let audio_decoder=MetalAudioDecoder::load(&audio_file.file,"")?;
    let result=(||->Result<()>{
        audio_file.unchanged()?;
        for j in &s.jobs{
            if cancelled(root){return Err("session cancelled before job".into());}
            // Reject ordinary changes to the pinned on-disk sources between
            // jobs, without repeated full checkpoint hash or reload.
            dit_file.unchanged()?;vae_file.unchanged()?;audio_file.unchanged()?;
            let stage=stage_dir(root,&j.id)?;let output=stage.join(&j.output);
            match j.mode{
                VideoTaskMode::ExplicitVideoStill=>{
                    let pixels=pair.still(s.width,s.height,1,"off",&context,s.seed,s.steps,s.shift_video,
                                          ||cancelled(root))?;
                    crate::image::write_png(&pixels,s.width,s.height,&output)?;
                }
                VideoTaskMode::LegacyVideo=>{
                    let (pixels,latent)=pair.video(s.width,s.height,j.frames,&context,s.seed,s.steps,
                                                   s.shift_video,s.shift_audio,||cancelled(root))?;
                    let waveform=audio_decoder.decode(&latent)?;
                    let spec=mmh3_output::MediaSpec{width:s.width,height:s.height,frames:j.frames,
                        fps:FPS,sample_rate:SAMPLE_RATE,channels:2};
                    // Native VideoToolbox + AAC, never user shell/ffmpeg.
                    let mut writer=crate::output::prepare(None,spec,&output)?;
                    writer.write_metal_video(&pixels)?;
                    writer.write_audio(waveform)?;
                    writer.finish()?;
                }
            }
            if cancelled(root){return Err("session cancelled before artifact publication".into());}
            let device=mmh3_metal::existing_device().ok_or("missing existing native device")?;
            device.synchronize()?;
            let (bytes,sha)=seal_output(&output,&root.join(&j.output))?;
            let fps=if j.frames==1{0}else{FPS};
            let rate=if j.frames==1{0}else{SAMPLE_RATE};
            let receipt=format!("{{\"schema\":\"mmh3.managed-video-still-job/v1\",\"id\":{},\"artifact\":{},\"sha256\":{},\"bytes\":{},\"width\":{},\"height\":{},\"frames\":{},\"fps\":{},\"sample_rate\":{},\"seed\":{},\"manifest_sha256\":{},\"dit_sha256\":{},\"video_vae_sha256\":{},\"text_encoder_sha256\":{},\"audio_vae_sha256\":{},\"same_resident_pair\":true}}\n",
                quote(&j.id),quote(&j.output),quote(&sha),bytes,s.width,s.height,j.frames,fps,rate,s.seed,quote(manifest_sha),quote(&s.dit.sha256),
                quote(&s.video_vae.sha256),quote(&s.text_encoder.sha256),quote(&s.audio_vae.sha256));
            publish_receipt(&root.join(format!("{}.receipt.json",j.id)),&receipt)?;
        }
        Ok(())
    })();
    // All outcome paths fence actual owned DiT/VAE before restoring. On an
    // uncertain fence keep the pair quarantined (Drop contract) and never
    // claim the Director terminal release; the outer wrapper requires zero.
    let audio_fence=mmh3_metal::existing_device().ok_or("missing existing audio device")
        .and_then(|d|d.synchronize().map_err(|_|"audio decoder fence failed"));
    let (audio_decoder,mut pair)=retain_on_unknown((audio_decoder,pair),audio_fence.map_err(Into::into))?;
    drop(audio_decoder);
    let pair_gate=pair.fence();
    let pair=retain_on_unknown(pair,pair_gate)?;
    if let Err(held)=owner.return_verified_video_still_pair(pair){
        // Preserve a refused holder until process exit; no cached-owner
        // replacement or success terminal evidence is inferred.
        std::mem::forget(held);
        return Err("managed resident pair could not be restored".into());
    }
    owner.release_all();
    if let Some(device)=mmh3_metal::existing_device(){device.synchronize()?;}
    result
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::{cell::Cell,rc::Rc};
    struct Owner(Rc<Cell<usize>>);
    impl Drop for Owner{fn drop(&mut self){self.0.set(self.0.get()+1);}}
    #[test]
    fn uncertain_session_fence_retains_all_dependent_owners(){
        let count=Rc::new(Cell::new(0));
        let a=Owner(count.clone());let b=Owner(count.clone());
        let result=retain_on_unknown((a,b),Err("synthetic unknown device fence".into()));
        assert!(result.is_err());assert_eq!(count.get(),0);
        let c=Owner(count.clone());let d=Owner(count.clone());
        let ok=retain_on_unknown((c,d),Ok(())).unwrap();
        assert_eq!(count.get(),0);drop(ok);assert_eq!(count.get(),2);
    }
}
