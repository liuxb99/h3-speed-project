//! Experimental same-resident video-checkpoint still task.
//! No CLI/server/Director deployment is enabled here. A future managed
//! process-scoped session owns these existing models and the lease; never
//! fall through the ordinary one-shot or separate image checkpoint route.
use mmh3_core::dit::inputs::DitInputs;
use mmh3_core::dit::sampler::euler_step;
use mmh3_core::dit::timestep::time_shift_sigma;
use mmh3_core::generation::{GenerationShape,VideoTaskMode,video_task_mode};
use mmh3_core::random::NormalSampler;
use mmh3_core::tensor::Tensor;
use mmh3_metal::dit::MetalDit;
use mmh3_metal::vae::MetalVideoDecoder;
use std::error::Error;
use std::path::PathBuf;
use crate::resident::{DitKey,VideoDecoderKey};
use mmh3_metal::{LinearPrecision,AttentionPrecision};

/// Actual existing cache identity plus the expected reviewed checkpoint
/// paths/sizes/precision. The cached u64 digests are the existing protocol
/// identities, not full authenticated SHA256. The enclosing managed task
/// must separately bind a trusted complete checkpoint manifest.
#[derive(Clone,Debug)]
pub(crate) struct ResidentVideoBinding {
    pub dit_key:DitKey,
    pub decoder_key:VideoDecoderKey,
    pub dit_path:PathBuf,
    pub dit_bytes:usize,
    pub decoder_path:PathBuf,
    pub decoder_bytes:usize,
    pub dit_precision:(LinearPrecision,AttentionPrecision),
    pub decoder_precision:(LinearPrecision,AttentionPrecision),
}
impl ResidentVideoBinding {
    pub(crate) fn verify<'a>(&self,dit:&'a MetalDit,decoder:&'a MetalVideoDecoder)
        ->Result<mmh3_metal::dit::VideoStillBinding<'a>,Box<dyn Error>> {
        if !self.dit_key.adapters.is_empty() || self.dit_bytes==0 || self.decoder_bytes==0 ||
           !self.dit_path.is_absolute() || !self.decoder_path.is_absolute() {
            return Err("first resident still requires exact unadapted reviewed video checkpoint metadata".into());
        }
        Ok(dit.bind_video_still(decoder,
            (&self.dit_path,self.dit_bytes,""),
            (&self.decoder_path,self.decoder_bytes,""),
            self.dit_precision,self.decoder_precision,(self.decoder_key.1,self.decoder_key.2))?)
    }
}

/// Takes ownership of existing resident objects, without changing their
/// checkpoint, precision, adapters or device. No constructor loads weights.
/// A failed fence quarantines both owners; no fallback or implicit reload.
pub struct ResidentVideoPair {
    dit: Option<MetalDit>,
    decoder: Option<MetalVideoDecoder>,
    pending: bool,
    binding: ResidentVideoBinding,
}
impl ResidentVideoPair {
    pub(crate) fn from_verified_cache(dit: MetalDit,decoder: MetalVideoDecoder,
        binding:ResidentVideoBinding) -> Self {
        Self { dit:Some(dit), decoder:Some(decoder), pending:false,binding }
    }

    pub fn is_pending(&self) -> bool { self.pending }

    /// Existing video session can take its exact original models back only
    /// after terminal fences. A held error must retain the pair.
    pub(crate) fn into_resident(mut self) -> Result<(ResidentVideoBinding,MetalDit,MetalVideoDecoder),Self> {
        if self.pending { return Err(self); }
        Ok((self.binding.clone(),self.dit.take().unwrap(),self.decoder.take().unwrap()))
    }

    /// A fence success permits future work on this same pair; it does not
    /// prove global Metal memory release or a hard cancellation deadline.
    pub fn fence(&mut self) -> Result<(),Box<dyn Error>> {
        let d=self.dit.as_ref().unwrap().device().synchronize();
        let v=self.decoder.as_ref().unwrap().synchronize_resident_video_owner();
        d?;v?;
        self.pending=false;
        Ok(())
    }

    /// Prompt-only, full dense video DiT, exact T1 and zero audio. The caller
    /// supplies already-encoded context from the existing native TE path.
    /// This is a functional native sampler/decoder entry point, not a new
    /// engine or checkpoint. The caller still must own resource admission.
    pub fn still(&mut self, width:usize,height:usize,frames:usize,image_vae:&str,
        context:&Tensor, seed:u64,steps:usize,shift:f32,
        mut cancelled:impl FnMut()->bool) -> Result<Tensor,Box<dyn Error>> {
        if self.pending {return Err("resident video owner is pending/fenced off".into());}
        if video_task_mode(frames,Some(image_vae))?!=VideoTaskMode::ExplicitVideoStill ||
           steps==0 || steps>50 || !shift.is_finite() || shift<=0.0 ||
           context.shape.len()!=2 || context.shape[0]==0 || context.shape[0]>4096 ||
           context.shape[1]!=5120 || context.data.len()!=context.shape[0]*5120 ||
           !context.data.iter().all(|v|v.is_finite()) {
            return Err("invalid explicit video still task".into());
        }
        let shape=GenerationShape::new_video_still(width,height)?;
        self.binding.verify(self.dit.as_ref().unwrap(),self.decoder.as_ref().unwrap())?;
        if cancelled(){return Err("still cancelled before dispatch".into());}
        self.pending=true;
        let result=(|| -> Result<Tensor,Box<dyn Error>> {
            let dit=self.dit.as_ref().unwrap();
            let decoder=self.decoder.as_ref().unwrap();
            let binding=self.binding.verify(dit,decoder)?;
            let prepared=dit.prepare_text(context)?;
            let mut noise=NormalSampler::new(seed);
            let dims=shape.video_latent_shape();
            let mut latent=Tensor::new(dims.clone(),noise.samples(dims.iter().product()));
            // Existing rectified-flow grid math, video stream only; no audio latent
            // samples or audio sigma schedule are allocated.
            let sigma=|i:usize|time_shift_sigma(1.0-i as f32/steps as f32,1.0,shift);
            for i in 0..steps {
                if cancelled(){return Err("still cancelled between native steps".into());}
                let inputs=DitInputs {
                    video:latent.clone(),audio:Tensor::new(shape.audio_latent_shape(),vec![]),
                    context:context.clone(),context_modalities:vec![],
                    keyframes:vec![],references:vec![],
                    sigma:sigma(i),shift_video:shift,shift_audio:1.0,
                };
                let out=prepared.forward_video_still(&inputs,&binding)?;
                if out.video.len()!=latent.data.len() || !out.audio.is_empty() ||
                   !out.video.iter().all(|v|v.is_finite()) {
                    return Err("invalid still native velocity".into());
                }
                euler_step(&mut latent.data,&out.video,sigma(i),sigma(i+1));
                if !latent.data.iter().all(|v|v.is_finite()) {
                    return Err("invalid still native Euler result".into());
                }
            }
            if cancelled(){return Err("still cancelled before video VAE".into());}
            let pixels=binding.decode(&latent)?;
            if cancelled(){return Err("still cancelled after video VAE".into());}
            Ok(pixels)
        })();
        // Error/cancel/success all cross the exact same fences. Never return
        // a pixel result while the owner remains uncertain.
        self.fence()?;
        result
    }
}

impl Drop for ResidentVideoPair {
    fn drop(&mut self) {
        if self.pending && self.fence().is_err() {
            // Preserve uncertain owners until process exit, never silently free
            // in-flight GPU allocations. A managed supervisor must retain the
            // durable lease; this is not a successful terminal release.
            if let Some(dit)=self.dit.take(){std::mem::forget(dit);}
            if let Some(decoder)=self.decoder.take(){std::mem::forget(decoder);}
        }
    }
}
