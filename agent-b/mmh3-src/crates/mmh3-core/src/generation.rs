//! Shapes of one generation request: the frame grid the video VAE decodes and the latent sizes that
//! match it.

use crate::vae::SPATIAL_RATIO;

pub const FPS: usize = 24;
pub const AUDIO_LATENTS_PER_SECOND: usize = 40;
pub const VIDEO_LATENT_CHANNELS: usize = 24;
pub const AUDIO_LATENT_CHANNELS: usize = 32;
pub const AUDIO_CHANNELS: usize = 2;
/// Width and height are multiples of the VAE's 16 pixels times the DiT's 2 × 2 patch.
pub const CANVAS_MULTIPLE: usize = 32;
/// Frame counts are `17n + 5`: the VAE encodes clips of 17 frames and keeps 5 latent frames of
/// each.
const FRAMES_PER_CHUNK: usize = 17;
const LATENTS_PER_CHUNK: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationShape {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub latent_frames: usize,
    pub audio_frames: usize,
}

impl GenerationShape {
    /// The shape for a canvas of `width × height` and at least `frames` frames, snapped up to the
    /// `17n + 5` grid.
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self, String> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(CANVAS_MULTIPLE)
            || !height.is_multiple_of(CANVAS_MULTIPLE)
        {
            return Err(format!(
                "width and height must be positive multiples of {CANVAS_MULTIPLE}, got {width}×{height}"
            ));
        }
        let mut frames = frames.max(LATENTS_PER_CHUNK);
        while frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK {
            frames += 1;
        }
        let latent_frames = (frames - LATENTS_PER_CHUNK) / FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2;
        let audio_frames = (frames as f64 / FPS as f64 * AUDIO_LATENTS_PER_SECOND as f64)
            .round_ties_even() as usize;
        Ok(GenerationShape {
            width,
            height,
            frames,
            latent_frames,
            audio_frames,
        })
    }

    /// Explicit experimental single still using the existing video checkpoint
    /// and video VAE. Legacy new(..., 1) continues to snap to five frames.
    /// This is geometry only, not a device/resource admission.
    pub fn new_video_still(width: usize, height: usize) -> Result<Self, String> {
        if width == 0 || height == 0 || width > 1024 || height > 1024
            || !width.is_multiple_of(CANVAS_MULTIPLE)
            || !height.is_multiple_of(CANVAS_MULTIPLE)
        {
            return Err("video still requires bounded positive multiples of 32, at most 1024 on each axis".into());
        }
        Ok(Self { width, height, frames: 1, latent_frames: 1, audio_frames: 0 })
    }

    /// `[channels, frames, height, width]` of the video latent.
    pub fn video_latent_shape(&self) -> Vec<usize> {
        vec![
            VIDEO_LATENT_CHANNELS,
            self.latent_frames,
            self.height / SPATIAL_RATIO,
            self.width / SPATIAL_RATIO,
        ]
    }

    /// `[channels, stereo channels, frames]` of the audio latent.
    pub fn audio_latent_shape(&self) -> Vec<usize> {
        vec![AUDIO_LATENT_CHANNELS, AUDIO_CHANNELS, self.audio_frames]
    }
}

/// Exact task-local compatibility decision, not a model switch or lease.
/// The explicit off option selects the video VAE; without it existing callers
/// preserve the old snapped-video behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoTaskMode { LegacyVideo, ExplicitVideoStill }

pub fn video_task_mode(frames: usize, image_vae: Option<&str>) -> Result<VideoTaskMode,String> {
    match (frames,image_vae) {
        (1,Some("off")) => Ok(VideoTaskMode::ExplicitVideoStill),
        (_,None) | (_,Some("off")) => Ok(VideoTaskMode::LegacyVideo),
        _ => Err("only task-local image-vae=off is supported on the video checkpoint".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_video_still_geometry_never_changes_legacy_snap() {
        use crate::dit::layout::{PackedLayout, SegmentKind};
        assert_eq!(video_task_mode(1,None).unwrap(),VideoTaskMode::LegacyVideo);
        assert_eq!(video_task_mode(1,Some("off")).unwrap(),VideoTaskMode::ExplicitVideoStill);
        assert_eq!(video_task_mode(22,Some("off")).unwrap(),VideoTaskMode::LegacyVideo);
        assert!(video_task_mode(1,Some("on")).is_err());
        for (w,h) in [(512,512),(768,768),(1024,1024),(512,288)] {
            let p=GenerationShape::new_video_still(w,h).unwrap();
            assert_eq!((p.frames,p.latent_frames,p.audio_frames),(1,1,0));
            assert_eq!(p.video_latent_shape(),vec![24,1,h/16,w/16]);
            assert_eq!(p.audio_latent_shape(),vec![32,2,0]);
            let layout=PackedLayout::text_to_video(33,1,h/16,w/16,0);
            assert_eq!(layout.segment(SegmentKind::Audio).len(),0);
            assert_eq!(layout.segment(SegmentKind::Video).len(),w*h/1024);
            assert_eq!(layout.len(),33+w*h/1024);
            assert_eq!(GenerationShape::new(w,h,1).unwrap().frames,5);
        }
        for (w,h) in [(0,512),(511,512),(512,513),(1056,512),(usize::MAX,32)] {
            assert!(GenerationShape::new_video_still(w,h).is_err());
        }
    }

    #[test]
    fn native_one_token_and_repeat_five_are_not_numerically_assumed_equal() {
        // Native video VAE T1 decodes a single temporal token and keeps its
        // last local pixel frame. Repeat-five schemes have five temporal
        // tokens and can select the same local index but different attention
        // context. Even a toy attention with identical video values and one
        // register can differ simply from normalization multiplicity.
        let video_patch=crate::vae::TEMPORAL_RATIO;
        assert_eq!(video_patch,4);
        let native=(1usize,video_patch-1);
        let repeated=(5usize,3usize);
        assert_eq!(native.1,repeated.1);
        assert_ne!(native.0,repeated.0);
        let attention=|tokens:usize| {
            let a=(tokens as f64)*1.0_f64.exp();
            2.0*a/(1.0+a)
        };
        assert!((attention(native.0)-attention(repeated.0)).abs()>0.3);
        // This is not a VAE checkpoint numerical oracle: real Metal and
        // CUDA video-VAE decode must be compared independently.
    }

    #[test]
    fn snaps_to_the_reference_grid() {
        let shape = GenerationShape::new(1344, 768, 120).unwrap();
        assert_eq!(
            (shape.frames, shape.latent_frames, shape.audio_frames),
            (124, 37, 207)
        );
        assert_eq!(shape.video_latent_shape(), vec![24, 37, 48, 84]);
        assert_eq!(shape.audio_latent_shape(), vec![32, 2, 207]);
        let small = GenerationShape::new(448, 256, 22).unwrap();
        assert_eq!(
            (small.frames, small.latent_frames, small.audio_frames),
            (22, 7, 37)
        );
        assert_eq!(GenerationShape::new(1344, 768, 1).unwrap().frames, 5);
        assert!(GenerationShape::new(1000, 768, 124).is_err());
    }
}
