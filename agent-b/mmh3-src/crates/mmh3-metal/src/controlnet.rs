//! Metal primitives for the pruned H3 ControlNet. These do not enable a production Pose path.
use crate::{Error, Result, ops::Array};
use mmh3_core::{
    controlnet::receives_skip,
    dit::layout::{Segment, SegmentKind},
};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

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
        assert_eq!(add_projected_skip(&hidden, &skip, &bias, &segments, 0.).unwrap().to_f32().unwrap(), hidden.to_f32().unwrap());
        assert!(add_projected_skip(&hidden, &skip, &bias, &segments[1..], 0.5).is_err());
    }
}
