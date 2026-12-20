//! Native contract for the pruned H3 Fun ControlNet. Probing does not read or upload weights.
use crate::dit::{config::PATCH_AREA, config::DitConfig, layout::SegmentKind};
use crate::safetensors::{DType, SafeTensors};

#[derive(Debug, PartialEq, Eq)]
pub struct PrunedControlNet {
    pub channels: usize,
    pub layers: Vec<usize>,
    pub inpaint_post_norm: bool,
}

pub fn receives_skip(kind: SegmentKind) -> bool {
    !matches!(
        kind,
        SegmentKind::Audio | SegmentKind::KeyframeAudio(_) | SegmentKind::ReferenceAudio(_)
    )
}

impl PrunedControlNet {
    pub fn probe(file: &SafeTensors, dit: &DitConfig) -> Result<Self, String> {
        let get = |name: &str| file.get(name).ok_or_else(|| format!("missing {name}"));
        let meta = |key: &str| file.metadata().iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        let check = |name: &str, shape: &[usize], quant: bool| {
            let info = get(name)?;
            if info.shape != shape || !(matches!(info.dtype, DType::BF16 | DType::F32 | DType::F16)
                || quant && info.dtype == DType::I8) {
                return Err(format!("{name}: expected {shape:?}, got {:?} {}", info.shape, info.dtype));
            }
            Ok(())
        };
        if !dit.has_audio() || dit.layers == 0 {
            return Err("Fun ControlNet requires the H3 video DiT".into());
        }
        if meta("minimax_h3_fun_controlnet").is_some_and(|form| form != "adaln_basis") {
            return Err("only pruned adaln_basis ControlNet checkpoints are supported".into());
        }
        let proj = &get("control_proj_in.weight")?.shape;
        if proj.len() != 2 || !proj[1].is_multiple_of(PATCH_AREA) || proj[1] / PATCH_AREA < dit.video_channels {
            return Err("control_proj_in.weight is not compatible with video latent channels".into());
        }
        check("control_proj_in.weight", &[dit.hidden, proj[1]], false)?;
        check("control_proj_in.bias", &[dit.hidden], false)?;
        let count = file.tensors().iter().filter(|info| {
            info.name.starts_with("control_blocks.") && info.name.ends_with(".after_proj.weight")
        }).count();
        if count == 0 || count > dit.layers {
            return Err(format!("unexpected control block count {count}"));
        }
        let layers = if let Some(raw) = meta("control_blocks_places") {
            let json = crate::json::parse(raw).map_err(|e| e.to_string())?;
            json.as_array().ok_or("control_blocks_places must be an array")?.iter().map(|v| {
                v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("invalid control block layer")
            }).collect::<Result<Vec<_>, _>>()?
        } else {
            (0..count).map(|i| i * (dit.layers / count)).collect()
        };
        if layers.len() != count || layers.first() != Some(&0)
            || layers.iter().any(|&i| i >= dit.layers) || layers.windows(2).any(|w| w[0] >= w[1]) {
            return Err("control injection layers must start at zero and strictly increase within the DiT".into());
        }
        let h = dit.hidden;
        // TELA consumes three modalities (text/video/audio), each with six AdaLN vectors.
        for i in 0..count {
            let base = format!("control_blocks.{i}");
            for (suffix, shape, quant) in [
                ("adaln_proj.linear.weight", vec![18 * h, dit.adaln_rank], false),
                ("after_proj.weight", vec![h, h], false),
                ("after_proj.bias", vec![h], false),
                ("attn.qkv_proj.weight", vec![3 * dit.inner(), h], true),
                ("attn.out_proj.weight", vec![h, dit.inner()], true),
                ("attn.q_norm.weight", vec![dit.head_dim], false),
                ("attn.k_norm.weight", vec![dit.head_dim], false),
                ("mlp.fc1.weight", vec![2 * dit.ffn, h], true),
                ("mlp.fc2.weight", vec![h, dit.ffn], true),
                ("norm1.weight", vec![h], false),
                ("norm2.weight", vec![h], false),
            ] {
                check(&format!("{base}.{suffix}"), &shape, quant)?;
            }
        }
        check("control_blocks.0.before_proj.weight", &[h, h], false)?;
        check("control_blocks.0.before_proj.bias", &[h], false)?;
        Ok(Self { channels: proj[1] / PATCH_AREA, layers, inpaint_post_norm: meta("inpaint_masked_pixel_mode") == Some("post_norm") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::write_f32;

    #[test]
    fn probes_pruned_layout_without_weight_upload() {
        let dit = DitConfig {
            hidden: 2, heads: 1, head_dim: 2, ffn: 3, layers: 4, refiner_layers: 0, text_dim: 2,
            video_channels: 1, audio_channels: 1, step_sigmas: vec![], audio_step_sigmas: vec![],
            adaln_rank: 2, adaln_grid: 4, rope_frequencies: 1, norm_eps: 1e-5,
        };
        let mut specs = vec![("control_proj_in.weight".to_owned(), vec![2, 8]),
            ("control_proj_in.bias".to_owned(), vec![2]),
            ("control_blocks.0.before_proj.weight".to_owned(), vec![2, 2]),
            ("control_blocks.0.before_proj.bias".to_owned(), vec![2])];
        for i in 0..2 {
            for (name, shape) in [
                ("adaln_proj.linear.weight", vec![36, 2]), ("after_proj.weight", vec![2, 2]),
                ("after_proj.bias", vec![2]), ("attn.qkv_proj.weight", vec![6, 2]),
                ("attn.out_proj.weight", vec![2, 2]), ("attn.q_norm.weight", vec![2]),
                ("attn.k_norm.weight", vec![2]), ("mlp.fc1.weight", vec![6, 2]),
                ("mlp.fc2.weight", vec![2, 3]), ("norm1.weight", vec![2]), ("norm2.weight", vec![2]),
            ] {
                specs.push((format!("control_blocks.{i}.{name}"), shape));
            }
        }
        let values = specs.iter().map(|(_, s)| vec![0.; s.iter().product()]).collect::<Vec<_>>();
        let inputs = specs.iter().zip(&values).map(|((n,s), v)| (n.as_str(), s.as_slice(), v.as_slice())).collect::<Vec<_>>();
        let dir = std::env::temp_dir().join(format!("mmh3-control-probe-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("control.safetensors");
        for (place, accepted) in [("[0,3]", true), ("[0,0]", false), ("[0,4]", false), ("[1,2]", false)] {
            write_f32(&path, &inputs, &[("control_blocks_places", place), ("minimax_h3_fun_controlnet", "adaln_basis")]).unwrap();
            let result = PrunedControlNet::probe(&SafeTensors::open(&path).unwrap(), &dit);
            assert_eq!(result.is_ok(), accepted);
            if let Ok(header) = result {
                assert_eq!(header.layers, [0, 3]);
                assert_eq!(header.channels, 2);
            }
        }
        write_f32(&path, &inputs[..inputs.len() - 1], &[]).unwrap();
        assert!(PrunedControlNet::probe(&SafeTensors::open(&path).unwrap(), &dit).unwrap_err().contains("norm2"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
