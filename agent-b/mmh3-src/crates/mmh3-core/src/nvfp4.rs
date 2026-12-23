//! Native packed NVFP4 checkpoint format, independent of model/compute backend.
//! E2M1/FP8 scales follow NVIDIA block scaling; checkpoint nibble order and scale
//! storage follow Comfy Kitchen's TensorCoreNVFP4Layout (format reference:
//! https://github.com/Comfy-Org/comfy-kitchen/tree/17b0307fc0b02a16389321313943fe06114c36ab).
//! TELA's generic NVFP4 scalar decoder is a separate numerical reference;
//! its internal low-first packing is not the checkpoint's high-first packing.

use crate::dit::veda::fp8_e4m3_to_f32;

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    rows: usize,
    cols: usize,
    block_cols: usize,
    tiles_per_row: usize,
    scales_len: usize,
}

impl Layout {
    pub fn new(rows: usize, cols: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || cols % 16 != 0 {
            return Err("NVFP4 requires nonempty rows and columns divisible by 16".into());
        }
        let block_cols = cols / 16;
        let row_tiles = rows.div_ceil(128);
        let tiles_per_row = block_cols.div_ceil(4);
        let scales_len = row_tiles.checked_mul(tiles_per_row)
            .and_then(|n| n.checked_mul(512)).ok_or("NVFP4 scale size overflow")?;
        rows.checked_mul(cols / 2).ok_or("NVFP4 weight size overflow")?;
        Ok(Self { rows, cols, block_cols, tiles_per_row, scales_len })
    }

    pub fn packed_row_bytes(self) -> usize { self.cols / 2 }
    pub fn scale_bytes(self) -> usize { self.scales_len }

    /// In a 128-row by four-group tile, 32 rows interleave four row banks,
    /// each of which contains the four 16-element scale groups.
    pub fn scale_index(self, row: usize, group: usize) -> Result<usize, String> {
        if row >= self.rows || group >= self.block_cols {
            return Err("NVFP4 scale index out of bounds".into());
        }
        let tile = (row / 128) * self.tiles_per_row + group / 4;
        Ok(tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + group % 4)
    }

    /// Dequantize only one row. Keep packed weights resident; callers may apply
    /// the same indexing to a fused tile on an accelerator instead of retaining
    /// a full expanded matrix. `scales` includes the blocked padding entries.
    pub fn decode_row(self, row: usize, packed: &[u8], scales: &[u8], global: f32,
        output: &mut [f32]) -> Result<(), String> {
        if packed.len() != self.packed_row_bytes() || scales.len() != self.scale_bytes()
            || output.len() != self.cols || !global.is_finite() || global < 0.0 {
            return Err("invalid NVFP4 packed row, scales, output or global scale".into());
        }
        for group in 0..self.block_cols {
            let factor = fp8_e4m3_to_f32(scales[self.scale_index(row, group)?]) * global;
            if !factor.is_finite() || factor < 0.0 {
                return Err("invalid NVFP4 block scale".into());
            }
            for (i, &byte) in packed[group * 8..group * 8 + 8].iter().enumerate() {
                output[group * 16 + i * 2] = e2m1(byte >> 4) * factor;
                output[group * 16 + i * 2 + 1] = e2m1(byte & 15) * factor;
            }
        }
        Ok(())
    }
}

fn e2m1(code: u8) -> f32 {
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = MAGNITUDES[(code & 7) as usize];
    if code & 8 != 0 { -magnitude } else { magnitude }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_layout_nibbles_and_padding() {
        let layout = Layout::new(129, 80).unwrap();
        assert_eq!(layout.scale_bytes(), 2048);
        for (r, g, expected) in [(0,0,0),(31,3,499),(32,0,4),(127,3,511),
            (0,4,512),(128,0,1024)] {
            assert_eq!(layout.scale_index(r,g).unwrap(), expected);
        }
        assert!(layout.scale_index(129, 0).is_err());
        assert!(Layout::new(1, 15).is_err());
        let mini = Layout::new(1, 16).unwrap();
        let mut scales = vec![0; mini.scale_bytes()];
        scales[0] = 0x38;
        let packed = [0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef];
        let mut dst = [0.;16];
        mini.decode_row(0,&packed,&scales,2.0,&mut dst).unwrap();
        assert_eq!(dst, [0.,1.,2.,3.,4.,6.,8.,12.,-0.,-1.,-2.,-3.,-4.,-6.,-8.,-12.]);
        scales[0] = 0x7f;
        assert!(mini.decode_row(0,&packed,&scales,2.0,&mut dst).is_err());
    }

    /// Real model rows only, opt-in; no checkpoint is generated, committed or loaded fully.
    #[cfg(target_os="macos")]
    #[test]
    #[ignore = "requires existing operator-provided NVFP4 and BF16 checkpoints"]
    fn real_nvfp4_checkpoint_rows_against_bf16() {
        use crate::{direct_file::DirectFile, numeric::bf16_to_f32, safetensors::{DType, SafeTensors}};
        use std::path::Path;
        let q_path = std::env::var("MMH3_NVFP4_TEST_CHECKPOINT").unwrap();
        let b_path = std::env::var("MMH3_NVFP4_TEST_BF16").unwrap();
        let q = SafeTensors::open(Path::new(&q_path)).unwrap();
        let b = SafeTensors::open(Path::new(&b_path)).unwrap();
        let qr = DirectFile::open_buffered(Path::new(&q_path)).unwrap();
        let br = DirectFile::open_buffered(Path::new(&b_path)).unwrap();
        assert!(qr.has_cache_bypass() && br.has_cache_bypass());
        let base = "model.layers.0.self_attn.q_proj";
        let qw = q.get(&format!("{base}.weight")).unwrap();
        let bw = b.get(&format!("{base}.weight")).unwrap();
        let scale = q.get(&format!("{base}.weight_scale")).unwrap();
        let global = q.get(&format!("{base}.weight_scale_2")).unwrap();
        let meta = q.get(&format!("{base}.comfy_quant")).unwrap();
        assert_eq!(qw.dtype,DType::U8); assert_eq!(bw.dtype,DType::BF16);
        assert_eq!(bw.shape,[8192,5120]); assert_eq!(qw.shape,[8192,2560]);
        assert_eq!(scale.dtype,DType::F8E4M3); assert_eq!(scale.shape,[8192,320]);
        assert_eq!(global.dtype,DType::F32); assert_eq!(global.byte_count(),4);
        let layout = Layout::new(bw.shape[0],bw.shape[1]).unwrap();
        let read = |f:&SafeTensors,r:&DirectFile,t:&crate::safetensors::TensorInfo| {
            let mut buf = vec![0;t.byte_count()];
            assert_eq!(r.read_at(f.file_offset(t),&mut buf).unwrap(),buf.len()); buf
        };
        let meta_bytes = read(&q,&qr,meta);
        let parsed = crate::json::parse(std::str::from_utf8(&meta_bytes).unwrap()).unwrap();
        assert_eq!(parsed.get("format").and_then(crate::json::Value::as_str),Some("nvfp4"));
        assert_eq!(parsed.get("full_precision_matrix_mult").and_then(crate::json::Value::as_bool),Some(true));
        let scales = read(&q,&qr,scale);
        let global = f32::from_le_bytes(read(&q,&qr,global).try_into().unwrap());
        let mut a = vec![0.;bw.shape[1]]; let mut wrong = a.clone();
        let cosine = |x:&[f32],y:&[f32]| { let(mut dot,mut xx,mut yy)=(0f64,0f64,0f64);
            for (&u,&v) in x.iter().zip(y) { let(u,v)=(u as f64,v as f64); dot+=u*v; xx+=u*u; yy+=v*v; }
            dot/(xx*yy).sqrt() };
        for row in [0,1,31,32,127,128,4096,8191] {
            let mut packed=vec![0;layout.packed_row_bytes()]; let mut raw=vec![0;bw.shape[1]*2];
            let off=q.file_offset(qw)+(row*packed.len()) as u64;
            assert_eq!(qr.read_at(off,&mut packed).unwrap(),packed.len());
            let off=b.file_offset(bw)+(row*raw.len()) as u64;
            assert_eq!(br.read_at(off,&mut raw).unwrap(),raw.len());
            let reference:Vec<_>=raw.chunks_exact(2).map(|x|bf16_to_f32(u16::from_le_bytes(x.try_into().unwrap()))).collect();
            layout.decode_row(row,&packed,&scales,global,&mut a).unwrap();
            for p in &mut packed { *p=p.rotate_left(4); }
            layout.decode_row(row,&packed,&scales,global,&mut wrong).unwrap();
            let (correct,bad)=(cosine(&a,&reference),cosine(&wrong,&reference));
            println!("row={row} checkpoint_vs_bf16={correct:.6} swapped_nibble_control={bad:.6}");
            assert!(correct.is_finite() && correct > bad + 0.2, "row {row} nibble order not established");
        }
    }
}
