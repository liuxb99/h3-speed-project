use crate::numeric::{bf16_to_f32, f16_to_f32};
use crate::safetensors::{DType, SafeTensors, TensorInfo};
use crate::direct_file::DirectFile;

/// A dense row-major FP32 tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape does not match the data length"
        );
        Tensor { shape, data }
    }

    /// Reads a floating-point tensor from a checkpoint and widens it to FP32.
    pub fn load(file: &SafeTensors, info: &TensorInfo) -> Result<Self, String> {
        let bytes = file.data(info);
        let mut data = Vec::with_capacity(info.element_count());
        Self::append_float(info, bytes, &mut data)?;
        Ok(Tensor::new(info.shape.clone(), data))
    }

    /// Same numerical decoding, using an already-open uncached, unaligned descriptor.
    /// Read bounded chunks so a one-shot adapter does not also fault its payload into
    /// the mapped checkpoint's file cache. A cache-bypass refusal is an error, not a credit.
    pub fn load_uncached(
        file: &SafeTensors,
        info: &TensorInfo,
        reader: &DirectFile,
    ) -> Result<Self, String> {
        if !reader.has_cache_bypass() || reader.is_direct() {
            return Err("uncached tensor load requires a non-direct cache-bypass descriptor".into());
        }
        if !matches!(info.dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(format!("tensor {} has unsupported dtype {}", info.name, info.dtype));
        }
        let mut data = Vec::with_capacity(info.element_count());
        const CHUNK: usize = 1 << 20;
        let mut buffer = vec![0; CHUNK.min(info.byte_count())];
        let base = file.file_offset(info);
        let mut offset = 0;
        while offset < info.byte_count() {
            let n = (info.byte_count() - offset).min(buffer.len());
            let position = base.checked_add(offset as u64).ok_or("tensor offset overflow")?;
            let got = reader.read_at(position, &mut buffer[..n]).map_err(|e| e.to_string())?;
            if got != n {
                return Err(format!("short read of tensor {}: {got}/{n}", info.name));
            }
            Self::append_float(info, &buffer[..n], &mut data)?;
            offset += n;
        }
        if data.len() != info.element_count() {
            return Err(format!("decoded tensor length mismatch for {}", info.name));
        }
        Ok(Tensor::new(info.shape.clone(), data))
    }

    fn append_float(info: &TensorInfo, bytes: &[u8], data: &mut Vec<f32>) -> Result<(), String> {
        match info.dtype {
            DType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .for_each(|&chunk| data.push(f32::from_le_bytes(chunk))),
            DType::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .for_each(|&chunk| data.push(bf16_to_f32(u16::from_le_bytes(chunk)))),
            DType::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .for_each(|&chunk| data.push(f16_to_f32(u16::from_le_bytes(chunk)))),
            other => {
                return Err(format!(
                    "tensor {} has unsupported dtype {other}",
                    info.name
                ));
            }
        };
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn uncached_tensor_matches_existing_checkpoint_bytes() {
    use std::path::Path;
    let path = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/dit_tiny.safetensors"));
    let file = SafeTensors::open(path).unwrap();
    let reader = DirectFile::open_buffered(path).unwrap();
    assert!(reader.has_cache_bypass());
    let mut checked = 0;
    let mut checked_bytes = 0;
    for info in file.tensors() {
        if matches!(info.dtype, DType::F32 | DType::BF16 | DType::F16) {
            let actual = Tensor::load_uncached(&file, info, &reader).unwrap();
            let expected = Tensor::load(&file, info).unwrap();
            assert_eq!(actual.shape, expected.shape, "{}", info.name);
            assert_eq!(actual.data.len(), expected.data.len(), "{}", info.name);
            assert!(actual.data.iter().zip(&expected.data).all(|(a,b)| a.to_bits() == b.to_bits()), "{}", info.name);
            checked += 1;
            checked_bytes += info.byte_count();
        }
    }
    assert!(checked > 0);
    println!("cache-bypass accepted; {checked} tensors, {checked_bytes} source bytes, bit-exact FP32 decoding");
}
