#![cfg(target_os = "macos")]

use mmh3_core::{direct_file::DirectFile, nvfp4::Layout, safetensors::{DType, SafeTensors}};
use mmh3_metal::{Device, ops::{Array, PackedNvfp4}};
use std::path::Path;

#[test]
#[ignore = "requires operator-provided existing NVFP4 checkpoint; one real matrix only"]
fn real_qwen_projection_fused_without_expanded_weights() {
    let filename = std::env::var("MMH3_NVFP4_TEST_CHECKPOINT").unwrap();
    let file = SafeTensors::open(Path::new(&filename)).unwrap();
    let reader = DirectFile::open_buffered(Path::new(&filename)).unwrap();
    assert!(reader.has_cache_bypass());
    let base = "model.layers.0.self_attn.q_proj";
    let payload = file.get(&format!("{base}.weight")).unwrap();
    let scale = file.get(&format!("{base}.weight_scale")).unwrap();
    let global = file.get(&format!("{base}.weight_scale_2")).unwrap();
    assert_eq!(payload.dtype, DType::U8);
    assert_eq!(scale.dtype,DType::F8E4M3);
    assert_eq!(global.dtype,DType::F32);
    let n = payload.shape[0]; let k = payload.shape[1]*2;
    assert_eq!([n,k],[8192,5120]);
    let read = |info:&mmh3_core::safetensors::TensorInfo| {
        let mut data=vec![0;info.byte_count()];
        assert_eq!(reader.read_at(file.file_offset(info),&mut data).unwrap(),data.len()); data
    };
    let packed=read(payload); let scales=read(scale);
    let global=f32::from_le_bytes(read(global).try_into().unwrap());
    let layout=Layout::new(n,k).unwrap();
    assert_eq!(scales.len(),layout.scale_bytes());
    let input:Vec<_>=(0..2*k).map(|x| (((x*13+7)%127) as f32-63.)/64.).collect();
    let device=Device::new().unwrap();
    let initial=device.release_idle().unwrap();
    let start=std::time::Instant::now();
    {
        let w=PackedNvfp4::new(&device,n,k,&packed,&scales,global).unwrap();
        let x=Array::from_f32(&device,2,k,&input).unwrap();
        let y=w.product(&x).unwrap();
        device.synchronize().unwrap();
        let result=y.to_f32().unwrap();
        assert_eq!(result.len(),2*n);
        assert!(result.iter().all(|f|f.is_finite()));
        let mut row=vec![0.;k]; let(mut squared,mut reference_squared)=(0f64,0f64);
        for out in [0,1,31,32,127,128,4096,8191] {
            layout.decode_row(out,&packed[out*k/2..(out+1)*k/2],&scales,global,&mut row).unwrap();
            for batch in 0..2 {
                let expected:f64=input[batch*k..(batch+1)*k].iter().zip(&row).map(|(a,b)|*a as f64**b as f64).sum();
                let real=result[batch*n+out] as f64;
                squared+=(real-expected).powi(2); reference_squared+=expected.powi(2);
            }
        }
        let rel=(squared/reference_squared).sqrt();
        println!("real NVFP4 matrix {n}x{k}, 2 input rows, relative L2 of 16 independent CPU dot products={rel:.8}, packed bytes={}, scale bytes={}, elapsed_ms={}, peak_metal_bytes={}",packed.len(),scales.len(),start.elapsed().as_millis(),device.stats().peak_allocated_bytes);
        assert!(rel<1e-4,"Metal/CPU numerical mismatch {rel}");
        let reused=w.product(&x).unwrap().to_f32().unwrap();
        assert_eq!(result,reused,"reused packed buffers changed output");
    }
    device.synchronize().unwrap();
    let end=device.release_idle().unwrap();
    println!("initial allocation={initial:?}; after drop and fence={end:?}; peak_metal_bytes={}",device.stats().peak_allocated_bytes);
}
