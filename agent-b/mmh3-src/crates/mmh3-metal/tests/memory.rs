#![cfg(target_os = "macos")]
//! What the device says it has left, which is its own test binary so that what this process takes
//! is what this file took.
use mmh3_metal::{Device, ops::Array};

/// The device counts what a context takes against the process, so what it leaves shrinks by the
/// memory a model would hold.
#[test]
fn taking_memory_leaves_less_of_it() {
    let device = Device::new().unwrap();
    let (before, recommended) = mmh3_metal::memory_info().unwrap();
    assert!(
        before > 0 && before <= recommended,
        "{before}/{recommended}"
    );

    let rows = 1024;
    let cols = 1024;
    let held = Array::zeros(&device, rows, cols).unwrap();
    let (after, _) = mmh3_metal::memory_info().unwrap();
    assert!(
        before - after >= rows * cols * 4,
        "an array of {} bytes left {before} and then {after}",
        rows * cols * 4
    );

    drop(held);
}

#[test]
fn releasing_idle_pool_does_not_release_live_arrays() {
    let device = Device::new().unwrap();
    let live = Array::from_f32(&device, 1, 4, &[2.0, -1.0, 4.0, 8.0]).unwrap();
    let idle = Array::zeros(&device, 1024, 1024).unwrap();
    let memory_before = mmh3_metal::host_memory();
    drop(idle);
    let (metal_before, released, metal_after) = device.release_idle().unwrap();
    let memory_after = mmh3_metal::host_memory();
    println!("rss/footprint/swap/pressure: {memory_before:?} -> {memory_after:?}; Metal: {metal_before} -> {metal_after}; released={released}");
    assert!(memory_before[0].is_some() && memory_before[1].is_some());
    assert!(released >= (1024 * 1024 * 4) as u64, "no idle pool released: {released}");
    assert_eq!(device.release_idle().unwrap().1, 0);
    assert_eq!(live.to_f32().unwrap(), [2.0, -1.0, 4.0, 8.0]);
}
