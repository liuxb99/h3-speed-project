use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const GIB: u64 = 1 << 30;
const PROTECTED: u64 = 8 * GIB;

#[derive(Clone, Copy)]
struct Sample {
    free: u64,
    compressor: u64,
    swap_used: u64,
    swap_out: u64,
    pressure: u64,
    footprint: u64,
}

struct Run {
    start: Sample,
    previous: Sample,
    max_footprint: u64,
    max_metal: u64,
    footprint_growth_limit: u64,
    measured_preview: bool,
    phase_admission: bool,
}

impl Run {
    fn validate_health(&self, sample: Sample) -> Result<(), &'static str> {
        if sample.pressure != 1 {
            return Err("pressure is not normal");
        }
        if self.phase_admission {
            // Bounded normal paging/compression is allowed; a meaningful cumulative
            // or abrupt paging rise still aborts the isolated job. A counter reset
            // is missing evidence, not a zero swapout.
            if sample.swap_out<self.start.swap_out || sample.swap_out<self.previous.swap_out
                || sample.swap_used.saturating_sub(self.start.swap_used)>512*(1<<20)
                || sample.swap_out.saturating_sub(self.start.swap_out)>16384
                || sample.swap_out.saturating_sub(self.previous.swap_out)>8192
                || sample.compressor.saturating_sub(self.start.compressor)>GIB
            {return Err("phase envelope exceeded bounded paging/compression");}
        } else {
            if sample.swap_used>self.start.swap_used || sample.swap_out!=self.start.swap_out {
                return Err("swap usage/cumulative swapouts changed adversely");
            }
            if sample.compressor.saturating_sub(self.start.compressor)>256*(1<<20) {
                return Err("compressor grew by more than 256 MiB");
            }
        }
        if sample.footprint.saturating_sub(self.start.footprint) > self.footprint_growth_limit {
            return Err("physical footprint growth exceeded opt-in budget");
        }
        Ok(())
    }

    fn validate(&self, sample:Sample)->Result<(), &'static str>{
        self.validate_boundary(sample,false)
    }

    fn validate_boundary(&self,sample:Sample,verified_text_release:bool)->Result<(), &'static str>{
        self.validate_health(sample)?;
        // New explicitly opted-in phase profile logs free/remaining demand, but
        // does not abort a healthy bounded job for transient free alone.
        if self.phase_admission{return Ok(());}
        // Use whole-host decline as an adverse observation, never count reclaimable
        // pages or the Metal recommendation as capacity, never add FP and Metal.
        // Only the measured small preview may recognize an actual fenced text
        // idle release. Its following real reference-VAE stage was measured at
        // <0.5 GiB Metal and <0.82 GiB footprint. Do not double-charge the
        // preceding text decline when evaluating that distinct verified phase.
        // The 2 GiB real free reserve and all other health/peak vetoes still apply.
        let decline=if self.measured_preview && verified_text_release{0}else{self.previous.free.saturating_sub(sample.free)};
        let reserve=if self.measured_preview {2*GIB}else{PROTECTED};
        if sample.free.saturating_sub(decline) < reserve {
            return Err("physical reserve would not cover the preceding boundary decline");
        }
        Ok(())
    }
}

// One offline invocation owns this state; production HTTP and worker paths do not opt in.
static RUN: Mutex<Option<Run>> = Mutex::new(None);

pub(super) fn check_before_release(stage:&str)->Result<(),Box<dyn std::error::Error>> {
    check_inner(stage,None,None,false)
}

pub(super) fn check(stage:&str,limit:Option<u64>,metal:Option<(u64,u64,u64,u64)>)->Result<(),Box<dyn std::error::Error>> {
    check_inner(stage,limit,metal,true)
}

// Before-load admission charges an entire process budget + checkpoint staging. Once
// the same guarded run owns its allocations, reserve only the larger remaining
// bound of the two overlapping ledgers plus bounded *future* scratch and margin.
// Never credit file cache or add allocated Metal to physical footprint.
fn remaining_stage_headroom(cap:u64,footprint_growth:u64,metal_live:u64,block_bytes:u64,reserve:u64)->Result<u64,&'static str>{
    if footprint_growth>cap || metal_live>cap || block_bytes==0 || block_bytes>1536*(1<<20) {
        return Err("invalid or exceeded guarded allocation envelope");
    }
    let remaining=(cap-footprint_growth).max(cap-metal_live);
    remaining.checked_add(block_bytes).and_then(|n|n.checked_add(GIB+reserve)).ok_or("incremental envelope overflow")
}

pub(super) fn initialized()->Result<bool,Box<dyn std::error::Error>>{
    if std::env::var("MMH3_METAL_POSE_DYNAMIC_VETO").as_deref()!=Ok("1"){return Ok(false);}
    Ok(RUN.lock().map_err(|_|"Metal Pose dynamic state poisoned")?.is_some())
}

pub(super) fn check_running(cap:u64,block_bytes:u64)->Result<(),Box<dyn std::error::Error>>{
    let [_,fp,swap,pressure]=mmh3_metal::host_memory();
    let [free,file_backed,anonymous,wired,compressor,outs]=mmh3_metal::vm_counters();
    let (Some(fp),Some(swap),Some(pressure),Some(free),Some(compressor),Some(outs))=(fp,swap,pressure,free,compressor,outs)
        else{return Err("missing running native memory ledger".into())};
    let (metal_free,metal_recommended)=mmh3_metal::memory_info()?;
    let metal_actual=metal_recommended.saturating_sub(metal_free)as u64;
    let logical=mmh3_metal::allocated_bytes()as u64;
    let (required,growth,remaining_metal,remaining_fp,margin,phase_admission)={
        let locked=RUN.lock().map_err(|_|"Metal Pose dynamic state poisoned")?;
        let state=locked.as_ref().ok_or("running gate without initial admission")?;
        if cap!=state.footprint_growth_limit{return Err("running Pose budget differs from admitted budget".into());}
        let sample=Sample{free,compressor,swap_used:swap,swap_out:outs,pressure,footprint:fp};
        state.validate_health(sample).map_err(|s|format!("running Pose veto: {s}"))?;
        let growth=fp.saturating_sub(state.start.footprint);
        let live=metal_actual.max(logical);
        let margin=if state.measured_preview{2*GIB}else{PROTECTED};
        let required=remaining_stage_headroom(cap,growth,live,block_bytes,margin)?;
        (required,growth,cap.saturating_sub(live),cap.saturating_sub(growth),margin,state.phase_admission)
    };
    // Pressure/paging/actual native allocations and retained footprint are all
    // evaluated before this physical reserve; cache is an observation only.
    eprintln!("pose_running_incremental admitted_cap={cap} footprint_growth={growth} metal_actual={metal_actual} metal_logical_live={logical} remaining_metal={remaining_metal} remaining_footprint={remaining_fp} future_control_block_bytes={block_bytes} reserve={margin} required_incremental={required} strict_free={free} file_backed={file_backed:?} wired={wired:?} anonymous={anonymous:?} compressed={compressor} pressure={pressure} swap={swap} swapouts={outs}");
    if !phase_admission && free<required{return Err(format!("Metal Pose running incremental reserve veto: free={free}, required={required}").into());}
    check("running_incremental_gate",None,Some((metal_actual,metal_actual,metal_recommended as u64,
        mmh3_metal::Device::shared()?.stats().peak_allocated_bytes)))
}

fn check_inner(

    stage: &str,
    limit: Option<u64>,
    metal: Option<(u64, u64, u64, u64)>,
    reserve: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var("MMH3_METAL_POSE_DYNAMIC_VETO").as_deref() != Ok("1") {
        return Ok(());
    }
    let mut locked = RUN.lock().map_err(|_| "Metal Pose dynamic state poisoned")?;
    if locked.is_none() && limit.is_none() {
        // An unrelated non-Pose phase must not opt in or create the state.
        return Ok(());
    }
    let [rss, footprint, swap_used, pressure] = mmh3_metal::host_memory();
    let [free, file_backed, anonymous, wired, compressor, swap_out] = mmh3_metal::vm_counters();
    let (Some(footprint), Some(swap_used), Some(pressure), Some(free), Some(compressor), Some(swap_out))
        = (footprint, swap_used, pressure, free, compressor, swap_out)
    else {
        return Err("Metal Pose dynamic veto: required native sample unavailable".into());
    };
    let s = Sample { free, compressor, swap_used, swap_out, pressure, footprint };
    let state = match locked.as_mut() {
        Some(state) => state,
        None => locked.insert(Run {
            start: s, previous: s, max_footprint: footprint, max_metal: 0,
            footprint_growth_limit: limit.ok_or("missing isolated Pose budget")?,
            measured_preview: std::env::var("MMH3_METAL_MEASURED_22F").as_deref()==Ok("1"),
            phase_admission: std::env::var("MMH3_METAL_PHASE_ADMISSION").as_deref()==Ok("1"),
        }),
    };
    state.max_footprint = state.max_footprint.max(footprint);
    if let Some((before, after, _, _)) = metal {
        state.max_metal = state.max_metal.max(before.max(after));
    }
    let ledger_peak = mmh3_metal::footprint_peak_bytes();
    let verified_text_release=stage=="after_text" && metal.is_some_and(|(before,after,_,_)|before>=after && after<=1<<20);
    let health=if reserve{state.validate_boundary(s,verified_text_release)}else{state.validate_health(s)};
    let verdict = health.and_then(|()| match ledger_peak {
        Some(peak) if peak.saturating_sub(state.start.footprint) <= state.footprint_growth_limit => Ok(()),
        Some(_) => Err("lifetime task ledger footprint exceeded opt-in budget"),
        None => Err("lifetime task ledger footprint unavailable"),
    });
    let epoch_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    eprintln!(
        "pose_dynamic stage={stage} pid={} epoch_ms={epoch_ms} rss_bytes={rss:?}          footprint_bytes={footprint} lifetime_ledger_peak_bytes={ledger_peak:?} sampled_footprint_peak_bytes={} strict_free_bytes={free}          file_backed_bytes={file_backed:?} anonymous_bytes={anonymous:?} wired_bytes={wired:?}          compressor_bytes={compressor} swap_used_bytes={swap_used} swapout_pages_total={swap_out}          pressure_level={pressure} metal_alloc_before_after_recommended_context_peak_bytes={metal:?}          sampled_metal_peak_bytes={:?} external_strata_speed=external_only verdict={verdict:?}",
        std::process::id(), state.max_footprint,
        (state.max_metal != 0).then_some(state.max_metal),
    );
    verdict.map_err(|cause| format!("Metal Pose dynamic veto at {stage}: {cause}"))?;
    if reserve {state.previous = s;}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_vm_and_task_ledgers_without_device_initialization() {
        let counters = mmh3_metal::vm_counters();
        let footprint = mmh3_metal::host_memory()[1].expect("current physical footprint");
        let peak = mmh3_metal::footprint_peak_bytes().expect("lifetime physical footprint");
        let free = counters[0].expect("strict free bytes");
        let swapouts = counters[5].expect("swapout page counter");
        assert!(counters.iter().all(Option::is_some));
        assert!(peak >= footprint && footprint > 0 && free > 0);
        let epoch_ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
        eprintln!("native ledger sample epoch_ms={epoch_ms} strict_free_bytes={free} swapout_pages_total={swapouts} footprint_bytes={footprint} ledger_peak_bytes={peak}");
    }

    #[test]
    fn historical_low_raw_never_gets_cache_credit() {
        let required = super::super::pose_headroom_bytes(23.0, 4_531_220_608).unwrap();
        // Rounded up as an upper bound from read-only natural-traffic samples;
        // this does not embed a host, PID, timestamps or exact external workload.
        assert!(super::super::pose_check_snapshot(required, Some(12 * GIB), Some(GIB), Some(1)).is_err());
        assert!(super::super::pose_check_snapshot(required, None, Some(GIB), Some(1)).is_err());
    }

    #[test]
    fn stage_profile_uses_pressure_paging_peak_and_not_transient_free(){
        let baseline=Sample{free:25*GIB,compressor:GIB,swap_used:GIB,swap_out:20000,pressure:1,footprint:1<<20};
        let run=Run{start:baseline,previous:baseline,max_footprint:0,max_metal:0,footprint_growth_limit:23*GIB,measured_preview:false,phase_admission:true};
        assert!(run.validate(Sample{free:128<<20,swap_used:GIB+(64<<20),swap_out:20064,compressor:GIB+(64<<20),..baseline}).is_ok());
        for bad in [Sample{pressure:2,..baseline},Sample{swap_out:0,..baseline},Sample{swap_out:30000,..baseline},Sample{swap_used:GIB+(513<<20),..baseline},Sample{compressor:2*GIB+1,..baseline},Sample{footprint:baseline.footprint+23*GIB+1,..baseline}]{
            assert!(run.validate(bad).is_err());
        }
    }

    #[test]
    fn running_budget_does_not_charge_loaded_checkpoint_again(){
        let required=remaining_stage_headroom(23*GIB,4*GIB+330*(1<<20),3*GIB,768*(1<<20),8*GIB).unwrap();
        assert_eq!(required,29*GIB+768*(1<<20));
        assert!(required<33*GIB);
        assert!(super::super::pose_check_snapshot(super::super::pose_headroom_bytes(23.,4_531_220_608).unwrap(),Some(33*GIB),Some(GIB),Some(1)).is_err());
        assert!(remaining_stage_headroom(23*GIB,24*GIB,3*GIB,768*(1<<20),8*GIB).is_err());
        assert!(remaining_stage_headroom(23*GIB,4*GIB,24*GIB,768*(1<<20),8*GIB).is_err());
    }

    #[test]
    fn measured_preview_preserves_paging_pressure_and_real_peak_veto(){
        let baseline=Sample{free:3*GIB,compressor:GIB,swap_used:GIB,swap_out:7,pressure:1,footprint:1<<20};
        let run=Run{start:baseline,previous:baseline,max_footprint:0,max_metal:0,footprint_growth_limit:4*GIB,measured_preview:true,phase_admission:false};
        assert!(run.validate(baseline).is_ok());
        let low=Sample{free:GIB,..baseline};assert!(run.validate_health(low).is_ok());assert!(run.validate(low).is_err());
        let same=Sample{free:2*GIB+1,..baseline};assert!(run.validate(same).is_err());assert!(run.validate_boundary(same,true).is_ok());
        assert!(run.validate_boundary(low,true).is_err());
        assert!(run.validate_health(Sample{pressure:2,..baseline}).is_err());
        for bad in [Sample{pressure:2,..baseline},Sample{swap_out:8,..baseline},Sample{swap_used:GIB+1,..baseline},Sample{compressor:GIB+(257<<20),..baseline},Sample{footprint:baseline.footprint+4*GIB+1,..baseline},Sample{free:GIB,..baseline},Sample{free:2*GIB+1,..baseline}]{assert!(run.validate(bad).is_err());}
    }

    #[test]
    fn adverse_inputs_are_refused_without_credit() {
        let baseline = Sample {
            free: 37 * GIB, compressor: 5 * GIB, swap_used: GIB, swap_out: 132_563_079,
            pressure: 1, footprint: 1 << 20,
        };
        let run = Run { start: baseline, previous: baseline, max_footprint: 0, max_metal: 0, footprint_growth_limit: 23 * GIB, measured_preview:false,phase_admission:false };
        assert!(run.validate(baseline).is_ok());
        for bad in [
            Sample { pressure: 2, ..baseline },
            Sample { swap_out: baseline.swap_out + 1, ..baseline },
            Sample { swap_out: 0, ..baseline },
            Sample { swap_used: baseline.swap_used + 1, ..baseline },
            Sample { compressor: baseline.compressor + 257 * (1 << 20), ..baseline },
            Sample { footprint: baseline.footprint + 23 * GIB + 1, ..baseline },
            Sample { free: 22 * GIB, ..baseline },
        ] {
            assert!(run.validate(bad).is_err());
        }
    }
}
