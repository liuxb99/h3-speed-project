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
}

impl Run {
    fn validate(&self, sample: Sample) -> Result<(), &'static str> {
        if sample.pressure != 1 {
            return Err("pressure is not normal");
        }
        if sample.swap_used > self.start.swap_used || sample.swap_out != self.start.swap_out {
            return Err("swap usage/cumulative swapouts changed adversely");
        }
        if sample.compressor.saturating_sub(self.start.compressor) > 256 * (1 << 20) {
            return Err("compressor grew by more than 256 MiB");
        }
        if sample.footprint.saturating_sub(self.start.footprint) > self.footprint_growth_limit {
            return Err("physical footprint growth exceeded opt-in budget");
        }
        // Use whole-host decline as an adverse observation, never count reclaimable
        // pages or the Metal recommendation as capacity, never add FP and Metal.
        let decline = self.previous.free.saturating_sub(sample.free);
        if sample.free.saturating_sub(decline) < PROTECTED {
            return Err("physical reserve would not cover the preceding boundary decline");
        }
        Ok(())
    }
}

// One offline invocation owns this state; production HTTP and worker paths do not opt in.
static RUN: Mutex<Option<Run>> = Mutex::new(None);

pub(super) fn check(
    stage: &str,
    limit: Option<u64>,
    metal: Option<(u64, u64, u64, u64)>,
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
        }),
    };
    state.max_footprint = state.max_footprint.max(footprint);
    if let Some((before, after, _, _)) = metal {
        state.max_metal = state.max_metal.max(before.max(after));
    }
    let ledger_peak = mmh3_metal::footprint_peak_bytes();
    let verdict = state.validate(s).and_then(|()| match ledger_peak {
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
    state.previous = s;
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
    fn adverse_inputs_are_refused_without_credit() {
        let baseline = Sample {
            free: 37 * GIB, compressor: 5 * GIB, swap_used: GIB, swap_out: 132_563_079,
            pressure: 1, footprint: 1 << 20,
        };
        let run = Run { start: baseline, previous: baseline, max_footprint: 0, max_metal: 0, footprint_growth_limit: 23 * GIB };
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
