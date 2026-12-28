//! Receipt for the existing one-shot local Metal video command, not the server.
use std::{
    error::Error,
    fs::{File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Run {
    dir: PathBuf,
    intent: String,
    id: String,
}

fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    File::open(path.parent().ok_or("receipt parent missing")?)?.sync_all()?;
    Ok(())
}

impl Run {
    fn start(dir: PathBuf, intent: String) -> Result<Self> {
        if intent.len() != 64 || !intent.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err("invalid Director intent digest".into());
        }
        let mut entropy = [0u8; 16];
        File::open("/dev/urandom")?.read_exact(&mut entropy)?;
        let id = format!("video_{}", entropy.iter().map(|b| format!("{b:02x}")).collect::<String>());
        let record = Self { dir, intent, id };
        publish(&record.dir.join("accepted"), record.payload("accepted", None).as_bytes())?;
        Ok(record)
    }

    fn payload(&self, state: &str, after_bytes: Option<u64>) -> String {
        let bytes = after_bytes.map_or_else(|| "unknown".to_string(), |n| n.to_string());
        format!("mmh3-video-run-v1\nintent={}\nrun={}\nstate={state}\nmetal_allocated_bytes={bytes}\n", self.intent, self.id)
    }

    fn terminal(&self, succeeded: bool, after_bytes: u64) -> Result<()> {
        if after_bytes != 0 {
            return Err("Metal resources still allocated; no terminal release receipt".into());
        }
        let state = if succeeded { "success" } else { "failure" };
        publish(&self.dir.join("terminal"), self.payload(state, Some(after_bytes)).as_bytes())
    }
}

fn sequence_args(args: &[String]) -> Result<Option<(&str,&str)>> {
    if !args.iter().any(|a| matches!(a.split('=').next().unwrap_or(""),"--sequence-manifest"|"--sequence-sha256")) {
        return Ok(None);
    }
    if args.len()!=4 || args[0]!="--sequence-manifest" || args[2]!="--sequence-sha256" ||
        !Path::new(&args[1]).is_absolute() || !mmh3_core::video_session::sha256_text(&args[3]) {
        return Err("exact sequence-manifest PATH sequence-sha256 SHA (no other arguments) required".into());
    }
    Ok(Some((&args[1],&args[3])))
}

pub fn generate(args: &[String], usage: &'static str) -> Result<()> {
    let sequence=sequence_args(args)?;
    if sequence.is_some() && (!cfg!(feature="metal-managed-video") ||
        std::env::var("MMH3_DIRECTOR_REQUIRE_LEASE").as_deref()!=Ok("1")) {
        return Err("sequence requires enrolled managed Metal entry".into());
    }
    let dir = std::env::var_os("MMH3_DIRECTOR_RECEIPT_DIR");
    let intent = std::env::var("MMH3_DIRECTOR_INTENT_SHA256").ok();
    match (dir, intent) {
        (None, None) => {
            if sequence.is_some(){return Err("sequence requires Director receipt and intent".into());}
            return mmh3::generate::run(args, usage);
        },
        (Some(dir), Some(intent)) => {
            if sequence.is_none() && (!args.iter().any(|arg| arg == "--pose-control")
                || args.iter().any(|arg| matches!(arg.split('=').next().unwrap_or(""), "--worker" | "--local-worker" | "--devices" | "--ffmpeg")))
            {
                return Err("Director receipt requires isolated local Metal Pose generation".into());
            }
            // No device is acquired before the existing generate guard. If generation
            // never creates a device, or crashes before finalization, no false release.
            let manifest=match sequence {
                Some((path,sha))=>Some((mmh3::managed_video_session::read_manifest(Path::new(path),sha)?,sha)),
                None=>None,
            };
            let run = Run::start(PathBuf::from(dir), intent)?;
            let actual = match manifest {
                Some((s,sha))=>mmh3::managed_video_session::run(&s,&std::env::current_dir()?,sha),
                None=>mmh3::generate::run(args, usage),
            };
            // Never allocate a fresh context merely to certify release.
            let result = mmh3_metal::existing_device()
                .ok_or("no live Metal context to reconcile")
                .and_then(|device| device.release_idle().map_err(|_| "Metal fence or trim failed"));
            if let Ok((_, _, after)) = result {
                run.terminal(actual.is_ok(), after)?;
            } else if actual.is_ok() {
                return Err("Metal release could not be verified".into());
            }
            actual
        }
        _ => Err("Director receipt directory and intent digest must be provided together".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_replay_and_no_terminal_for_nonzero_metal_allocation() {
        let dir = tempfile::tempdir().unwrap();
        let one = Run::start(dir.path().into(), "a".repeat(64)).unwrap();
        assert!(Run::start(dir.path().into(), "a".repeat(64)).is_err());
        assert!(one.terminal(false, 1).is_err());
        assert!(!dir.path().join("terminal").exists());
        one.terminal(false, 0).unwrap();
        assert!(one.terminal(true, 0).is_err());
        let evidence = std::fs::read_to_string(dir.path().join("terminal")).unwrap();
        assert!(evidence.contains(&format!("run={}", one.id)));
        assert!(evidence.contains("state=failure\nmetal_allocated_bytes=0\n"));
    }
}

/// Opt-in for a managed video executable invocation, not a system-wide lock.
/// Environment contract belongs to the enrolled Director parent.
pub(super) fn check_entry(
    managed: bool, command: Option<&str>, receipt: bool, intent: bool,
) -> Result<()> {
    if managed && (command != Some("generate") || !receipt || !intent) {
        return Err("managed Metal video mode requires one-shot Director receipt generation; server, worker, image and unmanaged CLI are not enrolled".into());
    }
    // Receipt inputs are never silently discarded in old server/worker/image.
    if (receipt || intent) && (command != Some("generate") || !receipt || !intent) {
        return Err("Director receipt inputs must both belong to one-shot generation".into());
    }
    Ok(())
}

#[test]
fn managed_entry_rejects_unreceipted_or_incompatible_commands() {
    for cmd in [None, Some("server"), Some("worker"), Some("image")] {
        assert!(check_entry(true, cmd, true, true).is_err());
        assert!(check_entry(false, cmd, true, true).is_err());
        assert!(check_entry(false, cmd, false, false).is_ok());
    }
    assert!(check_entry(true, Some("generate"), false, false).is_err());
    assert!(check_entry(true, Some("generate"), true, false).is_err());
    assert!(check_entry(true, Some("generate"), true, true).is_ok());
    assert!(check_entry(false, Some("generate"), false, false).is_ok());
}

/// Build policy cannot be removed by unsetting an environment variable.
pub(super) const fn requires_managed_entry(marker: bool) -> bool {
    cfg!(feature = "metal-managed-video") || marker
}

#[test]
fn appliance_build_rejects_bare_video_without_runtime_marker() {
    let managed = requires_managed_entry(false);
    assert_eq!(managed, cfg!(feature = "metal-managed-video"));
    for command in ["generate", "server", "worker", "image"] {
        assert_eq!(check_entry(managed, Some(command), false, false).is_err(), managed);
    }
    assert!(check_entry(managed, Some("generate"), true, true).is_ok());
}

#[test]
fn sequence_exact_no_mixed_argv(){
    let valid=vec!["--sequence-manifest".into(),"/private/approved/session.json".into(),
                   "--sequence-sha256".into(),"a".repeat(64)];
    assert!(sequence_args(&valid).unwrap().is_some());
    for bad in [
        vec!["--sequence-manifest".into()],
        vec!["--sequence-manifest=/tmp/test".into()],
        vec!["--sequence-sha256".into(),"b".repeat(64)],
        {let mut v=valid.clone();v.push("--pose-control".into());v},
        {let mut v=valid.clone();v[1]="relative.json".into();v},
        {let mut v=valid.clone();v[3]="x".repeat(64);v}
    ] {assert!(sequence_args(&bad).is_err());}
    assert!(sequence_args(&["--pose-control".into()]).unwrap().is_none());
}
