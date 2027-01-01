//! Persistent cache for engine-rate noise bursts.
//!
//! The instrument's knock/release/pedal bursts are synthesized at the reference rate and then
//! resampled to the engine rate. Only the final engine-rate set is cached, keyed by instrument
//! content and target rate; the reference-rate bursts are synthesized lazily on a miss. On a Pi
//! the synthesis/resampling takes most of the engine startup, so a hit skips both stages.
//!
//! The cache is strictly best-effort: a missing/unreadable/corrupt file returns `None` and the
//! caller rebuilds as before; write failures are ignored. Bump [`CACHE_VERSION`] whenever the
//! burst synthesis, resampling or serialized layout changes.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

const CACHE_VERSION: u32 = 2;
/// A corrupt cache must not make the loader allocate unbounded memory.
const MAX_BURST_SAMPLES: usize = 16_000_000;
const MAX_COUNT: usize = 100_000;
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// The cached bursts at engine rate, in the same channel-major stereo layout as
/// [`crate::noise::noise_burst`].
#[derive(Clone, Default)]
pub struct BurstSet {
    pub knock: Vec<Option<Arc<[f32]>>>,
    pub release: Vec<Arc<[f32]>>,
    pub pedal_down: Vec<Arc<[f32]>>,
    pub pedal_up: Vec<Arc<[f32]>>,
}

impl BurstSet {
    pub fn is_empty(&self) -> bool {
        self.knock.is_empty() && self.release.is_empty() && self.pedal_down.is_empty() && self.pedal_up.is_empty()
    }
}

fn cache_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = env("DUSSEK_CACHE")
        .or_else(|| env("XDG_CACHE_HOME").map(|d| d.join("dussek")))
        .or_else(|| env("HOME").map(|h| h.join(".cache/dussek")))?;
    Some(base.join("bursts"))
}

fn safe_name(name: &str) -> String {
    let mut s = String::new();
    for ch in name.chars() {
        s.push(if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') { ch } else { '_' });
        if s.len() >= 48 {
            break;
        }
    }
    let s = s.trim_matches('_');
    if s.is_empty() { "instrument".to_string() } else { s.to_string() }
}

fn cache_path(name: &str, content: u64, target_sr: f64) -> Option<PathBuf> {
    let dir = cache_dir()?;
    let rate = target_sr.round() as u64;
    Some(dir.join(format!("{}-{content:016x}-{rate}.bin", safe_name(name))))
}

#[derive(Serialize, Deserialize)]
struct BurstFile {
    version: u32,
    content: u64,
    target_sr: f64,
    knock: Vec<Option<Vec<f32>>>,
    release: Vec<Vec<f32>>,
    pedal_down: Vec<Vec<f32>>,
    pedal_up: Vec<Vec<f32>>,
}

fn encode(content: u64, target_sr: f64, set: &BurstSet) -> Option<Vec<u8>> {
    if set.knock.len() > MAX_COUNT
        || set.release.len() > MAX_COUNT
        || set.pedal_down.len() > MAX_COUNT
        || set.pedal_up.len() > MAX_COUNT
    {
        return None;
    }
    let too_long = |b: &Arc<[f32]>| b.len() > MAX_BURST_SAMPLES;
    if set.knock.iter().flatten().any(too_long)
        || set.release.iter().any(too_long)
        || set.pedal_down.iter().any(too_long)
        || set.pedal_up.iter().any(too_long)
    {
        return None;
    }
    let file = BurstFile {
        version: CACHE_VERSION,
        content,
        target_sr,
        knock: set.knock.iter().map(|b| b.as_ref().map(|b| b.to_vec())).collect(),
        release: set.release.iter().map(|b| b.to_vec()).collect(),
        pedal_down: set.pedal_down.iter().map(|b| b.to_vec()).collect(),
        pedal_up: set.pedal_up.iter().map(|b| b.to_vec()).collect(),
    };
    let bytes = postcard::to_vec(&file).ok()?;
    (bytes.len() as u64 <= MAX_FILE_BYTES).then_some(bytes)
}

fn decode(data: &[u8], content: u64, target_sr: f64) -> Option<BurstSet> {
    let (file, rest) = postcard::take_from_bytes::<BurstFile>(data).ok()?;
    if !rest.is_empty()
        || file.version != CACHE_VERSION
        || file.content != content
        || file.target_sr.to_bits() != target_sr.to_bits()
    {
        return None;
    }
    if file.knock.len() > MAX_COUNT
        || file.release.len() > MAX_COUNT
        || file.pedal_down.len() > MAX_COUNT
        || file.pedal_up.len() > MAX_COUNT
    {
        return None;
    }
    let too_long = |b: &Vec<f32>| b.len() > MAX_BURST_SAMPLES;
    if file.knock.iter().flatten().any(too_long)
        || file.release.iter().any(too_long)
        || file.pedal_down.iter().any(too_long)
        || file.pedal_up.iter().any(too_long)
    {
        return None;
    }
    Some(BurstSet {
        knock: file.knock.into_iter().map(|b| b.map(|b| Arc::<[f32]>::from(b))).collect(),
        release: file.release.into_iter().map(|b| Arc::<[f32]>::from(b)).collect(),
        pedal_down: file.pedal_down.into_iter().map(|b| Arc::<[f32]>::from(b)).collect(),
        pedal_up: file.pedal_up.into_iter().map(|b| Arc::<[f32]>::from(b)).collect(),
    })
}

fn save_file(path: &Path, content: u64, target_sr: f64, set: &BurstSet) -> bool {
    let Some(bytes) = encode(content, target_sr, set) else { return false };
    let Some(parent) = path.parent() else { return false };
    if std::fs::create_dir_all(parent).is_err() {
        return false;
    }
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    if std::fs::write(&tmp, &bytes).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    true
}

fn load_file(path: &Path, content: u64, target_sr: f64) -> Option<BurstSet> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > MAX_FILE_BYTES {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    decode(&data, content, target_sr)
}

/// Load the engine-rate bursts for an instrument at `target_sr`.
pub fn load(name: &str, content: u64, target_sr: f64) -> Option<BurstSet> {
    let path = cache_path(name, content, target_sr)?;
    load_file(&path, content, target_sr)
}

/// Store the engine-rate bursts for an instrument at `target_sr`.
pub fn save(name: &str, content: u64, target_sr: f64, set: &BurstSet) -> bool {
    if set.is_empty() {
        return false;
    }
    let Some(path) = cache_path(name, content, target_sr) else { return false };
    save_file(&path, content, target_sr, set)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postcard_round_trip_and_validation() {
        let dir = std::env::temp_dir().join(format!("dussek-burst-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("test.bin");
        let set = BurstSet {
            knock: vec![Some(Arc::from([0.25f32, -0.5, 0.75, 1.0].as_slice())), None],
            release: vec![Arc::from([1.0f32, 2.0].as_slice()), Arc::from([3.0f32, 4.0].as_slice())],
            pedal_down: vec![Arc::from([5.0f32, 6.0].as_slice())],
            pedal_up: vec![],
        };
        assert!(save_file(&path, 42, 33075.0, &set));
        let got = load_file(&path, 42, 33075.0).expect("load");
        assert_eq!(got.knock.len(), 2);
        assert_eq!(&got.knock[0].as_ref().unwrap()[..], &[0.25f32, -0.5, 0.75, 1.0][..]);
        assert!(got.knock[1].is_none());
        assert_eq!(&*got.release[1], &[3.0f32, 4.0][..]);
        assert_eq!(&*got.pedal_down[0], &[5.0f32, 6.0][..]);
        assert!(load_file(&path, 43, 33075.0).is_none());
        assert!(load_file(&path, 42, 44100.0).is_none());
        let mut data = std::fs::read(&path).unwrap();
        data.push(0);
        std::fs::write(&path, data).unwrap();
        assert!(load_file(&path, 42, 33075.0).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
