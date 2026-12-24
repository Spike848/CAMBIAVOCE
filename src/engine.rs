//! The live conversion: the microphone, a model's ONNX sessions, blocks on
//! a sliding window, SOLA, and the outputs (the cable or speakers the voice
//! goes to, and the headphones to hear it in).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use ort::session::Session;
use ort::value::Tensor;

use crate::faiss::Index;
use crate::resample::Resampler;

// Declared here, their files beside this one.
#[path = "limiter.rs"]
pub mod limiter;
#[path = "loudness.rs"]
pub mod loudness;

const RATE: u32 = 48_000;
/// How far playing stays behind the blocks arriving, against the card's jitter.
const CUSHION_MS: usize = 30;

pub static ON: AtomicBool = AtomicBool::new(true);
pub static MONITOR: AtomicBool = AtomicBool::new(false);
pub static KEY: AtomicI32 = AtomicI32::new(0);
pub static BLOCK_MS: AtomicU32 = AtomicU32::new(80);
pub static INDEX: AtomicU8 = AtomicU8::new(50);
pub static PROTECT: AtomicU8 = AtomicU8::new(33);
pub static VOLUME: AtomicU32 = AtomicU32::new(100);
pub static GATE_DB: AtomicI32 = AtomicI32::new(-55);
/// How much the voice follows the microphone's loudness, 0..=100: 0 leaves
/// the model's own.
pub static LOUDNESS: AtomicU32 = AtomicU32::new(0);
/// Beatrice voices only: the formant shift in half semitones, -4..=4, that
/// is ±2 semitones (the model's range).
pub static FORMANT: AtomicI32 = AtomicI32::new(0);
/// Beatrice voices with several speakers: which one (0 = the first), kept
/// in range by the voice.
pub static SPEAKER: AtomicI64 = AtomicI64::new(0);
pub static STATE: AtomicU8 = AtomicU8::new(0);
pub static LATENCY_MS: AtomicU32 = AtomicU32::new(0);
pub static COMPUTE_MS: AtomicU32 = AtomicU32::new(0);
pub static LEVEL_DB: AtomicI32 = AtomicI32::new(-100);
static MODEL_GEN: AtomicU64 = AtomicU64::new(0);
static DEVICES_GEN: AtomicU64 = AtomicU64::new(0);
/// Why the video card stopped while converting: voices load on the
/// processor from then on, until `retry_gpu` or the next start.
static GPU_BROKEN: Mutex<Option<String>> = Mutex::new(None);
/// Why the loaded RVC voice is on the processor though the card was wanted.
static GPU_ERROR: Mutex<Option<String>> = Mutex::new(None);
/// The next load keeps none of the open sessions: the card's device lasts,
/// broken, as long as one of them does.
static LOAD_AFRESH: AtomicBool = AtomicBool::new(false);
pub static ERROR: Mutex<String> = Mutex::new(String::new());
/// The parametric equalizer: on, and each band's frequency (Hz), gain (dB)
/// and Q; the first band is a low shelf, the last a high shelf.
static EQ: Mutex<(bool, Vec<(f32, f32, f32)>)> = Mutex::new((false, Vec::new()));
static EQ_GEN: AtomicU64 = AtomicU64::new(0);

pub fn set_eq(on: bool, bands: Vec<(f32, f32, f32)>) {
    if let Ok(mut eq) = EQ.lock() {
        *eq = (on, bands);
    }
    EQ_GEN.fetch_add(1, Ordering::SeqCst);
}

#[derive(Clone, Copy, Default)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}

impl Biquad {
    fn design(kind: usize, last: usize, freq: f32, gain: f32, q: f32) -> Self {
        let fs = RATE as f32;
        let a = 10f32.powf(gain / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * freq.clamp(10.0, fs * 0.45) / fs;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q.max(0.05));
        let root = 2.0 * a.sqrt() * alpha;
        let (b0, b1, b2, a0, a1, a2) = if kind == 0 {
            (
                a * ((a + 1.0) - (a - 1.0) * cos + root),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
                a * ((a + 1.0) - (a - 1.0) * cos - root),
                (a + 1.0) + (a - 1.0) * cos + root,
                -2.0 * ((a - 1.0) + (a + 1.0) * cos),
                (a + 1.0) + (a - 1.0) * cos - root,
            )
        } else if kind == last {
            (
                a * ((a + 1.0) + (a - 1.0) * cos + root),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                a * ((a + 1.0) + (a - 1.0) * cos - root),
                (a + 1.0) - (a - 1.0) * cos + root,
                2.0 * ((a - 1.0) - (a + 1.0) * cos),
                (a + 1.0) - (a - 1.0) * cos - root,
            )
        } else {
            (1.0 + alpha * a, -2.0 * cos, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cos, 1.0 - alpha / a)
        };
        Self {
            b: [b0 / a0, b1 / a0, b2 / a0],
            a: [a1 / a0, a2 / a0],
            z: [0.0; 2],
        }
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// The equalizer as the worker runs it, its filters redesigned when the
/// settings change, their state kept.
#[derive(Default)]
struct Equalizer {
    generation: u64,
    on: bool,
    bands: Vec<Option<Biquad>>,
}

impl Equalizer {
    fn process(&mut self, samples: &mut [f32]) {
        let generation = EQ_GEN.load(Ordering::SeqCst);
        if generation != self.generation {
            self.generation = generation;
            let (on, bands) = EQ.lock().map(|e| e.clone()).unwrap_or_default();
            self.on = on;
            let last = bands.len().saturating_sub(1);
            let old = std::mem::take(&mut self.bands);
            self.bands = bands
                .iter()
                .enumerate()
                .map(|(i, &(freq, gain, q))| {
                    (gain.abs() >= 0.05).then(|| {
                        let mut b = Biquad::design(i, last, freq, gain, q);
                        if let Some(Some(prev)) = old.get(i) {
                            b.z = prev.z;
                        }
                        b
                    })
                })
                .collect();
        }
        if !self.on {
            return;
        }
        for band in self.bands.iter_mut().flatten() {
            for s in samples.iter_mut() {
                *s = band.run(*s);
            }
            // A filter gone wrong would stay so for good: it starts again.
            if !band.z.iter().all(|z| z.is_finite()) {
                band.z = [0.0; 2];
            }
        }
    }
}

/// Samples that aren't numbers become silence, before they get into a
/// filter's or a crossfade's memory.
fn only_finite(samples: &mut [f32]) {
    for s in samples.iter_mut().filter(|s| !s.is_finite()) {
        *s = 0.0;
    }
}

/// The end of every live path, the volume already in: the equalizer, then
/// the limiter, last, so nothing before it needs to cut the peaks.
fn finish(equalizer: &mut Equalizer, limiter: &mut limiter::Limiter, samples: &mut [f32]) {
    only_finite(samples);
    equalizer.process(samples);
    limiter.process(samples);
}

/// The limiter over a whole 48 kHz file, its delay taken out.
pub(crate) fn limit_file(samples: &mut Vec<f32>) {
    let mut limiter = limiter::Limiter::new(RATE);
    let delay = limiter.delay();
    samples.resize(samples.len() + delay, 0.0);
    limiter.process(samples);
    samples.drain(..delay);
}

/// `Loudness` over a live voice. It remembers the sound it has heard, so it
/// must be given each moment once and in order: only what a block plays,
/// never the overlapping windows a block is cut from.
pub(crate) struct Follow {
    loudness: loudness::Loudness,
    sr: usize,
    active: bool,
}

impl Follow {
    pub(crate) fn new(sr: u32) -> Self {
        Self { loudness: loudness::Loudness::new(sr), sr: sr as usize, active: false }
    }

    /// `mic48` starts at the moment `output` was spoken, at 48 kHz.
    pub(crate) fn apply(&mut self, amount: f32, mic48: &[f32], output: &mut [f32]) {
        if amount <= 0.0 && !self.active {
            return;
        }
        // The nearest samples are enough: only their level is measured.
        let input: Vec<f32> = (0..output.len())
            .map(|i| mic48.get(i * RATE as usize / self.sr).copied().unwrap_or(0.0))
            .collect();
        // Just turned off: one more block at next to nothing brings the gain
        // back without a click, then it is left out.
        self.loudness.apply(&input, output, amount.max(1e-6));
        self.active = amount > 0.0;
        if !self.active {
            self.loudness.reset();
        }
    }
}

/// Warnings the window always shows, made of the parts below.
pub static NOTE: Mutex<String> = Mutex::new(String::new());
pub(crate) const NOTE_DEVICES: usize = 0;
pub(crate) const NOTE_VOICE: usize = 1;
pub(crate) const NOTE_BLOCKS: usize = 2;
pub(crate) const NOTE_HOTKEY: usize = 3;
pub(crate) const NOTE_INDEX: usize = 4;
static NOTES: Mutex<[String; 5]> =
    Mutex::new([String::new(), String::new(), String::new(), String::new(), String::new()]);

/// Sets one part of NOTE (empty to clear it).
pub(crate) fn set_note(part: usize, s: impl Into<String>) {
    let joined = {
        let Ok(mut notes) = NOTES.lock() else { return };
        notes[part] = s.into();
        notes.iter().filter(|n| !n.is_empty()).cloned().collect::<Vec<_>>().join(" · ")
    };
    set_text(&NOTE, joined);
}

/// Runs `f`, turning a panic into its message.
fn no_panic<T>(f: impl FnOnce() -> T) -> std::result::Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        p.downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "errore sconosciuto".into())
    })
}

static MODEL: Mutex<Option<(PathBuf, Option<PathBuf>)>> = Mutex::new(None);
static DEVICES: Mutex<[Option<String>; 3]> = Mutex::new([None, None, None]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    NoModel,
    Loading,
    Ready,
    Failed,
}

pub fn state() -> State {
    match STATE.load(Ordering::Relaxed) {
        1 => State::Loading,
        2 => State::Ready,
        3 => State::Failed,
        _ => State::NoModel,
    }
}

pub fn text(m: &Mutex<String>) -> String {
    m.lock().map(|s| s.clone()).unwrap_or_default()
}

fn set_text(m: &Mutex<String>, s: impl Into<String>) {
    if let Ok(mut t) = m.lock() {
        *t = s.into();
    }
}

/// The model (and its index) to load. The same ones as now change nothing,
/// so the live voice isn't interrupted, unless loading them had failed.
pub fn set_model(pth: Option<PathBuf>, index: Option<PathBuf>) {
    let wanted = pth.map(|p| (p, index));
    if let Ok(mut m) = MODEL.lock() {
        if *m == wanted && state() != State::Failed {
            return;
        }
        *m = wanted;
    }
    MODEL_GEN.fetch_add(1, Ordering::SeqCst);
}

/// Loads the current model again, as when its file changed in place (a
/// voice trained again).
pub fn reload_model() {
    MODEL_GEN.fetch_add(1, Ordering::SeqCst);
}

/// Why RVC is running on the processor although the video card was wanted.
pub fn gpu_error() -> Option<String> {
    GPU_ERROR.lock().ok().and_then(|e| e.clone())
}

/// Tries the video card again with the current voice; only ever at the
/// user's click. Without a failure it does nothing, as for a second click.
pub fn retry_gpu() {
    if GPU_ERROR.lock().ok().and_then(|mut e| e.take()).is_none() {
        return;
    }
    if let Ok(mut broken) = GPU_BROKEN.lock() {
        *broken = None;
    }
    LOAD_AFRESH.store(true, Ordering::SeqCst);
    MODEL_GEN.fetch_add(1, Ordering::SeqCst);
}

fn set_gpu_error(why: Option<String>) {
    if let Ok(mut e) = GPU_ERROR.lock() {
        *e = why;
    }
}

/// Microphone, output (cable/speakers) and headphones, by name; none for
/// the system's default.
pub fn set_devices(input: Option<String>, output: Option<String>, monitor: Option<String>) {
    if let Ok(mut d) = DEVICES.lock() {
        *d = [input, output, monitor];
    }
    DEVICES_GEN.fetch_add(1, Ordering::SeqCst);
}

/// The app's folder: the exe's, or `CAMBIAVOCE_HOME`.
pub fn home() -> PathBuf {
    if let Some(dir) = std::env::var_os("CAMBIAVOCE_HOME") {
        return PathBuf::from(dir);
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn data_dir() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache"));
    base.unwrap_or_else(home).join("Cambiavoce")
}

struct Rings {
    input: Mutex<VecDeque<f32>>,
    /// How many samples at the front of `input` were said while switched
    /// off: only for the level shown. Changed with `input` locked.
    input_off: AtomicUsize,
    input_rate: AtomicU32,
    wake: Condvar,
    output: Mutex<VecDeque<f32>>,
    output_rate: AtomicU32,
    /// What each player keeps over the usual cushion, in ms: the ring must
    /// have room for it.
    output_over: AtomicU32,
    monitor_over: AtomicU32,
    monitor: Mutex<VecDeque<f32>>,
    monitor_rate: AtomicU32,
}

fn rings() -> &'static Rings {
    static R: OnceLock<Rings> = OnceLock::new();
    R.get_or_init(|| Rings {
        input: Mutex::new(VecDeque::new()),
        input_off: AtomicUsize::new(0),
        input_rate: AtomicU32::new(RATE),
        wake: Condvar::new(),
        output: Mutex::new(VecDeque::new()),
        output_rate: AtomicU32::new(RATE),
        output_over: AtomicU32::new(0),
        monitor_over: AtomicU32::new(0),
        monitor: Mutex::new(VecDeque::new()),
        monitor_rate: AtomicU32::new(RATE),
    })
}

/// Runs the conversion in real time from a file, as the microphone would,
/// and plays it into a ring pulled every 10 ms, as a sound card would;
/// reports gaps and drops. For checking the timing without the devices.
pub fn simulate(samples: &[f32], blocks: &[u32]) -> String {
    if samples.len() < 480 {
        return "file troppo corto: servono almeno 10 ms\n".into();
    }
    let _ = std::thread::Builder::new().name("conversione".into()).spawn(worker);
    let r = rings();
    r.input_rate.store(RATE, Ordering::SeqCst);
    r.output_rate.store(RATE, Ordering::SeqCst);
    let mut report = String::new();
    let start = Instant::now();
    while state() != State::Ready && start.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(50));
    }
    for &ms in blocks {
        BLOCK_MS.store(ms, Ordering::SeqCst);
        // Let the new length build and warm up, feeding silence in time.
        let mut player = Player { publish: true, ..Player::default() };
        let mut out = vec![0f32; 480];
        let mut played: Vec<f32> = Vec::new();
        let mut seen = 0u64;
        let tick = Duration::from_millis(10);
        let mut next = Instant::now();
        for phase in 0..2 {
            GAPS.store(0, Ordering::SeqCst);
            DROPS.store(0, Ordering::SeqCst);
            let chunks: Vec<&[f32]> = if phase == 0 {
                vec![&samples[..480]; 150]
            } else {
                samples.chunks_exact(480).collect()
            };
            for chunk in chunks {
                if let Ok(mut q) = r.input.lock() {
                    if phase == 0 {
                        q.extend(std::iter::repeat_n(0.0, 480));
                    } else {
                        q.extend(chunk.iter().copied());
                    }
                }
                r.wake.notify_one();
                if let Ok(mut q) = r.output.lock() {
                    player.pull(&mut q, &mut out, RATE as usize);
                    r.output_over.store(player.over_ms(RATE as usize), Ordering::Relaxed);
                }
                if phase == 1 {
                    played.extend_from_slice(&out);
                    let gaps = GAPS.load(Ordering::SeqCst);
                    if gaps > seen {
                        seen = gaps;
                        report.push_str(&format!("  buco a {:.2} s\n", played.len() as f32 / RATE as f32));
                    }
                }
                next += tick;
                let now = Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                }
            }
        }
        report.push_str(&format!(
            "blocco {ms} ms: buchi {}, salti {}, calcolo {} ms, ritardo {} ms\n",
            GAPS.load(Ordering::SeqCst),
            DROPS.load(Ordering::SeqCst),
            COMPUTE_MS.load(Ordering::Relaxed),
            LATENCY_MS.load(Ordering::Relaxed)
        ));
        let bytes: Vec<u8> = played.iter().flat_map(|v| v.to_le_bytes()).collect();
        let _ = std::fs::write(data_dir().join(format!("simula-{ms}.f32")), bytes);
    }
    report
}

pub fn start() {
    let _ = std::thread::Builder::new().name("audio".into()).spawn(audio::run);
    let _ = std::thread::Builder::new().name("conversione".into()).spawn(worker);
}

pub mod audio {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    /// The microphones and the outputs there are now; none when Windows
    /// can't list them, which doesn't mean they are gone.
    pub fn names() -> Option<(Vec<String>, Vec<String>)> {
        let host = cpal::default_host();
        let inputs = host.input_devices().ok()?.filter_map(|d| d.name().ok()).collect();
        let outputs = host.output_devices().ok()?.filter_map(|d| d.name().ok()).collect();
        Some((inputs, outputs))
    }

    /// The streams whose device failed, one bit per slot (microphone,
    /// output, headphones).
    static FAILED: AtomicU8 = AtomicU8::new(0);

    pub fn run() {
        loop {
            let generation = DEVICES_GEN.load(Ordering::SeqCst);
            let [input, output, monitor] = DEVICES.lock().map(|d| d.clone()).unwrap_or_default();
            FAILED.store(0, Ordering::SeqCst);
            // Microphone, output, headphones: what's open, and what to say
            // about each. What fails to open is tried again every 3 s.
            let mut streams: [Option<cpal::Stream>; 3] = [None, None, None];
            let mut notes: [String; 3] = Default::default();
            let mut retry = Some(Instant::now());
            // Those on the system's default follow it when it changes in
            // Windows: checked every 3 s, reopened on the new one.
            let follows = [input.is_none(), output.as_deref() == Some("*"), monitor.is_none()];
            let mut defaults: [Option<String>; 3] = Default::default();
            // Those chosen by name but missing, playing on the default
            // meanwhile: checked every 3 s, reopened on theirs once back.
            let names = [input.clone(), None, monitor.clone()];
            let mut fallback = [false; 3];
            let mut check = Instant::now() + Duration::from_secs(3);
            let joined = |notes: &[String; 3]| notes.iter().filter(|n| !n.is_empty()).cloned().collect::<Vec<_>>().join(" · ");
            while DEVICES_GEN.load(Ordering::SeqCst) == generation {
                // A stream that failed (its device gone, say) is opened
                // again alone: the others keep playing.
                let failed = FAILED.swap(0, Ordering::SeqCst);
                for slot in 0..3 {
                    if failed & (1 << slot) != 0 && streams[slot].is_some() {
                        streams[slot] = None;
                        retry = Some(Instant::now() + Duration::from_millis(500));
                    }
                }
                // The headphones are open only while listening is on.
                let monitor_on = MONITOR.load(Ordering::Relaxed);
                if !monitor_on && (streams[2].is_some() || !notes[2].is_empty()) {
                    streams[2] = None;
                    notes[2].clear();
                    fallback[2] = false;
                    set_note(NOTE_DEVICES, joined(&notes));
                } else if monitor_on && streams[2].is_none() && retry.is_none() {
                    retry = Some(Instant::now());
                }
                if Instant::now() >= check {
                    check = Instant::now() + Duration::from_secs(3);
                    for slot in 0..3 {
                        if streams[slot].is_none() {
                            continue;
                        }
                        if fallback[slot] {
                            if names[slot].as_deref().is_some_and(|n| present(n, slot == 0)) {
                                streams[slot] = None;
                                retry = Some(Instant::now());
                            }
                            continue;
                        }
                        if !follows[slot] {
                            continue;
                        }
                        let now = default_name(slot == 0);
                        if now.is_some() && now != defaults[slot] {
                            streams[slot] = None;
                            retry = Some(Instant::now());
                        }
                    }
                }
                if retry.is_some_and(|at| Instant::now() >= at) {
                    let mut missing = false;
                    for slot in 0..3 {
                        if streams[slot].is_some() {
                            continue;
                        }
                        let opened = match slot {
                            2 if !monitor_on => {
                                notes[2].clear();
                                continue;
                            }
                            0 => open_input(input.as_deref()).map_err(|e| format!("microfono: {e:#}")),
                            1 => match output.as_deref() {
                                None => continue,
                                Some(name) => open_output((name != "*").then_some(name), false, true)
                                    .map_err(|e| format!("uscita: {e:#}")),
                            },
                            _ => open_output(monitor.as_deref(), true, false).map_err(|e| format!("ascolto: {e:#}")),
                        };
                        match opened {
                            Ok((s, note)) => {
                                streams[slot] = Some(s);
                                // Only the default standing in for a missing
                                // device leaves a word here.
                                fallback[slot] = slot != 1 && !note.is_empty();
                                notes[slot] = note;
                                if follows[slot] {
                                    defaults[slot] = default_name(slot == 0);
                                }
                            }
                            Err(e) => {
                                notes[slot] = e;
                                missing = true;
                            }
                        }
                    }
                    set_note(NOTE_DEVICES, joined(&notes));
                    retry = missing.then(|| Instant::now() + Duration::from_secs(3));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            drop(streams);
        }
    }

    /// Whether a device of this name is there now.
    fn present(name: &str, input: bool) -> bool {
        let host = cpal::default_host();
        let devices: Option<Box<dyn Iterator<Item = cpal::Device>>> = if input {
            host.input_devices().ok().map(|d| Box::new(d) as Box<dyn Iterator<Item = cpal::Device>>)
        } else {
            host.output_devices().ok().map(|d| Box::new(d) as Box<dyn Iterator<Item = cpal::Device>>)
        };
        devices.is_some_and(|mut d| d.any(|d| d.name().ok().as_deref() == Some(name)))
    }

    /// The name of the system's default microphone or output now.
    fn default_name(input: bool) -> Option<String> {
        let host = cpal::default_host();
        if input { host.default_input_device() } else { host.default_output_device() }.and_then(|d| d.name().ok())
    }

    /// The device by name, or the default with a word about it; `strict`:
    /// a missing one is an error, not the default.
    fn find(host: &cpal::Host, name: Option<&str>, input: bool, strict: bool) -> Result<(cpal::Device, String)> {
        let default = || {
            if input { host.default_input_device() } else { host.default_output_device() }
                .ok_or_else(|| anyhow!("nessun dispositivo"))
        };
        let Some(name) = name else {
            return Ok((default()?, String::new()));
        };
        let mut devices: Box<dyn Iterator<Item = cpal::Device>> = if input {
            Box::new(host.input_devices()?)
        } else {
            Box::new(host.output_devices()?)
        };
        if let Some(d) = devices.find(|d| d.name().ok().as_deref() == Some(name)) {
            return Ok((d, String::new()));
        }
        if strict {
            bail!("«{name}» non trovato, la voce non esce da nessuna parte");
        }
        let what = if input { "microfono" } else { "ascolto" };
        Ok((default()?, format!("{what}: «{name}» non trovato, uso il predefinito")))
    }

    /// What a stream's failure does: marks its slot, to be opened again.
    fn error(slot: usize) -> impl FnMut(cpal::StreamError) + Send + 'static {
        move |e| {
            eprintln!("audio: {e}");
            FAILED.fetch_or(1 << slot, Ordering::SeqCst);
        }
    }

    fn open_input(name: Option<&str>) -> Result<(cpal::Stream, String)> {
        let host = cpal::default_host();
        let (device, note) = find(&host, name, true, false)?;
        let config = device.default_input_config()?;
        let channels = usize::from(config.channels());
        let rate = config.sample_rate().0;
        rings().input_rate.store(rate, Ordering::SeqCst);
        // Room for a second and more, so the callback never grows the ring.
        if let Ok(mut q) = rings().input.lock() {
            q.reserve(2 * rate as usize);
        }
        let rate = rate as usize;
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => build_input::<f32>(&device, &config.into(), channels, rate)?,
            cpal::SampleFormat::I16 => build_input::<i16>(&device, &config.into(), channels, rate)?,
            cpal::SampleFormat::U16 => build_input::<u16>(&device, &config.into(), channels, rate)?,
            cpal::SampleFormat::I32 => build_input::<i32>(&device, &config.into(), channels, rate)?,
            other => bail!("formato {other:?}"),
        };
        stream.play()?;
        Ok((stream, note))
    }

    fn build_input<T>(device: &cpal::Device, config: &cpal::StreamConfig, channels: usize, rate: usize) -> Result<cpal::Stream>
    where
        T: cpal::SizedSample,
        f32: cpal::FromSample<T>,
    {
        let mut capture = Capture::new(rate);
        Ok(device.build_input_stream(
            config,
            move |data: &[T], info: &cpal::InputCallbackInfo| {
                let r = rings();
                let on = ON.load(Ordering::Relaxed);
                let at = info.timestamp();
                let age = at.callback.duration_since(&at.capture).map(|d| (d.as_secs_f64() * rate as f64) as usize);
                capture.take(data, channels, on, age, |s| <f32 as cpal::FromSample<T>>::from_sample_(s));
                if let Ok(mut q) = r.input.try_lock() {
                    capture.pass(&mut q, &r.input_off, r.input_rate.load(Ordering::Relaxed) as usize);
                }
                r.wake.notify_one();
            },
            error(0),
            None,
        )?)
    }

    fn open_output(name: Option<&str>, monitor: bool, strict: bool) -> Result<(cpal::Stream, String)> {
        let host = cpal::default_host();
        let (device, note) = find(&host, name, false, strict)?;
        let config = device.default_output_config()?;
        let channels = usize::from(config.channels());
        let r = rings();
        let rate = if monitor { &r.monitor_rate } else { &r.output_rate };
        let ring = if monitor { &r.monitor } else { &r.output };
        if rate.swap(config.sample_rate().0, Ordering::SeqCst) != config.sample_rate().0 {
            // Left at the old device's rate, it would play at another pitch.
            if let Ok(mut q) = ring.lock() {
                q.clear();
            }
        }
        // Room for the longest block and all that may wait before it, so the
        // ring never grows while it's locked.
        if let Ok(mut q) = ring.lock() {
            q.reserve(config.sample_rate().0 as usize);
        }
        let format = config.sample_format();
        let build = |c: &cpal::StreamConfig| -> Result<cpal::Stream> {
            Ok(match format {
                cpal::SampleFormat::F32 => build_output::<f32>(&device, c, channels, monitor)?,
                cpal::SampleFormat::I16 => build_output::<i16>(&device, c, channels, monitor)?,
                cpal::SampleFormat::U16 => build_output::<u16>(&device, c, channels, monitor)?,
                cpal::SampleFormat::I32 => build_output::<i32>(&device, c, channels, monitor)?,
                other => bail!("formato {other:?}"),
            })
        };
        // A device buffer of about 10 ms where the device takes it (Windows
        // raises it to its own minimum), the system's choice otherwise:
        // what sits in it is heard that much later.
        let small = match *config.buffer_size() {
            cpal::SupportedBufferSize::Range { min, max } => {
                let want = (config.sample_rate().0 / 100).clamp(min, max);
                (want <= config.sample_rate().0 / 50).then_some(want)
            }
            cpal::SupportedBufferSize::Unknown => None,
        };
        let mut wanted = config.config();
        let stream = match small {
            Some(frames) => {
                wanted.buffer_size = cpal::BufferSize::Fixed(frames);
                match build(&wanted) {
                    Ok(s) => s,
                    Err(_) => build(&config.config())?,
                }
            }
            None => build(&wanted)?,
        };
        stream.play()?;
        Ok((stream, note))
    }

    fn build_output<T>(device: &cpal::Device, config: &cpal::StreamConfig, channels: usize, monitor: bool) -> Result<cpal::Stream>
    where
        T: cpal::SizedSample + cpal::FromSample<f32>,
    {
        let rate = config.sample_rate.0 as usize;
        let mut player = Player { publish: !monitor, ..Player::default() };
        let mut buffer: Vec<f32> = Vec::with_capacity(16_384);
        Ok(device.build_output_stream(
            config,
            move |data: &mut [T], _: &_| {
                let r = rings();
                let ring = if monitor { &r.monitor } else { &r.output };
                let frames = data.len() / channels.max(1);
                buffer.resize(frames, 0.0);
                let q = lock_briefly(ring);
                if !ON.load(Ordering::Relaxed) {
                    // At once, not when the worker gets to it.
                    if let Some(mut q) = q {
                        q.clear();
                    }
                    player.silence(&mut buffer, rate);
                } else if let Some(mut q) = q {
                    player.pull(&mut q, &mut buffer, rate);
                    drop(q);
                    let over = if monitor { &r.monitor_over } else { &r.output_over };
                    over.store(player.over_ms(rate), Ordering::Relaxed);
                } else {
                    player.missed(&mut buffer, rate);
                }
                for (frame, v) in data.chunks_mut(channels.max(1)).zip(&buffer) {
                    frame.fill(T::from_sample_(*v));
                }
            },
            error(if monitor { 2 } else { 1 }),
            None,
        )?)
    }
}

pub static GAPS: AtomicU64 = AtomicU64::new(0);
pub static DROPS: AtomicU64 = AtomicU64::new(0);

/// The output ring's low point (just before a block arrives) in ms, for
/// the delay shown; `u32::MAX` while not measured yet.
static RING_MS: AtomicU32 = AtomicU32::new(u32::MAX);

/// The ring's part of the delay: measured, or the cushion until then.
fn ring_ms() -> u32 {
    match RING_MS.load(Ordering::Relaxed) {
        u32::MAX => CUSHION_MS as u32,
        ms => ms,
    }
}

/// An output's ring, for its callback: the worker holds it for a few
/// microseconds, worth trying again for; past 100 it's given up.
fn lock_briefly(ring: &Mutex<VecDeque<f32>>) -> Option<std::sync::MutexGuard<'_, VecDeque<f32>>> {
    if let Ok(q) = ring.try_lock() {
        return Some(q);
    }
    let start = Instant::now();
    while start.elapsed() < Duration::from_micros(100) {
        std::hint::spin_loop();
        if let Ok(q) = ring.try_lock() {
            return Some(q);
        }
    }
    None
}

/// Takes `cut` samples off the front, the last ones before the cut fading
/// into the first ones after it. It never allocates.
fn cut_front(q: &mut VecDeque<f32>, cut: usize, fade: usize) {
    let cut = cut.min(q.len());
    let fade = fade.min(q.len() - cut);
    // From the last one: with a cut shorter than the fade, what is read
    // hasn't been written yet.
    for i in (0..fade).rev() {
        let w = (i + 1) as f32 / (fade + 1) as f32;
        q[cut + i] = q[i] * (1.0 - w) + q[cut + i] * w;
    }
    q.drain(..cut);
}

/// Adds a block to an output's ring, which holds a block, 100 ms and what
/// its player keeps over the usual (`over_ms`): the oldest go when it's full
/// (then true).
fn push_block(q: &mut VecDeque<f32>, samples: &[f32], block_ms: u32, over_ms: u32, rate: usize) -> bool {
    q.extend(samples);
    let most = (block_ms + 100 + over_ms) as usize * rate / 1000;
    let full = q.len() > most;
    if full {
        cut_front(q, q.len() - most, rate / 100);
    }
    full
}

/// Leaves only the newest `n` samples.
fn keep_newest(q: &mut VecDeque<f32>, n: usize) {
    q.drain(..q.len().saturating_sub(n));
}

/// After a stall, what waits to be converted (at 48 kHz): more than three
/// blocks (or 160 ms, with short ones) can't be caught up with, only the
/// newest is kept.
fn trim_backlog(waiting: &mut VecDeque<f32>, block: usize) {
    if waiting.len() > (block * 3).max(RATE as usize * 160 / 1000) {
        cut_front(waiting, waiting.len() - block, RATE as usize / 100);
    }
}

/// The most channels told apart; with more, all are mixed.
const MIC_CHANNELS: usize = 32;

/// The microphone's channels into one. Those far quieter than the loudest
/// (the unused side of a stereo input) are left out, so they don't halve the
/// voice. Decided on about 1 s of sound, and not while nobody speaks, when
/// only noise is left on every side: a word's end must not change it.
#[derive(Default)]
struct MicMix {
    /// Each channel's mean power, smoothed, and how many samples are in it.
    energy: [f32; MIC_CHANNELS],
    heard: usize,
    /// The loudest power lately, going down 0.5 dB a second.
    peak: f32,
    /// Each channel's quietest power lately, going up 1 dB a second: its noise.
    floor: [f32; MIC_CHANNELS],
    used: [bool; MIC_CHANNELS],
    weights: [f32; MIC_CHANNELS],
    started: bool,
}

impl MicMix {
    /// Adds the mix to `out`, never past its capacity: it doesn't allocate.
    fn process<T: Copy>(&mut self, data: &[T], channels: usize, rate: usize, to: impl Fn(T) -> f32, out: &mut Vec<f32>) {
        let channels = channels.max(1);
        let room = out.capacity() - out.len();
        if channels == 1 || channels > MIC_CHANNELS {
            for frame in data.chunks(channels).take(room) {
                out.push(frame.iter().map(|s| to(*s)).sum::<f32>() / channels as f32);
            }
            return;
        }
        let mut now = [0f32; MIC_CHANNELS];
        for frame in data.chunks(channels) {
            for (e, s) in now.iter_mut().zip(frame) {
                let v = to(*s);
                *e += v * v;
            }
        }
        let frames = data.len() / channels;
        for e in &mut now {
            *e = if e.is_finite() { *e / frames.max(1) as f32 } else { 0.0 };
        }
        self.decide(&now[..channels], frames, rate);
        let count = self.used[..channels].iter().filter(|u| **u).count();
        let mut aim = [0f32; MIC_CHANNELS];
        for (a, u) in aim.iter_mut().zip(&self.used[..channels]) {
            // Nothing heard yet: all of them.
            *a = if count == 0 { 1.0 / channels as f32 } else if *u { 1.0 / count as f32 } else { 0.0 };
        }
        if !self.started {
            self.weights = aim;
            self.started = count > 0;
        }
        // From one choice to another in 50 ms at most.
        let step = 20.0 / rate.max(1) as f32;
        for frame in data.chunks(channels).take(room) {
            let mut sum = 0.0;
            for ((w, a), s) in self.weights.iter_mut().zip(&aim).zip(frame) {
                *w = if (a - *w).abs() <= step { *a } else { *w + step.copysign(a - *w) };
                sum += to(*s) * *w;
            }
            out.push(sum);
        }
    }

    fn decide(&mut self, now: &[f32], frames: usize, rate: usize) {
        let loudest = now.iter().copied().fold(0f32, f32::max);
        let rise = 10f32.powf(0.1 * frames as f32 / rate.max(1) as f32);
        for (f, n) in self.floor.iter_mut().zip(now) {
            let n = n.max(1e-9);
            *f = if *f > 0.0 { n.min(*f * rise) } else { n };
        }
        if loudest <= 0.0 {
            return;
        }
        if !self.started {
            // The first sound decides alone: a microphone on one side is
            // whole from its first moment.
            for (u, e) in self.used.iter_mut().zip(now) {
                *u = *e * 100.0 >= loudest;
            }
        }
        self.peak = loudest.max(self.peak * 10f32.powf(-0.05 * frames as f32 / rate.max(1) as f32));
        // Under -60 dB, or 20 dB under the voice, nobody is speaking.
        if loudest < 1e-6 || loudest < self.peak * 0.01 {
            return;
        }
        // The mean of what was heard until there is 1 s of it.
        self.heard = (self.heard + frames).min(rate.max(frames));
        let part = frames as f32 / self.heard as f32;
        for (e, n) in self.energy.iter_mut().zip(now) {
            *e += (n - *e) * part;
        }
        // In again within 14 dB of the loudest in use, and only with a sound
        // of its own: in a long pause noise is as loud on every side.
        let top = self.top();
        for ((u, e), f) in self.used.iter_mut().zip(&self.energy).zip(&self.floor[..now.len()]) {
            *u |= *e * 25.0 >= top && *e > 1e-6 && *e > *f * 10.0;
        }
        // Out 20 dB under it.
        let top = self.top();
        for (u, e) in self.used.iter_mut().zip(&self.energy) {
            *u &= *e * 100.0 >= top;
        }
    }

    /// The loudest channel in use.
    fn top(&self) -> f32 {
        self.energy.iter().zip(&self.used).filter(|(_, u)| **u).map(|(e, _)| *e).fold(0f32, f32::max)
    }
}

/// The microphone's callback: the mix, and what the ring couldn't take while
/// the worker held it, passed on next time (up to a second). It never waits
/// nor allocates.
struct Capture {
    rate: usize,
    mix: MicMix,
    pending: Vec<f32>,
    /// How many of `pending`, from the front, were said while off.
    off: usize,
    was_on: bool,
    /// Samples still to come that were recorded before switching on.
    late: usize,
}

impl Capture {
    fn new(rate: usize) -> Self {
        Self { rate, mix: MicMix::default(), pending: Vec::with_capacity(rate), off: 0, was_on: true, late: 0 }
    }

    /// `age`: how many samples ago the first of `data` was recorded, by the
    /// device's clock.
    fn take<T: Copy>(&mut self, data: &[T], channels: usize, on: bool, age: Option<usize>, to: impl Fn(T) -> f32) {
        let frames = data.len() / channels.max(1);
        let before = self.pending.len();
        self.mix.process(data, channels, self.rate, to, &mut self.pending);
        if !on {
            self.off = self.pending.len();
        } else {
            if !self.was_on {
                // All recorded until now is from before switching on, also
                // what the device has yet to hand over. An age shorter than
                // the sound itself, or of over 500 ms, isn't one: 50 ms then.
                self.late = age
                    .filter(|a| *a >= frames * 9 / 10 && *a <= self.rate / 2)
                    .unwrap_or(self.rate / 20)
                    .max(frames);
            }
            let old = self.late.min(frames);
            self.late -= old;
            if old > 0 {
                self.off = (before + old).min(self.pending.len());
            }
        }
        self.was_on = on;
    }

    /// Into the ring, at most `most` samples; `mark` is its `input_off`.
    fn pass(&mut self, q: &mut VecDeque<f32>, mark: &AtomicUsize, most: usize) {
        if self.off > 0 {
            mark.store(q.len() + self.off, Ordering::Relaxed);
            self.off = 0;
        }
        q.extend(self.pending.drain(..));
        let extra = q.len().saturating_sub(most);
        if extra > 0 {
            q.drain(..extra);
            mark.store(mark.load(Ordering::Relaxed).saturating_sub(extra), Ordering::Relaxed);
        }
    }
}

/// The microphone at 48 kHz, waiting to be converted: never anything said
/// while switched off.
struct Intake {
    input: Resampler,
    acc: VecDeque<f32>,
    /// Nothing taken since `rest`.
    rested: bool,
}

impl Intake {
    fn new() -> Self {
        Self { input: Resampler::new(RATE, RATE), acc: VecDeque::new(), rested: true }
    }

    /// Forgets everything; false when there was nothing to forget.
    fn rest(&mut self) -> bool {
        if self.rested {
            return false;
        }
        self.acc.clear();
        self.input = Resampler::new(self.input.from, RATE);
        self.rested = true;
        true
    }

    /// Takes what came from the microphone, its first `off` samples said
    /// while off. True when the voice must start afresh: it was switched off
    /// in between, even if the worker was too busy to see it.
    fn take(&mut self, chunk: &[f32], off: usize, rate: u32) -> bool {
        let afresh = off > 0 && self.rest();
        if self.input.from != rate {
            self.input = Resampler::new(rate, RATE);
        }
        let said = &chunk[off.min(chunk.len())..];
        if !said.is_empty() {
            self.acc.extend(self.input.process(said));
            self.rested = false;
        }
        afresh
    }
}

/// How far over the level to keep the ring's low point must stay to be
/// brought back in one jump; under it, the slow correction does.
const JUMP_OVER_MS: usize = 30;
/// Seconds before another jump, doubled (at most 4 times) each time the voice
/// breaks within `JUMP_TRIAL_S` of one: that delay was needed.
const JUMP_PAUSE_S: usize = 10;
const JUMP_TRIAL_S: usize = 30;

/// The most the cushion grows, when blocks keep coming late.
const EXTRA_MS: usize = 80;
/// Seconds without gaps before what the extra cushion didn't use is taken
/// back, a little at a time; two gaps closer than this are not chance.
const CALM_S: usize = 120;

/// How many samples a drift correction is spread over.
const EDIT_SPAN: usize = 32;

/// Plays from a ring: after a gap it waits a cushion before playing again,
/// so the next block arriving a little late doesn't cut the voice.
///
/// The microphone's and the output's clocks never run exactly together, so
/// the ring slowly fills or empties. Its low point over each 2 s is
/// watched: when it moves more than 15 ms away from where it settled, one
/// sample is dropped or added every 20 ms (32 samples played from 33 or 31,
/// inaudible) until it is back. With matching clocks nothing is touched.
///
/// After a stall the ring stays much fuller than it needs: when even its low
/// point over 2 s is far too high, the excess goes in one crossfaded jump,
/// in the first silence within 3 s, or without one after that.
///
/// When stalls come again and again (a game on the video card) the cushion
/// grows by what was missing, up to `EXTRA_MS`, and goes back slowly once the
/// low points show it isn't needed. Without gaps it stays as it is.
#[derive(Default)]
pub struct Player {
    primed: bool,
    waited: usize,
    /// The output's player, which tells the delay shown (not the headphones').
    pub publish: bool,
    /// Samples played in this 2 s window, and the ring's lowest fill in it.
    counted: usize,
    low: usize,
    windows: u32,
    smooth: Option<f32>,
    /// The fill to keep, learned once playing has settled.
    target: Option<usize>,
    /// -1 dropping samples, +1 adding, 0 neither; samples since the last.
    adjust: i32,
    since: usize,
    block_ms: u32,
    /// Samples left of the fade-in after a gap.
    fade: usize,
    /// It has played before: the ring no longer holds what gathered while
    /// the device was closed.
    started: bool,
    /// The low point of the last whole window.
    recent: usize,
    /// A jump to make: how many samples it still waits for silence.
    cutting: Option<usize>,
    /// Samples since the last jump, and how many times jumping was followed
    /// by a gap.
    jumped: Option<usize>,
    refused: u32,
    /// The size of the device's pulls: the smallest in the last window (a
    /// late one is bigger), and in this one.
    size: usize,
    smallest: usize,
    /// The cushion's extra, in samples.
    extra: usize,
    /// In a gap: the samples missing so far, and the level kept before it.
    dry: Option<usize>,
    had: usize,
    /// Samples since the last gap, and whether that one came soon after another.
    since_gap: Option<usize>,
    again: bool,
    /// Samples without gaps, and the lowest point in them.
    calm: usize,
    least: usize,
    /// Starting after being off: it waits for the extra cushion too.
    rested: bool,
    /// The last sample played, and what is left of it fading out.
    last: f32,
    edge: f32,
    step: f32,
    falling: usize,
}

impl Player {
    pub fn pull(&mut self, q: &mut VecDeque<f32>, out: &mut [f32], rate: usize) {
        self.play(q, out, rate, BLOCK_MS.load(Ordering::Relaxed));
    }

    /// Switched off: the last sample fades out, then nothing plays.
    fn silence(&mut self, out: &mut [f32], rate: usize) {
        if self.primed {
            self.release(rate);
        }
        self.primed = false;
        self.waited = 0;
        self.dry = None;
        self.rested = true;
        self.fall(out);
    }

    /// The ring couldn't be had in time: a gap, but nothing in it is lost.
    fn missed(&mut self, out: &mut [f32], rate: usize) {
        if self.primed {
            GAPS.fetch_add(1, Ordering::Relaxed);
            self.release(rate);
            self.fade = ramp(rate);
        }
        self.fall(out);
    }

    /// Lets the last sample played go down to zero rather than click.
    fn release(&mut self, rate: usize) {
        self.falling = ramp(rate);
        self.edge = self.last;
        self.step = self.last / (self.falling + 1) as f32;
        self.last = 0.0;
    }

    fn tail(&mut self) -> f32 {
        if self.falling == 0 {
            return 0.0;
        }
        self.falling -= 1;
        self.edge -= self.step;
        self.edge
    }

    /// Silence, after what is left of the last sound.
    fn fall(&mut self, out: &mut [f32]) {
        for o in out {
            *o = self.tail();
        }
    }

    /// The cushion without the extra. A big pull takes that much at once: it
    /// must be there, and some more.
    fn base(&self, rate: usize) -> usize {
        (rate * CUSHION_MS / 1000).max(self.size + rate / 50)
    }

    /// The most the ring's low point is let settle at.
    fn level(&self, rate: usize) -> usize {
        self.base(rate) + self.extra + self.size.min(rate / 100)
    }

    /// What is kept over the usual cushion, in ms.
    fn over_ms(&self, rate: usize) -> u32 {
        ((self.base(rate) + self.extra) * 1000 / rate).saturating_sub(CUSHION_MS) as u32
    }

    /// Whether to start playing in this pull, and from which sample.
    fn prime(&mut self, q: &mut VecDeque<f32>, frames: usize, rate: usize, block_ms: u32) -> Option<usize> {
        if q.len() < frames {
            self.waited = 0;
            self.dry = self.dry.map(|d| d + frames);
            return None;
        }
        if let Some(dry) = self.dry.take() {
            self.learn(dry, rate);
        }
        // After a gap the late block has already left the ring fuller.
        let wait = self.base(rate) + if self.rested { self.extra } else { 0 };
        let before = self.waited;
        self.waited += frames;
        let start = if self.size <= rate / 100 {
            (self.waited >= wait).then_some(0)
        } else {
            (self.waited > wait).then(|| wait.saturating_sub(before))
        }?;
        self.primed = true;
        self.waited = 0;
        self.rested = false;
        self.fade = ramp(rate);
        self.relearn(rate);
        if !self.started {
            // Just opened: what gathered meanwhile is only delay.
            self.started = true;
            keep_newest(q, (block_ms as usize * rate / 1000 + wait).max(frames));
        }
        Some(start)
    }

    /// After a gap `dry` samples long: what would have covered it. The first
    /// may be chance and gives 30 ms at most; one too long to be covered
    /// gives nothing, it would only be delay.
    fn learn(&mut self, dry: usize, rate: usize) {
        self.calm = 0;
        let most = rate * EXTRA_MS / 1000;
        let want = (self.had + dry + rate / 200).saturating_sub(self.base(rate));
        if want <= most + rate / 50 {
            let limit = if self.again { most } else { self.extra + rate * 30 / 1000 };
            self.extra = self.extra.max(want.min(limit).min(most));
        }
    }

    /// The ring ran out `missing` samples before the end of a pull.
    fn gap(&mut self, missing: usize, rate: usize) {
        GAPS.fetch_add(1, Ordering::Relaxed);
        if self.jumped.is_some_and(|n| n < JUMP_TRIAL_S * rate) {
            self.refused = (self.refused + 1).min(4);
        }
        self.had = self.target.unwrap_or(self.base(rate) + self.extra);
        self.dry = Some(missing);
        self.again = self.since_gap.is_some_and(|n| n < CALM_S * rate);
        self.since_gap = Some(0);
        self.primed = false;
        self.release(rate);
    }

    fn play(&mut self, q: &mut VecDeque<f32>, out: &mut [f32], rate: usize, block_ms: u32) {
        let frames = out.len();
        if frames == 0 {
            return;
        }
        self.jumped = self.jumped.map(|n| n.saturating_add(frames));
        self.since_gap = self.since_gap.map(|n| n.saturating_add(frames));
        self.size = if self.size == 0 { frames } else { self.size.min(frames) };
        let mut start = 0;
        if !self.primed {
            let Some(at) = self.prime(q, frames, rate, block_ms) else {
                self.fall(out);
                return;
            };
            self.fall(&mut out[..at]);
            start = at;
        }
        self.watch(q.len(), frames, rate, block_ms);
        self.jump(q, frames, rate);
        let spacing = if self.far(rate) { 0 } else { rate / 50 };
        if self.adjust != 0
            && self.since >= spacing
            && self.fade == 0
            && self.falling == 0
            && frames >= EDIT_SPAN
            && q.len() >= frames + EDIT_SPAN + 2
        {
            // EDIT_SPAN samples out of one more (or one fewer), linearly.
            let take = (EDIT_SPAN as i32 - self.adjust) as usize;
            let step = take as f32 / EDIT_SPAN as f32;
            for (i, o) in out[..EDIT_SPAN].iter_mut().enumerate() {
                let p = i as f32 * step;
                let a = p as usize;
                let (x0, x1) = (q[a], q[a + 1]);
                *o = (x0 + (x1 - x0) * (p - a as f32)).clamp(-1.0, 1.0);
                self.last = *o;
            }
            q.drain(..take);
            start = EDIT_SPAN;
            self.since = 0;
        }
        self.since = self.since.saturating_add(frames);
        for i in start..frames {
            let Some(v) = q.pop_front() else {
                self.gap(frames - i, rate);
                self.fall(&mut out[i..]);
                return;
            };
            let mut v = v.clamp(-1.0, 1.0);
            // A gap and the start after it ramp over 3 ms rather than click.
            if self.fade > 0 {
                v *= 1.0 - self.fade as f32 / ramp(rate) as f32;
                self.fade -= 1;
            }
            out[i] = (v + self.tail()).clamp(-1.0, 1.0);
            self.last = out[i];
        }
    }

    /// Starts measuring again, as after a gap or a new block length.
    fn relearn(&mut self, rate: usize) {
        self.counted = 0;
        self.windows = 0;
        self.smooth = None;
        self.target = None;
        self.adjust = 0;
        self.cutting = None;
        if self.publish {
            RING_MS.store(CUSHION_MS as u32 + self.over_ms(rate), Ordering::Relaxed);
        }
    }

    /// Makes the jump `watch` asked for, when its moment comes.
    fn jump(&mut self, q: &mut VecDeque<f32>, frames: usize, rate: usize) {
        let Some(left) = self.cutting else { return };
        let cut = self.recent.min(self.low).saturating_sub(self.level(rate));
        let fade = rate / 100;
        // The level came down by itself meanwhile.
        if cut < rate * JUMP_OVER_MS / 2000 || q.len() < cut + fade + frames {
            self.cutting = None;
            return;
        }
        // Silent all along, so no part of a word is lost.
        let quiet = q.iter().take(cut + fade).all(|v| v.abs() < 0.003);
        if !quiet && left > 0 {
            self.cutting = Some(left.saturating_sub(frames));
            return;
        }
        cut_front(q, cut, fade);
        if self.jumped.is_some_and(|n| n > 300 * rate) {
            self.refused = 0;
        }
        self.jumped = Some(0);
        self.cutting = None;
        self.adjust = 0;
        self.counted = 0;
        self.recent -= cut;
        self.smooth = self.smooth.map(|s| (s - cut as f32).max(0.0));
        if self.publish {
            RING_MS.store((self.recent * 1000 / rate) as u32, Ordering::Relaxed);
        }
    }

    /// More than 50 ms off: corrected faster (after a stall).
    fn far(&self, rate: usize) -> bool {
        match (self.smooth, self.target) {
            (Some(s), Some(t)) => (s - t as f32).abs() > (rate * 50 / 1000) as f32,
            _ => false,
        }
    }

    /// After a long calm, takes back what the low points left unused of the
    /// extra cushion.
    fn settle(&mut self, low: usize, frames: usize, rate: usize) {
        self.least = if self.calm == 0 { low } else { self.least.min(low) };
        self.calm += self.counted;
        if self.calm < CALM_S * rate {
            return;
        }
        self.calm = 0;
        let spare = self.least.saturating_sub(frames + rate / 100);
        self.extra -= self.extra.min(spare).min(rate / 50);
        self.target = self.target.map(|t| t.min(self.level(rate)));
    }

    fn watch(&mut self, fill: usize, frames: usize, rate: usize, block_ms: u32) {
        if block_ms != self.block_ms {
            self.block_ms = block_ms;
            self.relearn(rate);
        }
        self.low = if self.counted == 0 { fill } else { self.low.min(fill) };
        self.smallest = if self.counted == 0 { frames } else { self.smallest.min(frames) };
        self.counted += frames;
        if self.counted < 2 * rate {
            return;
        }
        let low = self.low;
        let before = std::mem::replace(&mut self.recent, low);
        self.size = self.smallest;
        self.settle(low, frames, rate);
        let pause = (JUMP_PAUSE_S << self.refused) * rate;
        if self.cutting.is_none()
            && low > self.level(rate) + rate * JUMP_OVER_MS / 1000
            && self.jumped.is_none_or(|n| n >= pause)
        {
            self.cutting = Some(3 * rate);
        }
        self.counted = 0;
        self.windows += 1;
        let smooth = self.smooth.map_or(low as f32, |s| 0.5 * s + 0.5 * low as f32);
        self.smooth = Some(smooth);
        if self.publish {
            // With stalls the low points tell less than what is kept.
            let kept = self.target.filter(|_| self.extra > 0).map_or(smooth, |t| smooth.max(t as f32));
            RING_MS.store((kept * 1000.0 / rate as f32) as u32, Ordering::Relaxed);
        }
        // The first window still settles; the second sets the level.
        if self.windows < 2 {
            return;
        }
        let Some(mut target) = self.target else {
            // No more than a cushion and one pull: after a late block (a gap
            // and priming again, or a slow start) the ring would otherwise
            // keep that extra delay for good; it is brought back slowly, as
            // for clock drift.
            self.target = Some(low.min(self.level(rate)));
            return;
        };
        if self.extra > 0 {
            // The first windows may have had a stall in them.
            target = target.max(low.min(self.level(rate)));
            self.target = Some(target);
        }
        let tolerance = (rate * 15 / 1000) as f32;
        let near = rate * 3 / 1000;
        let diff = smooth - target as f32;
        if self.adjust == 0 {
            if diff > tolerance {
                self.adjust = -1;
            } else if (diff < -tolerance || (diff < -(near as f32) && smooth < (frames + rate / 100) as f32))
                // One low window alone is a stall, not the clocks.
                && (self.extra == 0 || low.max(before) + near < target)
            {
                // Sooner when little is left: blocks come in steps of the
                // microphone's 10 ms, and one more step would be a gap.
                self.adjust = 1;
            }
        } else if (self.adjust < 0 && low <= target + near) || (self.adjust > 0 && low + near >= target) {
            self.adjust = 0;
        }
    }
}

/// The samples of a fade in or out around a gap.
fn ramp(rate: usize) -> usize {
    (rate * 3 / 1000).max(1)
}

/// Pushes 48 kHz audio to the outputs, each at its rate.
struct Emitter {
    output: Resampler,
    monitor: Resampler,
}

impl Emitter {
    fn new() -> Self {
        Self {
            output: Resampler::new(RATE, RATE),
            monitor: Resampler::new(RATE, RATE),
        }
    }

    fn emit(&mut self, samples: &[f32], block_ms: u32) {
        let r = rings();
        let rate = r.output_rate.load(Ordering::Relaxed);
        if self.output.to != rate {
            self.output = Resampler::new(RATE, rate);
        }
        let out = self.output.process(samples);
        if let Ok(mut q) = r.output.lock() {
            if push_block(&mut q, &out, block_ms, r.output_over.load(Ordering::Relaxed), rate as usize) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        let rate = r.monitor_rate.load(Ordering::Relaxed);
        if MONITOR.load(Ordering::Relaxed) {
            if self.monitor.to != rate {
                self.monitor = Resampler::new(RATE, rate);
            }
            let out = self.monitor.process(samples);
            if let Ok(mut q) = r.monitor.lock() {
                push_block(&mut q, &out, block_ms, r.monitor_over.load(Ordering::Relaxed), rate as usize);
            }
        } else if let Ok(mut q) = r.monitor.lock() {
            q.clear();
        }
    }
}

/// The conversion thread above normal priority, so a game busy on the
/// processor doesn't make the voice stutter.
fn raise_priority() {
    #[cfg(windows)]
    // SAFETY: only this thread's own priority changes.
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
}

/// Empties the microphone's ring.
fn clear_input() {
    if let Ok(mut q) = rings().input.lock() {
        q.clear();
        rings().input_off.store(0, Ordering::Relaxed);
    }
}

fn clear_outputs() {
    for ring in [&rings().output, &rings().monitor] {
        if let Ok(mut q) = ring.lock() {
            q.clear();
        }
    }
}

fn worker() {
    raise_priority();
    let mut loaded = u64::MAX;
    let mut models: Option<Models> = None;
    let mut stream: Option<Stream> = None;
    let mut beatrice: Option<crate::beatrice::Voice> = None;
    let mut bstream: Option<crate::beatrice::Stream> = None;
    let mut intake = Intake::new();
    // A stream was just made: of what was said meanwhile one block is kept,
    // which goes out at once; more would stay as delay.
    let mut settle = false;
    let mut emitter = Emitter::new();
    let mut equalizer = Equalizer::default();
    let mut limiter = limiter::Limiter::new(RATE);
    let limiter_ms = limiter.delay() as u32 * 1000 / RATE;
    let mut times: VecDeque<f32> = VecDeque::new();
    // The line about the loaded voice, put back when blocks work again, and
    // how many blocks in a row were lost.
    let mut info = String::new();
    let mut lost = 0u32;
    let r = rings();
    loop {
        let generation = MODEL_GEN.load(Ordering::SeqCst);
        if generation != loaded {
            loaded = generation;
            // The sessions the next voice may go on using; none after lost
            // blocks, which new ones may put right.
            let afresh = LOAD_AFRESH.swap(false, Ordering::SeqCst) || lost > 0;
            let old = models.take().filter(|_| !afresh);
            stream = None;
            beatrice = None;
            bstream = None;
            info.clear();
            lost = 0;
            set_note(NOTE_VOICE, "");
            set_note(NOTE_BLOCKS, "");
            set_note(NOTE_INDEX, "");
            let spec = MODEL.lock().ok().and_then(|m| m.clone());
            if let Some((pth, _)) = spec.as_ref().filter(|(p, _)| crate::beatrice::is_voice(p)) {
                drop(old);
                set_gpu_error(None);
                STATE.store(1, Ordering::SeqCst);
                set_text(&ERROR, "");
                let started = Instant::now();
                match no_panic(|| crate::beatrice::Voice::load(pth)) {
                    Ok(Ok(v)) => {
                        info = format!("Beatrice · 24 kHz · CPU · caricato in {:.1} s", started.elapsed().as_secs_f32());
                        set_text(&ERROR, info.clone());
                        beatrice = Some(v);
                        STATE.store(2, Ordering::SeqCst);
                    }
                    Ok(Err(e)) => {
                        set_text(&ERROR, format!("{e:#}"));
                        STATE.store(3, Ordering::SeqCst);
                    }
                    Err(p) => {
                        set_text(&ERROR, format!("errore interno nel caricare la voce: {p}"));
                        STATE.store(3, Ordering::SeqCst);
                    }
                }
                clear_input();
                intake.acc.clear();
            } else if let Some((pth, index)) = spec {
                STATE.store(1, Ordering::SeqCst);
                set_text(&ERROR, "");
                let started = Instant::now();
                let result = no_panic(|| Models::load(&pth, index.as_deref(), old));
                set_gpu_error(result.as_ref().ok().and_then(|r| r.as_ref().ok()).and_then(|m| m.gpu_error.clone()));
                match result {
                    Ok(Ok(m)) => {
                        info = format!(
                            "{} · {} kHz · {}{} · caricato in {:.1} s",
                            if m.version_two { "RVC v2" } else { "RVC v1" },
                            m.sr / 1000,
                            match (&m.gpu_error, m.directml) {
                                (_, true) => "scheda video".to_owned(),
                                (Some(e), false) => format!("CPU (scheda video non usabile: {e})"),
                                (None, false) => "CPU".to_owned(),
                            },
                            if m.index.is_some() { " · con index" } else { " · senza index" },
                            started.elapsed().as_secs_f32()
                        );
                        set_text(&ERROR, info.clone());
                        set_note(NOTE_VOICE, m.index_warning.clone());
                        models = Some(m);
                        STATE.store(2, Ordering::SeqCst);
                    }
                    Ok(Err(e)) => {
                        set_text(&ERROR, format!("{e:#}"));
                        STATE.store(3, Ordering::SeqCst);
                    }
                    Err(p) => {
                        set_text(&ERROR, format!("errore interno nel caricare la voce: {p}"));
                        STATE.store(3, Ordering::SeqCst);
                    }
                }
                clear_input();
                intake.acc.clear();
            } else {
                set_gpu_error(None);
                STATE.store(0, Ordering::SeqCst);
            }
        }
        let mut dead = false;
        let (chunk, off): (Vec<f32>, usize) = {
            let Ok(mut q) = r.input.lock() else { continue };
            if q.is_empty() {
                match r.wake.wait_timeout(q, Duration::from_millis(50)) {
                    Ok((woken, _)) => q = woken,
                    Err(_) => continue,
                }
            }
            (q.drain(..).collect(), r.input_off.swap(0, Ordering::Relaxed))
        };
        if chunk.is_empty() {
            continue;
        }
        let power = chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len() as f32;
        LEVEL_DB.store((10.0 * power.max(1e-10).log10()) as i32, Ordering::Relaxed);
        let rate = r.input_rate.load(Ordering::Relaxed);
        let on = ON.load(Ordering::Relaxed);
        let mut afresh = intake.take(&chunk, off, rate);
        if !on {
            afresh |= intake.rest();
        }
        if afresh {
            // Switched off: on again, nothing from before is left. The RVC
            // stream stays, emptied: its sessions are warm, and no work is
            // done until then.
            if let Some(s) = stream.as_mut() {
                s.reset();
            }
            if let Some(s) = bstream.take() {
                beatrice = Some(s.into_voice());
            }
            limiter.reset();
            emitter = Emitter::new();
            clear_outputs();
        }
        // Whole tens of milliseconds: the pitch kept from block to block
        // moves by 10 ms frames.
        let block_ms = (BLOCK_MS.load(Ordering::Relaxed) / 10 * 10).clamp(20, 300);
        if beatrice.is_some() || bstream.is_some() {
            if !on {
                clear_outputs();
                LATENCY_MS.store(0, Ordering::Relaxed);
                continue;
            }
            if bstream.as_ref().map(|s| s.block_ms) != Some(block_ms) {
                // A new block length: a new stream (its states start again).
                let voice = match (beatrice.take(), bstream.take()) {
                    (Some(v), _) => Some(v),
                    (None, Some(s)) => Some(s.into_voice()),
                    (None, None) => None,
                };
                let Some(voice) = voice else { continue };
                match no_panic(move || crate::beatrice::Stream::new(voice, block_ms)) {
                    Ok(s) => {
                        bstream = Some(s);
                        limiter.reset();
                    }
                    Err(p) => {
                        stopped(&p);
                        continue;
                    }
                }
                times.clear();
                settle = true;
            }
            let Some(s) = bstream.as_mut() else { continue };
            if std::mem::take(&mut settle) {
                keep_newest(&mut intake.acc, s.block48);
            }
            trim_backlog(&mut intake.acc, s.block48);
            while intake.acc.len() >= s.block48 {
                let block: Vec<f32> = intake.acc.drain(..s.block48).collect();
                let t = Instant::now();
                let key = KEY.load(Ordering::Relaxed) as f32;
                let formant = FORMANT.load(Ordering::Relaxed).clamp(-4, 4) as f32 / 2.0;
                let vq = f32::from(INDEX.load(Ordering::Relaxed)) / 100.0;
                let gate = GATE_DB.load(Ordering::Relaxed) as f32;
                let volume = VOLUME.load(Ordering::Relaxed) as f32 / 100.0;
                let mut out = match no_panic(|| s.process(&block, key, formant, vq, gate, volume)) {
                    Ok(Ok(out)) => {
                        recovered(&mut lost, &info);
                        out
                    }
                    Ok(Err(e)) => {
                        block_lost(&mut lost, &e);
                        vec![0.0; s.block48]
                    }
                    Err(p) => {
                        stopped(&p);
                        dead = true;
                        break;
                    }
                };
                times.push_back(t.elapsed().as_secs_f32() * 1000.0);
                if times.len() > 25 {
                    times.pop_front();
                }
                let mut sorted: Vec<f32> = times.iter().copied().collect();
                sorted.sort_by(f32::total_cmp);
                let compute = sorted[sorted.len() / 2] as u32;
                COMPUTE_MS.store(compute, Ordering::Relaxed);
                LATENCY_MS.store(
                    block_ms + crate::beatrice::ALGORITHMIC_MS + limiter_ms + compute + 20 + ring_ms(),
                    Ordering::Relaxed,
                );
                finish(&mut equalizer, &mut limiter, &mut out);
                // Switched off while converting: it isn't played.
                if !ON.load(Ordering::Relaxed) {
                    break;
                }
                emitter.emit(&out, block_ms);
            }
            if dead {
                beatrice = None;
                bstream = None;
            }
            continue;
        }
        let Some(m) = models.as_mut().filter(|_| on) else {
            // Off, or no voice: nothing goes out, not even your own voice.
            intake.acc.clear();
            clear_outputs();
            LATENCY_MS.store(0, Ordering::Relaxed);
            continue;
        };
        if stream.as_ref().map(|s| (s.block_ms, s.sr)) != Some((block_ms, m.sr)) {
            if !m.ready_for(block_ms) {
                set_note(NOTE_BLOCKS, format!("preparo la voce per blocchi da {block_ms} ms…"));
            }
            match m.use_block(block_ms) {
                Ok(()) => set_note(NOTE_BLOCKS, ""),
                Err(e) => set_note(
                    NOTE_BLOCKS,
                    format!("blocchi da {block_ms} ms non preparati, uso quelli di prima (più lenti): {e:#}"),
                ),
            }
            let mut s = match no_panic(|| Stream::new(block_ms, m.sr)) {
                Ok(s) => s,
                Err(p) => {
                    stopped(&p);
                    models = None;
                    continue;
                }
            };
            let silence = vec![0.0; s.block48];
            let _ = no_panic(|| s.process(m, &silence));
            let _ = no_panic(|| s.process(m, &silence));
            stream = Some(s);
            limiter.reset();
            times.clear();
            settle = true;
            // What was said meanwhile is in the microphone's ring.
            continue;
        }
        let Some(s) = stream.as_mut() else { continue };
        if std::mem::take(&mut settle) {
            keep_newest(&mut intake.acc, s.block48);
        }
        trim_backlog(&mut intake.acc, s.block48);
        while intake.acc.len() >= s.block48 {
            let block: Vec<f32> = intake.acc.drain(..s.block48).collect();
            let t = Instant::now();
            let mut out = match no_panic(|| s.process(m, &block)) {
                Ok(Ok(out)) => {
                    recovered(&mut lost, &info);
                    out
                }
                Ok(Err(e)) => {
                    block_lost(&mut lost, &e);
                    if lost >= GPU_LOST_BLOCKS && m.directml {
                        // The card stopped (a driver updated or reset, say):
                        // the voice is loaded again on the processor.
                        if let Ok(mut broken) = GPU_BROKEN.lock() {
                            *broken = Some(format!("si è fermata durante l'uso: {e:#}"));
                        }
                        MODEL_GEN.fetch_add(1, Ordering::SeqCst);
                        break;
                    }
                    vec![0.0; s.block48]
                }
                Err(p) => {
                    stopped(&p);
                    dead = true;
                    break;
                }
            };
            times.push_back(t.elapsed().as_secs_f32() * 1000.0);
            if times.len() > 25 {
                times.pop_front();
            }
            let mut sorted: Vec<f32> = times.iter().copied().collect();
            sorted.sort_by(f32::total_cmp);
            let compute = sorted[sorted.len() / 2] as u32;
            COMPUTE_MS.store(compute, Ordering::Relaxed);
            LATENCY_MS.store(s.algorithmic_ms + limiter_ms + compute + 20 + ring_ms(), Ordering::Relaxed);
            finish(&mut equalizer, &mut limiter, &mut out);
            // Switched off while converting: it isn't played.
            if !ON.load(Ordering::Relaxed) {
                break;
            }
            emitter.emit(&out, block_ms);
        }
        if dead {
            models = None;
            stream = None;
        }
    }
}

/// Blocks lost in a row on the video card before it is given up for the
/// processor.
const GPU_LOST_BLOCKS: u32 = 20;

/// A block that failed: said in the line under the voice at once, and in
/// the warnings (shown in every mode) after a few in a row.
fn block_lost(lost: &mut u32, e: &anyhow::Error) {
    *lost += 1;
    set_text(&ERROR, format!("blocco perso: {e:#}"));
    if *lost >= 3 {
        set_note(NOTE_BLOCKS, format!("la conversione si interrompe: {e:#}"));
    }
}

/// A block that worked: the error of the lost ones goes away.
fn recovered(lost: &mut u32, info: &str) {
    if *lost > 0 {
        *lost = 0;
        set_text(&ERROR, info);
        set_note(NOTE_BLOCKS, "");
    }
}

/// A panic while converting: the voice stops, said plainly; choosing it
/// again loads it again.
fn stopped(panic: &str) {
    set_text(&ERROR, format!("errore interno, voce fermata (sceglila di nuovo per riprovare): {panic}"));
    set_note(NOTE_BLOCKS, "");
    STATE.store(3, Ordering::SeqCst);
}

pub(crate) fn err<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow!("{e}"))
}

fn environment() -> Result<&'static ort::environment::Environment> {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let _init = INIT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    // A failure isn't kept: tried again with the next voice, as after the
    // runtime's files are put back.
    let env = (|| -> Result<ort::environment::Environment> {
        let dir = home().join("runtime");
        #[cfg(windows)]
        let runtime = {
            let directml = dir.join("DirectML.dll");
            if directml.exists() {
                // SAFETY: the DirectML shipped beside, loaded and kept, so
                // ONNX Runtime takes it rather than System32's older one.
                if let Ok(lib) = unsafe { libloading::Library::new(&directml) } {
                    std::mem::forget(lib);
                }
            }
            dir.join("onnxruntime.dll")
        };
        #[cfg(not(windows))]
        let runtime = dir.join("libonnxruntime.so");
        if !runtime.exists() {
            bail!("manca {}", runtime.display());
        }
        let builder = err(ort::init_from(&runtime))?;
        err(builder.with_name("cambiavoce").build())
    })()?;
    Ok(ENV.get_or_init(|| env))
}

#[derive(serde::Deserialize)]
struct Template {
    version: String,
    sr: u32,
    hop: usize,
    dim: usize,
    size: usize,
    tensors: Vec<TemplateTensor>,
}

#[derive(serde::Deserialize)]
struct TemplateTensor {
    name: String,
    offset: usize,
    shape: Vec<usize>,
}

pub struct Models {
    hubert: Session,
    rmvpe: Session,
    synth: Session,
    /// DirectML compiles a graph for its first shapes and runs others
    /// slowly: each block length gets its own sessions, the last few kept.
    current: u32,
    spare: Vec<(u32, Session, Session, Session)>,
    paths: [PathBuf; 3],
    index: Option<Index>,
    /// Why the index was left out, for the warnings.
    index_warning: String,
    directml: bool,
    /// Why the video card couldn't be used, when it was wanted.
    gpu_error: Option<String>,
    version_two: bool,
    pub sr: u32,
    hop: usize,
    dim: usize,
}

pub(crate) fn session(path: &Path, gpu: bool) -> Result<Session> {
    // On the processor no more threads than it has, none left spinning
    // between runs: HuBERT and RMVPE run at once, and a game shares it.
    let cores = std::thread::available_parallelism().map_or(6, |n| n.get());
    build_session(path, gpu, cores.min(6), false)
}

/// A session; on the processor with `threads` threads of its own.
pub(crate) fn session_threads(path: &Path, gpu: bool, threads: usize) -> Result<Session> {
    build_session(path, gpu, threads, true)
}

fn build_session(path: &Path, gpu: bool, threads: usize, spin: bool) -> Result<Session> {
    let env = environment()?;
    let builder = err(Session::builder(env))?;
    let builder = err(builder.with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3))?;
    let builder = err(builder.with_memory_pattern(false))?;
    let builder = err(builder.with_parallel_execution(false))?;
    let mut builder = if gpu {
        err(builder.with_execution_providers([ort::ep::DirectML::default()
            .with_device_id(0)
            .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
            .build()
            .error_on_failure()]))?
    } else {
        let builder = err(builder.with_intra_threads(threads.max(1)))?;
        if spin { builder } else { err(builder.with_intra_op_spinning(false))? }
    };
    err(builder.commit_from_file(path)).with_context(|| format!("{}", path.display()))
}

/// Where the graph made from a .pth goes: another file, or the same one
/// changed, has another folder.
fn cache_dir(pth_path: &Path) -> Result<PathBuf> {
    let meta = std::fs::metadata(pth_path)?;
    let stamp = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    Ok(data_dir().join("cache").join(format!("{}-{}-{stamp}-coda", cache_stem(pth_path), meta.len())))
}

fn cache_stem(pth_path: &Path) -> &str {
    pth_path.file_stem().and_then(|s| s.to_str()).unwrap_or("voce")
}

/// Writes the model's graph and weights, from the template for its
/// version and rate, into the cache; reused while the .pth is unchanged.
fn prepare(pth_path: &Path) -> Result<(PathBuf, Template)> {
    let pth = crate::pth::Pth::open(pth_path)?;
    let weights = pth
        .root
        .get("weight")
        .ok_or_else(|| anyhow!("il .pth non ha 'weight': non è un modello RVC da inferenza"))?;
    let crate::pth::V::Dict(items) = weights else {
        bail!("'weight' non è un dizionario");
    };
    let find = |name: &str| {
        items.iter().find_map(|(k, v)| match (k, v) {
            (crate::pth::V::Str(k), crate::pth::V::Tensor(t)) if k == name => Some(t.clone()),
            _ => None,
        })
    };
    if pth.root.get("f0").and_then(crate::pth::V::int) == Some(0) {
        bail!("modello senza pitch (f0 = 0): non gestito");
    }
    let phone = find("enc_p.emb_phone.weight").ok_or_else(|| anyhow!("manca enc_p.emb_phone"))?;
    let version = match pth.root.get("version").and_then(crate::pth::V::str) {
        Some(v) if v == "v1" || v == "v2" => v.to_owned(),
        _ if phone.shape.get(1) == Some(&768) => "v2".into(),
        _ => "v1".into(),
    };
    let sr = match pth.root.get("sr") {
        Some(crate::pth::V::Str(s)) => s.trim_end_matches('k').parse::<u32>().unwrap_or(40) * 1000,
        Some(crate::pth::V::Int(i)) => *i as u32,
        _ => match pth.root.get("config") {
            Some(crate::pth::V::List(c)) => c.last().and_then(crate::pth::V::int).unwrap_or(40_000) as u32,
            _ => 40_000,
        },
    };
    let tag = format!("synth-{version}-{}k", sr / 1000);
    let base = home().join("modelli-base");
    let template: Template = serde_json::from_slice(
        &std::fs::read(base.join(format!("{tag}.json"))).with_context(|| format!("manca il modello base {tag}"))?,
    )?;
    let stem = cache_stem(pth_path);
    let dir = cache_dir(pth_path)?;
    let graph = dir.join("model.onnx");
    let bin = dir.join("weights.bin");
    let base_graph = base.join(format!("{tag}.onnx"));
    // Both checked by size, as a copy cut short would leave them.
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    let graph_ok = size(&graph).is_some_and(|n| size(&base_graph).is_none_or(|want| n == want));
    if !(graph_ok && size(&bin) == Some(template.size as u64)) {
        remove_old_caches(stem, &dir);
        std::fs::create_dir_all(&dir)?;
        let mut buffer = vec![0u8; template.size];
        for t in &template.tensors {
            let info = find(&t.name).ok_or_else(|| anyhow!("il modello non ha {}", t.name))?;
            let values = pth.read(&info)?;
            let want: usize = t.shape.iter().product();
            let values = if t.name == "emb_g.weight" {
                // Only the first speaker is used: as many rows as fit.
                let mut full = vec![0f32; want];
                let n = values.len().min(want);
                full[..n].copy_from_slice(&values[..n]);
                full
            } else if info.shape != t.shape {
                bail!(
                    "{}: forma {:?}, il modello base vuole {:?}",
                    t.name,
                    info.shape,
                    t.shape
                );
            } else {
                values
            };
            for (i, v) in values.iter().enumerate() {
                let at = t.offset + i * 4;
                buffer[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        // Written beside and renamed: never half a file under the name.
        let part = dir.join("weights.bin.part");
        std::fs::write(&part, buffer)?;
        std::fs::rename(&part, &bin)?;
        let part = dir.join("model.onnx.part");
        std::fs::copy(&base_graph, &part).with_context(|| format!("manca il modello base {tag}"))?;
        std::fs::rename(&part, &graph)?;
    }
    Ok((graph, template))
}

/// Which of the open sessions the next voice goes on using.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    Nothing,
    /// HuBERT and RMVPE, the same for every voice of a version.
    Base,
    /// All of them: only the index is loaded.
    All,
}

/// `on_card`: where the open sessions are; `wanted`: whether the card is to
/// be used now. With the same voice on the processor the card isn't tried
/// again: only `retry_gpu` does that.
fn keep(same_voice: bool, on_card: bool, wanted: bool) -> Keep {
    match (on_card, wanted) {
        (true, false) => Keep::Nothing,
        _ if same_voice => Keep::All,
        _ if on_card == wanted => Keep::Base,
        _ => Keep::Nothing,
    }
}

/// The index for a voice of `dim`, or why it was left out: one that can't
/// be used leaves the voice working without it.
fn open_index(path: Option<&Path>, dim: usize) -> (Option<Index>, String) {
    let model_kind = |dim: usize| match dim {
        256 => "RVC v1".to_owned(),
        768 => "RVC v2".to_owned(),
        d => format!("dimensione {d}"),
    };
    let Some(path) = path else { return (None, String::new()) };
    match Index::open(path) {
        Ok(index) if index.dim == dim => (Some(index), String::new()),
        Ok(index) => {
            let warning = format!("index ignorato: è per {}, la voce è {}", model_kind(index.dim), model_kind(dim));
            (None, warning)
        }
        Err(e) => {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            (None, format!("index ignorato, non si apre ({name}): {e:#}"))
        }
    }
}

impl Models {
    /// Whether blocks of `block_ms` need no new sessions.
    fn ready_for(&self, block_ms: u32) -> bool {
        self.current == block_ms
            || self.current == 0
            || !self.directml
            || self.spare.iter().any(|e| e.0 == block_ms)
    }

    /// Sessions for blocks of `block_ms`: kept ones, or new.
    fn use_block(&mut self, block_ms: u32) -> Result<()> {
        if self.current == block_ms {
            return Ok(());
        }
        // On the processor any length runs as well on the same sessions.
        if self.current == 0 || !self.directml {
            self.current = block_ms;
            return Ok(());
        }
        let (h, r, s) = if let Some(at) = self.spare.iter().position(|e| e.0 == block_ms) {
            let (_, h, r, s) = self.spare.remove(at);
            (h, r, s)
        } else {
            (
                session(&self.paths[0], self.directml)?,
                session(&self.paths[1], self.directml)?,
                session(&self.paths[2], self.directml)?,
            )
        };
        let old_h = std::mem::replace(&mut self.hubert, h);
        let old_r = std::mem::replace(&mut self.rmvpe, r);
        let old_s = std::mem::replace(&mut self.synth, s);
        self.spare.push((self.current, old_h, old_r, old_s));
        // One set kept besides the one in use: each holds all three models
        // on the card.
        if self.spare.len() > 1 {
            self.spare.remove(0);
        }
        self.current = block_ms;
        Ok(())
    }

    /// `old`: the voice until now, whose sessions are used again where they
    /// are the same. What isn't kept is closed before anything is opened.
    fn load(pth: &Path, index: Option<&Path>, old: Option<Self>) -> Result<Self> {
        let broken = GPU_BROKEN.lock().ok().and_then(|b| b.clone());
        let mut directml = cfg!(windows) && std::env::var_os("CAMBIAVOCE_CPU").is_none() && broken.is_none();
        let mut base_kept = None;
        if let Some(mut old) = old {
            let graph = &old.paths[2];
            let same = graph.is_file() && cache_dir(pth).is_ok_and(|dir| graph.parent() == Some(dir.as_path()));
            match keep(same, old.directml, directml) {
                Keep::All => {
                    // The old index goes first: two could fill the memory.
                    old.index = None;
                    (old.index, old.index_warning) = open_index(index, old.dim);
                    return Ok(old);
                }
                // With the block length they are compiled for (their shapes
                // depend on nothing else). The old voice's own session, and
                // the spare ones made with it, close here.
                Keep::Base => {
                    let [path, ..] = old.paths;
                    base_kept = Some((old.hubert, old.rmvpe, path, old.current));
                }
                Keep::Nothing => {}
            }
        }
        let (graph, template) = prepare(pth)?;
        let base = home().join("modelli-base");
        let version_two = template.version == "v2";
        let hubert_path = base.join(if version_two { "hubert_v2.onnx" } else { "hubert_v1.onnx" });
        let rmvpe_path = base.join("rmvpe.onnx");
        let open = |gpu: bool| -> Result<(Session, Session, Session, u32)> {
            Ok((session(&hubert_path, gpu)?, session(&rmvpe_path, gpu)?, session(&graph, gpu)?, 0))
        };
        // The other version's HuBERT closes before this one's opens.
        let first = match base_kept.filter(|(_, _, path, _)| *path == hubert_path) {
            Some((hubert, rmvpe, _, current)) => session(&graph, directml)
                .map(|synth| (hubert, rmvpe, synth, current))
                // The kept ones are closed by now: a card that was reset
                // meanwhile may work again with everything opened anew.
                .or_else(|e| if directml { open(true) } else { Err(e) }),
            None => open(directml),
        };
        // If any of them fails on the video card, all three on the processor.
        let mut gpu_error = broken;
        let (hubert, rmvpe, synth, current) = match first {
            Ok(s) => s,
            Err(e) if directml => {
                directml = false;
                gpu_error = Some(format!("{e:#}"));
                open(false)?
            }
            Err(e) => return Err(e),
        };
        let (index, index_warning) = open_index(index, template.dim);
        Ok(Self {
            hubert,
            rmvpe,
            synth,
            current,
            spare: Vec::new(),
            paths: [hubert_path, rmvpe_path, graph],
            index,
            index_warning,
            directml,
            gpu_error,
            version_two,
            sr: template.sr,
            hop: template.hop,
            dim: template.dim,
        })
    }
}

/// Removes the caches of the same voice made from older versions of its
/// file: they are named "<stem>-<size>-<time>-coda".
fn remove_old_caches(stem: &str, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(data_dir().join("cache")) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep || !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(stem).and_then(|r| r.strip_prefix('-')) else { continue };
        let Some(numbers) = rest.strip_suffix("-coda") else { continue };
        let ours = numbers
            .split_once('-')
            .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty() && a.bytes().chain(b.bytes()).all(|c| c.is_ascii_digit()));
        if ours {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

fn decimator_taps() -> Vec<f32> {
    const TAPS: usize = 95;
    let cutoff = 7_400.0 / RATE as f32;
    let middle = (TAPS - 1) as f32 / 2.0;
    let mut taps: Vec<f32> = (0..TAPS)
        .map(|i| {
            let x = i as f32 - middle;
            let sinc = if x == 0.0 {
                2.0 * cutoff
            } else {
                (2.0 * std::f32::consts::PI * cutoff * x).sin() / (std::f32::consts::PI * x)
            };
            let w = 0.42 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (TAPS - 1) as f32).cos()
                + 0.08 * (4.0 * std::f32::consts::PI * i as f32 / (TAPS - 1) as f32).cos();
            sinc * w
        })
        .collect();
    let sum: f32 = taps.iter().sum();
    for t in &mut taps {
        *t /= sum;
    }
    taps
}

/// The conversion in blocks of one length, for a model's rate.
pub static STAGES: Mutex<[f32; 4]> = Mutex::new([0.0; 4]);

fn stage(i: usize, t: Instant) {
    if let Ok(mut s) = STAGES.lock() {
        s[i] = s[i] * 0.9 + t.elapsed().as_secs_f32() * 100.0;
    }
}

pub struct Stream {
    block_ms: u32,
    sr: u32,
    pub block48: usize,
    block: usize,
    crossfade: usize,
    search: usize,
    window: usize,
    rmvpe_window: usize,
    index_frames: usize,
    hist48: Vec<f32>,
    hist16: Vec<f32>,
    /// The pitch of the window's 10 ms frames, in Hz before the key: each
    /// block only the newest `rmvpe_tail` samples go through RMVPE (as RVC's
    /// live mode), the rest is kept, moved along by `f0_shift` frames.
    f0_cache: Vec<f32>,
    rmvpe_tail: usize,
    f0_shift: usize,
    taps: Vec<f32>,
    sola: Vec<f32>,
    fade_in: Vec<f32>,
    follow: Follow,
    gain: f32,
    rng: u64,
    to48: Resampler,
    algorithmic_ms: u32,
}

impl Stream {
    /// The delay the conversion itself needs, for the README's frames.
    #[cfg(test)]
    pub fn algorithmic(&self) -> u32 {
        self.algorithmic_ms
    }

    pub fn new(block_ms: u32, sr: u32) -> Self {
        let per_ms = sr as usize / 1000;
        let crossfade_ms = (block_ms * 3 / 8).clamp(10, 50) as usize;
        let search_ms = 10usize;
        // The sound before the block. At 100 ms, as much as at 160: nearly
        // its quality with less delay.
        let extra = if block_ms == 100 { 0.6 } else { 0.2 + f64::from(block_ms) / 400.0 };
        let need16 = ((extra + (block_ms as usize + crossfade_ms + search_ms) as f64 / 1000.0) * 16_000.0) as usize;
        let k = need16 / 320 + 1;
        let window = 320 * k + 80;
        let m = (window / 160 + 1).div_ceil(32);
        let rmvpe_window = (32 * m - 1) * 160;
        let block16 = block_ms as usize * 16;
        let rmvpe_tail = ((block16 + 800).div_ceil(5120) * 5120 - 160).min(rmvpe_window);
        let taps = decimator_taps();
        let crossfade = crossfade_ms * per_ms;
        let fade_in = (0..crossfade)
            .map(|i| {
                let x = i as f32 / (crossfade.max(2) - 1) as f32;
                (0.5 * std::f32::consts::PI * x).sin().powi(2)
            })
            .collect();
        Self {
            block_ms,
            sr,
            block48: block_ms as usize * 48,
            block: block_ms as usize * per_ms,
            crossfade,
            search: search_ms * per_ms,
            window,
            rmvpe_window,
            index_frames: (block_ms as usize + crossfade_ms + search_ms).div_ceil(20) + 2,
            hist48: vec![0.0; 3 * rmvpe_window + taps.len()],
            hist16: vec![0.0; rmvpe_window],
            f0_cache: vec![0.0; rmvpe_window / 160 + 1],
            rmvpe_tail,
            f0_shift: block16 / 160,
            taps,
            sola: vec![0.0; crossfade],
            fade_in,
            follow: Follow::new(sr),
            gain: 0.0,
            rng: 0x9E37_79B9_7F4A_7C15,
            to48: Resampler::new(sr, RATE),
            algorithmic_ms: block_ms + crossfade_ms as u32 + search_ms as u32 + 5,
        }
    }

    /// Forgets all it has heard and made, as if new.
    fn reset(&mut self) {
        for kept in [&mut self.hist48, &mut self.hist16, &mut self.f0_cache, &mut self.sola] {
            kept.fill(0.0);
        }
        self.follow = Follow::new(self.sr);
        self.gain = 0.0;
        self.to48 = Resampler::new(self.sr, RATE);
    }

    fn gaussian(&mut self) -> f32 {
        let mut next = || {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            ((self.rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (u, v) = (next(), next());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }

    /// One 48 kHz block in, about one 48 kHz block of the new voice out.
    pub fn process(&mut self, models: &mut Models, block: &[f32]) -> Result<Vec<f32>> {
        let b48 = self.block48;
        self.hist48.drain(..b48);
        self.hist48.extend_from_slice(block);
        let new16 = b48 / 3;
        self.hist16.drain(..new16);
        let len = self.hist48.len();
        let taps = self.taps.len();
        for i in 0..new16 {
            let end = len - b48 + 3 * i + 1;
            let v: f32 = self.hist48[end - taps..end].iter().zip(&self.taps).map(|(x, h)| x * h).sum();
            self.hist16.push(v);
        }
        let mut converted = self.convert(models)?;
        only_finite(&mut converted);
        let b = self.block;
        let xf = self.crossfade;
        let need = b + xf + self.search;
        if converted.len() < need {
            bail!("uscita corta: {}", converted.len());
        }
        let tail = &converted[converted.len() - need..];
        let mut best = (f32::MIN, 0);
        for offset in 0..=self.search {
            let part = &tail[offset..offset + xf];
            let cn: f32 = part.iter().zip(&self.sola).map(|(a, b)| a * b).sum();
            let cd: f32 = part.iter().map(|a| a * a).sum::<f32>() + 1e-8;
            let score = cn / cd.sqrt();
            if score > best.0 {
                best = (score, offset);
            }
        }
        let mut out: Vec<f32> = tail[best.1..best.1 + b + xf].to_vec();
        for (i, (o, s)) in out.iter_mut().zip(&self.sola).enumerate() {
            let fade = self.fade_in[i];
            *o = *o * fade + s * (1.0 - fade);
        }
        self.sola.copy_from_slice(&out[b..b + xf]);
        out.truncate(b);
        // The silence threshold, every 10 ms of what's played, by the
        // microphone at that moment: open as soon as the voice starts (it's
        // heard a little ahead), held 250 ms after it stops, so long blocks
        // don't cut the starts and ends of words.
        let gate = GATE_DB.load(Ordering::Relaxed) as f32;
        let volume = VOLUME.load(Ordering::Relaxed) as f32 / 100.0;
        let sr = self.sr as usize;
        let len48 = self.hist48.len();
        let back48 = (need - best.1) * RATE as usize / sr;
        let start48 = len48.saturating_sub(back48);
        // The microphone's loudness, on the `b` samples this block plays and
        // not on the whole window before SOLA: windows overlap by the
        // crossfade and the search, and Loudness would hear those moments
        // twice. What's played follows on from the block before, but for the
        // few ms the search moves it, and `sola` keeps the voice as it was
        // made, to get its gain once, when it is played. The microphone at
        // that moment is the gate's `start48`, less the bit of the window
        // too short for a frame and the decimator's delay (about 6 ms).
        let lag = self.window % 320 * 3 + self.taps.len() / 2;
        let amount = LOUDNESS.load(Ordering::Relaxed).min(100) as f32 / 100.0;
        self.follow.apply(amount, &self.hist48[start48.saturating_sub(lag)..], &mut out);
        let chunk = 480usize;
        let level_at = |pos: usize| -> f32 {
            let end = (pos + chunk).min(len48);
            let from = pos.min(end);
            let n = (end - from).max(1);
            let power = self.hist48[from..end].iter().map(|v| v * v).sum::<f32>() / n as f32;
            10.0 * power.max(1e-12).log10()
        };
        let step = (sr / 100).max(1);
        let mut i = 0;
        while i < b {
            let pos = start48 + i * RATE as usize / sr;
            let open = gate <= -90.0 || {
                let first = pos.saturating_sub(12_000);
                let last = (pos + 2 * chunk).min(len48.saturating_sub(1));
                let mut p = first;
                let mut loud = false;
                while p <= last {
                    if level_at(p) > gate {
                        loud = true;
                        break;
                    }
                    p += chunk;
                }
                loud
            };
            let target = if open { 1.0 } else { 0.0 };
            for v in out[i..(i + step).min(b)].iter_mut() {
                let speed = if target > self.gain { 0.01 } else { 0.0005 };
                self.gain += (target - self.gain) * speed;
                *v *= self.gain * volume;
            }
            i += step;
        }
        Ok(self.to48.process(&out))
    }

    fn convert(&mut self, models: &mut Models) -> Result<Vec<f32>> {
        let n = self.window;
        let nr = self.rmvpe_window;
        let dim = models.dim;
        let w16 = self.hist16[nr - n..].to_vec();
        // The cached pitch moves with the window first, whatever fails
        // below: the window has already moved.
        let step = self.f0_shift.min(self.f0_cache.len());
        self.f0_cache.copy_within(step.., 0);
        let cached = self.f0_cache.len();
        self.f0_cache[cached - step..].fill(0.0);
        let tail_len = self.rmvpe_tail;
        let wav = self.hist16[nr - tail_len..].to_vec();
        let index_frames = self.index_frames;
        let rate = f32::from(INDEX.load(Ordering::Relaxed)) / 100.0;
        let Models { hubert, rmvpe, index, .. } = &mut *models;
        let index = index.as_ref();
        let t0 = Instant::now();
        // HuBERT and the index on one thread, RMVPE on another: the card
        // works on both at once.
        let (features, pitch_rows) = std::thread::scope(|scope| {
            let pitch = scope.spawn(move || -> Result<(usize, Vec<f32>)> {
                raise_priority();
                let t = Instant::now();
                let outputs = err(rmvpe.run(ort::inputs![
                    "wav" => err(Tensor::from_array(([1usize, tail_len], wav)))?
                ]))?;
                let (shape, data) = err(output(&outputs, "hidden")?.try_extract_tensor::<f32>())?;
                let r = (shape[1] as usize, data.to_vec());
                stage(2, t);
                Ok(r)
            });
            let features = (|| -> Result<(usize, Vec<f32>, Vec<f32>)> {
                let outputs = err(hubert.run(ort::inputs![
                    "source" => err(Tensor::from_array(([1usize, n], w16)))?
                ]))?;
                let (shape, data) = err(output(&outputs, "feats")?.try_extract_tensor::<f32>())?;
                let (k, raw) = (shape[1] as usize, data.to_vec());
                stage(0, t0);
                let t1 = Instant::now();
                let mut blended = raw.clone();
                if let Some(index) = index.filter(|_| rate > 0.0 && k > 0) {
                    // Only the newest frames, as RVC's live mode, split over
                    // at most 4 threads.
                    let first = k.saturating_sub(index_frames);
                    let per = (k - first).div_ceil((k - first).clamp(1, 4)).max(1);
                    let raw_ref = &raw[..];
                    let mut broken = 0;
                    let rows: Vec<(usize, Vec<f32>)> = std::thread::scope(|inner| {
                        let handles: Vec<_> = (first..k)
                            .step_by(per)
                            .map(|start| {
                                inner.spawn(move || {
                                    raise_priority();
                                    (start..(start + per).min(k))
                                        .map(|f| {
                                            let v = &raw_ref[f * dim..f * dim + dim];
                                            let mut near = vec![0f32; dim];
                                            let found = index.blend(v, &mut near);
                                            (f, if found { near } else { Vec::new() })
                                        })
                                        .collect::<Vec<_>>()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .filter_map(|h| {
                                let rows = h.join().ok();
                                broken += usize::from(rows.is_none());
                                rows
                            })
                            .flatten()
                            .collect()
                    });
                    if broken > 0 {
                        set_note(NOTE_INDEX, "errore interno nell'index: alcuni pezzi della voce sono usciti senza");
                    }
                    for (f, near) in rows {
                        if near.is_empty() {
                            continue;
                        }
                        for (j, x) in near.iter().enumerate() {
                            blended[f * dim + j] = x * rate + raw[f * dim + j] * (1.0 - rate);
                        }
                    }
                }
                stage(1, t1);
                Ok((k, raw, blended))
            })();
            let pitch = pitch.join().map_err(|_| anyhow!("RMVPE si è fermato"))?;
            Ok::<_, anyhow::Error>((features, pitch))
        })?;
        let (k, raw, blended) = features?;
        let (frames, hidden) = pitch_rows?;
        if k == 0 {
            bail!("HuBERT vuoto");
        }
        let p = (n / 160).min(2 * k);
        let t3 = Instant::now();
        let offset = (nr - n) / 160;
        let shift = 2f32.powf(KEY.load(Ordering::Relaxed) as f32 / 12.0);
        // The first frames of the fresh stretch lack what came before them,
        // the last what comes after: RVC drops 3 and 1.
        let first = (nr - tail_len) / 160;
        for j in 3..frames.saturating_sub(1) {
            if let Some(slot) = self.f0_cache.get_mut(first + j) {
                *slot = decode(&hidden[j * 360..j * 360 + 360]);
            }
        }
        let mut f0 = vec![0f32; p];
        for (i, f) in f0.iter_mut().enumerate() {
            if let Some(v) = self.f0_cache.get(offset + i) {
                *f = v * shift;
            }
        }
        let protect = f32::from(PROTECT.load(Ordering::Relaxed)) / 100.0;
        let mut phone = Vec::with_capacity(p * dim);
        for (i, f) in f0.iter().enumerate() {
            let src = (i / 2).min(k - 1) * dim;
            let w = if protect < 0.5 && *f <= 0.0 { protect } else { 1.0 };
            for j in 0..dim {
                phone.push(blended[src + j] * w + raw[src + j] * (1.0 - w));
            }
        }
        let pitch: Vec<i64> = f0.iter().map(|&f| coarse(f)).collect();
        // Only the frames whose sound is kept, and a margin for the
        // decoder's edge, go through the flow and the decoder.
        let hop = models.hop;
        let keep = (self.block + self.crossfade + self.search).div_ceil(hop) + 10;
        let tail = keep.min(p);
        let rnd: Vec<f32> = (0..192 * tail).map(|_| self.gaussian() * 0.66666).collect();
        let outputs = err(models.synth.run(ort::inputs![
            "phone" => err(Tensor::from_array(([1usize, p, dim], phone)))?,
            "phone_lengths" => err(Tensor::from_array(([1usize], vec![p as i64])))?,
            "pitch" => err(Tensor::from_array(([1usize, p], pitch)))?,
            "pitchf" => err(Tensor::from_array(([1usize, p], f0)))?,
            "ds" => err(Tensor::from_array(([1usize], vec![0i64])))?,
            "rnd" => err(Tensor::from_array(([1usize, 192, tail], rnd)))?
        ]))?;
        let (_, audio) = err(output(&outputs, "audio")?.try_extract_tensor::<f32>())?;
        let audio = audio.to_vec();
        stage(3, t3);
        Ok(audio)
    }
}

/// A graph's output by name, an error rather than a panic when missing.
pub(crate) fn output<'a>(outputs: &'a ort::session::SessionOutputs, name: &str) -> Result<&'a ort::value::DynValue> {
    outputs.get(name).ok_or_else(|| anyhow!("il modello non dà '{name}'"))
}

pub(crate) fn decode(row: &[f32]) -> f32 {
    let mut c = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[c] {
            c = i;
        }
    }
    if row[c] <= 0.03 {
        return 0.0;
    }
    let (mut num, mut den) = (0f32, 0f32);
    for (j, v) in row.iter().enumerate().take((c + 5).min(360)).skip(c.saturating_sub(4)) {
        num += v * (20.0 * j as f32 + 1_997.379_4);
        den += v;
    }
    if den <= 0.0 {
        return 0.0;
    }
    let f0 = 10.0 * 2f32.powf(num / den / 1200.0);
    if f0 <= 10.0 { 0.0 } else { f0 }
}

pub(crate) fn coarse(f0: f32) -> i64 {
    let min = 1127.0 * (1.0f32 + 50.0 / 700.0).ln();
    let max = 1127.0 * (1.0f32 + 1100.0 / 700.0).ln();
    let mut mel = 1127.0 * (1.0 + f0 / 700.0).ln();
    if mel > 0.0 {
        mel = (mel - min) * 254.0 / (max - min) + 1.0;
    }
    (mel.round() as i64).clamp(1, 255)
}

/// Converts a file offline (48 kHz mono f32), for testing a model.
pub fn convert_file(pth: &Path, index: Option<&Path>, samples: &[f32], block_ms: u32) -> Result<Vec<f32>> {
    let mut models = Models::load(pth, index, None)?;
    models.use_block(block_ms)?;
    let mut stream = Stream::new(block_ms, models.sr);
    let mut out = Vec::new();
    let mut times = Vec::new();
    for block in samples.chunks_exact(stream.block48) {
        let t = Instant::now();
        out.extend(stream.process(&mut models, block)?);
        times.push(t.elapsed().as_secs_f32() * 1000.0);
    }
    limit_file(&mut out);
    times.sort_by(f32::total_cmp);
    if times.is_empty() {
        bail!("file troppo corto per un blocco da {block_ms} ms");
    }
    let info = format!(
        "blocco {block_ms} ms: mediana {:.1} ms, 90% {:.1} ms, scheda video {}, index {} | hubert {:.1} index {:.1} rmvpe {:.1} synth {:.1} | finestre {} {}\n",
        times[times.len() / 2],
        times[times.len() * 9 / 10],
        models.directml,
        models.index.is_some(),
        STAGES.lock().map(|s| s[0]).unwrap_or(0.0),
        STAGES.lock().map(|s| s[1]).unwrap_or(0.0),
        STAGES.lock().map(|s| s[2]).unwrap_or(0.0),
        STAGES.lock().map(|s| s[3]).unwrap_or(0.0),
        stream.window,
        stream.rmvpe_window
    );
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(data_dir().join("prova.txt"))
        .and_then(|mut f| std::io::Write::write_all(&mut f, info.as_bytes()));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, level: f32) -> Vec<f32> {
        let mut seed = 1u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * level
            })
            .collect()
    }

    /// The live path without devices or models: the microphone, a worker
    /// taking `compute` ms a block, the ring, and a card pulling.
    struct Bench {
        block_ms: u32,
        /// Samples the card takes at once.
        frames: usize,
        /// Extra samples the microphone makes, per million.
        ppm: f64,
        /// Up to this many ms more for each block.
        jitter: usize,
        /// Stalls of the worker: when (ms), how long (ms).
        stalls: Vec<(usize, usize)>,
        /// Speech with pauses, or a tone without any.
        pauses: bool,
    }

    #[derive(Default)]
    struct Played {
        /// When (ms), and for the jumps whether it was silent there.
        gaps: Vec<usize>,
        jumps: Vec<(usize, bool)>,
        /// The ring's low point in each second, in ms.
        lows: Vec<usize>,
        /// The biggest step between two samples in all that is heard.
        steepest: f32,
        most_extra: usize,
    }

    impl Bench {
        fn run(&self, seconds: usize) -> Played {
            let block = self.block_ms as usize * 48;
            let sound: Vec<f32> = (0..144_000)
                .map(|n| {
                    let loud = !self.pauses || n % 72_000 < 57_600;
                    if loud { ((n % 48_000) as f32 * 220.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.3 } else { 0.0 }
                })
                .collect();
            let mut player = Player::default();
            let (mut waiting, mut ring) = (VecDeque::new(), VecDeque::new());
            let mut out = vec![0f32; self.frames];
            let mut due = 0;
            let mut busy: Option<(usize, Vec<f32>)> = None;
            let (mut said, mut owed, mut seed, mut last) = (0usize, 0f64, 7u32, 0f32);
            let mut played = Played::default();
            let mut low = usize::MAX;
            let mut stalls = &self.stalls[..];
            for now in (0..seconds * 1000).step_by(10) {
                owed += 480.0 * (1.0 + self.ppm / 1e6);
                while owed >= 1.0 {
                    waiting.push_back(sound[said % sound.len()]);
                    said += 1;
                    owed -= 1.0;
                }
                while stalls.first().is_some_and(|&(at, long)| at + long <= now) {
                    stalls = &stalls[1..];
                }
                let stalled = stalls.first().is_some_and(|&(at, _)| now >= at);
                while !stalled {
                    if let Some((done, _)) = &busy {
                        if *done > now {
                            break;
                        }
                        let (_, samples) = busy.take().unwrap();
                        push_block(&mut ring, &samples, self.block_ms, player.over_ms(48_000), 48_000);
                    }
                    trim_backlog(&mut waiting, block);
                    if waiting.len() < block {
                        break;
                    }
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let compute = 20 + (seed >> 8) as usize % (self.jitter + 1);
                    busy = Some((now + compute, waiting.drain(..block).collect()));
                }
                low = low.min(ring.len() / 48);
                if now % 1000 == 990 {
                    played.lows.push(std::mem::replace(&mut low, usize::MAX));
                }
                due += 480;
                while due >= self.frames {
                    due -= self.frames;
                    let silent = ring.iter().take(1920).all(|v| *v == 0.0);
                    let was = player.primed;
                    player.play(&mut ring, &mut out, 48_000, self.block_ms);
                    if was && !player.primed {
                        played.gaps.push(now);
                    }
                    if player.jumped == Some(0) {
                        played.jumps.push((now, silent));
                    }
                    for v in &out {
                        played.steepest = played.steepest.max((v - last).abs());
                        last = *v;
                    }
                    played.most_extra = played.most_extra.max(player.extra);
                }
            }
            // The tone alone moves 0.0087 a sample, the ramps add 0.002 each.
            assert!(played.steepest < 0.0135, "a click of {} ({} ms blocks)", played.steepest, self.block_ms);
            played
        }
    }

    #[test]
    fn a_stall_leaves_no_lasting_delay() {
        for block_ms in [80, 100, 160] {
            for long in (150..=450).step_by(50) {
                for at in (10_000..10_160).step_by(30) {
                    let case = format!("{block_ms} ms, stall of {long} at {at}");
                    let bench = Bench { block_ms, frames: 480, ppm: 0.0, jitter: 0, stalls: vec![(at, long)], pauses: true };
                    let played = bench.run(24);
                    // The stall itself is heard, nothing after it.
                    assert!(played.gaps.iter().all(|g| (at..at + long + 200).contains(g)), "{case}: {:?}", played.gaps);
                    assert!(played.jumps.len() <= 1, "{case}: {:?}", played.jumps);
                    assert!(played.jumps.iter().all(|j| j.1), "{case}: jumped while speaking");
                    // Within 6 s the ring is near where it was, but for the
                    // 30 ms a gap may add to the cushion for a while.
                    let most = 70 + played.most_extra / 48;
                    assert!(most <= 100 && played.lows[17..].iter().all(|l| (20..=most).contains(l)), "{case}: {:?}", played.lows);
                }
            }
        }
    }

    #[test]
    fn the_stalls_tried_do_need_the_jump() {
        let bench = Bench { block_ms: 80, frames: 480, ppm: 0.0, jitter: 0, stalls: vec![(10_000, 200)], pauses: true };
        let played = bench.run(24);
        assert_eq!(played.jumps.len(), 1);
        assert!(played.lows[11] > 70, "{:?}", played.lows);
    }

    #[test]
    fn without_a_silence_it_jumps_anyway_and_smoothly() {
        let bench = Bench { block_ms: 160, frames: 480, ppm: 0.0, jitter: 0, stalls: vec![(10_000, 200)], pauses: false };
        let played = bench.run(24);
        assert_eq!(played.jumps.len(), 1);
        assert!(played.lows[18..].iter().all(|l| *l <= 70), "{:?}", played.lows);
        assert!(played.steepest > 0.008);
    }

    #[test]
    fn ordinary_jitter_neither_jumps_nor_breaks() {
        for block_ms in [80, 100, 160] {
            let played = Bench { block_ms, frames: 480, ppm: 0.0, jitter: 25, stalls: Vec::new(), pauses: true }.run(120);
            assert!(played.gaps.is_empty() && played.jumps.is_empty(), "{block_ms}: {:?} {:?}", played.gaps, played.jumps);
        }
    }

    #[test]
    fn clocks_apart_are_followed_without_jumps() {
        for ppm in [-200.0, 200.0] {
            let played = Bench { block_ms: 80, frames: 480, ppm, jitter: 0, stalls: Vec::new(), pauses: true }.run(600);
            assert!(played.gaps.is_empty() && played.jumps.is_empty(), "{ppm}: {:?} {:?}", played.gaps, played.jumps);
            assert!(played.lows[1..].iter().all(|l| (5..=60).contains(l)), "{ppm}: {:?}", played.lows);
        }
    }

    #[test]
    fn repeated_stalls_soon_stop_making_gaps() {
        // Stalls of (ms) every (ms), 20 minutes: the gaps with blocks of 40,
        // 80, 100 and 160 ms. A fixed cushion gave those on the right.
        let cases = [
            (45, 9000, [1, 1, 1, 1]),  // 1, 1, 1, 33
            (90, 13_000, [2, 2, 2, 2]), // 49, 51, 49, 46
            (45, 5000, [1, 1, 1, 1]),  // 1, 1, 1, 30
            (90, 5030, [7, 2, 3, 2]),  // 88, 37, 54, 36
        ];
        std::thread::scope(|scope| {
            for (long, every, most) in cases {
                for (block_ms, most) in [40, 80, 100, 160].into_iter().zip(most) {
                    scope.spawn(move || {
                        let stalls = (1..1_200_000 / every).map(|i| (i * every, long)).collect();
                        let played = Bench { block_ms, frames: 480, ppm: 0.0, jitter: 0, stalls, pauses: true }.run(1200);
                        assert!(played.gaps.len() <= most, "{long} every {every}, {block_ms}: {} {:?}", played.gaps.len(), played.gaps);
                        assert!(played.most_extra <= EXTRA_MS * 48);
                    });
                }
            }
        });
    }

    #[test]
    fn the_extra_cushion_goes_after_a_long_calm() {
        // Two gaps, then nothing: at the end the delay is the usual one.
        let stalls = vec![(20_000, 90), (33_000, 90)];
        let played = Bench { block_ms: 80, frames: 480, ppm: 0.0, jitter: 0, stalls, pauses: true }.run(1200);
        assert!(played.most_extra > 0);
        assert!(played.lows[60..100].iter().all(|l| *l > 60), "{:?}", &played.lows[60..100]);
        assert!(played.lows[1100..].iter().all(|l| *l <= 60), "{:?}", &played.lows[1100..]);
    }

    #[test]
    fn a_card_taking_much_at_once_does_not_break() {
        for frames in [1024, 2048] {
            for block_ms in [80, 100, 160] {
                let played = Bench { block_ms, frames, ppm: 0.0, jitter: 25, stalls: Vec::new(), pauses: true }.run(300);
                assert!(played.gaps.is_empty(), "{frames}, {block_ms}: {:?}", played.gaps);
            }
        }
    }

    #[test]
    fn the_delay_shown_counts_the_extra_cushion() {
        let mut player = Player { publish: true, extra: 50 * 48, size: 480, block_ms: 80, ..Player::default() };
        player.relearn(48_000);
        assert_eq!(ring_ms(), 80);
        // A stall in every other window lowers its low point, not the delay.
        for pull in 0..200 * 8 {
            let fill = if pull % 400 == 100 { 20 * 48 } else { 85 * 48 };
            player.watch(fill, 480, 48_000, 80);
            assert!((80..=85).contains(&ring_ms()) || pull < 799, "{pull}: {}", ring_ms());
        }
    }

    /// 10 ms pulls of a loud steady sound, then what `end` does; the biggest
    /// step heard, and the last pull.
    fn ended(ring_ms: usize, end: impl Fn(&mut Player, &mut VecDeque<f32>, &mut [f32])) -> (f32, [f32; 480], Player) {
        let mut ring: VecDeque<f32> = vec![0.8; ring_ms * 48].into();
        let (mut player, mut out, mut heard) = (Player::default(), [0f32; 480], Vec::new());
        for _ in 0..6 {
            player.play(&mut ring, &mut out, 48_000, 80);
            heard.extend(out);
        }
        for _ in 0..2 {
            end(&mut player, &mut ring, &mut out);
            heard.extend(out);
        }
        (heard.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0f32, f32::max), out, player)
    }

    #[test]
    fn every_end_of_the_sound_fades() {
        // 0.8 over 3 ms: 0.0056 a sample.
        // The ring ends exactly with a pull (two were silent before).
        let (step, out, player) = ended(40, |p, q, out| p.play(q, out, 48_000, 80));
        assert!(step < 0.006 && out == [0.0; 480] && !player.primed, "{step}");
        // Switched off, with sound still in the ring.
        let (step, out, player) = ended(100, |p, _, out| p.silence(out, 48_000));
        assert!(step < 0.006 && out == [0.0; 480] && !player.primed, "{step}");
        // The ring held by the worker: it goes on right after.
        let (step, out, mut player) = ended(100, |p, _, out| p.missed(out, 48_000));
        assert!(step < 0.006 && out == [0.0; 480] && player.primed, "{step}");
        let mut ring: VecDeque<f32> = vec![0.8; 960].into();
        let mut out = [0f32; 480];
        player.play(&mut ring, &mut out, 48_000, 80);
        assert!(out[0] < 0.006 && out[479] == 0.8);
    }

    #[test]
    fn a_ring_held_for_long_is_given_up() {
        let ring = Mutex::new(VecDeque::from([1.0f32]));
        assert!(lock_briefly(&ring).is_some());
        let held = ring.lock().unwrap();
        assert!(lock_briefly(&ring).is_none());
        drop(held);
        assert!(lock_briefly(&ring).is_some());
    }

    #[test]
    fn a_cut_shorter_than_its_fade_does_not_click() {
        let mut ring: VecDeque<f32> = (0..2000).map(|i| (i as f32 * 0.05).sin()).collect();
        let first = ring[0];
        cut_front(&mut ring, 60, 480);
        assert_eq!(ring.len(), 1940);
        assert!((ring[0] - first).abs() < 0.06);
        assert!(ring.iter().zip(ring.iter().skip(1)).all(|(a, b)| (a - b).abs() < 0.06));
    }

    #[test]
    fn stalls_again_and_again_make_jumps_rarer() {
        let stalls = (1..30).map(|i| (i * 8000, 200)).collect();
        let played = Bench { block_ms: 80, frames: 480, ppm: 0.0, jitter: 0, stalls, pauses: true }.run(240);
        assert!((1..=5).contains(&played.jumps.len()), "{:?}", played.jumps);
    }

    #[test]
    fn a_device_opened_again_starts_from_one_block_and_the_cushion() {
        let mut ring: VecDeque<f32> = noise(180 * 48, 0.1).into();
        let mut player = Player::default();
        let mut out = [0f32; 480];
        for _ in 0..3 {
            player.play(&mut ring, &mut out, 48_000, 80);
        }
        assert!(player.primed);
        assert_eq!(ring.len(), 110 * 48 - 480);
        // Only when just opened: after a gap nothing is thrown away.
        player.primed = false;
        ring.extend(noise(80 * 48, 0.1));
        let before = ring.len();
        for _ in 0..3 {
            player.play(&mut ring, &mut out, 48_000, 80);
        }
        assert_eq!(ring.len(), before - 480);
    }

    /// Stereo callbacks of 10 ms through the mix.
    fn mixed(mix: &mut MicMix, left: &[f32], right: &[f32]) -> Vec<f32> {
        let data: Vec<f32> = left.iter().zip(right).flat_map(|(l, r)| [*l, *r]).collect();
        let mut out = Vec::with_capacity(left.len());
        let room = out.capacity();
        for callback in data.chunks(960) {
            mix.process(callback, 2, 48_000, |s| s, &mut out);
        }
        assert_eq!((out.len(), out.capacity()), (left.len(), room));
        out
    }

    #[test]
    fn a_microphone_on_one_side_is_whole_from_the_start() {
        let voice = noise(4800, 0.2);
        for side in 0..2 {
            let silent = vec![0f32; 4800];
            let (l, r) = if side == 0 { (&voice, &silent) } else { (&silent, &voice) };
            assert_eq!(mixed(&mut MicMix::default(), l, r), voice);
        }
    }

    #[test]
    fn the_end_of_a_word_keeps_its_level() {
        // The voice on the left goes down into the noise both sides have,
        // and stays there 5 s; then it speaks again.
        let mut mix = MicMix::default();
        let mut left = noise(96_000, 0.3);
        left.extend(noise(48_000, 1.0).iter().enumerate().map(|(i, v)| v * 0.3 * 10f32.powf(-(i as f32) / 19_200.0)));
        left.extend(noise(240_000, 0.001));
        left.extend(noise(48_000, 0.3));
        let right: Vec<f32> = noise(left.len(), 0.001).into_iter().rev().collect();
        assert_eq!(mixed(&mut mix, &left, &right), left);
    }

    #[test]
    fn the_unused_side_stays_out_in_a_long_pause() {
        // A minute of the room's noise, on the unused side as loud or louder.
        for level in [0.004, 0.01] {
            let mut left = noise(96_000, 0.3);
            left.extend(noise(60 * 48_000, 0.004));
            left.extend(noise(48_000, 0.3));
            let right: Vec<f32> = noise(left.len(), level).into_iter().rev().collect();
            assert_eq!(mixed(&mut MicMix::default(), &left, &right), left, "{level}");
        }
    }

    #[test]
    fn a_true_stereo_microphone_is_averaged_and_changes_are_ramped() {
        let mut mix = MicMix::default();
        let level = vec![0.2f32; 96_000];
        assert!(mixed(&mut mix, &level, &level).iter().all(|v| (v - 0.2).abs() < 1e-6));
        // The right side is unplugged: left out, without a step.
        let out = mixed(&mut mix, &vec![0.2; 480_000], &vec![0.0; 480_000]);
        assert!((out[479_999] - 0.2).abs() < 1e-6);
        assert!(out.windows(2).all(|w| (w[1] - w[0]).abs() < 0.001));
        // Between the two thresholds nothing changes: 17 dB under is still
        // out, 10 dB under comes back.
        mixed(&mut mix, &level, &vec![0.028; 96_000]);
        assert!(!mix.used[1]);
        mixed(&mut mix, &level, &vec![0.063; 96_000]);
        assert!(mix.used[1]);
        mixed(&mut mix, &level, &vec![0.028; 96_000]);
        assert!(mix.used[1]);
    }

    /// What reaches the conversion when the voice is on, off, on: 0.1 is said
    /// while on, 0.9 while off. `worker`: whether it looks at the ring at a
    /// callback, `held`: whether it holds the ring just then.
    /// `age`: how many callbacks old the sound is, as the device tells.
    fn heard(rate: u32, age: Option<usize>, worker: impl Fn(usize) -> bool, held: impl Fn(usize) -> bool) -> (Vec<f32>, usize) {
        let mut capture = Capture::new(rate as usize);
        let mut intake = Intake::new();
        let (mut ring, mark) = (VecDeque::new(), AtomicUsize::new(0));
        let (mut converted, mut afresh) = (Vec::new(), 0);
        for i in 0..90 {
            let on = !(30..60).contains(&i);
            // After the click still comes sound from before it.
            let level = if on && !(60..60 + age.unwrap_or(5)).contains(&i) { 0.1f32 } else { 0.9 };
            capture.take(&vec![level; rate as usize / 100], 1, on, age.map(|a| a * rate as usize / 100), |s| s);
            if !held(i) {
                capture.pass(&mut ring, &mark, rate as usize);
            }
            if worker(i) {
                let chunk: Vec<f32> = ring.drain(..).collect();
                afresh += usize::from(intake.take(&chunk, mark.swap(0, Ordering::Relaxed), rate));
                if !on {
                    afresh += usize::from(intake.rest());
                }
                converted.extend(intake.acc.drain(..));
            }
        }
        (converted, afresh)
    }

    #[test]
    fn what_is_said_while_off_never_reaches_the_conversion() {
        for (rate, age) in [(48_000, Some(1)), (44_100, Some(1)), (48_000, Some(12)), (44_100, None)] {
            for (name, (out, afresh)) in [
                ("always", heard(rate, age, |_| true, |_| false)),
                ("ring held at the click", heard(rate, age, |_| true, |i| (55..63).contains(&i))),
                // Too busy to see it off at all.
                ("worker stalled", heard(rate, age, |i| !(25..65).contains(&i), |_| false)),
                ("both", heard(rate, age, |i| !(25..65).contains(&i), |i| (28..63).contains(&i))),
            ] {
                assert!(out.iter().all(|v| *v < 0.12), "{rate}, {age:?}, {name}");
                assert_eq!(afresh, 1, "{rate}, {age:?}, {name}");
                // All that was said after switching on is there.
                let after = (30 - age.unwrap_or(5)) * 480 - 40;
                assert!(out.len() >= after && out[out.len() - after..].iter().all(|v| *v > 0.09), "{rate}, {age:?}, {name}");
            }
        }
    }

    #[test]
    fn a_wrong_capture_time_is_not_believed() {
        // Shorter than the sound itself, too long, or none: 50 ms.
        for (age, late) in [(Some(0), 2400), (Some(48_000), 2400), (None, 2400), (Some(960), 960)] {
            let mut capture = Capture::new(48_000);
            capture.take(&[0.0; 480], 1, false, None, |s: f32| s);
            for _ in 0..10 {
                capture.take(&[0.0; 480], 1, true, age, |s: f32| s);
            }
            assert_eq!(capture.off, 480 + late, "{age:?}");
        }
    }

    #[test]
    fn an_overflowing_ring_still_knows_what_was_said_while_off() {
        let mut capture = Capture::new(1000);
        let (mut ring, mark) = (VecDeque::new(), AtomicUsize::new(0));
        for (level, on, count) in [(0.9f32, false, 80), (0.9, true, 1), (0.1, true, 50)] {
            for _ in 0..count {
                capture.take(&[level; 10], 1, on, Some(10), |s| s);
                capture.pass(&mut ring, &mark, 1000);
            }
        }
        assert_eq!((ring.len(), mark.load(Ordering::Relaxed)), (1000, 500));
        assert!(ring.iter().skip(500).all(|v| *v == 0.1));
    }

    #[test]
    fn off_is_silence_and_forgets_the_voice() {
        let mut ring: VecDeque<f32> = noise(9600, 0.5).into();
        let mut player = Player::default();
        let mut out = [0.5f32; 480];
        for _ in 0..4 {
            player.play(&mut ring, &mut out, 48_000, 80);
        }
        assert!(player.primed);
        player.silence(&mut out, 48_000);
        assert!(!player.primed && out[144..].iter().all(|v| *v == 0.0));
        player.silence(&mut out, 48_000);
        assert!(out.iter().all(|v| *v == 0.0));
        let mut stream = Stream::new(80, 40_000);
        for kept in [&mut stream.hist48, &mut stream.hist16, &mut stream.f0_cache, &mut stream.sola] {
            kept.fill(0.9);
        }
        stream.gain = 1.0;
        stream.to48.process(&[0.9; 400]);
        stream.reset();
        for kept in [&stream.hist48, &stream.hist16, &stream.f0_cache, &stream.sola] {
            assert!(kept.iter().all(|v| *v == 0.0));
        }
        assert_eq!(stream.gain, 0.0);
        assert!(stream.to48.process(&[0.0; 400]).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn what_is_kept_from_the_warm_up_adds_no_delay() {
        // 90 ms said during the warm-up, then steady: the ring's low point
        // is the cushion, as without it.
        let mut waiting: VecDeque<f32> = noise(90 * 48, 0.1).into();
        keep_newest(&mut waiting, 80 * 48);
        let (mut ring, mut player, mut out) = (VecDeque::new(), Player::default(), [0f32; 480]);
        let mut low = usize::MAX;
        for tick in 0..400 {
            if waiting.len() >= 80 * 48 {
                push_block(&mut ring, &waiting.drain(..80 * 48).collect::<Vec<_>>(), 80, 0, 48_000);
            }
            if tick > 20 {
                low = low.min(ring.len() / 48);
            }
            player.play(&mut ring, &mut out, 48_000, 80);
            waiting.extend([0.1; 480]);
        }
        assert!(player.primed && low <= CUSHION_MS + 10, "{low}");
    }

    #[test]
    fn windows_of_each_block_length() {
        let shape = |ms| {
            let s = Stream::new(ms, 40_000);
            (s.window, s.rmvpe_window, s.rmvpe_tail, s.algorithmic_ms)
        };
        assert_eq!(shape(40), (6160, 10080, 4960, 70));
        assert_eq!(shape(80), (8720, 10080, 4960, 125));
        assert_eq!(shape(160), (13520, 15200, 4960, 225));
        // As much sound before the block as 160 has.
        assert_eq!(shape(100), (12240, 15200, 4960, 152));
    }

    #[test]
    fn sessions_are_kept_only_where_they_fit() {
        // (same voice, sessions on the card, card wanted)
        assert_eq!(keep(true, true, true), Keep::All);
        assert_eq!(keep(false, true, true), Keep::Base);
        assert_eq!(keep(false, false, false), Keep::Base);
        // The card stopped: not even the same voice keeps its sessions.
        assert_eq!(keep(true, true, false), Keep::Nothing);
        assert_eq!(keep(false, true, false), Keep::Nothing);
        // On the processor after a failure: a new index doesn't try the card
        // again, another voice does.
        assert_eq!(keep(true, false, true), Keep::All);
        assert_eq!(keep(false, false, true), Keep::Nothing);
    }

    #[test]
    fn retrying_the_card_forgets_the_failure_once() {
        let before = MODEL_GEN.load(Ordering::SeqCst);
        retry_gpu();
        assert_eq!(MODEL_GEN.load(Ordering::SeqCst), before);
        *GPU_BROKEN.lock().unwrap() = Some("ferma".into());
        set_gpu_error(Some("ferma".into()));
        assert_eq!(gpu_error().as_deref(), Some("ferma"));
        retry_gpu();
        retry_gpu();
        assert_eq!(MODEL_GEN.load(Ordering::SeqCst), before + 1);
        assert_eq!(gpu_error(), None);
        assert!(GPU_BROKEN.lock().unwrap().is_none());
        assert!(LOAD_AFRESH.swap(false, Ordering::SeqCst));
    }

    #[test]
    fn a_loud_voice_through_the_equalizer_is_limited_not_cut() {
        set_eq(true, vec![(100.0, 12.0, 0.7), (1000.0, 12.0, 1.0), (8000.0, 12.0, 0.7)]);
        let mut equalizer = Equalizer::default();
        let mut limiter = limiter::Limiter::new(RATE);
        let mut samples = noise(48_000, 1.5);
        samples[100] = f32::NAN;
        samples[200] = f32::INFINITY;
        finish(&mut equalizer, &mut limiter, &mut samples);
        set_eq(false, Vec::new());
        assert!(samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(samples[47_000..].iter().any(|v| v.abs() > 0.1));
    }

    #[test]
    fn a_limited_file_keeps_its_length_and_timing() {
        let quiet = noise(5000, 0.5);
        let mut out = quiet.clone();
        limit_file(&mut out);
        assert_eq!(out, quiet);
        let mut empty = Vec::new();
        limit_file(&mut empty);
        assert!(empty.is_empty());
    }

    #[test]
    fn loudness_off_changes_nothing_and_turning_it_off_does_not_jump() {
        // 40 kHz voice, 48 kHz microphone, blocks of 80 ms.
        let mut follow = Follow::new(40_000);
        let voice = vec![0.2f32; 3200];
        let mut out = voice.clone();
        follow.apply(0.0, &noise(3840, 0.1), &mut out);
        assert_eq!(out, voice);
        let mut played = Vec::new();
        for (level, amount) in [(0.2, 1.0); 40].into_iter().chain([(0.02, 1.0); 5]).chain([(0.02, 0.0); 3]) {
            let mut out = voice.clone();
            follow.apply(amount, &noise(3840, level), &mut out);
            played.extend(out);
        }
        // Softer with the microphone, back to the voice itself after.
        assert!(played[44 * 3200] < 0.1);
        assert_eq!(played[46 * 3200..], [voice.clone(), voice].concat());
        assert!(played.windows(2).all(|w| (w[1] - w[0]).abs() < 0.002));
    }
}
