//! Training a voice, from a folder of recordings to a .pth and its .index
//! in the voices folder:
//!
//! 1. the recordings are cut and measured here ([crate::dati]): pieces at
//!    the model's rate, HuBERT's features and the pitch;
//! 2. the .index is built here ([crate::indice]), no Python needed;
//! 3. the model is trained by PyTorch on the graphics card, starting from
//!    RVC's pre-trained models, in a Python environment this module
//!    installs once with uv; the script is inside the exe.
//!
//! Everything a job does goes to a status the window shows and to
//! registro.txt in the training folder.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
#[allow(unused_imports)]
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

use crate::{dati, engine, indice};

#[path = "addestra_beatrice.rs"]
mod beatrice;

/// The training script and what it needs, written beside Python each run.
const SCRIPTS: [(&str, &str); 12] = [
    ("train.py", include_str!("../addestramento/train.py")),
    ("mel.py", include_str!("../addestramento/mel.py")),
    ("models.py", include_str!("../addestramento/models.py")),
    ("modules.py", include_str!("../addestramento/modules.py")),
    ("attentions.py", include_str!("../addestramento/attentions.py")),
    ("commons.py", include_str!("../addestramento/commons.py")),
    ("transforms.py", include_str!("../addestramento/transforms.py")),
    ("configs/v1/32k.json", include_str!("../addestramento/configs/v1/32k.json")),
    ("configs/v1/40k.json", include_str!("../addestramento/configs/v1/40k.json")),
    ("configs/v1/48k.json", include_str!("../addestramento/configs/v1/48k.json")),
    ("configs/v2/32k.json", include_str!("../addestramento/configs/v2/32k.json")),
    ("configs/v2/48k.json", include_str!("../addestramento/configs/v2/48k.json")),
];

/// A fixed uv, so a new release can't change how the environment is built.
const UV_URL: &str = "https://github.com/astral-sh/uv/releases/download/0.9.17/uv-x86_64-pc-windows-msvc.zip";
const PRETRAINED: &str = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main";

#[derive(Clone, Debug)]
pub struct Job {
    pub name: String,
    pub dataset: PathBuf,
    pub version_two: bool,
    pub sr: u32,
    pub epochs: u32,
    pub batch: u32,
    pub save_every: u32,
    /// Train the model too; otherwise only the data and the index.
    pub train: bool,
    /// Start from RVC's pre-trained models even if this voice has a
    /// checkpoint to go on from.
    pub fresh: bool,
    /// How much of the PC it takes: 0 all, 1 balanced, 2 light.
    pub mode: u8,
    /// The pre-trained model it starts from, an index in BASES.
    pub base: usize,
    /// Stop by itself once the voice stops improving.
    pub auto_stop: bool,
    /// Train a Beatrice voice instead of an RVC one.
    pub beatrice: bool,
    /// Beatrice's training steps.
    pub steps: u32,
}

/// The pre-trained models a voice can start from: the name shown, what it
/// is, the folder in the mirror, the generator's and the discriminator's
/// file (with {sr} for 32/40/48) and the rates it exists for. All RVC v2
/// with pitch, the same network: only the starting weights change.
pub const BASES: [(&str, &str, &str, &str, &str, &[u32]); 5] = [
    ("RVC ufficiale", "I modelli di partenza originali di RVC (2023): leggeri da scaricare (220 MB), i più collaudati.", "", "f0G{sr}k.pth", "f0D{sr}k.pth", &[32000, 40000, 48000]),
    ("TITAN", "Di blaise-tk, addestrato su molte ore di voce pulita: voce naturale, consigliato per il parlato.", "TITAN", "G-f0{sr}k-TITAN-Medium.pth", "D-f0{sr}k-TITAN-Medium.pth", &[32000, 40000, 48000]),
    ("Ov2 Super", "Di ORVC: il più veloce a imparare nelle nostre prove (in 10-20 epoche arriva dove RVC ufficiale arriva in 20-40), adatto anche a pochi minuti di voce. Non esiste a 48 kHz.", "Ov2", "f0Ov2Super{sr}kG.pth", "f0Ov2Super{sr}kD.pth", &[32000, 40000]),
    ("Snowie V3.1", "Di MUSTAR: multilingue, buono per voci di lingue diverse dall'inglese e per il canto leggero.", "Snowie", "G_SnowieV3.1_{sr}k.pth", "D_SnowieV3.1_{sr}k.pth", &[32000, 40000, 48000]),
    ("KLM 4.3", "Di SeoulStreamingStation: pensato per il canto, voce chiara anche sulle note alte.", "KLM", "G_KLM43_X3_{sr}k.pth", "D_KLM43_X3_{sr}k.pth", &[32000, 40000, 48000]),
];

const MIRROR: &str = "https://huggingface.co/Politrees/RVC_resources/resolve/main/pretrained/v2";

/// Whether a base exists for this version and rate.
pub fn base_available(base: usize, version_two: bool, sr: u32) -> bool {
    base == 0 || (version_two && BASES.get(base).is_some_and(|b| b.5.contains(&sr)))
}

/// A first, rough guess of the epochs a voice needs, from the minutes of
/// voice: the real one comes during the training, from how it improves on
/// the pieces kept apart.
pub fn epochs_guess(minutes: f64, base: usize) -> u32 {
    let e = 120.0 * minutes.max(0.5).powf(0.25) * if base == 0 { 1.0 } else { 0.7 };
    ((e / 10.0).round() * 10.0).clamp(60.0, 600.0) as u32
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub busy: bool,
    /// What it's doing, in a few words.
    pub what: String,
    pub progress: Option<f32>,
    pub detail: String,
    pub log: VecDeque<String>,
    /// Goes up each time a job ends.
    pub finished: u64,
    pub failed: bool,
    /// The voice a job made or updated, as a file name in voci.
    pub voice: Option<String>,
    /// The training is paused.
    pub paused: bool,
    /// The epochs it estimates the voice needs, and at which epoch it said so.
    pub estimate: Option<(u32, u32)>,
    /// The epoch that came closest on the pieces kept apart.
    pub best: Option<u32>,
}

fn status() -> &'static Mutex<Status> {
    static S: OnceLock<Mutex<Status>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(Status::default()))
}

static STOP: AtomicBool = AtomicBool::new(false);

/// The mode and the pause asked for, kept here too so that what is chosen
/// before Python starts reaches it when it starts.
static MODE: AtomicU8 = AtomicU8::new(1);
static PAUSE_ASKED: AtomicBool = AtomicBool::new(false);

/// The experiment the training runs in, for the mode and the pause.
static RUNNING: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The error of a job the user stopped: not a failure.
#[derive(Debug)]
pub struct Fermato;

impl std::fmt::Display for Fermato {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("fermato")
    }
}

impl std::error::Error for Fermato {}

fn is_stop(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<Fermato>())
}

/// A program that ended badly, with its exit status.
#[derive(Debug)]
struct Exit {
    label: String,
    status: std::process::ExitStatus,
}

impl std::fmt::Display for Exit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} è uscito con {}", self.label, self.status)
    }
}

impl std::error::Error for Exit {}

/// Changes how much of the PC the training takes (the running one reads
/// it within a couple of seconds, one about to start takes it at start).
pub fn set_mode(mode: u8) {
    let mode = mode.min(2);
    MODE.store(mode, Ordering::SeqCst);
    if let Ok(r) = RUNNING.lock()
        && let Some(exp) = r.as_ref()
    {
        let _ = std::fs::write(exp.join("MODO"), mode.to_string());
    }
}

/// Pauses the training (the card's memory it keeps) or lets it go on; asked
/// before Python starts, it starts paused. The user's choice: a pause the
/// memory guard made becomes theirs, or ends.
pub fn pause(on: bool) {
    if GUARD_PAUSED.swap(false, Ordering::SeqCst) {
        set_guard_text(None);
    }
    set_pause(on);
}

fn set_pause(on: bool) {
    PAUSE_ASKED.store(on, Ordering::SeqCst);
    with(|s| s.paused = on);
    if let Ok(r) = RUNNING.lock()
        && let Some(exp) = r.as_ref()
    {
        let file = exp.join("PAUSA");
        if on {
            let _ = std::fs::write(file, b"");
        } else {
            let _ = std::fs::remove_file(file);
        }
    }
}

/// Hands the mode and the pause asked for to the training about to start
/// in `exp`, and marks it as the running one.
fn hand_controls(exp: &Path) -> Result<()> {
    let mut r = RUNNING.lock().map_err(|_| anyhow!("stato dell'addestramento non leggibile"))?;
    std::fs::write(exp.join("MODO"), MODE.load(Ordering::SeqCst).min(2).to_string())?;
    if PAUSE_ASKED.load(Ordering::SeqCst) {
        std::fs::write(exp.join("PAUSA"), b"")?;
    } else {
        let _ = std::fs::remove_file(exp.join("PAUSA"));
    }
    *r = Some(exp.to_path_buf());
    Ok(())
}

fn clear_running() {
    if let Ok(mut r) = RUNNING.lock() {
        *r = None;
    }
}

/// The memory guard's words while it has paused or stopped the training,
/// and whether the pause is its own (one the user chose it never ends).
static GUARD_TEXT: Mutex<Option<String>> = Mutex::new(None);
static GUARD_PAUSED: AtomicBool = AtomicBool::new(false);

/// Why the training was paused or stopped on its own, for the window.
pub fn gpu_guard() -> Option<String> {
    GUARD_TEXT.lock().ok().and_then(|t| t.clone())
}

fn set_guard_text(text: Option<String>) {
    if let Ok(mut t) = GUARD_TEXT.lock() {
        *t = text;
    }
}

/// A short command's exit and output, or None if it doesn't start or
/// takes longer than `limit` (then it's killed): nvidia-smi can hang with
/// the card's driver, and nothing here may wait on it for ever.
fn quick_output(cmd: &mut Command, limit: Duration) -> Option<(std::process::ExitStatus, Vec<u8>)> {
    hidden(cmd);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = cmd.spawn().ok()?;
    let mut out = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = out.read_to_end(&mut bytes);
        bytes
    });
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some((status, reader.join().unwrap_or_default())),
            Ok(None) if started.elapsed() < limit => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// nvidia-smi's first line (the first card, the one PyTorch uses: its
/// Python gets CUDA_DEVICE_ORDER=PCI_BUS_ID, nvidia-smi's own order).
fn nvidia_smi(args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args(args);
    let (status, out) = quick_output(&mut cmd, Duration::from_secs(5))?;
    if !status.success() {
        return None;
    }
    String::from_utf8_lossy(&out).lines().next().map(str::to_owned)
}

/// The card's memory used and in all, in MB.
fn card_memory() -> Option<(f64, f64)> {
    let line = nvidia_smi(&["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])?;
    let (used, total) = line.split_once(',')?;
    let (used, total) = (used.trim().parse::<f64>().ok()?, total.trim().parse::<f64>().ok()?);
    (total > 0.0).then_some((used, total))
}

/// Watches the card's memory while a training runs: the card has crashed
/// before with its memory full. Ends (and joins) when dropped.
struct MemoryWatch {
    done: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl MemoryWatch {
    fn start() -> Self {
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let thread = {
            let done = done.clone();
            std::thread::spawn(move || watch_memory(&done))
        };
        Self { done, thread: Some(thread) }
    }
}

impl Drop for MemoryWatch {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        // Its pause ends with the training; a stop of its own stays said
        // till the next job.
        if GUARD_PAUSED.swap(false, Ordering::SeqCst) {
            set_guard_text(None);
        }
    }
}

/// Every 3 s: at 92% (or CV_LIMITE_MEMORIA_MB) twice in a row it pauses
/// the training, still there a minute later it stops it with a save; under
/// 80% (or that limit less 12% of the card) for 10 s its own pause ends.
/// A pause the user chose is only told about, never turned into a stop.
fn watch_memory(done: &AtomicBool) {
    let limit_mb = std::env::var("CV_LIMITE_MEMORIA_MB").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v > 0.0);
    let gb = |mb: f64| mb / 1024.0;
    let mut failures = 0;
    let mut worked = false;
    let mut told = false;
    let mut high_polls = 0;
    let mut high_since: Option<Instant> = None;
    let mut low_since: Option<Instant> = None;
    let mut stopped_it = false;
    while !done.load(Ordering::SeqCst) {
        match card_memory() {
            // No NVIDIA card, or nvidia-smi not working: nothing to watch.
            None => {
                failures += 1;
                if failures >= 3 && !worked {
                    return;
                }
                // It worked before: the card is there, so it goes on trying.
                if failures == 3 {
                    log("Non riesco più a leggere la memoria della scheda video (nvidia-smi): riprovo.");
                }
            }
            Some((used, total)) => {
                if failures >= 3 {
                    log("Di nuovo leggo la memoria della scheda video.");
                }
                failures = 0;
                worked = true;
                let high = limit_mb.unwrap_or(total * 0.92);
                let low = limit_mb.map_or(total * 0.80, |l| l * 0.87);
                let now = format!("{:.1} di {:.0} GB", gb(used), gb(total));
                if used >= high {
                    high_polls += 1;
                    low_since = None;
                    if high_polls >= 2
                        && !stopped_it
                        && !STOP.load(Ordering::SeqCst)
                        && PAUSE_ASKED.load(Ordering::SeqCst)
                        && !GUARD_PAUSED.load(Ordering::SeqCst)
                    {
                        // The user's pause: maybe just to free the card for
                        // something else. Said once, never stopped.
                        high_since = None;
                        if !told {
                            told = true;
                            log(format!(
                                "Memoria della scheda video quasi piena ({now}) con l'addestramento in pausa: se la scheda si blocca, ferma l'addestramento (salva dove è arrivato)."
                            ));
                        }
                    } else if high_polls >= 2 && !stopped_it && !STOP.load(Ordering::SeqCst) {
                        match high_since {
                            None => {
                                high_since = Some(Instant::now());
                                if GUARD_PAUSED.load(Ordering::SeqCst) {
                                    // Already paused by this guard: a new
                                    // high after a dip only restarts the minute.
                                } else {
                                    GUARD_PAUSED.store(true, Ordering::SeqCst);
                                    set_pause(true);
                                    log(format!(
                                        "Memoria della scheda video quasi piena ({now}): metto in pausa l'addestramento perché la scheda non si blocchi; riparte da solo quando si libera."
                                    ));
                                    set_guard_text(Some(format!(
                                        "Messo in pausa da solo: la memoria della scheda video era quasi piena ({now}). Riparte quando si libera."
                                    )));
                                }
                            }
                            Some(since) if since.elapsed() >= Duration::from_secs(60) => {
                                stopped_it = true;
                                GUARD_PAUSED.store(false, Ordering::SeqCst);
                                log(format!(
                                    "La memoria della scheda video resta quasi piena ({now}) da più di un minuto: fermo l'addestramento salvando dove è arrivato."
                                ));
                                set_guard_text(Some(format!(
                                    "Fermato da solo: la memoria della scheda video restava quasi piena ({now}). Il lavoro è salvato: chiudi i programmi che usano la scheda e riparti, riprende da dove era."
                                )));
                                stop();
                            }
                            Some(_) => {}
                        }
                    }
                } else {
                    high_polls = 0;
                    high_since = None;
                    told = false;
                    if used < low {
                        let since = *low_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= Duration::from_secs(10)
                            && GUARD_PAUSED.swap(false, Ordering::SeqCst)
                            && !STOP.load(Ordering::SeqCst)
                        {
                            set_pause(false);
                            set_guard_text(None);
                            log(format!("Memoria della scheda video di nuovo libera ({now}): riprendo l'addestramento."));
                        }
                    } else {
                        low_since = None;
                    }
                }
            }
        }
        // 3 s, in short sleeps so it ends with the training.
        for _ in 0..12 {
            if done.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
}

/// A child process that is killed if left running (an error, a panic),
/// and that, for a training, takes the running mark with it.
struct Guard {
    child: Child,
    running: bool,
}

impl std::ops::Deref for Guard {
    type Target = Child;
    fn deref(&self) -> &Child {
        &self.child
    }
}

impl std::ops::DerefMut for Guard {
    fn deref_mut(&mut self) -> &mut Child {
        &mut self.child
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            kill_tree(&mut self.child);
        }
        if self.running {
            clear_running();
        }
    }
}

/// Ends a child and what it started (uv's builds, Python's workers): kill()
/// alone leaves the grandchildren running till the app closes.
fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/F", "/T", "/PID", &child.id().to_string()]);
        let _ = quick_output(&mut cmd, Duration::from_secs(10));
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Starts a program that closes with the app (on Windows, through a job
/// object; its own children go with it).
fn spawn(cmd: &mut Command) -> std::io::Result<Child> {
    let child = cmd.spawn()?;
    #[cfg(windows)]
    close_with_app(&child);
    Ok(child)
}

#[cfg(windows)]
fn close_with_app(child: &Child) {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct BasicLimits {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    struct IoCounters {
        counts: [u64; 6],
    }
    #[repr(C)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, length: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    }
    const EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const KILL_ON_JOB_CLOSE: u32 = 0x2000;

    // One job for the app's life: Windows closes its handle when the app
    // ends, however it ends, and that kills what is in it.
    static JOB: OnceLock<usize> = OnceLock::new();
    let job = *JOB.get_or_init(|| {
        // SAFETY: plain Win32 calls with a zeroed struct of the documented layout.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return 0;
            }
            let mut info: ExtendedLimits = std::mem::zeroed();
            info.basic.limit_flags = KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                EXTENDED_LIMIT_INFORMATION,
                (&raw const info).cast(),
                std::mem::size_of::<ExtendedLimits>() as u32,
            );
            if ok == 0 { 0 } else { job as usize }
        }
    });
    if job != 0 {
        // SAFETY: the job handle lives as long as the app, the process
        // handle as long as `child`.
        unsafe {
            AssignProcessToJobObject(job as *mut c_void, child.as_raw_handle());
        }
    }
}

/// The state for the window, with only the newest log lines (it shows
/// fewer than 40): it's read four times a second.
pub fn snapshot() -> Status {
    status()
        .lock()
        .map(|s| {
            let skip = s.log.len().saturating_sub(40);
            Status { log: s.log.iter().skip(skip).cloned().collect(), ..s.clone_without_log() }
        })
        .unwrap_or_default()
}

impl Status {
    fn clone_without_log(&self) -> Status {
        Status {
            busy: self.busy,
            what: self.what.clone(),
            progress: self.progress,
            detail: self.detail.clone(),
            log: VecDeque::new(),
            finished: self.finished,
            failed: self.failed,
            voice: self.voice.clone(),
            paused: self.paused,
            estimate: self.estimate,
            best: self.best,
        }
    }
}

/// The window's state as the README's frames need it.
#[cfg(test)]
pub fn pose(f: impl FnOnce(&mut Status)) {
    with(f);
}

fn with(f: impl FnOnce(&mut Status)) {
    if let Ok(mut s) = status().lock() {
        f(&mut s);
    }
}

/// registro.txt, kept open; past 5 MB it becomes registro-vecchio.txt
/// (the one before goes) and a new one starts.
fn log_file(line: &str) {
    static FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
    const MAX: u64 = 5 * 1024 * 1024;
    let Ok(mut file) = FILE.lock() else { return };
    let path = root().join("registro.txt");
    if file.as_ref().and_then(|f| f.metadata().ok()).is_some_and(|m| m.len() > MAX) {
        *file = None;
        let _ = std::fs::rename(&path, root().join("registro-vecchio.txt"));
    }
    if file.is_none() {
        let _ = std::fs::create_dir_all(root());
        *file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok();
        // Also an old file left from before, too big already.
        if file.as_ref().and_then(|f| f.metadata().ok()).is_some_and(|m| m.len() > MAX) {
            *file = None;
            let _ = std::fs::rename(&path, root().join("registro-vecchio.txt"));
            *file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok();
        }
    }
    if let Some(f) = file.as_mut() {
        let _ = writeln!(f, "{line}");
    }
}

pub fn log(line: impl Into<String>) {
    let line = line.into();
    log_file(&line);
    with(|s| {
        s.log.push_back(line);
        while s.log.len() > 300 {
            s.log.pop_front();
        }
    });
}

fn phase(what: &str, progress: Option<f32>, detail: impl Into<String>) {
    let detail = detail.into();
    with(|s| {
        s.what = what.to_owned();
        s.progress = progress;
        s.detail = detail;
    });
}

/// The training folder: Python, the pre-trained models, each voice's data.
pub fn root() -> PathBuf {
    engine::data_dir().join("addestramento")
}

fn python() -> PathBuf {
    let env = root().join("python");
    if cfg!(windows) { env.join("Scripts").join("python.exe") } else { env.join("bin").join("python") }
}

/// Python and PyTorch are installed.
pub fn env_ready() -> bool {
    root().join("pronto.txt").exists() && python().exists()
}

/// What the environment has, as the setup found it.
pub fn env_info() -> String {
    std::fs::read_to_string(root().join("pronto.txt")).unwrap_or_default().trim().to_owned()
}

pub fn experiment(name: &str) -> PathBuf {
    root().join("esperimenti").join(safe(name))
}

/// A name fit for a file: letters, digits, - and _.
pub fn safe(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if s.is_empty() { "voce".to_owned() } else { s }
}

/// The graphics card PyTorch will use, and its memory in MB.
pub fn nvidia() -> Option<(String, u32)> {
    let line = nvidia_smi(&["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])?;
    let (name, memory) = line.rsplit_once(',')?;
    Some((name.trim().to_owned(), memory.trim().parse().unwrap_or(0)))
}

/// The batch that fits the card: what RVC users run on that memory.
pub fn batch_for(memory_mb: u32) -> u32 {
    match memory_mb {
        m if m >= 20_000 => 16,
        m if m >= 14_000 => 12,
        m if m >= 10_000 => 8,
        m if m >= 7_000 => 6,
        _ => 4,
    }
}

/// The card's CUDA compute capability, as 8.9.
fn compute_capability() -> Option<f32> {
    nvidia_smi(&["--query-gpu=compute_cap", "--format=csv,noheader"])?.trim().parse().ok()
}

fn hidden(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

fn begin(what: &str) -> bool {
    let mut started = false;
    with(|s| {
        if !s.busy {
            s.busy = true;
            s.failed = false;
            s.what = what.to_owned();
            s.progress = None;
            s.detail.clear();
            // Nothing of the job before: its voice is not this one's.
            s.voice = None;
            s.estimate = None;
            s.best = None;
            s.paused = false;
            started = true;
        }
    });
    if started {
        STOP.store(false, Ordering::SeqCst);
        PAUSE_ASKED.store(false, Ordering::SeqCst);
        GUARD_PAUSED.store(false, Ordering::SeqCst);
        set_guard_text(None);
    }
    started
}

fn end(result: Result<()>) {
    // Stopped by the user: not a failure, whatever the stop broke on the way.
    let stop = result.as_ref().is_err_and(|e| is_stop(e) || STOP.load(Ordering::SeqCst));
    match &result {
        Ok(()) => log("Fatto."),
        Err(_) if stop => log("Fermato."),
        Err(e) => log(format!("Errore: {e:#}")),
    }
    with(|s| {
        s.busy = false;
        s.failed = result.is_err() && !stop;
        s.finished += 1;
        if stop {
            s.what = "Fermato".to_owned();
            s.progress = None;
            s.detail.clear();
        } else if let Err(e) = &result {
            s.what = "Non è andato a buon fine".to_owned();
            s.detail = format!("{e:#}");
        } else {
            s.what = "Finito".to_owned();
            s.progress = Some(1.0);
        }
    });
}

/// Installs Python and PyTorch, on its own thread; false if busy.
pub fn beatrice_ready() -> bool {
    beatrice::ready()
}

pub fn beatrice_info() -> String {
    beatrice::info()
}

/// Prepares Beatrice here, to its end (for the command line).
pub fn setup_beatrice_now() -> Result<()> {
    if !begin("Preparo Beatrice") {
        bail!("già occupato");
    }
    let result = beatrice::setup();
    let copy = result.as_ref().map(|_| ()).map_err(|e| anyhow!("{e:#}"));
    end(result);
    copy
}

pub fn start_setup_beatrice() -> bool {
    if !begin("Preparo Beatrice") {
        return false;
    }
    std::thread::spawn(|| end(beatrice::setup()));
    true
}

pub fn start_setup() -> bool {
    if !begin("Preparo l'ambiente") {
        return false;
    }
    std::thread::spawn(|| end(setup()));
    true
}

/// Starts a job on its own thread; false if one is running.
pub fn start(job: Job) -> bool {
    if !begin("Preparo gli audio") {
        return false;
    }
    MODE.store(job.mode.min(2), Ordering::SeqCst);
    std::thread::spawn(move || end(run(&job)));
    true
}

/// Asks the job to stop: the training saves where it is first.
pub fn stop() {
    STOP.store(true, Ordering::SeqCst);
    log("Fermo richiesto…");
}

/// Runs one to its end here (for the command line).
pub fn run_now(job: Option<Job>) -> Result<()> {
    if !begin("…") {
        bail!("già occupato");
    }
    if let Some(job) = &job {
        MODE.store(job.mode.min(2), Ordering::SeqCst);
    }
    let result = match job {
        Some(job) => run(&job),
        None => setup(),
    };
    let copy = result.as_ref().map(|_| ()).map_err(|e| anyhow!("{e:#}"));
    end(result);
    copy
}

pub fn stopped() -> Result<()> {
    if STOP.load(Ordering::SeqCst) {
        return Err(Fermato.into());
    }
    Ok(())
}

/// Runs a command, its lines into the log, till it ends; killed if asked
/// to stop.
fn run_logged(mut cmd: Command, label: &str) -> Result<()> {
    hidden(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    let mut child = Guard { child: spawn(&mut cmd).with_context(|| format!("non parte {label}"))?, running: false };
    let readers = pipe_lines(&mut child, |line| log(format!("  {line}")));
    loop {
        if let Some(code) = child.try_wait()? {
            for r in readers {
                let _ = r.join();
            }
            if !code.success() {
                return Err(Exit { label: label.to_owned(), status: code }.into());
            }
            return Ok(());
        }
        if STOP.load(Ordering::SeqCst) {
            kill_tree(&mut child);
            return Err(Fermato.into());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Runs a command to its end and gives back its exit and its output and
/// errors; stopped by the stop asked for, and after `limit`.
fn run_captured(mut cmd: Command, label: &str, limit: Duration) -> Result<(std::process::ExitStatus, String, String)> {
    hidden(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    let mut child = Guard { child: spawn(&mut cmd).with_context(|| format!("non parte {label}"))?, running: false };
    fn read_all(pipe: Option<impl std::io::Read + Send + 'static>) -> Option<std::thread::JoinHandle<Vec<u8>>> {
        pipe.map(|mut p| {
            std::thread::spawn(move || {
                let mut bytes = Vec::new();
                let _ = p.read_to_end(&mut bytes);
                bytes
            })
        })
    }
    let out = read_all(child.stdout.take());
    let err = read_all(child.stderr.take());
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if STOP.load(Ordering::SeqCst) {
            kill_tree(&mut child);
            return Err(Fermato.into());
        }
        if started.elapsed() > limit {
            kill_tree(&mut child);
            bail!("{label} non ha finito in {}", duration(limit.as_secs_f64()));
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    let text = |h: Option<std::thread::JoinHandle<Vec<u8>>>| h.and_then(|h| h.join().ok()).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    Ok((status, text(out), text(err)))
}

/// Between pieces of the preparation: waits while the user's pause lasts
/// (Python isn't there yet to take it), then the stop.
fn hold() -> Result<()> {
    if PAUSE_ASKED.load(Ordering::SeqCst) && !STOP.load(Ordering::SeqCst) {
        let mut before = (String::new(), None, String::new());
        with(|s| before = (s.what.clone(), s.progress, s.detail.clone()));
        phase("In pausa", None, "la preparazione degli audio è ferma; «Riprendi» per continuare");
        log("In pausa.");
        while PAUSE_ASKED.load(Ordering::SeqCst) && !STOP.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(250));
        }
        phase(&before.0, before.1, before.2);
        if !STOP.load(Ordering::SeqCst) {
            log("Ripreso.");
        }
    }
    stopped()
}

fn pipe_lines(child: &mut Child, on: impl Fn(String) + Clone + Send + 'static) -> Vec<std::thread::JoinHandle<()>> {
    let mut readers = Vec::new();
    if let Some(out) = child.stdout.take() {
        let on = on.clone();
        readers.push(std::thread::spawn(move || drain(out, &on)));
    }
    if let Some(err) = child.stderr.take() {
        readers.push(std::thread::spawn(move || drain(err, &on)));
    }
    readers
}

/// Every line of a pipe till it closes, whatever its encoding (Windows'
/// code page included): a pipe left unread would block the program.
fn drain(pipe: impl std::io::Read, on: &impl Fn(String)) {
    let mut reader = BufReader::new(pipe);
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        match reader.read_until(b'\n', &mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(_) => on(String::from_utf8_lossy(&buffer).trim_end_matches(['\r', '\n']).to_owned()),
        }
    }
}

fn download(url: &str, to: &Path) -> Result<()> {
    if let Some(dir) = to.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let part = to.with_extension("parte");
    // A piece left from more than a day ago may be of a file changed since:
    // going on from it would make a broken file, so it starts again.
    let stale = std::fs::metadata(&part).and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|d| d > Duration::from_secs(24 * 3600)));
    if stale {
        let _ = std::fs::remove_file(&part);
    }
    // Big files from HuggingFace often break halfway (connection reset):
    // each try goes on from where the last stopped (-C -), and a stall of
    // 60 s counts as broken.
    let host = url.split("://").nth(1).unwrap_or(url).split('/').next().unwrap_or(url);
    let mut last_code = None;
    let mut started = false;
    for attempt in 1..=25 {
        stopped()?;
        let mut cmd = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
        cmd.args(["-L", "--fail", "-sS", "-C", "-", "--speed-limit", "1024", "--speed-time", "60", "-o"])
            .arg(&part)
            .arg(url);
        match run_logged(cmd, "curl") {
            Ok(()) => {
                std::fs::rename(&part, to)?;
                return Ok(());
            }
            Err(e) => {
                if is_stop(&e) || STOP.load(Ordering::SeqCst) {
                    return Err(Fermato.into());
                }
                started |= e.downcast_ref::<Exit>().is_some();
                last_code = e.downcast_ref::<Exit>().and_then(|x| x.status.code());
                // The server refused to go on from the piece (no ranges, or
                // a range past the file's end, 416): the next try starts over.
                if matches!(last_code, Some(22 | 33 | 36)) && std::fs::metadata(&part).is_ok_and(|m| m.len() > 0) {
                    let _ = std::fs::remove_file(&part);
                }
                let got = std::fs::metadata(&part).map_or(0, |m| m.len());
                log(format!("Download interrotto ({} MB finora), riprendo (tentativo {attempt})…", got / 1_000_000));
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
        }
    }
    let why = match last_code {
        Some(code) => format!("l'ultimo tentativo è finito con il codice {code} di curl ({})", curl_reason(code)),
        None if started => "curl si è chiuso senza un codice d'uscita".to_owned(),
        None => "curl non parte".to_owned(),
    };
    bail!("non riesco a scaricare da {host} dopo 25 tentativi: {why}. Controlla la connessione e riprova: il download riprende da dove era")
}

/// What a curl exit code means, in a few words.
fn curl_reason(code: i32) -> &'static str {
    match code {
        6 => "indirizzo non trovato: manca la connessione?",
        7 => "il server non risponde",
        18 | 56 => "connessione interrotta",
        22 => "il server ha risposto con un errore: il file non è disponibile",
        23 => "non riesco a scrivere sul disco: spazio finito?",
        28 => "troppo lento o bloccato",
        35 | 60 => "problema con la connessione sicura",
        _ => "errore di rete",
    }
}

fn uv() -> PathBuf {
    root().join("uv").join(if cfg!(windows) { "uv.exe" } else { "uv" })
}

fn uv_command() -> Command {
    let mut cmd = Command::new(uv());
    cmd.env("UV_CACHE_DIR", root().join("cache-uv"))
        .env("UV_PYTHON_INSTALL_DIR", root().join("python-base"))
        .env("UV_NO_PROGRESS", "1");
    cmd
}

/// uv answers: a file cut short by a stopped extraction doesn't.
fn uv_works() -> bool {
    let mut cmd = Command::new(uv());
    cmd.arg("--version");
    uv().exists() && quick_output(&mut cmd, Duration::from_secs(30)).is_some_and(|(status, _)| status.success())
}

/// uv, the Python manager both environments use, downloaded once.
fn ensure_uv() -> Result<()> {
    let root = root();
    std::fs::create_dir_all(&root)?;
    if uv_works() {
        return Ok(());
    }
    if uv().exists() {
        log("uv non funziona (estrazione interrotta?): lo scarico di nuovo.");
    }
    phase("Preparo l'ambiente", Some(0.05), "scarico uv (il gestore di Python)");
    log("Scarico uv…");
    let zip = root.join("uv.zip");
    download(UV_URL, &zip)?;
    // Into a folder of its own, then in place: never half a uv.
    let temp = root.join("uv-nuovo");
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp)?;
    let mut cmd = Command::new("tar");
    cmd.arg("-xf").arg(&zip).arg("-C").arg(&temp);
    let extracted = run_logged(cmd, "tar");
    let _ = std::fs::remove_file(&zip);
    extracted?;
    let _ = std::fs::remove_dir_all(root.join("uv"));
    std::fs::rename(&temp, root.join("uv")).context("non metto uv al suo posto")?;
    if !uv_works() {
        let _ = std::fs::remove_dir_all(root.join("uv"));
        bail!("uv scaricato non funziona: riprova (lo scarico di nuovo)");
    }
    Ok(())
}

/// The message when PyTorch can't see the NVIDIA card there is.
fn no_cuda(card: &str, button: &str) -> String {
    format!("PyTorch non vede la scheda video NVIDIA ({card}): aggiorna i driver NVIDIA e poi «{button}».")
}

/// Before a training, from what the setup found (no Python run): PyTorch
/// without CUDA while an NVIDIA card is there is an error; with no card at
/// all it goes on the processor. True if there is a card.
fn check_cuda(info: &str, button: &str) -> Result<bool> {
    match nvidia() {
        Some((card, _)) if info.contains("senza CUDA") => bail!("{}", no_cuda(&card, button)),
        Some(_) => Ok(true),
        None => {
            log("Nessuna scheda NVIDIA: l'addestramento va sul processore e sarà molto lento.");
            Ok(false)
        }
    }
}

/// The experiment folder kept for this voice's name: safe() gives "mario?"
/// and "mario!" the same folder, so the name is written in it (nome.txt,
/// once the folder exists). Old folders without it are taken as they are.
fn claim(exp: &Path, name: &str) -> Result<()> {
    let name = name.trim();
    let file = exp.join("nome.txt");
    if let Ok(other) = std::fs::read_to_string(&file) {
        let other = other.trim();
        if !other.is_empty() && other != name {
            bail!("Il nome «{name}» finirebbe negli stessi file della voce «{other}»: scegli un nome un po' diverso.");
        }
    }
    if exp.is_dir() {
        std::fs::write(&file, name)?;
    }
    Ok(())
}

/// uv's cache (some GB) serves only while installing: the environments
/// don't need it (their files are copies or hard links), so it goes.
fn clean_uv_cache() {
    let dir = root().join("cache-uv");
    if !dir.exists() {
        return;
    }
    phase("Faccio spazio", None, "tolgo la cache di uv");
    let before = free_space(&root());
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => match (before, free_space(&root())) {
            (Some(b), Some(a)) => log(format!("Tolta la cache di uv (serviva solo a installare): liberati {:.1} GB.", a.saturating_sub(b) as f64 / 1e9)),
            _ => log("Tolta la cache di uv (serviva solo a installare)."),
        },
        Err(e) => log(format!("Non riesco a togliere la cache di uv ({e}): non serve più, si può cancellare a mano {}", dir.display())),
    }
}

/// The free space on the disk of `path`, in bytes.
#[cfg(windows)]
fn free_space(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, available: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut available = 0u64;
    // SAFETY: a NUL-terminated path and pointers to live u64s.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(available)
}

#[cfg(not(windows))]
fn free_space(_path: &Path) -> Option<u64> {
    None
}

fn setup() -> Result<()> {
    let root = root();
    std::fs::create_dir_all(&root)?;
    let _ = std::fs::remove_file(root.join("pronto.txt"));
    ensure_uv()?;
    stopped()?;
    phase("Preparo l'ambiente", Some(0.15), "installo Python 3.12");
    log("Creo l'ambiente Python…");
    let mut cmd = uv_command();
    cmd.args(["venv", "--allow-existing", "--python", "3.12"]).arg(root.join("python"));
    run_logged(cmd, "uv venv")?;
    stopped()?;
    let card = nvidia();
    let index = match &card {
        Some((name, memory)) => {
            log(format!("Scheda video: {name} ({} GB): PyTorch con CUDA.", memory / 1024));
            // The CUDA 12.8 builds leave out the cards before the GTX 16xx.
            if compute_capability().is_some_and(|c| c < 7.0) {
                "https://download.pytorch.org/whl/cu126"
            } else {
                "https://download.pytorch.org/whl/cu128"
            }
        }
        None => {
            log("Nessuna scheda NVIDIA: PyTorch per il processore (l'addestramento sarà lento).");
            "https://download.pytorch.org/whl/cpu"
        }
    };
    phase("Preparo l'ambiente", Some(0.3), "scarico PyTorch (circa 3 GB, qualche minuto)");
    log("Installo PyTorch e numpy…");
    let mut cmd = uv_command();
    cmd.args(["pip", "install", "--python"])
        .arg(python())
        // The versions the trainer was tried with.
        .args(["torch==2.11.0", "numpy<3", "--index-url", index]);
    run_logged(cmd, "uv pip")?;
    phase("Preparo l'ambiente", Some(0.95), "controllo PyTorch");
    let mut cmd = Command::new(python());
    cmd.args([
        "-c",
        "import torch, numpy\nok = torch.cuda.is_available()\nif ok: (torch.ones(8, device='cuda') * 2).sum().item()\nprint('PyTorch %s, %s' % (torch.__version__, ('CUDA: ' + torch.cuda.get_device_name(0)) if ok else 'senza CUDA'))",
    ])
    .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    let (status, out, err) = run_captured(cmd, "Python", Duration::from_secs(600))?;
    let info = out.trim().to_owned();
    if !status.success() || info.is_empty() {
        bail!("PyTorch non si carica: {}", err.trim());
    }
    log(info.clone());
    if let Some((name, _)) = &card
        && info.ends_with("senza CUDA")
    {
        bail!("{}", no_cuda(name, "Reinstalla l'ambiente"));
    }
    std::fs::write(root.join("pronto.txt"), info)?;
    clean_uv_cache();
    Ok(())
}

/// RVC's pre-trained generator and discriminator for a version and rate,
/// downloaded the first time.
fn pretrained(version_two: bool, sr: u32, base: usize) -> Result<(PathBuf, PathBuf)> {
    let base = if base_available(base, version_two, sr) { base } else { 0 };
    let (label, _, folder, g, d, _) = BASES[base];
    let k = (sr / 1000).to_string();
    let mut paths = Vec::new();
    for pattern in [g, d] {
        let name = pattern.replace("{sr}", &k);
        let (path, url) = if base == 0 {
            let folder = if version_two { "pretrained_v2" } else { "pretrained" };
            (root().join("pre-addestrati").join(folder).join(&name), format!("{PRETRAINED}/{folder}/{name}"))
        } else {
            (root().join("pre-addestrati").join(folder).join(&name), format!("{MIRROR}/{k}k/{folder}/{name}"))
        };
        if std::fs::metadata(&path).map(|m| m.len() < 1_000_000).unwrap_or(true) {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            phase("Scarico i modelli di partenza", None, format!("{label}: {name}"));
            log(format!("Scarico {label} ({name}): la prima volta può volerci un po'…"));
            download(&url, &path)?;
            // A page of error, or a file cut short, is not a model.
            let size = std::fs::metadata(&path).map_or(0, |m| m.len());
            if size < 1_000_000 {
                let _ = std::fs::remove_file(&path);
                bail!("il file scaricato {name} è troppo piccolo ({size} byte): non è il modello, riprova più tardi");
            }
        }
        paths.push(path);
    }
    Ok((paths.remove(0), paths.remove(0)))
}

/// The model's kind: when it changes, the checkpoints no longer fit.
fn kind(job: &Job) -> String {
    format!("versione {} · {} Hz\n", if job.version_two { "v2" } else { "v1" }, job.sr)
}

/// What the data was made from: when it changes, it's made again. The paths
/// start from the folder of recordings, so moving it changes nothing.
fn signature(job: &Job, files: &[PathBuf]) -> String {
    kind(job) + &files_signature_from(files, Some(&job.dataset))
}

/// The same data: equal signatures, or an old one with whole paths that
/// differs only in the folder all the recordings were in.
fn same_data(old: &str, new: &str) -> bool {
    if old == new {
        return true;
    }
    let (mut old, mut new) = (old.lines(), new.lines());
    if old.next() != new.next() {
        return false;
    }
    let (old, new): (Vec<_>, Vec<_>) = (old.collect(), new.collect());
    let mut folder = None;
    !new.is_empty()
        && old.len() == new.len()
        && old.iter().zip(&new).all(|(a, b)| {
            let (Some((from, stamp)), Some((to, stamp_now))) = (a.split_once('\t'), b.split_once('\t')) else { return false };
            let Some(prefix) = from.strip_suffix(to) else { return false };
            stamp == stamp_now && (prefix.is_empty() || prefix.ends_with(['/', '\\'])) && *folder.get_or_insert(prefix) == prefix
        })
}

/// FNV-1a: the same in every version of the app, unlike the hashes of std.
fn fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3));
    format!("{hash:016x}")
}

/// Who each piece is, a line each: its number, the fingerprint of its audio
/// and the recording it comes from. The numbers change when recordings are
/// added; with this train.py still knows which pieces it learned from.
fn manifest(exp: &Path, sign: &str) -> String {
    let sources: Vec<String> = sign
        .lines()
        .skip(1)
        .map(|l| {
            let mut parts = l.split('\t');
            let name = parts.next().unwrap_or_default().rsplit(['/', '\\']).next().unwrap_or_default();
            format!("{name}|{}", parts.next().unwrap_or_default())
        })
        .collect();
    let mut lines: Vec<String> = std::fs::read_dir(exp.join("0_gt"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            let id = path.file_name()?.to_str()?.strip_suffix(".npy")?.to_owned();
            if id.starts_with("mute") {
                return None;
            }
            let source = id.split_once('_').and_then(|(file, _)| file.parse::<usize>().ok()).and_then(|i| sources.get(i));
            Some(format!("{id}\t{}\t{}\n", fingerprint(&std::fs::read(&path).ok()?), source.map_or("", String::as_str)))
        })
        .collect();
    lines.sort();
    lines.concat()
}

/// Written aside first, so a crash leaves the old file or the new one.
fn write_whole(path: &Path, text: &str) -> Result<()> {
    let temp = path.with_extension("tmp");
    std::fs::write(&temp, text).with_context(|| format!("non scrivo {}", temp.display()))?;
    std::fs::rename(&temp, path).with_context(|| format!("non scrivo {}", path.display()))
}

/// Before the data goes: which pieces it had, for train.py. One already
/// there stays, as no training has read it yet; without dati.txt the data
/// is unfinished and says nothing.
fn remember_pieces(exp: &Path) -> Result<()> {
    let before = exp.join("pezzi-prima.txt");
    let Ok(sign) = std::fs::read_to_string(exp.join("dati.txt")) else { return Ok(()) };
    if before.exists() {
        return Ok(());
    }
    let text = std::fs::read_to_string(exp.join("pezzi.txt")).unwrap_or_else(|_| manifest(exp, &sign));
    write_whole(&before, &text)
}

/// Says that the voice in voci came from this training.
const MINE: &str = "voce-di-questo-addestramento.txt";

/// The slicer the data was cut with, see [dati::SLICER].
const SLICER_FILE: &str = "taglio.txt";

/// The data was cut by an older slicer; before 2 nothing was noted.
fn cut_by_older(exp: &Path) -> bool {
    std::fs::read_to_string(exp.join(SLICER_FILE)).ok().and_then(|s| s.trim().parse::<u32>().ok()).is_none_or(|v| v < dati::SLICER)
}

/// What a training run leaves in its folder, beside the data.
const RUN: [&str; 10] = [
    "G_latest.pth",
    "D_latest.pth",
    "G_prima.pth",
    "D_prima.pth",
    "G_latest.pth.tmp",
    "D_latest.pth.tmp",
    "pesi",
    "ascolto",
    "stato.json",
    "pezzi-prima.txt",
];

/// Year, month, day, hour, minute and second (UTC) as a folder's name.
fn dated(secs: u64) -> String {
    let (days, s) = (secs / 86_400, secs % 86_400);
    // Days to a date, in years that start in March.
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{:02}_{:02}-{:02}-{:02}", doy - (153 * mp + 2) / 5 + 1, s / 3600, s / 60 % 60, s % 60)
}

/// A folder not there yet for the training replaced, by date: the ones set
/// aside before are never touched. "." can't be in a safe name.
fn aside_folder(experiments: &Path, name: &str) -> Result<PathBuf> {
    let old = experiments.join(".vecchi");
    std::fs::create_dir_all(&old).with_context(|| format!("non creo {}", old.display()))?;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let stem = format!("{name}.{}", dated(now));
    let free = (1..1000).map(|n| old.join(if n == 1 { stem.clone() } else { format!("{stem}.{n}") })).find(|p| !p.exists());
    free.ok_or_else(|| anyhow!("non trovo un nome libero in {}", old.display()))
}

/// The run in `exp` moved to `aside`, the data left. All or nothing: if a
/// file doesn't move, the others come back and nothing is deleted.
fn move_run(exp: &Path, aside: &Path) -> Result<()> {
    std::fs::create_dir_all(aside).with_context(|| format!("non creo {}", aside.display()))?;
    let mut moved = Vec::new();
    for name in RUN {
        let from = exp.join(name);
        if !from.exists() {
            continue;
        }
        if let Err(e) = std::fs::rename(&from, aside.join(name)) {
            for name in moved {
                let _ = std::fs::rename(aside.join(name), exp.join(name));
            }
            // Only if empty: what didn't come back stays there.
            let _ = std::fs::remove_dir(aside);
            return Err(e).with_context(|| cannot_set_aside(&from));
        }
        moved.push(name);
    }
    let _ = std::fs::copy(exp.join("base.txt"), aside.join("base.txt"));
    Ok(())
}

/// Where the folder that takes an experiment's place is made ready.
fn staged_folder(exp: &Path) -> Option<PathBuf> {
    Some(exp.parent()?.join(".nuovi").join(exp.file_name()?))
}

/// The empty folder that takes the experiment's place, whole before
/// anything moves: with its name and, if the voice in voci was this
/// training's, the marker that says so.
fn stage(exp: &Path, name: &str, kind: &str) -> Result<PathBuf> {
    let new = staged_folder(exp).ok_or_else(|| anyhow!("cartella non valida: {}", exp.display()))?;
    if new.exists() {
        std::fs::remove_dir_all(&new).with_context(|| format!("non svuoto {}", new.display()))?;
    }
    std::fs::create_dir_all(&new).with_context(|| format!("non creo {}", new.display()))?;
    std::fs::write(new.join("nome.txt"), name.trim())?;
    std::fs::write(new.join("tipo.txt"), kind)?;
    if exp.join(MINE).exists() {
        std::fs::copy(exp.join(MINE), new.join(MINE))?;
    }
    Ok(new)
}

/// The experiment moved whole to `aside`, an empty one in its place.
fn replace_experiment(exp: &Path, aside: &Path, name: &str, kind: &str) -> Result<()> {
    let new = stage(exp, name, kind)?;
    std::fs::rename(exp, aside).with_context(|| cannot_set_aside(exp))?;
    if let Err(e) = std::fs::rename(&new, exp) {
        let _ = std::fs::rename(aside, exp);
        return Err(e).with_context(|| cannot_set_aside(exp));
    }
    Ok(())
}

/// The app closed between the two moves: the new folder takes its place
/// now, its marker with it. With the experiment there, a staged one is
/// only a leftover.
fn finish_replacing(exp: &Path) -> Result<()> {
    let Some(new) = staged_folder(exp).filter(|p| p.exists()) else { return Ok(()) };
    if exp.exists() {
        let _ = std::fs::remove_dir_all(&new);
        return Ok(());
    }
    // Without nome.txt and tipo.txt it was never finished, so nothing had moved.
    if new.join("nome.txt").exists() && new.join("tipo.txt").exists() {
        std::fs::rename(&new, exp).with_context(|| format!("non metto {} al suo posto", new.display()))?;
    }
    Ok(())
}

fn cannot_set_aside(what: &Path) -> String {
    format!(
        "Non riesco a mettere da parte l'addestramento di prima ({}): non cancello niente e mi fermo. Chiudi i programmi che usano quella cartella e riprova",
        what.display()
    )
}

/// The audio files, their sizes and times: when they change, the data
/// made from them is made again.
fn files_signature(files: &[PathBuf]) -> String {
    files_signature_from(files, None)
}

fn files_signature_from(files: &[PathBuf], folder: Option<&Path>) -> String {
    let mut s = String::new();
    for f in files {
        let meta = std::fs::metadata(f).ok();
        let stamp = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let shown = folder.and_then(|d| f.strip_prefix(d).ok()).unwrap_or(f);
        s.push_str(&format!("{}\t{}\t{stamp}\n", shown.display(), meta.map_or(0, |m| m.len())));
    }
    s
}

fn run(job: &Job) -> Result<()> {
    if job.beatrice {
        return beatrice::run(job);
    }
    let name = safe(&job.name);
    let exp = experiment(&name);
    finish_replacing(&exp)?;
    claim(&exp, &job.name)?;
    let version = if job.version_two { "v2" } else { "v1" };
    log(format!(
        "— {name}: {} · {} kHz · {} —",
        if job.version_two { "RVC v2" } else { "RVC v1" },
        job.sr / 1000,
        if job.train { format!("{} epoche, batch {}", job.epochs, job.batch) } else { "solo index".to_owned() }
    ));
    if ![32_000, 40_000, 48_000].contains(&job.sr) {
        bail!("frequenza {} Hz: RVC ha solo 32, 40 e 48 kHz", job.sr);
    }
    let files = dati::audio_files(&job.dataset);
    if files.is_empty() {
        bail!("nessun audio in {} ({})", job.dataset.display(), dati::AUDIO.join(", "));
    }
    // A voice in voci with this name that this training didn't make is
    // someone else's: never overwritten, its index neither.
    let mine = exp.join(MINE);
    if engine::home().join("voci").join(format!("{name}.pth")).exists() && !mine.exists() {
        bail!("in voci c'è già una voce «{name}» che non viene da qui: scegli un altro nome");
    }
    let sign = signature(job, &files);
    let ready = std::fs::read_to_string(exp.join("dati.txt")).is_ok_and(|s| same_data(&s, &sign));
    if ready {
        log("Dati già preparati da quegli audio: li riuso.");
        if cut_by_older(&exp) {
            // Never made again by itself. Adding a recording does it, and
            // keeps the checkpoints; "Riparti da zero" keeps the data.
            log(
                "Questi dati li ha preparati una versione precedente, che scartava più voce nelle registrazioni basse: li uso così. Per rifarli aggiungi almeno una registrazione alla cartella: l'addestramento fatto finora resta e le epoche scelte si aggiungono.",
            );
        }
        if !exp.join("pezzi.txt").exists() {
            write_whole(&exp.join("pezzi.txt"), &manifest(&exp, &sign))?;
        }
    } else {
        if std::fs::read_to_string(exp.join("tipo.txt")).is_ok_and(|k| k != kind(job)) {
            log("Versione o frequenza cambiate: riparto da zero, anche col modello.");
            // The old training set aside, its saves kept (its data, big and
            // made again from the audio, not).
            let aside = aside_folder(&root().join("esperimenti"), &name)?;
            replace_experiment(&exp, &aside, &job.name, &kind(job))?;
            for folder in ["0_gt", "2_feat", "3_f0", "4_f0nsf", "5_spec"] {
                let _ = std::fs::remove_dir_all(aside.join(folder));
            }
            log(format!("L'addestramento di prima (con i salvataggi in pesi) resta in {}.", aside.display()));
        } else if exp.exists() {
            // Only the data: the checkpoints and the saves in pesi stay.
            log("Audio cambiati (o preparazione interrotta): rifaccio i dati, l'addestramento riprende da dove era.");
            remember_pieces(&exp)?;
            // First, or data half deleted would still pass for ready.
            let _ = std::fs::remove_file(exp.join("dati.txt"));
            let _ = std::fs::remove_file(exp.join("pezzi.txt"));
            let _ = std::fs::remove_file(exp.join(SLICER_FILE));
            for folder in ["0_gt", "2_feat", "3_f0", "4_f0nsf", "5_spec"] {
                let _ = std::fs::remove_dir_all(exp.join(folder));
            }
            // The recordings made of the old pieces; the trials' history
            // stays, train.py decides whether it still counts.
            for entry in std::fs::read_dir(exp.join("ascolto")).into_iter().flatten().flatten() {
                if entry.path().extension().is_some_and(|e| e == "wav") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        std::fs::create_dir_all(&exp)?;
        claim(&exp, &job.name)?;
        std::fs::write(exp.join("tipo.txt"), kind(job))?;
        prepare(job, &files, &exp)?;
        write_whole(&exp.join("pezzi.txt"), &manifest(&exp, &sign))?;
        std::fs::write(exp.join(SLICER_FILE), dati::SLICER.to_string())?;
        std::fs::write(exp.join("dati.txt"), &sign)?;
    }
    stopped()?;
    // The same data gives the same index: made again only when it changed.
    let index_mark = exp.join("indice.txt");
    let has_index = std::fs::read_dir(engine::home().join("voci")).is_ok_and(|d| {
        d.flatten().any(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("added_IVF") && n.ends_with(&index_suffix(&name, version))
        })
    });
    if ready && has_index && std::fs::read_to_string(&index_mark).is_ok_and(|s| same_data(&s, &sign)) {
        log("Index già fatto da quei dati: lo tengo.");
    } else {
        build_index(&exp, &name, version, if job.version_two { 768 } else { 256 })?;
        let _ = std::fs::write(&index_mark, &sign);
    }
    if job.train {
        stopped()?;
        train(job, &exp, &name, version)?;
    }
    Ok(())
}

fn prepare(job: &Job, files: &[PathBuf], exp: &Path) -> Result<()> {
    for folder in ["0_gt", "2_feat", "3_f0", "4_f0nsf"] {
        std::fs::create_dir_all(exp.join(folder))?;
    }
    phase("Preparo gli audio", Some(0.0), "carico HuBERT e RMVPE");
    let mut ex = dati::Extractor::new(job.version_two)?;
    log(format!(
        "{} file audio; misuro voce e intonazione {}.",
        files.len(),
        if ex.gpu { "sulla scheda video" } else { "sul processore" }
    ));
    if let Some(why) = &ex.gpu_error {
        log(format!("La scheda video non si è potuta usare per questo passo: {why}"));
    }
    let started = Instant::now();
    let (mut seconds, mut count) = (0f64, 0usize);
    for (fi, path) in files.iter().enumerate() {
        hold()?;
        let shown = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        phase("Preparo gli audio", Some(fi as f32 / files.len() as f32), format!("{}/{} · {shown}", fi + 1, files.len()));
        let long = dati::duration(path);
        if long > 3600.0 {
            log(format!("{shown} dura {:.0} minuti: lo preparo a blocchi di 10 minuti.", long / 60.0));
        }
        // Long files in windows of ten minutes, so the copies stay small;
        // the numbering goes on across the windows.
        let mut k = 0usize;
        let (mut kept, mut total) = (0f64, 0f64);
        let done = dati::decode_windows(path, |audio, rate| {
            hold()?;
            let mut audio = crate::resample::resample(audio, rate, job.sr);
            dati::high_pass(&mut audio, job.sr);
            // Here, where the file's own threshold holds.
            kept += dati::voice_seconds(&audio, job.sr);
            total += audio.len() as f64 / f64::from(job.sr);
            for piece in dati::pieces(&audio, job.sr) {
                let id = format!("{fi:04}_{k:03}");
                write_piece(&mut ex, exp, &id, &piece, job.sr)?;
                seconds += piece.len() as f64 / f64::from(job.sr);
                count += 1;
                k += 1;
            }
            Ok(())
        });
        match done {
            Ok(result) => result?,
            Err(e) if format!("{e:#}").contains("parte leggibile") => log(format!("{shown}: {e:#}")),
            Err(e) => log(format!("Salto {shown}: {e:#}")),
        }
        // With many files, only those that lost more than half.
        if total > 0.0 && (files.len() <= 20 || kept < total / 2.0) {
            log(dati::kept_line(&shown, kept, total));
        }
    }
    if seconds < 10.0 {
        bail!("troppo poco parlato utile ({seconds:.0} s): servono almeno qualche minuto, meglio 10-30");
    }
    // Two pieces of silence, as RVC adds, so the model learns to be quiet.
    for k in 0..2 {
        let silence = vec![0f32; 3 * job.sr as usize];
        write_piece(&mut ex, exp, &format!("mute_{k}"), &silence, job.sr)?;
    }
    log(format!(
        "{count} pezzi, {:.1} minuti di voce, in {:.0} s.{}",
        seconds / 60.0,
        started.elapsed().as_secs_f32(),
        if seconds < 300.0 { " Poco: con meno di 5 minuti la voce viene meno fedele." } else { "" }
    ));
    Ok(())
}

fn write_piece(ex: &mut dati::Extractor, exp: &Path, id: &str, piece: &[f32], sr: u32) -> Result<()> {
    let w16 = crate::resample::resample(piece, sr, 16_000);
    let (frames, feats) = ex.features(&w16)?;
    let pitch = if piece.iter().all(|v| *v == 0.0) { vec![0.0; w16.len() / 160 + 1] } else { ex.pitch(&w16)? };
    let coarse: Vec<u8> = pitch.iter().flat_map(|&f| engine::coarse(f).to_le_bytes()).collect();
    let file = |folder: &str| exp.join(folder).join(format!("{id}.npy"));
    dati::write_npy(&file("0_gt"), "<f4", &[piece.len()], &dati::f32_bytes(piece))?;
    dati::write_npy(&file("2_feat"), "<f4", &[frames, ex.dim], &dati::f32_bytes(&feats))?;
    dati::write_npy(&file("3_f0"), "<i8", &[pitch.len()], &coarse)?;
    dati::write_npy(&file("4_f0nsf"), "<f4", &[pitch.len()], &dati::f32_bytes(&pitch))?;
    Ok(())
}

/// The end of the .index's name in voci, RVC's way.
fn index_suffix(name: &str, version: &str) -> String {
    format!("_Flat_nprobe_1_{name}_{version}.index")
}

/// The .index from the features, into voci with RVC's name for it; the
/// old index of the same voice goes.
fn build_index(exp: &Path, name: &str, version: &str, dim: usize) -> Result<()> {
    phase("Creo l'index", Some(0.0), "leggo le caratteristiche");
    let mut all = Vec::new();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(exp.join("2_feat"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "npy"))
        .filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mute")))
        .collect();
    paths.sort();
    for p in paths {
        let (shape, values) = dati::read_npy_f32(&p)?;
        if shape.get(1) != Some(&dim) {
            bail!("{}: dimensione {:?}, attesa {dim}", p.display(), shape);
        }
        all.extend(values);
    }
    let started = Instant::now();
    let vectors = all.len() / dim;
    let (nlist, bytes) = indice::build_owned(all, dim, |p, what| phase("Creo l'index", Some(p), what))?;
    let voices = engine::home().join("voci");
    std::fs::create_dir_all(&voices)?;
    let suffix = index_suffix(name, version);
    // Written aside first: the old one goes only once the new one is whole.
    let file = voices.join(format!("added_IVF{nlist}{suffix}"));
    let temp = file.with_extension("index-nuovo");
    std::fs::write(&temp, bytes).with_context(|| format!("non scrivo {}", temp.display()))?;
    for entry in std::fs::read_dir(&voices)?.flatten() {
        let n = entry.file_name().to_string_lossy().into_owned();
        if n.starts_with("added_IVF") && n.ends_with(&suffix) {
            // Set aside, not deleted: the voice finds only the new one.
            let _ = std::fs::rename(entry.path(), entry.path().with_extension("index-vecchio"));
            log(format!("L'index precedente resta come {n}-vecchio."));
        }
    }
    std::fs::rename(&temp, &file).with_context(|| format!("non metto l'index in {}", file.display()))?;
    log(format!(
        "Index: {} ({} vettori, {nlist} liste, {:.1} s).",
        file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        vectors,
        started.elapsed().as_secs_f32()
    ));
    Ok(())
}

fn train(job: &Job, exp: &Path, name: &str, version: &str) -> Result<()> {
    if !env_ready() {
        bail!("prima prepara l'ambiente di addestramento (Python e PyTorch): l'index è già pronto");
    }
    let card = check_cuda(&env_info(), "Reinstalla l'ambiente")?;
    let base = if base_available(job.base, job.version_two, job.sr) { job.base } else { 0 };
    if base != job.base {
        log(format!("{} non esiste per questa versione e frequenza: parto da RVC ufficiale.", BASES[job.base.min(BASES.len() - 1)].0));
    }
    let (g, d) = pretrained(job.version_two, job.sr, base)?;
    // A checkpoint made from another base would not be the voice asked for.
    let base_file = exp.join("base.txt");
    let mut fresh = job.fresh;
    let has_run = RUN.iter().any(|f| exp.join(f).exists());
    if !fresh && has_run && std::fs::read_to_string(&base_file).is_ok_and(|b| b.trim() != BASES[base].0) {
        log("Modello di partenza cambiato: riparto da zero con il nuovo.");
        fresh = true;
    }
    if fresh && has_run {
        // Set aside, not deleted: the new voice may come out worse.
        let aside = aside_folder(&root().join("esperimenti"), name)?;
        move_run(exp, &aside)?;
        log(format!("L'addestramento di prima (con i salvataggi in pesi) resta in {}.", aside.display()));
    }
    std::fs::write(&base_file, BASES[base].0)?;
    with(|s| {
        s.estimate = None;
        s.best = None;
    });
    let code = root().join("codice");
    for (file, text) in SCRIPTS {
        let path = code.join(file);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&path, text)?;
    }
    let voices = engine::home().join("voci");
    std::fs::create_dir_all(&voices)?;
    let stop_file = exp.join("STOP");
    let _ = std::fs::remove_file(&stop_file);
    std::fs::write(exp.join(MINE), format!("{name}.pth\n"))?;
    let mut cmd = Command::new(python());
    cmd.arg("-u")
        .arg(code.join("train.py"))
        .arg("--exp")
        .arg(exp)
        .arg("--name")
        .arg(name)
        .args(["--version", version, "--sr", &format!("{}k", job.sr / 1000)])
        .args(["--epochs", &job.epochs.to_string(), "--batch", &job.batch.to_string()])
        .args(["--save-every", &job.save_every.to_string()])
        .args(["--modo", &MODE.load(Ordering::SeqCst).min(2).to_string()])
        .args(["--base", BASES[base].0])
        .args(["--auto-stop", if job.auto_stop { "1" } else { "0" }])
        .arg("--voices")
        .arg(&voices)
        .arg("--g")
        .arg(&g)
        .arg("--d")
        .arg(&d)
        .current_dir(&code)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONWARNINGS", "ignore")
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .env("CV_NVIDIA", if card { "1" } else { "0" });
    if fresh {
        cmd.arg("--fresh");
    }
    hidden(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    phase("Addestro", None, "avvio PyTorch");
    log("Avvio l'addestramento…");
    hand_controls(exp)?;
    let child = match spawn(&mut cmd) {
        Ok(c) => c,
        Err(e) => {
            clear_running();
            return Err(e).context("Python non parte");
        }
    };
    let mut child = Guard { child, running: true };
    let watch = MemoryWatch::start();
    let error: std::sync::Arc<Mutex<Option<String>>> = Default::default();
    // Why it may have crashed, said only if it did.
    let hint: std::sync::Arc<Mutex<Option<String>>> = Default::default();
    let ended = std::sync::Arc::new(AtomicBool::new(false));
    let nothing_saved = std::sync::Arc::new(AtomicBool::new(false));
    let voice = format!("{name}.pth");
    let readers = {
        let error = error.clone();
        let hint = hint.clone();
        let ended = ended.clone();
        let nothing_saved = nothing_saved.clone();
        let started = Instant::now();
        let first_epoch = std::sync::Arc::new(Mutex::new(None::<(u32, Instant)>));
        pipe_lines(&mut child, move |line| {
            let Some(event) = line.trim().strip_prefix('{').and_then(|_| serde_json::from_str::<serde_json::Value>(line.trim()).ok()) else {
                let quiet = line.contains("Warning") || line.contains("warnings.warn") || line.trim().is_empty() || line.contains("return self.fget");
                if !quiet {
                    log(format!("  {line}"));
                }
                if line.contains("WinError 1455") {
                    if let Ok(mut e) = hint.lock() {
                        *e = Some(
                            "Windows ha finito la memoria virtuale (file di paging troppo piccolo): chiudi qualche programma, o lascia gestire a Windows le dimensioni del file di paging, e riparti: riprende da dove era".to_owned(),
                        );
                    }
                }
                return;
            };
            let num = |k: &str| event.get(k).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let text = |k: &str| event.get(k).and_then(serde_json::Value::as_str).unwrap_or_default().to_owned();
            match event.get("t").and_then(serde_json::Value::as_str).unwrap_or_default() {
                "info" => log(text("msg")),
                "modo" => {
                    let note = text("note");
                    log(format!("Modalità: {}{}", text("nome"), if note.is_empty() { String::new() } else { format!(" ({note})") }));
                }
                "pausa" => {
                    with(|s| s.paused = true);
                    phase("In pausa", None, "la scheda video non calcola (la sua memoria resta occupata); «Riprendi» per continuare");
                    log("In pausa.");
                }
                "ripreso" => {
                    with(|s| s.paused = false);
                    log("Ripreso.");
                }
                "spettri" => phase("Calcolo gli spettrogrammi", Some((num("fatti") / num("di").max(1.0)) as f32), format!("{}/{}", num("fatti"), num("di"))),
                "via" => {
                    if let Ok(mut f) = first_epoch.lock() {
                        *f = Some((num("epoca") as u32, Instant::now()));
                    }
                    log(format!(
                        "{} pezzi, batch {}, {} passi per epoca; parto dall'epoca {} di {}.",
                        num("pezzi"),
                        num("batch"),
                        num("passi"),
                        num("epoca"),
                        num("epoche")
                    ));
                }
                "passo" => {
                    let (e, total) = (num("epoca"), num("epoche").max(1.0));
                    let done = (e - 1.0 + num("passo") / num("passi").max(1.0)) / total;
                    let eta = first_epoch.lock().ok().and_then(|f| *f).and_then(|(from, at)| {
                        let fraction = done - (f64::from(from) - 1.0) / total;
                        (fraction > 0.002).then(|| at.elapsed().as_secs_f64() / fraction * (1.0 - done))
                    });
                    phase(
                        "Addestro",
                        Some(done as f32),
                        format!(
                            "epoca {e} di {total} · passo {} di {} · mel {:.1}{}",
                            num("passo"),
                            num("passi"),
                            num("mel"),
                            eta.map(|s| format!(" · mancano circa {}", duration(s))).unwrap_or_default()
                        ),
                    );
                }
                "epoca" => log(format!(
                    "Epoca {}/{}: mel {:.2} · kl {:.2} · generatore {:.2} · discriminatore {:.2} · {:.1} s · {:.1} GB",
                    num("epoca"),
                    num("epoche"),
                    num("mel"),
                    num("kl"),
                    num("gen"),
                    num("disc"),
                    num("secondi"),
                    num("memoria")
                )),
                "prova" => {
                    let (epoch, best, guess) = (num("epoca") as u32, num("migliore") as u32, num("stima") as u32);
                    with(|s| {
                        s.best = Some(best);
                        if guess > 0 {
                            s.estimate = Some((guess, epoch));
                        }
                    });
                    log(format!(
                        "Prova all'epoca {epoch}: distanza dalla voce vera {:.4}{}{}",
                        num("distanza"),
                        if best == epoch { " · la migliore finora".to_owned() } else { format!(" · la migliore resta l'epoca {best}") },
                        if guess > 0 { format!(" · stima: smette di migliorare verso l'epoca {guess}") } else { String::new() }
                    ));
                }
                "auto" => log(format!(
                    "Dall'epoca {} la voce non migliora più in modo significativo: mi fermo all'epoca {} per non sovra-addestrarla.",
                    num("significativa"),
                    num("epoca")
                )),
                "scelta" => log(format!(
                    "Tengo come voce finale l'epoca {} (la più vicina alla voce vera), non l'ultima ({}): l'ultima resta in pesi/.",
                    num("epoca"),
                    num("ultima")
                )),
                "salvato" => {
                    let (epoch, in_use) = (num("epoca"), num("voce"));
                    log(if in_use > 0.0 && in_use != epoch {
                        format!("Salvata l'epoca {epoch} in pesi/; la voce in uso resta la migliore, l'epoca {in_use}.")
                    } else {
                        format!("Salvata la voce all'epoca {epoch} (copia in pesi/).")
                    });
                    with(|s| s.voice = Some(voice.clone()));
                }
                "fine" | "fermato" => {
                    ended.store(true, Ordering::SeqCst);
                    let file = text("file");
                    if !file.is_empty() && Path::new(&file).exists() {
                        with(|s| s.voice = Some(voice.clone()));
                        log(format!(
                            "Voce pronta: {} (epoca {}, {} in tutto).",
                            voice,
                            num("epoca"),
                            duration(started.elapsed().as_secs_f64())
                        ));
                    } else {
                        nothing_saved.store(true, Ordering::SeqCst);
                        log("Fermato prima della prima epoca: nessuna voce salvata.");
                    }
                }
                "errore" => {
                    let msg = text("msg");
                    log(format!("Errore dell'addestramento: {msg}"));
                    if let Ok(mut e) = error.lock() {
                        *e = Some(msg);
                    }
                }
                _ => log(format!("  {line}")),
            }
        })
    };
    let mut asked: Option<Instant> = None;
    let code = loop {
        if let Some(code) = child.try_wait()? {
            break code;
        }
        if STOP.load(Ordering::SeqCst) && asked.is_none() {
            asked = Some(Instant::now());
            let _ = std::fs::write(&stop_file, b"");
            let _ = std::fs::remove_file(exp.join("PAUSA"));
            phase("Fermo l'addestramento", None, "salvo dove è arrivato");
        }
        if asked.is_some_and(|t| t.elapsed() > Duration::from_secs(120)) {
            log("Non si ferma: lo chiudo.");
            kill_tree(&mut child);
        }
        std::thread::sleep(Duration::from_millis(250));
    };
    drop(watch);
    for r in readers {
        let _ = r.join();
    }
    clear_running();
    with(|s| s.paused = false);
    PAUSE_ASKED.store(false, Ordering::SeqCst);
    let _ = std::fs::remove_file(&stop_file);
    let _ = std::fs::remove_file(exp.join("PAUSA"));
    if let Some(msg) = error.lock().ok().and_then(|e| e.clone()) {
        bail!("{msg}");
    }
    if !code.success() || !ended.load(Ordering::SeqCst) {
        if let Some(msg) = hint.lock().ok().and_then(|e| e.clone()) {
            bail!("{msg}");
        }
        // 0xC0000005 / 0xC0000409 / 0xC00000FD: a crash, on Windows almost
        // always the virtual memory (RAM + paging file) run out.
        let crashed = code.code().is_some_and(|c| matches!(c as u32, 0xC000_0005 | 0xC000_0409 | 0xC000_00FD | 0xC000_012D));
        if crashed {
            bail!(
                "Python si è chiuso di colpo: di solito la memoria virtuale di Windows (RAM + file di paging) è finita. Chiudi qualche programma o ingrandisci il file di paging, poi riparti: riprende dall'ultimo salvataggio."
            );
        }
        bail!("l'addestramento si è interrotto ({code}): vedi il registro");
    }
    if nothing_saved.load(Ordering::SeqCst) {
        return Err(Fermato.into());
    }
    Ok(())
}

pub fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min", s.div_ceil(60)),
        _ => format!("{} h {} min", s / 3600, (s % 3600) / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cambiavoce-addestra-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn moving_the_folder_is_not_new_data() {
        let new = "versione v2 · 40000 Hz\na.wav\t10\t5\nsub\\b.wav\t20\t6\n";
        let old = "versione v2 · 40000 Hz\nD:\\voci\\a.wav\t10\t5\nD:\\voci\\sub\\b.wav\t20\t6\n";
        assert!(same_data(new, new));
        assert!(same_data(old, new));
        assert!(!same_data(&old.replace("\t20\t", "\t21\t"), new));
        assert!(!same_data(&old.replace("v2", "v1"), new));
        assert!(!same_data(&old.replace("voci\\sub", "altre\\sub"), new));
        assert!(!same_data(&old.replace("voci\\a.wav", "voci\\la.wav"), new));
        assert!(!same_data("versione v2 · 40000 Hz\na.wav\t10\t5\n", new));
    }

    #[test]
    fn dates_are_right() {
        assert_eq!(dated(0), "1970-01-01_00-00-00");
        assert_eq!(dated(951_782_400), "2000-02-29_00-00-00");
        assert_eq!(dated(1_735_689_599), "2024-12-31_23-59-59");
    }

    #[test]
    fn a_piece_keeps_its_fingerprint_when_the_numbers_change() {
        let exp = folder("pezzi");
        std::fs::create_dir_all(exp.join("0_gt")).unwrap();
        std::fs::write(exp.join("0_gt/0000_000.npy"), b"voce").unwrap();
        std::fs::write(exp.join("0_gt/mute_0.npy"), b"").unwrap();
        let sign = "versione v2 · 40000 Hz\nD:\\voci\\a.wav\t10\t5\n";
        let first = manifest(&exp, sign);
        assert_eq!(first, format!("0000_000\t{}\ta.wav|10\n", fingerprint(b"voce")));
        std::fs::write(exp.join("dati.txt"), sign).unwrap();
        remember_pieces(&exp).unwrap();
        // A second change, before any training, keeps the first memory.
        std::fs::write(exp.join("0_gt/0000_000.npy"), b"altra").unwrap();
        remember_pieces(&exp).unwrap();
        assert_eq!(std::fs::read_to_string(exp.join("pezzi-prima.txt")).unwrap(), first);
        std::fs::remove_dir_all(&exp).unwrap();
    }

    #[test]
    fn dying_between_the_two_moves_keeps_the_name() {
        let all = folder("nuovi");
        let exp = all.join("voce");
        std::fs::create_dir_all(&exp).unwrap();
        std::fs::write(exp.join(MINE), "voce.pth\n").unwrap();
        std::fs::write(exp.join("G_latest.pth"), b"g").unwrap();
        // The app dies with the old one moved and the new not yet in place.
        stage(&exp, "voce", "v2").unwrap();
        std::fs::rename(&exp, all.join("vecchia")).unwrap();
        finish_replacing(&exp).unwrap();
        assert!(exp.join(MINE).exists() && !exp.join("G_latest.pth").exists());
        assert!(claim(&exp, "voce").is_ok() && claim(&exp, "un'altra").is_err());

        // Without a marker there, none is made: the voice is someone else's.
        std::fs::remove_file(exp.join(MINE)).unwrap();
        replace_experiment(&exp, &all.join("vecchia2"), "voce", "v1").unwrap();
        assert!(exp.join("tipo.txt").exists() && !exp.join(MINE).exists());

        // Dead before anything moved: the leftover goes, the experiment stays.
        std::fs::write(exp.join("G_latest.pth"), b"g").unwrap();
        let new = stage(&exp, "voce", "v2").unwrap();
        finish_replacing(&exp).unwrap();
        assert!(exp.join("G_latest.pth").exists() && !new.exists());
        std::fs::remove_dir_all(&all).unwrap();
    }

    #[test]
    fn data_without_a_noted_slicer_is_older() {
        let exp = folder("taglio");
        assert!(cut_by_older(&exp));
        std::fs::write(exp.join(SLICER_FILE), "1").unwrap();
        assert!(cut_by_older(&exp));
        std::fs::write(exp.join(SLICER_FILE), dati::SLICER.to_string()).unwrap();
        assert!(!cut_by_older(&exp));
        std::fs::remove_dir_all(&exp).unwrap();
    }

    #[test]
    fn a_replaced_run_is_set_aside_whole() {
        let all = folder("vecchi");
        let exp = all.join("voce");
        std::fs::create_dir_all(exp.join("pesi")).unwrap();
        std::fs::create_dir_all(exp.join("0_gt")).unwrap();
        std::fs::write(exp.join("pesi/voce_migliore.pth"), b"migliore").unwrap();
        std::fs::write(exp.join("G_latest.pth"), b"g").unwrap();
        let aside = aside_folder(&all, "voce").unwrap();
        move_run(&exp, &aside).unwrap();
        assert_eq!(std::fs::read(aside.join("pesi/voce_migliore.pth")).unwrap(), b"migliore");
        assert!(aside.join("G_latest.pth").exists() && !exp.join("G_latest.pth").exists() && exp.join("0_gt").exists());
        assert_ne!(aside_folder(&all, "voce").unwrap(), aside);

        // One that can't move: the ones before it come back.
        let blocked = all.join("bloccata");
        std::fs::write(exp.join("G_latest.pth"), b"g2").unwrap();
        std::fs::create_dir_all(exp.join("pesi")).unwrap();
        std::fs::create_dir_all(blocked.join("pesi/occupata")).unwrap();
        assert!(move_run(&exp, &blocked).is_err());
        assert_eq!(std::fs::read(exp.join("G_latest.pth")).unwrap(), b"g2");
        std::fs::remove_dir_all(&all).unwrap();
    }
}
