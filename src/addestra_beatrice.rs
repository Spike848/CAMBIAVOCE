//! Training Beatrice voices: its own Python (the trainer wants PyTorch 2.8
//! with torchaudio below 2.9), the official trainer at a fixed commit with
//! our preamble in front (progress, the PC modes, pause, stop), the
//! recordings cut into ~5 s pieces, and at the end the export to the
//! ONNX graphs the live engine runs (voci/NAME.beatrice).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use super::{
    Fermato, Guard, Job, MemoryWatch, PAUSE_ASKED, STOP, check_cuda, claim, clean_uv_cache, clear_running, duration, hand_controls, hidden, hold, kill_tree, log,
    no_cuda, nvidia, phase, pipe_lines, quick_output, root, run_captured, run_logged, safe, spawn, stopped, uv_command, with,
};
use crate::{dati, engine};

/// The trainer's commit the export was checked against (2.0.0-rc.0).
/// How the preamble's message on the card's memory starts.
const MEMORY_FULL: &str = "Memoria della scheda video finita";
/// How the preamble's message on PyTorch not seeing the card starts.
const NO_CUDA: &str = "PyTorch non vede la scheda video NVIDIA";
const TRAINER_REPO: &str = "fierce-cats/beatrice-trainer";
const TRAINER_COMMIT: &str = "f34836de014b86956096878aecb8d3b17feaaa0b";
const PREAMBLE: &str = include_str!("../addestramento/beatrice/preambolo.py");
const EXPORT: &str = include_str!("../addestramento/beatrice/export_onnx.py");

pub fn dir() -> PathBuf {
    root().join("beatrice")
}

fn python() -> PathBuf {
    dir().join("python").join(if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" })
}

fn trainer() -> PathBuf {
    dir().join("trainer")
}

pub fn ready() -> bool {
    python().exists() && dir().join("pronto.txt").exists() && trainer().join("beatrice_trainer").join("cambiavoce_train.py").exists()
}

pub fn info() -> String {
    std::fs::read_to_string(dir().join("pronto.txt")).unwrap_or_default().trim().to_owned()
}

/// Python, PyTorch 2.8, the trainer and its assets (about 4 GB, once).
pub fn setup() -> Result<()> {
    let dir = dir();
    std::fs::create_dir_all(&dir)?;
    let _ = std::fs::remove_file(dir.join("pronto.txt"));
    super::ensure_uv()?;
    stopped()?;
    phase("Preparo Beatrice", Some(0.05), "Python 3.12");
    log("Beatrice: creo il suo ambiente Python (separato da quello di RVC)…");
    let mut cmd = uv_command();
    cmd.args(["venv", "--allow-existing", "--python", "3.12"]).arg(dir.join("python"));
    run_logged(cmd, "uv venv")?;
    stopped()?;
    let card = nvidia();
    let index = match &card {
        Some(_) if super::compute_capability().is_some_and(|c| c < 7.0) => "https://download.pytorch.org/whl/cu126",
        Some(_) => "https://download.pytorch.org/whl/cu128",
        None => {
            log("Nessuna scheda NVIDIA: PyTorch per il processore (l'addestramento sarà molto lento).");
            "https://download.pytorch.org/whl/cpu"
        }
    };
    phase("Preparo Beatrice", Some(0.15), "PyTorch 2.8 (circa 3 GB)");
    log("Beatrice: installo PyTorch 2.8 e torchaudio…");
    let mut cmd = uv_command();
    cmd.args(["pip", "install", "--python"])
        .arg(python())
        .args(["torch==2.8.0", "torchaudio==2.8.0", "--index-url", index]);
    run_logged(cmd, "uv pip")?;
    stopped()?;
    phase("Preparo Beatrice", Some(0.55), "le altre librerie");
    // The versions the trainer and the export were tried with: a newer
    // onnx or onnxscript may not fit PyTorch 2.8's exporter.
    let mut cmd = uv_command();
    cmd.args(["pip", "install", "--python"]).arg(python()).args([
        "numpy==2.5.5",
        "tqdm==4.70.2",
        "tensorboard==2.22.0",
        "soundfile==0.14.0",
        "pyworld==0.3.5",
        "onnx==1.24.0",
        "onnx-ir==1.2.0",
        "onnxscript==0.7.2",
        "huggingface_hub==2.8.0",
    ]);
    run_logged(cmd, "uv pip")?;
    stopped()?;
    phase("Preparo Beatrice", Some(0.65), "l'addestratore e i suoi dati (circa 900 MB)");
    log(format!("Beatrice: scarico l'addestratore ufficiale ({TRAINER_REPO}, versione 2.0.0-rc.0)…"));
    // The folder as an argument, not inside the code: no quoting to get wrong.
    let script = format!(
        "import sys\nfrom huggingface_hub import snapshot_download\nsnapshot_download({TRAINER_REPO:?}, revision={TRAINER_COMMIT:?}, local_dir=sys.argv[1])"
    );
    let mut cmd = Command::new(python());
    cmd.args(["-c", &script])
        .arg(trainer())
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .env("PYTHONIOENCODING", "utf-8");
    run_logged(cmd, "scarico")?;
    // The trainer finds its own folder by a .git in it.
    std::fs::create_dir_all(trainer().join(".git"))?;
    write_scripts()?;
    phase("Preparo Beatrice", Some(0.95), "controllo");
    let mut cmd = Command::new(python());
    cmd.args([
        "-c",
        "import torch, torchaudio, pyworld, onnx\nok = torch.cuda.is_available()\nif ok: (torch.ones(8, device='cuda') * 2).sum().item()\nprint('PyTorch %s, %s' % (torch.__version__, ('CUDA: ' + torch.cuda.get_device_name(0)) if ok else 'senza CUDA'))",
    ])
    .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    let (status, out, err) = run_captured(cmd, "Python di Beatrice", Duration::from_secs(600))?;
    let text = out.trim().to_owned();
    if !status.success() || text.is_empty() {
        bail!("PyTorch di Beatrice non si carica: {}", err.trim());
    }
    log(format!("Beatrice pronto: {text}"));
    if let Some((name, _)) = &card
        && text.ends_with("senza CUDA")
    {
        bail!("{}", no_cuda(name, "Reinstalla Beatrice"));
    }
    std::fs::write(dir.join("pronto.txt"), text)?;
    clean_uv_cache();
    Ok(())
}

/// Our preamble in front of the official trainer, and the export script.
fn write_scripts() -> Result<()> {
    let original = trainer().join("beatrice_trainer").join("__main__.py");
    let text = std::fs::read_to_string(&original).with_context(|| format!("{}", original.display()))?;
    std::fs::write(trainer().join("beatrice_trainer").join("cambiavoce_train.py"), format!("{PREAMBLE}{text}"))?;
    std::fs::write(dir().join("export_onnx.py"), EXPORT)?;
    Ok(())
}

fn write_wav(path: &Path, samples: &[f32], sr: u32) -> Result<()> {
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    let data = (samples.len() * 2) as u32;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sr.to_le_bytes());
    bytes.extend_from_slice(&(sr * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for v in samples {
        bytes.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// The recordings in pieces of 2-5 s of voice (the trainer takes 4 s at a
/// time, and with few long files its loader leaves the card idle), copied
/// until there are at least 150.
fn prepare(files: &[PathBuf], out: &Path) -> Result<f64> {
    std::fs::create_dir_all(out)?;
    let mut written = Vec::new();
    let mut seconds = 0.0;
    for (k, file) in files.iter().enumerate() {
        hold()?;
        phase("Preparo gli audio", Some(k as f32 / files.len() as f32), file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
        let long = dati::duration(file);
        if long > 3600.0 {
            log(format!("{} dura {:.0} minuti: lo preparo a blocchi di 10 minuti.", file.display(), long / 60.0));
        }
        let (mut kept, mut total) = (0.0, 0.0);
        // Long files in windows of ten minutes, so the copies stay small.
        let done = dati::decode_windows(file, |audio, sr| {
            hold()?;
            let mut audio = audio.to_vec();
            dati::high_pass(&mut audio, sr);
            kept += dati::voice_seconds(&audio, sr);
            total += audio.len() as f64 / f64::from(sr);
            let piece = 5 * sr as usize;
            for (a, b) in dati::slice(&audio, sr) {
                let mut start = a;
                while start < b {
                    let end = (start + piece).min(b);
                    // A last bit shorter than 2 s goes with the one before.
                    let end = if b - end < 2 * sr as usize { b } else { end };
                    if end - start >= sr as usize / 2 {
                        let path = out.join(format!("{k:03}-{:05}.wav", written.len()));
                        write_wav(&path, &audio[start..end], sr)?;
                        seconds += (end - start) as f64 / f64::from(sr);
                        written.push(path);
                    }
                    start = end;
                }
            }
            Ok(())
        });
        match done {
            Ok(result) => result?,
            Err(e) => log(format!("Salto {}: {e:#}", file.display())),
        }
        // With many files only those that lost a lot: the log is short.
        if total > 0.0 && (files.len() <= 20 || kept < total / 2.0) {
            let shown = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            log(dati::kept_line(&shown, kept, total));
        }
    }
    if written.is_empty() {
        bail!("nessun pezzo di voce negli audio");
    }
    let original = written.len();
    let mut copy = 1;
    while written.len() < 150 {
        for i in 0..original {
            let to = out.join(format!("copia{copy}-{i:05}.wav"));
            std::fs::copy(&written[i], &to)?;
            written.push(to);
        }
        copy += 1;
    }
    log(format!(
        "{} pezzi di voce ({:.1} minuti){}.",
        original,
        seconds / 60.0,
        if written.len() > original { format!(", ripetuti fino a {} file per tenere occupata la scheda", written.len()) } else { String::new() }
    ));
    Ok(seconds)
}

/// The trainer's check at the first and the last step converts its own
/// example files whole, in one go: on the card that takes all its memory
/// for a moment (16 GB seen), and its score isn't used here. It gets one
/// 2 s piece of this voice instead.
fn short_test(pieces: &Path, test: &Path) -> Result<()> {
    let _ = std::fs::remove_dir_all(test);
    std::fs::create_dir_all(test)?;
    let mut wavs: Vec<PathBuf> = std::fs::read_dir(pieces)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wav")))
        .collect();
    wavs.sort();
    let first = wavs.first().context("nessun pezzo di voce per la prova")?;
    let (audio, sr) = dati::decode(first)?;
    let end = audio.len().min(2 * sr as usize);
    write_wav(&test.join("prova.wav"), &audio[..end], sr)
}

fn config(job: &Job, path: &Path, test: &Path, exp: &Path, resume: bool) -> Result<()> {
    let t = trainer();
    let mut h: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(t.join("assets").join("default_config.json"))?)?;
    let steps = job.steps.clamp(500, 100_000);
    let set = |h: &mut serde_json::Map<String, serde_json::Value>, k: &str, v: serde_json::Value| {
        h.insert(k.to_owned(), v);
    };
    set(&mut h, "n_steps", steps.into());
    // The warmup of the first run, kept: a different one on resuming (with
    // other steps asked) would bend the learning rate's curve midway.
    let kept = exp.join("riscaldamento.txt");
    let warmup = match std::fs::read_to_string(&kept).ok().and_then(|s| s.trim().parse::<u32>().ok()) {
        Some(w) if resume => w,
        _ => {
            let w = (steps / 2).min(5000);
            std::fs::write(&kept, w.to_string())?;
            w
        }
    };
    set(&mut h, "warmup_steps", warmup.into());
    set(&mut h, "batch_size", job.batch.clamp(1, 32).into());
    set(&mut h, "save_interval", ((steps / 10).max(500) / 100 * 100).into());
    set(&mut h, "evaluation_interval", (steps + 1).into());
    // Each loader process loads PyTorch again: two are enough.
    set(&mut h, "num_workers", 2.into());
    for (key, rel) in [
        ("phone_extractor_file", "assets/pretrained/122_checkpoint_03000000.pt"),
        ("pitch_estimator_file", "assets/pretrained/104_3_checkpoint_00300000.pt"),
        ("pretrained_file", "assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz"),
        ("in_ir_wav_dir", "assets/ir"),
        ("in_noise_wav_dir", "assets/noise"),
        ("in_test_wav_dir", "assets/test"),
    ] {
        let current = h.get(key).and_then(|v| v.as_str()).unwrap_or(rel).to_owned();
        set(&mut h, key, t.join(current).display().to_string().into());
    }
    set(&mut h, "in_test_wav_dir", test.display().to_string().into());
    std::fs::write(path, serde_json::to_string_pretty(&h)?)?;
    Ok(())
}

/// The folders in a voice's experiment: the pieces, the new ones being
/// made, the old ones during a swap, the trainer's saves.
const DATA: &str = "dati";
const NEW_DATA: &str = "dati-nuovi";
const OLD_DATA: &str = "dati-vecchi";
const OUT: &str = "uscita";
/// The audio the pieces come from; for the new ones, written once they
/// are all there.
const SIGN: &str = "dati.txt";
const NEW_SIGN: &str = "dati-nuovi.txt";
/// How things were before a swap, there only while it goes on.
const SWAP: &str = "scambio.json";

/// Written whole or not at all, also if the PC goes off.
fn write_whole(path: &Path, text: &str) -> Result<()> {
    use std::io::Write as _;
    let temp = path.with_extension("tmp");
    let mut file = std::fs::File::create(&temp).with_context(|| format!("non scrivo {}", temp.display()))?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&temp, path).with_context(|| format!("non scrivo {}", path.display()))
}

/// Renames a folder; tried for a second, as an antivirus or the search
/// index may hold a file in it for a moment.
fn move_folder(from: &Path, to: &Path) -> Result<()> {
    let mut tries = 0;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if tries >= 5 || e.kind() == std::io::ErrorKind::NotFound => {
                return Err(e).with_context(|| format!("non sposto {} in {}", from.display(), to.display()));
            }
            Err(_) => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
}

fn remove_folder(path: &Path) -> Result<()> {
    if path.exists() {
        std::fs::remove_dir_all(path).with_context(|| format!("non svuoto {} (è aperta in un altro programma?)", path.display()))?;
    }
    Ok(())
}

/// A day (UTC) as 2026-12-22, from the days since 1970.
fn date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{:02}", doy - (153 * mp + 2) / 5 + 1)
}

/// The name for the old saves' folder, one not used yet.
fn aside_name(exp: &Path) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let base = format!("{OUT}-vecchia-{}", date((now / 86_400) as i64));
    let mut name = base.clone();
    let mut n = 2;
    while exp.join(&name).exists() {
        name = format!("{base}-{n}");
        n += 1;
    }
    name
}

/// Undoes a swap that didn't get to its end (an error, or the app closed
/// midway). Every step looks at what is there, so it can be cut short and
/// done again too.
fn undo_swap(exp: &Path) -> Result<()> {
    let journal = exp.join(SWAP);
    let text = match std::fs::read_to_string(&journal) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("non leggo {}", journal.display())),
    };
    let before: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("{} è rovinato", journal.display()))?;
    let (data, new, old) = (exp.join(DATA), exp.join(NEW_DATA), exp.join(OLD_DATA));
    let had_data = before["dati"].as_bool().unwrap_or(true);
    // The new pieces in place already: back to where they were made.
    if data.exists() && !new.exists() && (old.exists() || !had_data) {
        move_folder(&data, &new)?;
    }
    if old.exists() {
        move_folder(&old, &data)?;
    }
    if let Some(name) = before["salvataggi"].as_str() {
        let aside = exp.join(name);
        if aside.exists() {
            move_folder(&aside, &exp.join(OUT))?;
        }
    }
    match before["firma"].as_str() {
        Some(sign) => write_whole(&exp.join(SIGN), sign)?,
        None if exp.join(SIGN).exists() => std::fs::remove_file(exp.join(SIGN))?,
        None => {}
    }
    std::fs::remove_file(&journal).with_context(|| format!("non tolgo {}", journal.display()))
}

/// The new pieces in the place of the old, and the old saves in a folder
/// with the date, which is returned: all of it or nothing. It is done when
/// the note on how things were goes.
fn swap_in(exp: &Path, sign: &str) -> Result<Option<PathBuf>> {
    let (data, new, old, out) = (exp.join(DATA), exp.join(NEW_DATA), exp.join(OLD_DATA), exp.join(OUT));
    remove_folder(&old)?;
    let aside = out.exists().then(|| aside_name(exp));
    let before = serde_json::json!({
        "dati": data.exists(),
        "salvataggi": aside,
        "firma": std::fs::read_to_string(exp.join(SIGN)).ok(),
    });
    let journal = exp.join(SWAP);
    write_whole(&journal, &before.to_string())?;
    let moved = (|| {
        if data.exists() {
            move_folder(&data, &old)?;
        }
        if let Some(name) = &aside {
            move_folder(&out, &exp.join(name))?;
        }
        move_folder(&new, &data)?;
        write_whole(&exp.join(SIGN), sign)?;
        std::fs::remove_file(&journal).with_context(|| format!("non tolgo {}", journal.display()))
    })();
    if let Err(e) = moved {
        if let Err(undo) = undo_swap(exp) {
            bail!(
                "non riesco a mettere i nuovi pezzi al loro posto ({e:#}) né a rimettere tutto com'era ({undo:#}): non toccare {}, al prossimo avvio dell'addestramento ci riprovo",
                exp.display()
            );
        }
        return Err(e.context("non riesco a mettere i nuovi pezzi al loro posto: pezzi e salvataggi di prima sono rimasti com'erano. Chiudi le finestre e i programmi aperti su quella cartella e riprova"));
    }
    let _ = std::fs::remove_dir_all(&old);
    let _ = std::fs::remove_file(exp.join(NEW_SIGN));
    Ok(aside.map(|name| exp.join(name)))
}

/// New pieces made by `make` beside the old ones, then swapped in. Till
/// then the old pieces and saves aren't touched. Pieces already made from
/// this audio, whose swap didn't work, are taken as they are.
fn renew(exp: &Path, name: &str, sign: &str, make: impl FnOnce(&Path) -> Result<()>) -> Result<Option<PathBuf>> {
    let new = exp.join(NEW_DATA);
    let made = std::fs::read_to_string(exp.join(NEW_SIGN)).is_ok_and(|s| s == sign) && new.join(name).is_dir();
    if !made {
        if exp.join(NEW_SIGN).exists() {
            std::fs::remove_file(exp.join(NEW_SIGN))?;
        }
        remove_folder(&new)?;
        std::fs::create_dir_all(&new)?;
        make(&new.join(name))?;
        write_whole(&exp.join(NEW_SIGN), sign)?;
    }
    swap_in(exp, sign)
}

/// What is noted with the pieces: the audio they come from and, on the last
/// line, the slicer that cut them.
fn noted(sign: &str) -> String {
    format!("{sign}taglio {}\n", dati::SLICER)
}

/// The note's audio and its slicer; none for pieces from before it was noted.
fn read_note(note: &str) -> (&str, Option<u32>) {
    let body = note.strip_suffix('\n').unwrap_or(note);
    let start = body.rfind('\n').map_or(0, |i| i + 1);
    match body[start..].strip_prefix("taglio ").and_then(|v| v.parse().ok()) {
        Some(version) => (&note[..start], Some(version)),
        None => (note, None),
    }
}

pub fn run(job: &Job) -> Result<()> {
    let name = safe(&job.name);
    let exp = super::experiment(&format!("{name}-beatrice"));
    log(format!("— {name}: Beatrice · {} passi, batch {} —", job.steps, job.batch));
    claim(&exp, &job.name)?;
    if !ready() {
        bail!("prima prepara Beatrice (il suo Python e l'addestratore)");
    }
    let card = check_cuda(&info(), "Reinstalla Beatrice")?;
    let files = dati::audio_files(&job.dataset);
    if files.is_empty() {
        bail!("nessun audio in {} ({})", job.dataset.display(), dati::AUDIO.join(", "));
    }
    let voices = engine::home().join("voci");
    let target = voices.join(format!("{name}.beatrice"));
    let mine = exp.join("voce-di-questo-addestramento.txt");
    if target.exists() && !mine.exists() {
        bail!("in voci c'è già una voce «{name}.beatrice» che non viene da qui: scegli un altro nome");
    }
    write_scripts()?;
    let out = exp.join(OUT);
    let data = exp.join(DATA);
    undo_swap(&exp).context("lo scambio dei pezzi interrotto l'altra volta non si annulla")?;
    // Only the audio counts: RVC's version and rate don't touch Beatrice.
    // The old signature had them on its first line, and is taken too.
    let sign = super::files_signature(&files);
    let note = std::fs::read_to_string(exp.join(SIGN)).unwrap_or_default();
    let (made, slicer) = read_note(&note);
    let same = made == sign || made.split_once('\n').is_some_and(|(kind, rest)| kind.starts_with("versione ") && rest == sign);
    if same && data.join(&name).is_dir() {
        log("Pezzi già preparati da quegli audio: li riuso.");
        if slicer.is_none_or(|v| v < dati::SLICER) {
            log("Questi pezzi li ha preparati una versione precedente, che poteva scartare le voci registrate basse: per rifarli aggiungi, togli o rinomina un file audio (l'addestramento riparte da zero, i salvataggi di prima restano da parte).");
        }
        if made != sign {
            write_whole(&exp.join(SIGN), &sign)?;
        }
        // What an interrupted preparation or an old swap left.
        for folder in [NEW_DATA, OLD_DATA] {
            let _ = std::fs::remove_dir_all(exp.join(folder));
        }
        let _ = std::fs::remove_file(exp.join(NEW_SIGN));
    } else {
        std::fs::create_dir_all(&exp)?;
        if out.exists() {
            log("Audio cambiati: preparo i nuovi pezzi; finché non sono pronti i salvataggi di prima non si toccano.");
        }
        if let Some(aside) = renew(&exp, &name, &noted(&sign), |to| prepare(&files, to).map(drop))? {
            log(format!(
                "Riparto da zero (Beatrice costruisce i suoi suoni di riferimento dai dati). I salvataggi di prima restano in {}: se non ti servono puoi cancellarli.",
                aside.display()
            ));
        }
    }
    if job.fresh && out.exists() {
        log("Riparto da zero.");
        std::fs::remove_dir_all(&out)?;
    }
    let cfg = exp.join("config.json");
    let test = exp.join("prova-breve");
    short_test(&data.join(&name), &test)?;
    phase("Addestro Beatrice", None, "controllo l'ultimo salvataggio");
    let mut resume = usable_latest(&out, whole_gzip)?;
    config(job, &cfg, &test, &exp, resume)?;
    std::fs::create_dir_all(&voices)?;
    let stop_file = exp.join("STOP");
    let _ = std::fs::remove_file(&stop_file);
    claim(&exp, &job.name)?;
    std::fs::write(&mine, format!("{name}.beatrice"))?;
    let started = Instant::now();
    let mut attempt = 0;
    loop {
        attempt += 1;
        if attempt > 1 {
            phase("Addestro Beatrice", None, "controllo l'ultimo salvataggio");
            resume = usable_latest(&out, whole_gzip)?;
        }
        phase("Addestro Beatrice", Some(0.0), if resume { "riprendo dall'ultimo salvataggio" } else { "avvio (la prima volta prepara i suoi dati)" });
        match train(&exp, &out, &data, &cfg, resume, card)? {
            Outcome::Done => break,
            Outcome::Stopped => {
                // The stop is done: the short export that follows must not
                // be killed by it, it gives the voice learned so far.
                STOP.store(false, Ordering::SeqCst);
                if saves(&out)?.is_empty() {
                    log("Fermato prima del primo salvataggio: nessuna voce da esportare.");
                    return Err(Fermato.into());
                }
                log("Fermato: esporto la voce fin qui; l'addestramento riprende da qui la prossima volta.");
                break;
            }
            // Out of the card's memory it would only fail again the same way.
            Outcome::Crashed(why)
                if attempt < 4
                    && !why.starts_with(MEMORY_FULL)
                    && !why.starts_with(NO_CUDA)
                    && saves(&out).is_ok_and(|s| !s.is_empty())
                    && !STOP.load(Ordering::SeqCst) =>
            {
                log(format!("L'addestramento si è interrotto ({why}): riprendo dall'ultimo salvataggio."));
                std::thread::sleep(Duration::from_secs(5));
                // Stopped meanwhile: no Python started only to stop it.
                if STOP.load(Ordering::SeqCst) {
                    STOP.store(false, Ordering::SeqCst);
                    log("Fermato: esporto la voce fin qui; l'addestramento riprende da qui la prossima volta.");
                    break;
                }
            }
            Outcome::Crashed(why) => bail!("l'addestramento di Beatrice si è interrotto: {why}"),
        }
    }
    let checkpoint = out.join(LATEST);
    phase("Esporto la voce", None, "controllo l'ultimo salvataggio");
    if !usable_latest(&out, whole_gzip)? {
        bail!("nessun salvataggio intero da esportare");
    }
    export(&checkpoint, &target)?;
    with(|s| s.voice = Some(format!("{name}.beatrice")));
    log(format!("Voce pronta: {name}.beatrice ({} in tutto).", duration(started.elapsed().as_secs_f64())));
    Ok(())
}

const LATEST: &str = "checkpoint_latest.pt.gz";

/// How a save is; a check that can't be made is an error, not one of these.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Save {
    Whole,
    Damaged,
}

/// The exit code of [CHECK] for a damaged save: Python's own failures give
/// others.
const DAMAGED: i32 = 65;
/// Reads a save to its end. An empty one gives no error, but isn't whole.
const CHECK: &str = "import gzip, sys, zlib
try:
    size = 0
    with gzip.open(sys.argv[1], 'rb') as f:
        while part := f.read(1 << 24):
            size += len(part)
    code = 0 if size else 65
except (EOFError, gzip.BadGzipFile, zlib.error):
    code = 65
except BaseException as e:
    sys.stdout.buffer.write(repr(e).encode('utf-8', 'replace'))
    code = 1
sys.stdout.flush()
sys.exit(code)
";

/// Whether a save is whole or cut short by a crash, read by Beatrice's
/// Python (on the processor).
fn whole_gzip(path: &Path) -> Result<Save> {
    check_gzip(&python(), path)
}

fn check_gzip(python: &Path, path: &Path) -> Result<Save> {
    let mut cmd = Command::new(python);
    cmd.args(["-I", "-c", CHECK]).arg(path).env("CUDA_VISIBLE_DEVICES", "");
    let why = match quick_output(&mut cmd, Duration::from_secs(600)) {
        Some((status, _)) if status.success() => return Ok(Save::Whole),
        Some((status, _)) if status.code() == Some(DAMAGED) => return Ok(Save::Damaged),
        Some((status, said)) => format!("{status} {}", String::from_utf8_lossy(&said).chars().take(300).collect::<String>()),
        None => "Python non parte o non finisce in 10 minuti".to_owned(),
    };
    bail!(
        "non riesco a controllare il salvataggio {} ({}): non ho toccato niente. Chiudi i programmi che usano molta memoria o quel file e riprova, l'addestramento riprende da lì",
        path.display(),
        why.trim()
    )
}

/// The trainer's saves: the latest first, then the numbered, newest first.
fn saves(out: &Path) -> Result<Vec<PathBuf>> {
    let unread = || format!("non leggo i salvataggi in {}", out.display());
    let dir = match std::fs::read_dir(out) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(unread),
    };
    let mut found = Vec::new();
    for e in dir {
        let e = e.with_context(unread)?;
        let n = e.file_name().to_string_lossy().into_owned();
        if n.starts_with("checkpoint_") && n.ends_with(".pt.gz") {
            found.push((n == LATEST, e.metadata().and_then(|m| m.modified()).with_context(unread)?, e.path()));
        }
    }
    found.sort_by(|a, b| b.cmp(a));
    Ok(found.into_iter().map(|(_, _, path)| path).collect())
}

/// A damaged save renamed, so that neither the trainer nor [prune] takes it
/// for one of theirs.
fn set_damaged_aside(save: &Path) -> Result<PathBuf> {
    let name = save.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut to = save.with_file_name(format!("rovinato-{name}"));
    let mut n = 2;
    while to.exists() {
        to = save.with_file_name(format!("rovinato-{n}-{name}"));
        n += 1;
    }
    std::fs::rename(save, &to).with_context(|| format!("non rinomino il salvataggio rovinato {}", save.display()))?;
    Ok(to)
}

/// checkpoint_latest whole, or else the newest whole numbered save copied
/// in its place; false if there is none. The damaged ones are renamed, and
/// only once every check needed has given an answer: an error before
/// leaves all as it was.
fn usable_latest(out: &Path, check: impl Fn(&Path) -> Result<Save>) -> Result<bool> {
    let latest = out.join(LATEST);
    let mut damaged = Vec::new();
    let mut whole = None;
    for save in saves(out)? {
        match check(&save)? {
            Save::Whole => {
                whole = Some(save);
                break;
            }
            Save::Damaged => damaged.push(save),
        }
    }
    if whole.as_ref() == Some(&latest) {
        return Ok(true);
    }
    // Copied under another name first: a full disk stops here.
    let copy = out.join("copia-salvataggio.tmp");
    if let Some(save) = &whole
        && let Err(e) = std::fs::copy(save, &copy)
    {
        let _ = std::fs::remove_file(&copy);
        return Err(e).with_context(|| format!("non copio il salvataggio {}: quelli che c'erano non li ho toccati", save.display()));
    }
    for save in &damaged {
        match set_damaged_aside(save) {
            Ok(to) => log(format!("Un salvataggio di Beatrice è incompleto: non lo uso, resta come {}.", to.display())),
            Err(e) => {
                let _ = std::fs::remove_file(&copy);
                return Err(e);
            }
        }
    }
    let Some(save) = whole else {
        if !damaged.is_empty() {
            log("Non c'è un salvataggio intero di Beatrice.");
        }
        return Ok(false);
    };
    std::fs::rename(&copy, &latest).with_context(|| format!("non metto il salvataggio in {}", latest.display()))?;
    log(format!("Riprendo dal salvataggio {}.", save.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
    Ok(true)
}

/// The trainer keeps every save (220 MB each): the latest stays, and the
/// newest numbered one too, in case the latest was cut short by a crash.
/// The newest paraphernalia_ folder stays: the export reads the voices'
/// names and average pitch from it.
fn prune(out: &Path, min_age: Duration) {
    let Ok(dir) = std::fs::read_dir(out) else { return };
    let entries: Vec<_> = dir.flatten().collect();
    let newest_of = |prefix: &str| {
        entries
            .iter()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.starts_with(prefix) && n != "checkpoint_latest.pt.gz"
            })
            .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
            .map(|e| e.file_name())
    };
    let newest = newest_of("paraphernalia_");
    let newest_save = newest_of("checkpoint_");
    for e in entries.iter() {
        let name = e.file_name().to_string_lossy().into_owned();
        let numbered = (name.starts_with("checkpoint_") && name != "checkpoint_latest.pt.gz" && Some(e.file_name()) != newest_save)
            || (name.starts_with("paraphernalia_") && Some(e.file_name()) != newest);
        let old = e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|d| d >= min_age));
        if numbered && old {
            let path = e.path();
            let _ = if path.is_dir() { std::fs::remove_dir_all(&path) } else { std::fs::remove_file(&path) };
        }
    }
}

enum Outcome {
    Done,
    Stopped,
    Crashed(String),
}

fn train(exp: &Path, out: &Path, data: &Path, cfg: &Path, resume: bool, card: bool) -> Result<Outcome> {
    let mut cmd = Command::new(python());
    cmd.arg("-u")
        .arg(trainer().join("beatrice_trainer").join("cambiavoce_train.py"))
        .arg("-d")
        .arg(data)
        .arg("-o")
        .arg(out)
        .arg("-c")
        .arg(cfg)
        .current_dir(trainer())
        .env("CV_EXP", exp)
        .env("CV_OUT", out)
        .env("TORCH_HOME", dir().join("torch"))
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONWARNINGS", "ignore")
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .env("CV_NVIDIA", if card { "1" } else { "0" })
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if resume {
        cmd.arg("-r");
    }
    hidden(&mut cmd);
    hand_controls(exp)?;
    let child = match spawn(&mut cmd) {
        Ok(c) => c,
        Err(e) => {
            clear_running();
            return Err(e).context("Python di Beatrice non parte");
        }
    };
    let mut child = Guard { child, running: true };
    let watch = MemoryWatch::start();
    let stopped_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let last_error = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let readers = {
        let (stopped_flag, last_error) = (stopped_flag.clone(), last_error.clone());
        pipe_lines(&mut child, move |line: String| {
            let line = line.trim_end().to_owned();
            if line.is_empty() {
                return;
            }
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
                // The trainer's own lines: errors kept for the message.
                if line.contains("Error") || line.contains("error:") {
                    if let Ok(mut e) = last_error.lock() {
                        // Our own Italian explanation, if it came, stays.
                        if !e.starts_with(MEMORY_FULL) && !e.starts_with(NO_CUDA) {
                            *e = line.chars().take(300).collect();
                        }
                    }
                }
                if !line.starts_with("  ") && line.len() < 400 {
                    log(format!("  {line}"));
                }
                return;
            };
            let num = |k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
            let text = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or_default().to_owned();
            match v.get("t").and_then(|t| t.as_str()).unwrap_or_default() {
                "bpasso" => {
                    let (step, steps, from, secs) = (num("passo"), num("passi").max(1.0), num("da"), num("secondi"));
                    let rate = secs / (step - from).max(1.0);
                    let left = (steps - step).max(0.0) * rate;
                    phase(
                        "Addestro Beatrice",
                        Some((step / steps) as f32),
                        format!("passo {step:.0} di {steps:.0} · {:.2} s a passo · mancano {}", rate, duration(left)),
                    );
                }
                "modo" => log(format!("Modalità: {}", text("nome"))),
                "pausa" => {
                    with(|s| s.paused = true);
                    phase("In pausa", None, "la scheda video non calcola (la sua memoria resta occupata); «Riprendi» per continuare");
                    log("In pausa.");
                }
                "ripreso" => {
                    with(|s| s.paused = false);
                    log("Ripreso.");
                }
                "fermato" => stopped_flag.store(true, Ordering::SeqCst),
                "info" => log(text("msg")),
                "errore" => {
                    let msg = text("msg");
                    log(msg.clone());
                    if let Ok(mut e) = last_error.lock() {
                        *e = msg;
                    }
                }
                _ => {}
            }
        })
    };
    let mut asked: Option<Instant> = None;
    let mut pruned = Instant::now();
    let code = loop {
        if let Some(code) = child.try_wait()? {
            break code;
        }
        if pruned.elapsed() > Duration::from_secs(30) {
            pruned = Instant::now();
            prune(out, Duration::from_secs(60));
        }
        if STOP.load(Ordering::SeqCst) && asked.is_none() {
            asked = Some(Instant::now());
            let _ = std::fs::write(exp.join("STOP"), b"");
            let _ = std::fs::remove_file(exp.join("PAUSA"));
            phase("Fermo l'addestramento", None, "salvo dove è arrivato");
        }
        if asked.is_some_and(|t| t.elapsed() > Duration::from_secs(180)) {
            log("Non si ferma: lo chiudo (riprende dall'ultimo salvataggio).");
            kill_tree(&mut child);
        }
        std::thread::sleep(Duration::from_millis(250));
    };
    drop(watch);
    for r in readers {
        let _ = r.join();
    }
    // After a crash the older saves stay till one has been checked: the
    // newest may be the one cut short.
    if code.success() {
        prune(out, Duration::ZERO);
    }
    clear_running();
    with(|s| s.paused = false);
    PAUSE_ASKED.store(false, Ordering::SeqCst);
    let _ = std::fs::remove_file(exp.join("STOP"));
    let _ = std::fs::remove_file(exp.join("PAUSA"));
    if stopped_flag.load(Ordering::SeqCst) || (asked.is_some() && STOP.load(Ordering::SeqCst)) {
        return Ok(Outcome::Stopped);
    }
    if code.success() {
        return Ok(Outcome::Done);
    }
    let why = last_error.lock().map(|e| e.clone()).unwrap_or_default();
    let crashed = code.code().is_some_and(|c| matches!(c as u32, 0xC000_0005 | 0xC000_0409 | 0xC000_00FD | 0xC000_012D));
    Ok(Outcome::Crashed(if crashed {
        "Python si è chiuso di colpo, di solito per la memoria virtuale di Windows finita".to_owned()
    } else if why.is_empty() {
        format!("{code}")
    } else {
        why
    }))
}

/// The checkpoint to the live engine's graphs, on the processor.
fn export(checkpoint: &Path, target: &Path) -> Result<()> {
    phase("Esporto la voce", None, "i grafi ONNX per il cambiavoce dal vivo");
    log("Esporto la voce per il cambiavoce dal vivo…");
    let temp = target.with_extension("beatrice-nuova");
    let _ = std::fs::remove_dir_all(&temp);
    let mut cmd = Command::new(python());
    cmd.arg(dir().join("export_onnx.py"))
        .arg("--checkpoint")
        .arg(checkpoint)
        .arg("--out-dir")
        .arg(&temp)
        .arg("--trainer-dir")
        .arg(trainer())
        .args(["--kv-cap", "400"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONWARNINGS", "ignore");
    run_logged(cmd, "esportazione")?;
    let _ = std::fs::remove_file(temp.join("dsp_consts.pt"));
    if !crate::beatrice::is_voice(&temp) {
        bail!("l'esportazione non ha prodotto i grafi");
    }
    // The old voice set aside, the new one in its place, then the old one
    // gone: never a moment without a working voice.
    let old = target.with_extension("beatrice-vecchia");
    let _ = std::fs::remove_dir_all(&old);
    let had = target.exists();
    if had {
        std::fs::rename(target, &old).with_context(|| format!("non sostituisco {} (è in uso?)", target.display()))?;
    }
    if let Err(e) = std::fs::rename(&temp, target) {
        if had {
            let _ = std::fs::rename(&old, target);
        }
        return Err(e).with_context(|| format!("non metto la nuova voce in {}", target.display()));
    }
    if had {
        let _ = std::fs::remove_dir_all(&old);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An experiment with old pieces and saves, gone at the end.
    struct Exp(PathBuf);
    impl Exp {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("cambiavoce-beatrice-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(path.join(DATA).join("voce")).unwrap();
            std::fs::create_dir_all(path.join(OUT)).unwrap();
            std::fs::write(path.join(DATA).join("voce/vecchio.wav"), "v").unwrap();
            std::fs::write(path.join(OUT).join("checkpoint_latest.pt.gz"), "c").unwrap();
            std::fs::write(path.join(SIGN), "prima").unwrap();
            Self(path)
        }

        fn as_before(&self) -> bool {
            self.0.join(DATA).join("voce/vecchio.wav").exists()
                && !self.0.join(DATA).join("voce/nuovo.wav").exists()
                && self.0.join(OUT).join("checkpoint_latest.pt.gz").exists()
                && std::fs::read_to_string(self.0.join(SIGN)).unwrap() == "prima"
                && !self.0.join(SWAP).exists()
                && !self.0.join(OLD_DATA).exists()
        }
    }
    impl Drop for Exp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A second of synthetic voice cut and written as a new piece.
    fn make(to: &Path) -> Result<()> {
        std::fs::create_dir_all(to)?;
        let audio: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        let (a, b) = dati::slice(&audio, 8000)[0];
        write_wav(&to.join("nuovo.wav"), &audio[a..b], 8000)
    }

    #[test]
    fn new_pieces_go_in_and_old_saves_stay_aside() {
        let e = Exp::new("scambio");
        for n in 1..=2 {
            let aside = renew(&e.0, "voce", "dopo", make).unwrap().unwrap();
            assert!(aside.join("checkpoint_latest.pt.gz").exists());
            assert_eq!(aside.display().to_string().ends_with("-2"), n == 2);
            assert!(!e.0.join(OUT).exists());
            assert_eq!(dati::decode(&e.0.join(DATA).join("voce/nuovo.wav")).unwrap().0.len(), 8000);
            assert!(!e.0.join(DATA).join("voce/vecchio.wav").exists());
            assert_eq!(std::fs::read_to_string(e.0.join(SIGN)).unwrap(), "dopo");
            for left in [NEW_DATA, OLD_DATA, NEW_SIGN, SWAP] {
                assert!(!e.0.join(left).exists(), "{left}");
            }
            // Again the same day, with new saves.
            std::fs::create_dir_all(e.0.join(OUT)).unwrap();
            std::fs::write(e.0.join(OUT).join("checkpoint_latest.pt.gz"), "c").unwrap();
        }
    }

    #[test]
    fn a_failed_preparation_touches_nothing() {
        let e = Exp::new("fermato");
        let stopped = renew(&e.0, "voce", "dopo", |to| {
            make(to)?;
            Err(Fermato.into())
        });
        assert!(stopped.unwrap_err().is::<Fermato>());
        assert!(e.as_before());
        // Half-made pieces are not taken for whole ones.
        renew(&e.0, "voce", "dopo", |to| {
            assert!(!to.exists());
            make(to)
        })
        .unwrap();
    }

    #[test]
    fn a_failed_move_puts_everything_back() {
        let e = Exp::new("spostamento");
        // No new pieces to move: the last of the moves fails.
        let error = format!("{:#}", swap_in(&e.0, "dopo").unwrap_err());
        assert!(error.contains("sono rimasti com'erano"), "{error}");
        assert!(e.as_before());
    }

    #[test]
    fn a_crash_at_any_step_is_undone() {
        for step in 0..=4 {
            for had_data in [true, false] {
                let e = Exp::new(&format!("crollo-{step}-{had_data}"));
                let at = |n: &str| e.0.join(n);
                if !had_data {
                    std::fs::remove_dir_all(at(DATA)).unwrap();
                }
                make(&at(NEW_DATA).join("voce")).unwrap();
                write_whole(&at(NEW_SIGN), "dopo").unwrap();
                let note = serde_json::json!({ "dati": had_data, "salvataggi": "uscita-vecchia-x", "firma": "prima" });
                write_whole(&at(SWAP), &note.to_string()).unwrap();
                if step >= 1 && had_data {
                    std::fs::rename(at(DATA), at(OLD_DATA)).unwrap();
                }
                if step >= 2 {
                    std::fs::rename(at(OUT), at("uscita-vecchia-x")).unwrap();
                }
                if step >= 3 {
                    std::fs::rename(at(NEW_DATA), at(DATA)).unwrap();
                }
                if step >= 4 {
                    write_whole(&at(SIGN), "dopo").unwrap();
                }
                undo_swap(&e.0).unwrap();
                assert!(at(OUT).join("checkpoint_latest.pt.gz").exists());
                assert_eq!(at(DATA).exists(), had_data);
                assert!(!had_data || e.as_before(), "step {step}");
                // The new pieces are whole: swapped in without making them again.
                renew(&e.0, "voce", "dopo", |_| bail!("rifatti")).unwrap();
                assert!(at(DATA).join("voce/nuovo.wav").exists());
            }
        }
    }

    /// A folder of saves; each file's text says how the fake check finds it.
    fn saves_of(name: &str, files: &[(&str, &str)]) -> Exp {
        let e = Exp::new(name);
        let out = e.0.join(OUT);
        std::fs::remove_file(out.join(LATEST)).unwrap();
        for (i, (file, text)) in files.iter().enumerate() {
            std::fs::write(out.join(file), text).unwrap();
            let time = std::time::UNIX_EPOCH + Duration::from_secs(1_000_000 + i as u64);
            std::fs::File::options().write(true).open(out.join(file)).unwrap().set_modified(time).unwrap();
        }
        e
    }

    fn fake(path: &Path) -> Result<Save> {
        match std::fs::read_to_string(path)?.as_str() {
            "rotto" => Ok(Save::Damaged),
            "bloccato" => bail!("non riesco a controllare"),
            _ => Ok(Save::Whole),
        }
    }

    fn listing(out: &Path) -> Vec<(String, String)> {
        let mut all: Vec<_> = std::fs::read_dir(out)
            .unwrap()
            .flatten()
            .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read_to_string(e.path()).unwrap()))
            .collect();
        all.sort();
        all
    }

    #[test]
    fn a_save_that_cannot_be_checked_is_not_touched() {
        for files in [
            &[("checkpoint_1.pt.gz", "uno"), (LATEST, "bloccato")][..],
            // The latest is damaged, but nothing is known of the others.
            &[("checkpoint_1.pt.gz", "bloccato"), (LATEST, "rotto")][..],
        ] {
            let e = saves_of("bloccato", files);
            let out = e.0.join(OUT);
            let before = listing(&out);
            assert!(usable_latest(&out, fake).is_err());
            assert_eq!(listing(&out), before);
        }
        // Python not there at all: an error, not damage.
        let error = check_gzip(Path::new("/non/esiste/python"), Path::new("x")).unwrap_err().to_string();
        assert!(error.contains("non ho toccato niente"), "{error}");
    }

    #[test]
    fn a_damaged_latest_is_renamed_and_the_newest_whole_save_taken() {
        let e = saves_of("rotto", &[("checkpoint_1.pt.gz", "uno"), ("checkpoint_2.pt.gz", "due"), ("checkpoint_3.pt.gz", "rotto"), (LATEST, "rotto")]);
        let out = e.0.join(OUT);
        assert!(usable_latest(&out, fake).unwrap());
        assert_eq!(std::fs::read_to_string(out.join(LATEST)).unwrap(), "due");
        prune(&out, Duration::ZERO);
        let left: Vec<String> = listing(&out).into_iter().map(|(n, _)| n).collect();
        assert_eq!(left, ["checkpoint_2.pt.gz", LATEST, "rovinato-checkpoint_3.pt.gz", "rovinato-checkpoint_latest.pt.gz"]);
        // No whole one: false, and still nothing deleted.
        std::fs::write(out.join(LATEST), "rotto").unwrap();
        std::fs::write(out.join("checkpoint_2.pt.gz"), "rotto").unwrap();
        assert!(!usable_latest(&out, fake).unwrap());
        assert_eq!(listing(&out).len(), 4);
        assert!(saves(&out).unwrap().is_empty());
        assert!(!usable_latest(&e.0.join("manca"), fake).unwrap());
    }

    #[test]
    fn the_slicer_is_noted_with_new_pieces_only() {
        let sign = "a.wav\t10\t20\nb.wav\t30\t40\n";
        assert_eq!(read_note(&noted(sign)), (sign, Some(dati::SLICER)));
        assert_eq!(read_note(sign), (sign, None));
        assert_eq!(read_note(""), ("", None));
    }

    #[test]
    fn dates() {
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(19_782), "2024-02-29");
        assert_eq!(date(20_809), "2026-12-22");
    }
}

