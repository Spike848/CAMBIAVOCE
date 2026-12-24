//! What a voice learns from: audio files decoded, cleaned and cut into
//! pieces as RVC cuts them (silences, 3.7 s with 0.3 s overlap), and for
//! each piece what the model is trained on: HuBERT's features and the
//! pitch, from the same ONNX models the live conversion uses, written as
//! .npy files that PyTorch's side reads.

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use ort::session::Session;
use ort::value::Tensor;

use crate::engine;

/// The kinds of file read for training.
pub const AUDIO: [&str; 7] = ["wav", "mp3", "flac", "ogg", "m4a", "aac", "mp4"];

/// The audio files in a folder and the folders inside it, in order.
pub fn audio_files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    // Each folder once: a link or junction back up the tree would go round
    // for ever, and two links to one folder would count its files twice.
    let mut seen = std::collections::HashSet::new();
    while let Some(d) = stack.pop() {
        if !seen.insert(std::fs::canonicalize(&d).unwrap_or_else(|_| d.clone())) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| AUDIO.contains(&e.to_lowercase().as_str()))
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// How long a recording lasts, from its header (no decoding); for formats
/// whose header does not say, a guess from the size at 128 kbit/s.
pub fn duration(path: &Path) -> f64 {
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let guess = || std::fs::metadata(path).map_or(0.0, |m| m.len() as f64 / 16_000.0);
    let Ok(file) = std::fs::File::open(path) else { return 0.0 };
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let Ok(probed) = symphonia::default::get_probe().format(&hint, stream, &FormatOptions::default(), &MetadataOptions::default()) else {
        return guess();
    };
    let Some(track) = probed.format.default_track() else { return guess() };
    match (track.codec_params.n_frames, track.codec_params.sample_rate) {
        (Some(n), Some(sr)) if sr > 0 => n as f64 / f64::from(sr),
        _ => guess(),
    }
}

/// A file decoded to mono, at its own rate.
pub fn decode(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut out = Vec::new();
    let mut sr = 0;
    stream(path, |samples, rate| {
        // A rate that changes halfway: the rest brought to the first one.
        if sr == 0 || rate == sr {
            out.extend_from_slice(samples);
            sr = rate;
        } else {
            out.extend(crate::resample::resample(samples, rate, sr));
        }
        Ok(())
    })?;
    Ok((out, sr))
}

/// How much of a recording is handled at once: a long file goes in
/// windows of about this many seconds, so its copies stay small.
pub const WINDOW_SECONDS: usize = 600;

/// A file decoded to mono and handed to `each` in windows of about ten
/// minutes, each cut at the quietest moment of its last 30 s; a file up to
/// ten minutes long is handed whole, as [decode] gives it. The outer error
/// is the file that can't be read (from some point on: then what came
/// before it has been handed), the inner one what `each` returned.
pub fn decode_windows(path: &Path, mut each: impl FnMut(&[f32], u32) -> Result<()>) -> Result<Result<()>> {
    let mut pending: Vec<f32> = Vec::new();
    let mut failed = None;
    let mut sr = 0;
    let mut handed = false;
    // One threshold for the whole file, so a window is cut as it would be
    // with the rest around it. A long file is read once more to measure it.
    let mut threshold: Option<f32> = None;
    let read = stream(path, |samples, rate| {
        // The rate changed halfway (a chained file): what came before goes
        // at its own rate, not mixed with the new one.
        if rate != sr && !pending.is_empty() {
            handed = true;
            let level = *threshold.get_or_insert_with(|| file_threshold(path));
            if let Err(e) = with_threshold(level, || each(&pending, sr)) {
                failed = Some(e);
                bail!("interrotto");
            }
            pending.clear();
        }
        sr = rate;
        pending.extend_from_slice(samples);
        let window = WINDOW_SECONDS * rate as usize;
        while pending.len() >= window {
            let cut = quietest(&pending[..window], rate);
            handed = true;
            let level = *threshold.get_or_insert_with(|| file_threshold(path));
            if let Err(e) = with_threshold(level, || each(&pending[..cut], rate)) {
                failed = Some(e);
                bail!("interrotto");
            }
            pending.drain(..cut);
        }
        Ok(())
    });
    if let Some(e) = failed {
        return Ok(Err(e));
    }
    // Nothing handed yet: what is pending is the whole file.
    let level = threshold.unwrap_or_else(|| voice_threshold(&pending, sr));
    if let Err(e) = read {
        if !handed && pending.is_empty() {
            return Err(e);
        }
        // Unreadable halfway: what was read is good and goes in too, and
        // the error says so.
        if !pending.is_empty()
            && sr > 0
            && let Err(inner) = with_threshold(level, || each(&pending, sr))
        {
            return Ok(Err(inner));
        }
        return Err(e.context("usata solo la parte leggibile, il resto del file è rovinato"));
    }
    if pending.is_empty() {
        return Ok(Ok(()));
    }
    Ok(with_threshold(level, || each(&pending, sr)))
}

/// Where to cut a window: the middle of its quietest 50 ms in the last 30 s.
fn quietest(audio: &[f32], sr: u32) -> usize {
    let frame = (sr as usize / 20).max(1);
    let from = audio.len().saturating_sub(30 * sr as usize);
    let mut best = (f32::MAX, audio.len());
    let mut at = from;
    while at + frame <= audio.len() {
        let energy: f32 = audio[at..at + frame].iter().map(|v| v * v).sum();
        if energy < best.0 {
            best = (energy, at + frame / 2);
        }
        at += frame;
    }
    best.1.max(1)
}

/// Decodes a file packet by packet, handing each stretch to `each` as mono
/// at its own rate.
fn stream(path: &Path, mut each: impl FnMut(&[f32], u32) -> Result<()>) -> Result<()> {
    use symphonia::core::audio::{SampleBuffer, SignalSpec};
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let file = std::fs::File::open(path)?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        stream,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow!("nessuna traccia audio"))?;
    let mut track_id = track.id;
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut mono = Vec::new();
    let mut any = false;
    let mut buffer: Option<(usize, SignalSpec, SampleBuffer<f32>)> = None;
    let mut resets = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            // The tracks changed (a chained file): the new one decoded too,
            // rather than the rest of the file dropped.
            Err(Error::ResetRequired) if resets < 16 => {
                resets += 1;
                let Some(track) = format.default_track() else { break };
                track_id = track.id;
                decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
                continue;
            }
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        rate = spec.rate;
        let channels = spec.channels.count().max(1);
        let frames = decoded.capacity();
        // A new buffer for more frames or another layout (more channels
        // would not fit in the old one).
        if buffer.as_ref().is_none_or(|(n, s, _)| *n < frames || *s != spec) {
            buffer = Some((frames, spec, SampleBuffer::new(frames as u64, spec)));
        }
        let Some((_, _, b)) = buffer.as_mut() else { continue };
        b.copy_interleaved_ref(decoded);
        mono.clear();
        mono.extend(b.samples().chunks(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32));
        if !mono.is_empty() && rate > 0 {
            any = true;
            each(&mono, rate)?;
        }
    }
    if rate == 0 || !any {
        bail!("audio vuoto");
    }
    Ok(())
}

/// Takes out the rumble under 48 Hz before cutting, as RVC does: a
/// Butterworth high-pass of the fourth order (RVC's is of the fifth, a
/// little steeper; the voice above 48 Hz is the same).
pub fn high_pass(samples: &mut [f32], sr: u32) {
    for q in [0.541_196_1f64, 1.306_563] {
        let w0 = 2.0 * std::f64::consts::PI * 48.0 / f64::from(sr);
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + cos) / 2.0 / a0;
        let b1 = -(1.0 + cos) / a0;
        let b2 = b0;
        let a1 = -2.0 * cos / a0;
        let a2 = (1.0 - alpha) / a0;
        let (mut z1, mut z2) = (0f64, 0f64);
        for s in samples.iter_mut() {
            let x = f64::from(*s);
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            *s = y as f32;
        }
    }
}

/// Below this level (dBFS) RVC's slicer hears silence.
const SILENCE_DB: f32 = -42.0;
/// A voice under this level is quiet: the threshold goes down as much as
/// the voice is below it. At this level or above nothing changes.
const QUIET_DB: f32 = -32.0;
/// How far the threshold can go down.
const LOWEST_DB: f32 = -57.0;

fn amplitude(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// The levels of a recording every 50 ms, without the rumble. Measured in
/// blocks of 10 s, so a whole file and its stream give the same.
#[derive(Default)]
struct Levels {
    frames: Vec<f32>,
    block: Vec<f32>,
    sr: u32,
}

impl Levels {
    fn push(&mut self, mut samples: &[f32], sr: u32) {
        if sr != self.sr {
            self.flush();
            self.sr = sr;
        }
        let size = (10 * sr as usize).max(1);
        while !samples.is_empty() {
            let n = (size - self.block.len()).min(samples.len());
            self.block.extend_from_slice(&samples[..n]);
            samples = &samples[n..];
            if self.block.len() == size {
                self.flush();
            }
        }
    }

    fn flush(&mut self) {
        if self.block.is_empty() {
            return;
        }
        high_pass(&mut self.block, self.sr);
        let frame = (self.sr as usize / 20).max(1);
        // The first 0.1 s is the filter settling.
        for f in self.block.get(2 * frame..).unwrap_or_default().chunks_exact(frame) {
            let rms = (f.iter().map(|v| v * v).sum::<f32>() / frame as f32).sqrt();
            self.frames.push(20.0 * rms.max(1e-5).log10());
        }
        self.block.clear();
    }

    /// The slicer's threshold (dBFS): lower only for a quiet voice, never
    /// down to the room's noise.
    fn threshold(mut self) -> f32 {
        self.flush();
        // Digital silence says nothing about the room.
        let mut heard: Vec<f32> = self.frames.iter().copied().filter(|&l| l > -90.0).collect();
        if heard.is_empty() {
            return SILENCE_DB;
        }
        heard.sort_by(f32::total_cmp);
        let floor = heard[heard.len() / 10];
        // What stands out of the noise for 0.15 s or more: not the clicks.
        let mut active = Vec::new();
        let (mut change, mut changes) = (0f32, 0usize);
        let mut i = 0;
        while i < self.frames.len() {
            let run = self.frames[i..].iter().take_while(|&&l| l > floor + 10.0).count();
            if run >= 3 {
                active.extend_from_slice(&self.frames[i..i + run]);
                // How much the level moves in a quarter of a second.
                for w in self.frames[i..(i + run + 4).min(self.frames.len())].windows(5) {
                    let (low, high) = w.iter().fold((f32::MAX, f32::MIN), |(a, b), &l| (a.min(l), b.max(l)));
                    change += high - low.max(floor);
                    changes += 1;
                }
            }
            i += run.max(1);
        }
        // A voice goes up and down with its syllables; a fan that starts or
        // a car going by doesn't.
        if active.len() < (self.frames.len() / 50).max(20) || change / (changes.max(1) as f32) < 6.0 {
            return SILENCE_DB;
        }
        active.sort_by(f32::total_cmp);
        let voice = active[(active.len() - 1) * 95 / 100];
        if voice >= QUIET_DB {
            return SILENCE_DB;
        }
        (SILENCE_DB + voice - QUIET_DB).max(LOWEST_DB).max(floor + 6.0).min(SILENCE_DB)
    }
}

fn voice_threshold(audio: &[f32], sr: u32) -> f32 {
    let mut levels = Levels::default();
    levels.push(audio, sr);
    levels.threshold()
}

/// The threshold for a file too long to be held whole. Of one unreadable
/// halfway, what can be read counts, as in [decode_windows].
fn file_threshold(path: &Path) -> f32 {
    let mut levels = Levels::default();
    let _ = stream(path, |samples, rate| {
        // Asked to stop: whoever takes the window sees it too.
        crate::addestra::stopped()?;
        levels.push(samples, rate);
        Ok(())
    });
    levels.threshold()
}

thread_local! {
    /// The threshold of the file [decode_windows] is handing, for [slice].
    static THRESHOLD: std::cell::Cell<Option<f32>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with this threshold for [slice], then puts back the one before.
fn with_threshold<T>(db: f32, f: impl FnOnce() -> T) -> T {
    struct Back(Option<f32>);
    impl Drop for Back {
        fn drop(&mut self) {
            THRESHOLD.set(self.0);
        }
    }
    let _back = Back(THRESHOLD.replace(Some(db)));
    f()
}

/// How many seconds of this audio [slice] keeps.
pub fn voice_seconds(audio: &[f32], sr: u32) -> f64 {
    slice(audio, sr).iter().map(|(a, b)| b - a).sum::<usize>() as f64 / f64::from(sr)
}

/// The log's line on how much of a file was kept, both in seconds.
pub fn kept_line(name: &str, kept: f64, total: f64) -> String {
    format!(
        "{name}: tenuti {:.1} minuti di voce su {:.1}.{}",
        kept / 60.0,
        total / 60.0,
        if kept < total / 2.0 { " Più di metà è silenzio o voce troppo bassa." } else { "" }
    )
}

fn argmin(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x < v[best] {
            best = i;
        }
    }
    best
}

/// The slicer's version, to be raised when it cuts differently: noted with
/// the pieces, so those of an older one can be told. Before 2, which hears
/// quiet voices, nothing was noted.
pub const SLICER: u32 = 2;

/// Where the voice is, between the silences: RVC's slicer (-42 dB, at
/// least 1.5 s a piece, cuts in silences of 0.4 s, 0.5 s of silence kept).
/// For a quiet voice the threshold is lower: the file's one inside
/// [decode_windows], else this audio's own.
pub fn slice(audio: &[f32], sr: u32) -> Vec<(usize, usize)> {
    let sr = sr as usize;
    let hop = sr * 15 / 1000;
    let win = (sr * 400 / 1000).min(4 * hop);
    let min_length = 1500 / 15;
    let min_interval = 400 / 15;
    let max_kept = 500 / 15;
    if audio.len().div_ceil(hop) <= min_length {
        return vec![(0, audio.len())];
    }
    let threshold = amplitude(THRESHOLD.get().unwrap_or_else(|| voice_threshold(audio, sr as u32)));
    let frames = audio.len() / hop + 1;
    let rms: Vec<f32> = (0..frames)
        .map(|i| {
            let middle = i * hop;
            let from = middle.saturating_sub(win / 2);
            let to = (middle + win / 2).min(audio.len());
            let n = (to - from).max(1);
            (audio[from..to].iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt()
        })
        .collect();
    let mut tags: Vec<(usize, usize)> = Vec::new();
    let mut silence_start: Option<usize> = None;
    let mut clip_start = 0;
    for (i, &level) in rms.iter().enumerate() {
        if level < threshold {
            if silence_start.is_none() {
                silence_start = Some(i);
            }
            continue;
        }
        let Some(start) = silence_start else { continue };
        let leading = start == 0 && i > max_kept;
        let middle = i - start >= min_interval && i - clip_start >= min_length;
        if !leading && !middle {
            silence_start = None;
            continue;
        }
        if i - start <= max_kept {
            let pos = argmin(&rms[start..=i]) + start;
            tags.push(if start == 0 { (0, pos) } else { (pos, pos) });
            clip_start = pos;
        } else if i - start <= max_kept * 2 {
            let pos = argmin(&rms[i - max_kept..=start + max_kept]) + i - max_kept;
            let pos_l = argmin(&rms[start..=start + max_kept]) + start;
            let pos_r = argmin(&rms[i - max_kept..=i]) + i - max_kept;
            if start == 0 {
                tags.push((0, pos_r));
                clip_start = pos_r;
            } else {
                tags.push((pos_l.min(pos), pos_r.max(pos)));
                clip_start = pos_r.max(pos);
            }
        } else {
            let pos_l = argmin(&rms[start..=start + max_kept]) + start;
            let pos_r = argmin(&rms[i - max_kept..=i]) + i - max_kept;
            tags.push(if start == 0 { (0, pos_r) } else { (pos_l, pos_r) });
            clip_start = pos_r;
        }
        silence_start = None;
    }
    if let Some(start) = silence_start
        && frames - start >= min_interval
    {
        let end = (start + max_kept).min(frames - 1);
        let pos = argmin(&rms[start..=end]) + start;
        tags.push((pos, frames + 1));
    }
    let cut = |a: usize, b: usize| (a * hop, (b * hop).min(audio.len()));
    if tags.is_empty() {
        return vec![(0, audio.len())];
    }
    let mut chunks = Vec::new();
    if tags[0].0 > 0 {
        chunks.push(cut(0, tags[0].0));
    }
    for pair in tags.windows(2) {
        chunks.push(cut(pair[0].1, pair[1].0));
    }
    if tags[tags.len() - 1].1 < frames {
        chunks.push(cut(tags[tags.len() - 1].1, frames));
    }
    chunks.retain(|(a, b)| b > a);
    chunks
}

/// The pieces a file gives, at the model's rate: each stretch of voice in
/// 3.7 s windows overlapping by 0.3 s, normalized as RVC normalizes.
pub fn pieces(audio: &[f32], sr: u32) -> Vec<Vec<f32>> {
    let per = (3.7 * sr as f32) as usize;
    let step = (3.4 * sr as f32) as usize;
    let tail = 4 * sr as usize;
    let mut out = Vec::new();
    let mut push = |piece: &[f32]| {
        let peak = piece.iter().fold(0f32, |m, v| m.max(v.abs()));
        if peak > 2.5 || peak < 1e-3 || piece.len() < sr as usize / 2 {
            return;
        }
        out.push(piece.iter().map(|v| v / peak * (0.9 * 0.75) + 0.25 * v).collect());
    };
    for (a, b) in slice(audio, sr) {
        let part = &audio[a..b];
        let mut start = 0;
        loop {
            if part.len().saturating_sub(start) > tail {
                push(&part[start..start + per]);
                start += step;
            } else {
                push(&part[start.min(part.len())..]);
                break;
            }
        }
    }
    out
}

/// Writes a .npy file numpy reads: \`descr\` as '<f4' or '<i8'.
pub fn write_npy(path: &Path, descr: &str, shape: &[usize], bytes: &[u8]) -> Result<()> {
    let shape = match shape {
        [n] => format!("({n},)"),
        _ => format!("({})", shape.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + bytes.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(bytes);
    std::fs::write(path, out)?;
    Ok(())
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A float32 .npy's shape and values.
pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("{} non è un .npy", path.display());
    }
    let (len, start): (usize, usize) = if bytes[6] == 1 {
        (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10)
    } else {
        if bytes.len() < 12 {
            bail!("{}: .npy troncato", path.display());
        }
        (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
    };
    let Some(end) = start.checked_add(len).filter(|&e| e <= bytes.len()) else {
        bail!("{}: .npy troncato", path.display());
    };
    let header = String::from_utf8_lossy(&bytes[start..end]);
    if !header.contains("'<f4'") {
        bail!("{}: non float32", path.display());
    }
    let shape: Vec<usize> = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let Some(need) = shape.iter().try_fold(4usize, |n, &d| n.checked_mul(d)) else {
        bail!("{}: forma {shape:?} non valida", path.display());
    };
    let data = &bytes[end..];
    if data.len() < need {
        bail!("{}: .npy troncato ({} byte di dati, ne servono {need})", path.display(), data.len());
    }
    let values = data[..need]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((shape, values))
}

/// HuBERT and RMVPE, for whole pieces at 16 kHz.
pub struct Extractor {
    hubert: Session,
    rmvpe: Session,
    pub dim: usize,
    pub gpu: bool,
    /// Why the card wasn't used, when it could have been.
    pub gpu_error: Option<String>,
}

impl Extractor {
    pub fn new(version_two: bool) -> Result<Self> {
        let base = engine::home().join("modelli-base");
        let hubert_path = base.join(if version_two { "hubert_v2.onnx" } else { "hubert_v1.onnx" });
        let mut gpu = cfg!(windows) && std::env::var_os("CAMBIAVOCE_CPU").is_none();
        let mut gpu_error = None;
        let hubert = match engine::session(&hubert_path, gpu) {
            Ok(s) => s,
            Err(e) if gpu => {
                gpu = false;
                gpu_error = Some(format!("{e:#}"));
                engine::session(&hubert_path, false)?
            }
            Err(e) => return Err(e),
        };
        // RMVPE too may not load on the card: then both on the processor.
        let rmvpe_path = base.join("rmvpe.onnx");
        let (hubert, rmvpe) = match engine::session(&rmvpe_path, gpu) {
            Ok(r) => (hubert, r),
            Err(e) if gpu => {
                gpu = false;
                gpu_error = Some(format!("{e:#}"));
                drop(hubert);
                (engine::session(&hubert_path, false)?, engine::session(&rmvpe_path, false)?)
            }
            Err(e) => return Err(e),
        };
        Ok(Self {
            hubert,
            rmvpe,
            dim: if version_two { 768 } else { 256 },
            gpu,
            gpu_error,
        })
    }

    /// HuBERT's features, 50 a second: how many, and their values.
    pub fn features(&mut self, w16: &[f32]) -> Result<(usize, Vec<f32>)> {
        let outputs = engine::err(self.hubert.run(ort::inputs![
            "source" => engine::err(Tensor::from_array(([1usize, w16.len()], w16.to_vec())))?
        ]))?;
        let (shape, data) = engine::err(outputs["feats"].try_extract_tensor::<f32>())?;
        Ok((shape[1] as usize, data.to_vec()))
    }

    /// The pitch in Hz, 100 a second (one per 160 samples, and one more),
    /// 0 where there's no voice.
    pub fn pitch(&mut self, w16: &[f32]) -> Result<Vec<f32>> {
        let frames = w16.len() / 160 + 1;
        let len = (32 * frames.div_ceil(32) - 1) * 160;
        let mut wav = w16.to_vec();
        wav.resize(len.max(w16.len()), 0.0);
        let outputs = engine::err(self.rmvpe.run(ort::inputs![
            "wav" => engine::err(Tensor::from_array(([1usize, wav.len()], wav)))?
        ]))?;
        let (shape, data) = engine::err(outputs["hidden"].try_extract_tensor::<f32>())?;
        let rows = shape[1] as usize;
        Ok((0..frames)
            .map(|i| if i < rows { engine::decode(&data[i * 360..i * 360 + 360]) } else { 0.0 })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 8000;

    /// Even noise between -amount and amount.
    fn noise(seconds: usize, amount: f32) -> Vec<f32> {
        let mut x = 0x2545_f491u32;
        (0..seconds * SR as usize)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32 * 2.0 - 1.0) * amount
            })
            .collect()
    }

    /// Phrases of 3 s with 2 s of pause, four syllables a second, over a
    /// noise far below.
    fn speech(seconds: usize, peak: f32) -> Vec<f32> {
        let mut out = noise(seconds, peak * 0.003);
        for (i, v) in out.iter_mut().enumerate() {
            let t = i as f32 / SR as f32;
            if t % 5.0 < 3.0 {
                let syllable = (std::f32::consts::PI * 4.0 * (t % 5.0)).sin().powi(2);
                let phase = std::f32::consts::TAU * 150.0 * (t % 1.0);
                *v += peak * syllable * (phase.sin() + 0.5 * (2.0 * phase).sin()) / 1.5;
            }
        }
        out
    }

    /// A 16-bit wav in the temporary folder, gone at the end.
    struct Wav(PathBuf);
    impl Wav {
        fn new(name: &str, audio: &[f32]) -> Self {
            let path = std::env::temp_dir().join(format!("cambiavoce-dati-{}-{name}.wav", std::process::id()));
            let size = audio.len() as u32 * 2;
            let mut b = b"RIFF".to_vec();
            b.extend((36 + size).to_le_bytes());
            b.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
            b.extend(SR.to_le_bytes());
            b.extend((SR * 2).to_le_bytes());
            b.extend(b"\x02\0\x10\0data");
            b.extend(size.to_le_bytes());
            b.extend(audio.iter().flat_map(|v| ((v * 32767.0) as i16).to_le_bytes()));
            std::fs::write(&path, b).unwrap();
            Self(path)
        }
    }
    impl Drop for Wav {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn a_normal_voice_keeps_the_usual_threshold() {
        for peak in [0.8, 0.3, 0.12] {
            assert_eq!(voice_threshold(&speech(60, peak), SR), SILENCE_DB, "peak {peak}");
        }
        // Little speech in a long silence is still normal.
        let mut sparse = noise(300, 0.001);
        sparse.extend(speech(15, 0.4));
        assert_eq!(voice_threshold(&sparse, SR), SILENCE_DB);
    }

    #[test]
    fn a_quiet_voice_is_kept_as_a_normal_one() {
        let (normal, quiet) = (speech(60, 0.4), speech(60, 0.012));
        let kept = voice_seconds(&quiet, SR);
        let usual = with_threshold(SILENCE_DB, || voice_seconds(&quiet, SR));
        assert!(voice_threshold(&quiet, SR) < SILENCE_DB);
        assert!((kept - voice_seconds(&normal, SR)).abs() < 3.0, "{kept}");
        assert!(usual < kept / 2.0, "{usual} {kept}");
        // With the noise of a room only 20 dB under the voice, and with
        // the pauses made silent by a noise gate.
        let noisy: Vec<f32> = quiet.iter().zip(noise(60, 0.0008)).map(|(a, b)| a + b).collect();
        let kept = voice_seconds(&noisy, SR);
        assert!((25.0..50.0).contains(&kept), "{kept}");
        let gated: Vec<f32> = noisy.iter().enumerate().map(|(i, v)| if i % (5 * SR as usize) < 3 * SR as usize { *v } else { 0.0 }).collect();
        assert!(voice_threshold(&gated, SR) < SILENCE_DB);
        // However quiet, only so far.
        assert!(voice_threshold(&speech(60, 0.004), SR) >= LOWEST_DB);
    }

    #[test]
    fn room_noise_is_not_a_voice() {
        for amount in [0.0, 0.0005, 0.005, 0.01] {
            assert_eq!(voice_threshold(&noise(60, amount), SR), SILENCE_DB, "noise {amount}");
        }
        // Cars going by, one every 20 s.
        let cars: Vec<f32> = noise(120, 0.02)
            .iter()
            .enumerate()
            .map(|(i, v)| v * (0.02 + (std::f32::consts::PI * i as f32 / SR as f32 / 20.0).sin().powi(4)))
            .collect();
        assert_eq!(voice_threshold(&cars, SR), SILENCE_DB);
        // A fan that starts halfway, and clicks.
        let mut fan = noise(60, 0.0005);
        fan.extend(noise(60, 0.008));
        assert_eq!(voice_threshold(&fan, SR), SILENCE_DB);
        let mut clicks = noise(60, 0.0005);
        for at in (0..clicks.len()).step_by(SR as usize / 2) {
            clicks[at..at + 40].fill(0.02);
        }
        assert_eq!(voice_threshold(&clicks, SR), SILENCE_DB);
    }

    #[test]
    fn a_long_file_is_cut_as_a_whole_one() {
        // Eleven minutes of quiet voice, and the same with a normal voice
        // only after the first window: that window must not be judged alone.
        let quiet = speech(660, 0.012);
        let mut late = speech(620, 0.012);
        late.extend(speech(200, 0.4));
        for (name, audio) in [("basso", quiet), ("tardi", late)] {
            let wav = Wav::new(name, &audio);
            let (whole, sr) = decode(&wav.0).unwrap();
            let expected = voice_threshold(&whole, sr);
            assert_eq!(expected < SILENCE_DB, name == "basso", "{name}: {expected}");
            let (mut windows, mut kept, mut samples) = (0, 0.0, 0);
            decode_windows(&wav.0, |part, sr| {
                assert_eq!(THRESHOLD.get(), Some(expected));
                windows += 1;
                samples += part.len();
                kept += voice_seconds(part, sr);
                Ok(())
            })
            .unwrap()
            .unwrap();
            assert_eq!(THRESHOLD.get(), None);
            assert!(windows > 1);
            assert_eq!(samples, whole.len());
            assert!((kept - voice_seconds(&whole, sr)).abs() < 3.0, "{name}: {kept}");
        }
    }
}
