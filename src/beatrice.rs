//! Beatrice v2 voices, as an alternative to RVC: three ONNX graphs exported
//! from the trainer (phone extractor, pitch estimator, converter), streaming
//! with explicit states, and the vocoder's signal processing done here
//! (pitch pulses, filtered noise, post filter). Everything on the processor:
//! the graphs are small and DirectML runs their many tiny steps slowly.
//! The details are in addestramento/beatrice/SPEC.md.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use ort::session::Session;
use ort::value::Tensor;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::engine::{err, output, session_threads};

const HOP: usize = 240;
const IR_LEN: usize = 512;
const PF_FFT: usize = 768;

#[derive(serde::Deserialize)]
struct Info {
    kv_cap: usize,
    phone_conv_state_len: usize,
    phone_kv_blocks: usize,
    pitch_conv_state_len: usize,
    converter_conv_state_len: usize,
    #[serde(default)]
    speakers: Vec<Speaker>,
}

#[derive(serde::Deserialize, Clone, Debug)]
struct Speaker {
    id: i64,
    #[serde(default)]
    name: Option<String>,
}

/// The names of a voice's speakers, in the order `engine::SPEAKER` picks
/// them ("Voce N" for one without a name); empty when it can't be read.
pub fn speakers(dir: &Path) -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Names {
        #[serde(default)]
        speakers: Vec<Speaker>,
    }
    std::fs::read_to_string(dir.join("model_info.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Names>(&s).ok())
        .map(|n| {
            n.speakers
                .into_iter()
                .enumerate()
                .map(|(i, s)| s.name.filter(|n| !n.trim().is_empty()).unwrap_or_else(|| format!("Voce {}", i + 1)))
                .collect()
        })
        .unwrap_or_default()
}

/// A folder with a Beatrice voice in it.
pub fn is_voice(dir: &Path) -> bool {
    dir.join("model_info.json").is_file() && dir.join("converter.onnx").is_file()
}

pub struct Voice {
    pe: Session,
    pi: Session,
    cv: Session,
    info: Info,
    window: Vec<f32>,
}

impl Voice {
    pub fn load(dir: &Path) -> Result<Self> {
        let info: Info = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model_info.json")).context("model_info.json")?,
        )?;
        // The states' sizes come from the file: kept to what an export makes
        // (a cap of 400 frames, states of tens), so a broken or hostile one
        // can't ask for gigabytes when the stream starts.
        let sizes = [
            info.kv_cap,
            info.phone_kv_blocks,
            info.phone_conv_state_len,
            info.pitch_conv_state_len,
            info.converter_conv_state_len,
        ];
        let kv = info.phone_kv_blocks.checked_mul(info.kv_cap).and_then(|n| n.checked_mul(256));
        if sizes.iter().any(|&n| n > 65_536) || kv.is_none_or(|n| n > 64 << 20) {
            return Err(anyhow!("model_info.json: dimensioni degli stati non valide ({sizes:?})"));
        }
        let bytes = std::fs::read(dir.join("ir_window.f32")).context("ir_window.f32")?;
        if bytes.len() != IR_LEN * 4 {
            return Err(anyhow!("ir_window.f32: {} byte invece di {}", bytes.len(), IR_LEN * 4));
        }
        let window = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        // The two extractors run at the same time, about half the cores
        // each, at most 6 (more threads only wait on each other: with 16
        // each a block took twice as long); the converter after them.
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let half = (cores / 2).clamp(1, 6);
        Ok(Self {
            pe: session_threads(&dir.join("phone_extractor.onnx"), false, half)?,
            pi: session_threads(&dir.join("pitch_estimator.onnx"), false, half)?,
            cv: session_threads(&dir.join("converter.onnx"), false, cores.min(6))?,
            info,
            window,
        })
    }

    /// The speaker id for the choice `n` (0 = the first), kept in range.
    fn speaker_id(&self, n: i64) -> i64 {
        let speakers = &self.info.speakers;
        if speakers.is_empty() {
            return 0;
        }
        speakers[n.clamp(0, speakers.len() as i64 - 1) as usize].id
    }
}

/// The states of one stream through a voice.
pub struct Live {
    frame_offset: i64,
    pe_wav: Vec<f32>,
    pe_conv: Vec<f32>,
    pe_kv: Vec<f32>,
    pi_wav: Vec<f32>,
    pi_conv: Vec<f32>,
    cv_conv: Vec<f32>,
    dsp: Dsp,
}

fn take(outputs: &ort::session::SessionOutputs, name: &str) -> Result<Vec<f32>> {
    let (_, data) = err(output(outputs, name)?.try_extract_tensor::<f32>())?;
    Ok(data.to_vec())
}

impl Live {
    pub fn new(voice: &Voice) -> Self {
        let i = &voice.info;
        Self {
            frame_offset: 0,
            pe_wav: vec![0.0; 80],
            pe_conv: vec![0.0; 128 * i.phone_conv_state_len],
            pe_kv: vec![0.0; i.phone_kv_blocks * i.kv_cap * 256],
            pi_wav: vec![0.0; 560],
            pi_conv: vec![0.0; 192 * i.pitch_conv_state_len],
            cv_conv: vec![0.0; 256 * i.converter_conv_state_len],
            dsp: Dsp::new(voice.window.clone()),
        }
    }

    /// 16 kHz samples in (a whole number of 10 ms frames), as many 24 kHz
    /// samples out: `key` and `formant` in semitones, `vq` 0..1 how much
    /// of the target voice's own sounds replaces the input's. After an
    /// error the states start again, so only that block is lost.
    pub fn process(&mut self, voice: &mut Voice, x16: &[f32], speaker: i64, key: f32, formant: f32, vq: f32) -> Result<Vec<f32>> {
        let result = self.step(voice, x16, speaker, key, formant, vq);
        if result.is_err() {
            self.reset_states(&voice.info);
        }
        result
    }

    fn step(&mut self, voice: &mut Voice, x16: &[f32], speaker: i64, key: f32, formant: f32, vq: f32) -> Result<Vec<f32>> {
        let n = x16.len() / 160;
        if n == 0 {
            return Ok(Vec::new());
        }
        let x16 = &x16[..n * 160];
        let info = &voice.info;
        let fo = self.frame_offset;
        let (pe, pi, cv) = (&mut voice.pe, &mut voice.pi, &mut voice.cv);
        let (phone_len, kv_blocks, kv_cap, pitch_len) =
            (info.phone_conv_state_len, info.phone_kv_blocks, info.kv_cap, info.pitch_conv_state_len);
        let pe_in = (x16.to_vec(), std::mem::take(&mut self.pe_wav), std::mem::take(&mut self.pe_conv), std::mem::take(&mut self.pe_kv));
        let pi_in = (x16.to_vec(), std::mem::take(&mut self.pi_wav), std::mem::take(&mut self.pi_conv));
        // The two extractors are independent: one thread each.
        let (phone, pitch) = std::thread::scope(|scope| {
            let pitch = scope.spawn(move || -> Result<_> {
                let out = err(pi.run(ort::inputs![
                    "wav" => err(Tensor::from_array(([1usize, n * 160], pi_in.0)))?,
                    "wav_hist" => err(Tensor::from_array(([1usize, 560], pi_in.1)))?,
                    "conv_state" => err(Tensor::from_array(([1usize, 192, pitch_len], pi_in.2)))?,
                    "frame_offset" => err(Tensor::from_array(([1usize], vec![fo])))?
                ]))?;
                let (_, qp) = err(output(&out, "quantized_pitch")?.try_extract_tensor::<i64>())?;
                Ok((
                    qp.to_vec(),
                    take(&out, "pitch_features")?,
                    take(&out, "energy")?,
                    take(&out, "wav_hist_out")?,
                    take(&out, "conv_state_out")?,
                ))
            });
            let phone = (|| -> Result<_> {
                let out = err(pe.run(ort::inputs![
                    "wav" => err(Tensor::from_array(([1usize, n * 160], pe_in.0)))?,
                    "wav_hist" => err(Tensor::from_array(([1usize, 80], pe_in.1)))?,
                    "conv_state" => err(Tensor::from_array(([1usize, 128, phone_len], pe_in.2)))?,
                    "kv_cache" => err(Tensor::from_array(([kv_blocks, kv_cap, 256], pe_in.3)))?,
                    "frame_offset" => err(Tensor::from_array(([1usize], vec![fo])))?
                ]))?;
                Ok((take(&out, "phone")?, take(&out, "wav_hist_out")?, take(&out, "conv_state_out")?, take(&out, "kv_cache_out")?))
            })();
            let pitch = pitch.join().map_err(|_| anyhow!("stima dell'intonazione fermata"))?;
            Ok::<_, anyhow::Error>((phone, pitch))
        })?;
        let (phone, pe_wav, pe_conv, pe_kv) = phone?;
        let (qp, pf, en, pi_wav, pi_conv) = pitch?;
        (self.pe_wav, self.pe_conv, self.pe_kv, self.pi_wav, self.pi_conv) = (pe_wav, pe_conv, pe_kv, pi_wav, pi_conv);
        let cv_len = info.converter_conv_state_len;
        let out = err(cv.run(ort::inputs![
            "phone" => err(Tensor::from_array(([1usize, 128, n], phone)))?,
            "quantized_pitch" => err(Tensor::from_array(([1usize, n], qp)))?,
            "pitch_features" => err(Tensor::from_array(([1usize, 3, n], pf)))?,
            "energy" => err(Tensor::from_array(([1usize, 1, n], en)))?,
            "speaker_id" => err(Tensor::from_array(([1usize], vec![speaker])))?,
            "pitch_shift_semitones" => err(Tensor::from_array(([1usize], vec![key])))?,
            // ±2 semitones is the model's range (the window's -4..=4 halves).
            "formant_shift_semitones" => err(Tensor::from_array(([1usize], vec![formant.clamp(-2.0, 2.0)])))?,
            "vq_strength" => err(Tensor::from_array(([1usize], vec![vq.clamp(0.0, 1.0)])))?,
            "conv_state" => err(Tensor::from_array(([1usize, 256, cv_len], std::mem::take(&mut self.cv_conv))))?,
            "frame_offset" => err(Tensor::from_array(([1usize], vec![fo])))?
        ]))?;
        let amp = take(&out, "ir_amp")?;
        let phase = take(&out, "ir_phase")?;
        let ap = take(&out, "aperiodicity")?;
        let post = take(&out, "post_filter")?;
        let hz = take(&out, "pitch_hz")?;
        self.cv_conv = take(&out, "conv_state_out")?;
        if amp.len() < n * 257 || phase.len() < n * 257 || ap.len() < n * 240 || post.len() < n * 512 || hz.len() < n {
            return Err(anyhow!(
                "uscite del convertitore corte: {} {} {} {} {} per {n} frame",
                amp.len(),
                phase.len(),
                ap.len(),
                post.len(),
                hz.len()
            ));
        }
        let mut audio = Vec::with_capacity(n * HOP);
        for i in 0..n {
            // The first two frames of a stream are the graphs' look-ahead.
            if fo - 2 + (i as i64) < 0 {
                audio.extend(std::iter::repeat_n(0.0, HOP));
                continue;
            }
            audio.extend_from_slice(self.dsp.frame(
                &amp[i * 257..i * 257 + 257],
                &phase[i * 257..i * 257 + 257],
                &ap[i * 240..i * 240 + 240],
                &post[i * 512..i * 512 + 512],
                hz[i],
            ));
        }
        self.frame_offset += n as i64;
        Ok(audio)
    }

    /// After an error halfway the states are gone: start the stream again.
    fn reset_states(&mut self, info: &Info) {
        self.frame_offset = 0;
        self.pe_wav = vec![0.0; 80];
        self.pe_conv = vec![0.0; 128 * info.phone_conv_state_len];
        self.pe_kv = vec![0.0; info.phone_kv_blocks * info.kv_cap * 256];
        self.pi_wav = vec![0.0; 560];
        self.pi_conv = vec![0.0; 192 * info.pitch_conv_state_len];
        self.cv_conv = vec![0.0; 256 * info.converter_conv_state_len];
        self.dsp = Dsp::new(self.dsp.window.clone());
    }
}

/// The vocoder after the converter, frame by frame (240 samples at 24 kHz):
/// a pulse per pitch period shaped by the frame's impulse response, noise
/// shaped by the aperiodicity, both through the frame's post filter. A port
/// of the trainer's Vocoder.forward (checked to 134 dB against it).
struct Dsp {
    window: Vec<f32>,
    hann: Vec<f32>,
    delay: Vec<f32>,
    t: u64,
    cum: f64,
    init_phase: f32,
    prev_ph: Option<f32>,
    prev_amp: Vec<f32>,
    prev_phase: Vec<f32>,
    prev_h: Vec<f32>,
    periodic: Vec<f32>,
    aperiodic: Vec<f32>,
    out: Vec<f32>,
    noise: Vec<f32>,
    rng: u64,
    ir_inv: Arc<dyn ComplexToReal<f32>>,
    n_fwd: Arc<dyn RealToComplex<f32>>,
    n_inv: Arc<dyn ComplexToReal<f32>>,
    pf_fwd: Arc<dyn RealToComplex<f32>>,
    pf_inv: Arc<dyn ComplexToReal<f32>>,
    ph: Vec<f32>,
    emit: Vec<f32>,
    // Work buffers, kept so a frame allocates nothing.
    ir: Vec<f32>,
    ir_spec: Vec<Complex32>,
    n_in: Vec<f32>,
    n_spec: Vec<Complex32>,
    n_out: Vec<f32>,
    taps: Vec<f32>,
    filter: Vec<Complex32>,
    seg: Vec<f32>,
    seg_spec: Vec<Complex32>,
    conv: Vec<f32>,
    scratch: Vec<Complex32>,
}

impl Dsp {
    fn new(window: Vec<f32>) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let hann = (0..2 * HOP)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (2 * HOP) as f64).cos()) as f32)
            .collect();
        let step = (-2.0 * std::f64::consts::PI / IR_LEN as f64) as f32;
        let delay = (0..=IR_LEN / 2).map(|k| k as f32 * step).collect();
        let ir_inv = planner.plan_fft_inverse(IR_LEN);
        let n_fwd = planner.plan_fft_forward(2 * HOP);
        let n_inv = planner.plan_fft_inverse(2 * HOP);
        let pf_fwd = planner.plan_fft_forward(PF_FFT);
        let pf_inv = planner.plan_fft_inverse(PF_FFT);
        let scratch = [
            ir_inv.get_scratch_len(),
            n_fwd.get_scratch_len(),
            n_inv.get_scratch_len(),
            pf_fwd.get_scratch_len(),
            pf_inv.get_scratch_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let mut dsp = Self {
            window,
            hann,
            delay,
            t: 0,
            cum: 0.0,
            init_phase: 0.0,
            prev_ph: None,
            prev_amp: vec![0.0; 257],
            prev_phase: vec![0.0; 257],
            prev_h: vec![0.0; 512],
            periodic: vec![0.0; 1024],
            aperiodic: vec![0.0; 2 * HOP],
            out: vec![0.0; 1024 + 256],
            noise: Vec::with_capacity(2 * HOP),
            rng: 0x2545_F491_4F6C_DD1D,
            ir: vec![0.0; IR_LEN],
            ir_spec: ir_inv.make_input_vec(),
            n_in: vec![0.0; 2 * HOP],
            n_spec: n_fwd.make_output_vec(),
            n_out: vec![0.0; 2 * HOP],
            taps: vec![0.0; PF_FFT],
            filter: pf_fwd.make_output_vec(),
            seg: vec![0.0; PF_FFT],
            seg_spec: pf_fwd.make_output_vec(),
            conv: vec![0.0; PF_FFT],
            scratch: vec![Complex32::new(0.0, 0.0); scratch],
            ir_inv,
            n_fwd,
            n_inv,
            pf_fwd,
            pf_inv,
            ph: vec![0.0; HOP],
            emit: vec![0.0; HOP],
        };
        dsp.init_phase = dsp.uniform();
        for _ in 0..2 * HOP {
            let v = dsp.uniform() - 0.5;
            dsp.noise.push(v);
        }
        dsp
    }

    fn uniform(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        ((self.rng >> 40) as f32) / (1u64 << 24) as f32
    }

    /// The pulse's impulse response into `self.ir`: the frame's own
    /// spectrum, or the previous frame's (`prev`).
    fn pulse(&mut self, prev: bool, amp: &[f32], phase: &[f32], frac: f32) {
        let (amp, phase) = if prev { (&self.prev_amp[..], &self.prev_phase[..]) } else { (amp, phase) };
        for (k, s) in self.ir_spec.iter_mut().enumerate() {
            *s = Complex32::from_polar(amp[k], phase[k] + self.delay[k] * frac);
        }
        self.ir_spec[0].im = 0.0;
        self.ir_spec[IR_LEN / 2].im = 0.0;
        let _ = self.ir_inv.process_with_scratch(&mut self.ir_spec, &mut self.ir, &mut self.scratch);
        let scale = 1.0 / IR_LEN as f32;
        for (v, w) in self.ir.iter_mut().zip(&self.window) {
            *v *= scale * w;
        }
    }

    fn frame(&mut self, amp: &[f32], phase: &[f32], aperiodicity: &[f32], post: &[f32], pitch_hz: f32) -> &[f32] {
        // 1. The phase of each sample (in f64, as the trainer's cumsum).
        // A pitch that isn't a number would stay in the running phase for
        // good (no pulse ever again): taken as unvoiced instead.
        let nf = if pitch_hz.is_finite() { pitch_hz / 24_000.0 } else { 0.0 };
        if !self.cum.is_finite() {
            self.cum = 0.0;
        }
        for j in 0..HOP {
            if self.t == 0 && j == 0 {
                self.cum = f64::from(self.init_phase);
            } else {
                self.cum += f64::from(nf);
            }
            self.ph[j] = self.cum.rem_euclid(1.0) as f32;
        }
        // 2. A pulse where the phase wraps.
        for j in 0..HOP {
            let a = if j == 0 { self.prev_ph } else { Some(self.ph[j - 1]) };
            let Some(a) = a else { continue };
            let b = self.ph[j];
            if a > b {
                let numer = 1.0 - a;
                let frac = numer / (numer + b);
                self.pulse(j == 0, amp, phase, frac);
                for (p, v) in self.periodic[j..j + IR_LEN].iter_mut().zip(&self.ir) {
                    *p += v;
                }
            }
        }
        self.prev_ph = Some(self.ph[HOP - 1]);
        self.prev_amp.copy_from_slice(amp);
        self.prev_phase.copy_from_slice(phase);
        // 3. Noise through the aperiodicity, overlap-added with a Hann window.
        // (The transforms use their input as scratch: it's filled anew.)
        self.n_in.copy_from_slice(&self.noise);
        let spec = &mut self.n_spec;
        let _ = self.n_fwd.process_with_scratch(&mut self.n_in, spec, &mut self.scratch);
        spec[0] = Complex32::new(0.0, 0.0);
        for k in 1..=HOP {
            spec[k] *= aperiodicity[k - 1];
        }
        spec[HOP].im = 0.0;
        let _ = self.n_inv.process_with_scratch(spec, &mut self.n_out, &mut self.scratch);
        let scale = 1.0 / (2 * HOP) as f32;
        for k in 0..2 * HOP {
            self.aperiodic[k] += self.n_out[k] * scale * self.hann[k];
        }
        // 4. The post filter, on the periodic and the noise together.
        self.taps.fill(0.0);
        self.taps[..512].copy_from_slice(post);
        let _ = self.pf_fwd.process_with_scratch(&mut self.taps, &mut self.filter, &mut self.scratch);
        if self.t > 0 {
            // The previous frame's last periodic sample, final only now.
            let d = self.periodic[0];
            for k in 0..512 {
                self.out[k] += d * self.prev_h[k];
            }
        }
        self.seg.fill(0.0);
        for k in 0..HOP {
            let p = if k == HOP - 1 { 0.0 } else { self.periodic[1 + k] };
            self.seg[k] = p + self.aperiodic[k];
        }
        let s = &mut self.seg_spec;
        let _ = self.pf_fwd.process_with_scratch(&mut self.seg, s, &mut self.scratch);
        for (a, b) in s.iter_mut().zip(&self.filter) {
            *a *= b;
        }
        s[0].im = 0.0;
        s[PF_FFT / 2].im = 0.0;
        let _ = self.pf_inv.process_with_scratch(s, &mut self.conv, &mut self.scratch);
        let scale = 1.0 / PF_FFT as f32;
        for k in 0..PF_FFT {
            self.out[1 + k] += self.conv[k] * scale;
        }
        // 5. Out with 240 samples, everything moves on.
        self.emit.copy_from_slice(&self.out[..HOP]);
        // Nothing that isn't a number goes out, nor stays in the overlaps.
        if self.emit.iter().any(|v| !v.is_finite()) {
            for buf in [&mut self.emit, &mut self.out, &mut self.periodic, &mut self.aperiodic] {
                for v in buf.iter_mut().filter(|v| !v.is_finite()) {
                    *v = 0.0;
                }
            }
        }
        for buf in [&mut self.out, &mut self.periodic, &mut self.aperiodic] {
            buf.copy_within(HOP.., 0);
            let len = buf.len();
            buf[len - HOP..].fill(0.0);
        }
        self.noise.copy_within(HOP.., 0);
        for k in HOP..2 * HOP {
            self.noise[k] = self.uniform() - 0.5;
        }
        self.prev_h.copy_from_slice(post);
        self.t += 1;
        &self.emit
    }
}

/// A voice in the live chain: 48 kHz blocks in and out, with the silence
/// threshold and the volume of the RVC path.
pub struct Stream {
    voice: Voice,
    live: Live,
    to16: crate::resample::Resampler,
    buf16: Vec<f32>,
    to48: crate::resample::Resampler,
    /// The microphone's level every 10 ms, newest last.
    levels: std::collections::VecDeque<f32>,
    /// The last of the microphone at 48 kHz, for its loudness.
    mic48: Vec<f32>,
    follow: crate::engine::Follow,
    gain: f32,
    pub block_ms: u32,
    pub block48: usize,
}

/// Latency of the graphs beyond the block: their look-ahead and the post
/// filter's overlap (SPEC.md §6).
pub const ALGORITHMIC_MS: u32 = 28;

/// How far back in the 48 kHz microphone the sound of the next frames
/// starts: the `waiting16` samples not converted yet, and the graphs' delay.
fn mic_back(waiting16: usize) -> usize {
    waiting16 * 3 + ALGORITHMIC_MS as usize * 48
}

impl Stream {
    pub fn new(voice: Voice, block_ms: u32) -> Self {
        let live = Live::new(&voice);
        Self {
            voice,
            live,
            to16: crate::resample::Resampler::new(48_000, 16_000),
            buf16: Vec::new(),
            to48: crate::resample::Resampler::new(24_000, 48_000),
            levels: std::collections::VecDeque::new(),
            mic48: Vec::new(),
            follow: crate::engine::Follow::new(24_000),
            gain: 0.0,
            block_ms,
            block48: block_ms as usize * 48,
        }
    }

    pub fn into_voice(self) -> Voice {
        self.voice
    }

    pub fn process(&mut self, block: &[f32], key: f32, formant: f32, vq: f32, gate_db: f32, volume: f32) -> Result<Vec<f32>> {
        for chunk in block.chunks(480) {
            let power = chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len().max(1) as f32;
            self.levels.push_back(10.0 * power.max(1e-12).log10());
        }
        let keep = (300 + self.block_ms as usize) / 10 + 4;
        while self.levels.len() > keep {
            self.levels.pop_front();
        }
        self.buf16.extend(self.to16.process(block));
        let frames = self.buf16.len() / 160;
        self.mic48.extend_from_slice(block);
        let back = mic_back(self.buf16.len());
        if self.mic48.len() < back {
            // The stream's start: silence before it.
            let missing = back - self.mic48.len();
            self.mic48.splice(0..0, std::iter::repeat_n(0.0, missing));
        }
        self.mic48.drain(..self.mic48.len() - back);
        let x: Vec<f32> = self.buf16.drain(..frames * 160).collect();
        let speaker = self.voice.speaker_id(crate::engine::SPEAKER.load(std::sync::atomic::Ordering::Relaxed));
        let mut out = self.live.process(&mut self.voice, &x, speaker, key, formant, vq)?;
        // The microphone's loudness: blocks don't overlap here, and the delay
        // is known exactly (SPEC.md §6), so each moment is given once.
        let amount = crate::engine::LOUDNESS.load(std::sync::atomic::Ordering::Relaxed).min(100) as f32 / 100.0;
        self.follow.apply(amount, &self.mic48, &mut out);
        // The gate by the microphone at the time each 10 ms was spoken, open
        // as the voice starts (20 ms ahead of it), held 250 ms after.
        // The levels of this very block were just pushed, and `out` is this
        // block converted: its last 10 ms (segment `segments - 1`) were
        // spoken in the level `len - 1` less the graphs' look-ahead (2
        // frames, ALGORITHMIC_MS / 10). So segment `s` was spoken at
        // `len - ago`, with `ago = segments - s + 2`: the block is already
        // in `segments - s`, not to be counted again (counting it twice
        // looked a block too early and cut the starts of words).
        let len = self.levels.len();
        let segments = out.len().div_ceil(240).max(1);
        for (s, piece) in out.chunks_mut(240).enumerate() {
            let ago = (segments - s) + ALGORITHMIC_MS as usize / 10;
            // Up to 2 levels after it (exclusive end), 24 before it.
            let newest = (len.saturating_sub(ago) + 3).min(len);
            let oldest = newest.saturating_sub(25 + 2);
            let open = gate_db <= -90.0 || self.levels.range(oldest..newest.min(len)).any(|&l| l > gate_db);
            let target = if open { 1.0 } else { 0.0 };
            for v in piece.iter_mut() {
                let speed = if target > self.gain { 0.02 } else { 0.001 };
                self.gain += (target - self.gain) * speed;
                *v *= self.gain * volume;
            }
        }
        Ok(self.to48.process(&out))
    }
}

/// Converts a file offline (48 kHz mono f32) through the live chain.
pub fn convert_file(dir: &Path, samples: &[f32], block_ms: u32, key: f32) -> Result<Vec<f32>> {
    let mut stream = Stream::new(Voice::load(dir)?, block_ms);
    if stream.block48 == 0 {
        return Err(anyhow!("blocco di 0 ms"));
    }
    // The input padded with silence, so its last part (shorter than a
    // block) and the graphs' delay come out too; the delay is then taken
    // off the start, and the output is as long as the input.
    let delay = ALGORITHMIC_MS as usize * 48;
    let mut input = samples.to_vec();
    input.resize((samples.len() + delay).div_ceil(stream.block48) * stream.block48, 0.0);
    let mut out = Vec::new();
    let mut times = Vec::new();
    for block in input.chunks_exact(stream.block48) {
        let t = std::time::Instant::now();
        out.extend(stream.process(block, key, 0.0, 1.0, -90.0, 1.0)?);
        times.push(t.elapsed().as_secs_f32() * 1000.0);
    }
    times.sort_by(f32::total_cmp);
    if !times.is_empty() {
        let info = format!(
            "Beatrice, blocco {block_ms} ms: mediana {:.1} ms, 90% {:.1} ms\n",
            times[times.len() / 2],
            times[times.len() * 9 / 10]
        );
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(crate::engine::data_dir().join("prova.txt"))
            .and_then(|mut f| std::io::Write::write_all(&mut f, info.as_bytes()));
    }
    out.drain(..delay.min(out.len()));
    out.truncate(samples.len());
    crate::engine::limit_file(&mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_microphone_is_taken_when_the_sound_was_spoken() {
        // An 80 ms block, all of it converted: from 28 ms before it.
        assert_eq!(mic_back(1280), 3840 + 28 * 48);
        // 50 samples were still waiting: it starts that much earlier.
        assert_eq!(mic_back(1330), 3840 + 150 + 28 * 48);
    }
}
