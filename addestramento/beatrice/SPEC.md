# Beatrice v2 (trainer 2.0.0-rc.0) — realtime ONNX pipeline spec for the Rust engine

Everything here was derived from the trainer source
(\`trainer/beatrice_trainer/__main__.py\`, fierce-cats/beatrice-trainer @ f34836d, MIT) and
verified numerically by \`verify.py\` (see "Verification" at the end). No code or binary from
the closed-source Beatrice runtime / VST / VCClient was used.

Files in this folder:

| file | purpose |
|---|---|
| \`export_onnx.py\` | checkpoint (\`*.pt.gz\`) → \`phone_extractor.onnx\`, \`pitch_estimator.onnx\`, \`converter.onnx\`, \`ir_window.f32\`, \`model_info.json\` |
| \`dsp_reference.py\` | numpy, frame-by-frame reference of the vocoder DSP that follows \`converter.onnx\` — port this 1:1 to Rust |
| \`verify.py\` | ONNX streaming (+ DSP reference) vs trainer offline PyTorch, writes \`out/*.wav\`, CPU timings |
| \`dml_check.py\` | DirectML-EP vs CPU-EP comparison (run with \`venv_dml\`) |
| \`split_data.py\` | splits \`data/<speaker>/*\` into ~5 s chunks (see training pitfalls) |
| \`config_short.json\` | the short-training config used for the test run |

---------------------------------------------------------------------------------------------

## 1. Signal flow and rates

\`\`\`
mic ──► resample to 16 kHz mono f32 (no gain/normalisation)
        │ block of n frames = 160·n samples (n ≥ 1, 1 frame = 10 ms; 40 ms block = n 4)
        ├─► phone_extractor.onnx ──► phone [1,128,n]          ┐
        └─► pitch_estimator.onnx ──► quantized_pitch, pitch_features, energy  ├─► converter.onnx
                                                                            ┘   │ per frame:
            ir_amp[257], ir_phase[257], aperiodicity[240], post_filter[512], pitch_hz
                                                    │
                                     Rust DSP (dsp_reference.py) — 240 samples / frame
                                                    ▼
                                         24 kHz mono f32 output
\`\`\`

* Input: **16 000 Hz** mono float (−1..1). The trainer feeds raw levels (training randomises peak
  amplitude in 0.1…1.0 and adds noise at 20–45 dB SNR), so no AGC/normalisation is required.
* Output: **24 000 Hz** mono float, 240 samples per 10 ms frame. No loudness/post-gain stage
  exists in the trainer; the output can exceed ±1 slightly (clip/limit in the engine).
* Hop: 160 samples @16 k in, 240 samples @24 k out (both 10 ms).
* Block size: any integer number of frames \`n ≥ 1\` (need not be a multiple of 4). All three
  graphs have a dynamic frame axis. Verified for n = 4, 8, 16 (40/80/160 ms).

## 2. Common conventions

* All tensors fp32 unless noted; integer tensors are int64. Batch is always 1.
* \`frame_offset\` (int64 \`[1]\`) = number of 10 ms frames fed **before** this block
  (0 for the first block, then += n). Pass the *same* value to all three graphs of a block.
  It is used for start-of-stream masking and the attention history validity, so it must be
  exact; reset it to 0 together with all states.
* Every state input \`X\` has a matching output \`X_out\` (same shape) that becomes the next
  block's input. Initial value of **every** state = zeros.
* Call order per block: phone_extractor, pitch_estimator (independent, may run in parallel),
  then converter, then the DSP for the n returned frames.
* Frame-index bookkeeping (frame index \`t\` = 10 ms frame of the stream, see §7 for latency):
  * \`phone\` returned for frames \`frame_offset … frame_offset+n−1\`
  * \`quantized_pitch\`, \`pitch_features\` for frames \`frame_offset−2 … +n−3\`
  * \`energy\` for frames \`frame_offset−1 … +n−2\`
  * converter outputs for frames \`frame_offset−2 … frame_offset+n−3\`
  These offsets are already accounted for inside the graphs (the converter consumes this
  block's phone/pitch/energy directly) — the engine just pipes tensors through.
  **The first two converter output frames of the very first block (t = −2, −1) are pre-roll**:
  do not feed them to the DSP (emit 480 zero samples instead to keep the latency constant).

## 3. Graphs

### 3.1 phone_extractor.onnx (speaker-independent, ~14.9 MB)

| name | shape | dtype | meaning |
|---|---|---|---|
| in \`wav\` | [1, 160·n] | f32 | new 16 kHz samples |
| in \`wav_hist\` | [1, 80] | f32 | last 80 input samples (state) |
| in \`conv_state\` | [1, 128, 328] | f32 | causal-conv histories: embed (8) + 20 blocks × 16 |
| in \`kv_cache\` | [20, CAP, 256] | f32 | self-attention K‖V of the last CAP frames, per block |
| in \`frame_offset\` | [1] | i64 | see §2 |
| out \`phone\` | [1, 128, n] | f32 | raw PhoneExtractor head output (before VQ / RMS-norm) |
| out \`wav_hist_out\`, \`conv_state_out\`, \`kv_cache_out\` | as inputs | | next states |

CAP = \`model_info.json:kv_cap\` (default **400 frames = 4 s**, multiple of 4, fixed at export).
The PhoneExtractor contains causal self-attention (20 blocks, 4 heads × 32, no positional
encoding) over frames of the same phase (t mod 4). Offline, the trainer attends to *all*
previous frames of the utterance; a realtime engine must bound that, so the graph keeps a
sliding window of CAP frames (slots older than the stream start are masked via
\`frame_offset\`). CAP = 400 matches the 4 s clips the converter is trained on. With
CAP ≥ utterance length the output is identical to offline (verified); with CAP = 400 on an
8.2 s file the phone features differ from the trainer's whole-file offline run after 4 s
(see Verification) — expected, since the offline reference then has > 4 s of history.
Cost grows linearly with CAP (state = 20·CAP·256·4 B = 8 MB at CAP 400).

### 3.2 pitch_estimator.onnx (speaker-independent, ~8.0 MB)

| name | shape | dtype | meaning |
|---|---|---|---|
| in \`wav\` | [1, 160·n] | f32 | same samples as phone_extractor |
| in \`wav_hist\` | [1, 560] | f32 | last 560 input samples |
| in \`conv_state\` | [1, 192, 290] | f32 | embed (2) + 9 blocks × 32 |
| in \`frame_offset\` | [1] | i64 | |
| out \`quantized_pitch\` | [1, n] | i64 | pitch bin 1…447 (never 0), 96 bins/octave |
| out \`pitch_features\` | [1, 3, n] | f32 | [unvoiced prob, half-pitch ratio, double-pitch ratio] |
| out \`energy\` | [1, 1, n] | f32 | 0.5·log10(max(Σ(frame·cosine win)², 1e-3)) |
| out \`wav_hist_out\`, \`conv_state_out\` | | | |

Inside: the trainer's \`extract_pitch_features\` (560-sample window, hop 160, 64-bin DFT
instantaneous-frequency features, 256-lag YIN-like difference function) implemented with
MatMul/Gather/CumSum (no DFT op → DirectML friendly), the ConvNeXt backbone, the 448-bin head
and \`PitchEstimator.sample_pitch\` (softmax, 4-bin band argmax, half/double features).
Pitch in Hz = 55·2^(bin/96) (bin 1 = 55.4 Hz, bin 447 = 1388 Hz). The engine does not need to
convert anything: the converter takes the bins and returns \`pitch_hz\`.

### 3.3 converter.onnx (model-specific; ~17.9 MB for 1 speaker, +~1.8 MB per extra speaker)

| name | shape | dtype | meaning |
|---|---|---|---|
| in \`phone\` | [1, 128, n] | f32 | from phone_extractor |
| in \`quantized_pitch\` | [1, n] | i64 | from pitch_estimator |
| in \`pitch_features\` | [1, 3, n] | f32 | from pitch_estimator |
| in \`energy\` | [1, 1, n] | f32 | from pitch_estimator |
| in \`speaker_id\` | [1] | i64 | target voice 0…n_speakers−1 (out of range → ORT error) |
| in \`pitch_shift_semitones\` | [1] | f32 | any value; applied as round(semitones·8) bins |
| in \`formant_shift_semitones\` | [1] | f32 | −2…+2, quantised to 0.5 st (index round((fs+2)·2), clamped 0…8) |
| in \`vq_strength\` | [1] | f32 | 1.0 = trainer behaviour (kNN-VQ fully on); 0 = raw phones; lerp in between |
| in \`conv_state\` | [1, 256, 268] | f32 | prenet (6 + 4×32) + ir gen (2 + 2×32) + aperiodicity (2+32) + post-filter (2+32) |
| in \`frame_offset\` | [1] | i64 | |
| out \`ir_amp\` | [1, n, 257] | f32 | periodic-excitation spectrum magnitude (exp already applied) |
| out \`ir_phase\` | [1, n, 257] | f32 | its phase (rad), incl. the +π on odd bins and 0 at DC/Nyquist |
| out \`aperiodicity\` | [1, n, 240] | f32 | noise gains for rFFT bins 1…240 (bin 0 forced to 0) |
| out \`post_filter\` | [1, n, 512] | f32 | per-frame FIR (tap 0 already has +1) |
| out \`pitch_hz\` | [1, n] | f32 | 55·2^(shifted_bin/96) for the DSP |
| out \`conv_state_out\` | | | |

Inside (same order as \`ConverterNetwork.forward\` in eval mode):
1. **VQ** (\`VectorQuantizer\`, part of inference: the trainer installs it as a forward hook on
   the phone-extractor head): cosine-normalise each phone frame, dot with the target speaker's
   512×128 codebook, take the mean of the top-4 codes. Mixed with the raw phone by
   \`vq_strength\`, then RMS-normalised over channels (eps = 1.19e-7).
2. **Pitch shift**: \`bin' = clamp(bin + round(st·96/12), 1, 447)\` (bins equal to 0 untouched;
   they never occur). Round = half-to-even (torch/ONNX semantics). Shifts both the pitch
   conditioning embedding and the excitation frequency.
3. Frame embedding: embed_phone(phone) + sinusoidal embedding(bin') + embed_pitch_features
   ([energy, pitch_features]) + embed_speaker[speaker_id] + embed_formant_shift[index]; SiLU.
4. Vocoder nets: prenet (ConvNeXt ×4 with cross-attention to the speaker's 384×128
   key/value embedding — K/V are pre-projected per speaker at export time, so speaker
   switching is free), then ir / aperiodicity / post-filter generators.
5. The trainer's CrossAttention calls \`scaled_dot_product_attention(dropout_p=0.1)\`
   unconditionally (dropout even in eval). The ONNX graph has **no dropout** (correct
   inference); the offline reference in verify.py is run with that dropout disabled.

Speaker metadata: \`model_info.json:speakers[i] = {id, name, average_pitch_midi}\` (copied from
the paraphernalia toml). Automatic pitch shift as the trainer does for its test set:
\`round(12·log2(f0_target/f0_source))\` = \`average_pitch_midi_target − source_midi\`.

## 4. DSP after converter.onnx (Rust) — see dsp_reference.py

Constants: HOP 240, IR_LEN 512, post-filter FFT 768, SR 24000, \`ir_window\` = 512 learned
floats (\`ir_window.f32\`, little-endian f32; also in the checkpoint as
\`net_g.vocoder.ir_window\`). Noise: uniform in [−0.5, 0.5) (any RNG; the trainer uses torch.rand).
Initial pulse phase: uniform [0,1) (trainer: torch.rand) — any value.

State: \`cum\` (f64 un-wrapped phase sum), \`prev_ph\` (f32 phase of the previous frame's last
sample), previous frame's \`ir_amp/ir_phase\` and \`post_filter\`, periodic buffer (1024 f32,
covers absolute samples [240t−1, …)), aperiodic buffer (480), output accumulator (≥1024),
excitation stream (keep the 240 samples shared by consecutive noise frames).

For each frame t = 0,1,2,… (in order; skip the pre-roll frames t<0):

1. **Phase**: \`nf = f32(pitch_hz / 24000)\`; for j in 0..240: \`cum += nf\` (f64), except the very
   first sample of the stream where \`cum = init_phase\`; \`ph[j] = f32(cum mod 1.0)\`.
2. **Pitch marks**: for every consecutive pair (a, b) = (ph[j−1], ph[j]) with ph[−1] = prev_ph,
   if a > b there is a pulse starting at absolute sample base+j−1:
   \`numer = 1−a; frac = numer/(numer+b)\` (f32);
   \`spec[k] = amp[k]·exp(i·(phase[k] − k·2π/512·frac))\`, k = 0..256;
   \`ir = irfft512(spec) · ir_window\`; add to periodic buffer at base+j−1 … +511.
   amp/phase are the *current* frame's, except for j = 0 (pulse at the previous frame's last
   sample) which uses the *previous* frame's amp/phase.
3. **Noise**: e = excitation[240t … 240t+479]; X = rfft480(e) (rectangular window);
   X[0] = 0; X[1..=240] *= aperiodicity[0..240]; y = irfft480(X) · hann_periodic(480);
   overlap-add y at absolute 240t … 240t+479.
4. **Post filter** (linear, per frame): H = rfft768(post_filter_t).
   seg = periodic[240t … 240t+239] with its last sample set to 0 (it may still receive a
   pulse, see step 2 of the next frame) + aperiodic[240t … 240t+239];
   conv = irfft768(rfft768(seg)·H); add conv[k] to output at absolute 240t−120+k (k<768).
   Also (t>0) add \`periodic[240t−1] · post_filter_{t−1}[k]\` at absolute 240t−121+k (k<512)
   — the deferred last periodic sample of the previous frame, now final.
5. **Emit** output samples [240t−121, 240t+119) (240 samples) and slide all buffers by 240.

This reproduces \`Vocoder.forward\` (overlap_add + generate_noise + post filter + the
\`[120 : 120+L·240]\` trim) exactly (verify: 134 dB SNR with identical noise/phase).
Cost: 1 irfft512 per pitch pulse (≈ f0/100 per frame), 1 rfft/irfft480, 1 rfft768 of the
filter + 1 rfft/irfft768 per frame — negligible vs. the nets.

## 5. Order of calls per block (pseudo-code)

\`\`\`
on block (x16k: [160*n]):
    fo = [frame_offset]
    phone, pe.wav_hist, pe.conv, pe.kv = phone_extractor(x16k, pe.wav_hist, pe.conv, pe.kv, fo)
    qp, pf, en, pi.wav_hist, pi.conv  = pitch_estimator(x16k, pi.wav_hist, pi.conv, fo)
    a, p, ap, pfl, hz, cv.conv = converter(phone, qp, pf, en, spk, shift, formant, vq, cv.conv, fo)
    for i in 0..n:
        t = frame_offset - 2 + i
        out += (t < 0) ? zeros(240) : dsp.process_frame(a[i], p[i], ap[i], pfl[i], hz[i])
    frame_offset += n
\`\`\`
Use ORT IoBinding with ping-pong state buffers to avoid copying the 8 MB kv_cache.

## 6. Latency

Algorithmic (exact, from the index bookkeeping, verified by alignment in verify.py):
output stream sample j (24 kHz, counting the 480 pre-roll zeros) equals the offline output of
input \`[40 zeros] + x\` at sample j − 601, i.e. corresponds to input time j/24000 − 27.54 ms.
Contributions: pitch window/embed look-ahead 2 frames + prenet look-ahead 2 frames (22.5 ms
total beyond the block end, of which 2.5 ms is the 40-sample framing offset), post-filter
overlap 120 samples + 1 deferred sample (5.04 ms).
**Total = block length + 27.5 ms + compute time + resampler + audio-device buffers**
(e.g. 40 ms block → ≈ 67.5 ms + I/O).

## 7. Start-up, resets, pitfalls

* Start-up transient: the trainer pads the utterance start with reflection of future frames for
  energy / pitch conditioning, which a causal stream cannot do. The first ≈2.5 s of a stream may
  differ slightly from the offline file conversion; afterwards the output is identical to the
  offline path to ~1e-5 (all later layers are finite-receptive-field causal convs).
* Reset (device change, model change): zero all states, frame_offset = 0, reset DSP.
* Changing \`speaker_id\`, \`pitch_shift\`, \`formant_shift\`, \`vq_strength\` between blocks is fine
  (no re-init needed); the conv states make the change glide over a few frames.
* \`frame_offset\` is int64; the DSP phase sum is f64 — do not use f32 accumulators.
* The phone-extractor KV window: the engine must not reset/shrink \`kv_cache\` between blocks;
  CAP is baked into the graph (re-export to change it: \`--kv-cap\`).
* Recommended EP: **CPU**. DirectML runs these graphs with numerically identical results
  (dml_check.py: ≥117 dB SNR vs CPU, pitch bins 100 % equal) but is far slower per block
  (hundreds of tiny ops + shape ops partitioned to CPU; measured ~220 ms per 40 ms block on a
  heavily loaded RTX 4080 SUPER vs ~8–11 ms on CPU).
* Input level: do not normalise per block. Feed silence as zeros (not denormals).
* Resampling: the trainer uses torchaudio \`Resample\` (sinc, width 6, rolloff 0.99); any good
  polyphase resampler is fine.

## 8. Assets needed at inference

Only the exported files: \`phone_extractor.onnx\` (14.9 MB) + \`pitch_estimator.onnx\` (8.0 MB)
(identical for every Beatrice 2.0.0-rc.0 model, export once), and per model
\`converter.onnx\` (~17.9 MB, 1 speaker), \`ir_window.f32\` (2 KB, also baked as constant in
nothing else — needed by the DSP), \`model_info.json\`.
They are generated from these trainer assets (training-time only, not needed by the engine):

| asset | size | used for |
|---|---|---|
| assets/pretrained/122_checkpoint_03000000.pt | 14 657 692 B | PhoneExtractor weights (also copied into every training checkpoint) |
| assets/pretrained/104_3_checkpoint_00300000.pt | 7 061 178 B | PitchEstimator weights (also copied into every checkpoint) |
| assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz | 153 189 983 B | fine-tuning base (200 LibriTTS-R speakers), training only |
| assets/noise (259 MB), assets/ir (6.7 MB) | | training augmentation only |
| assets/test (8 wavs) | | evaluation during training |
| UTMOS (torch.hub tarepan/SpeechMOS v1.0.0 + 392 MB checkpoint) | | downloaded on first training run into \`$TORCH_HOME\` |

## 9. Running the trainer non-interactively

\`\`\`
cd trainer
<venv>\Scripts\python.exe -u beatrice_trainer\__main__.py -d <data_dir> -o <out_dir> -c <config.json> [-r]
\`\`\`
* Windows: call the **\`__main__.py\` file**, not the package dir (\`python beatrice_trainer\`):
  DataLoader workers are spawned and must re-import the script, otherwise every worker dies
  with \`AttributeError: Can't get attribute 'WavDataset' on <module '__main__'>\`.
* \`<data_dir>/<speaker_name>/**/*.wav|flac|mp3|…\`; one sub-directory per target voice
  (also for a single voice). Directory order = speaker id.
* \`-r\` resumes from \`<out_dir>/checkpoint_latest.pt.gz\` (needs the same out_dir). Without
  \`-r\` the out_dir must not already contain a checkpoint. Note that \`n_steps\` etc. are
  re-read from the config on resume, so a run can be extended by raising \`n_steps\` + \`-r\`.
* Relative paths inside the config are relative to the trainer repo root (it looks for \`.git\`
  above \`__main__.py\`, so keep the cloned repo layout).
* Set \`TORCH_HOME\` to a writable folder: the first evaluation downloads UTMOS (≈400 MB).
* Output (\`<out_dir>\`): \`config.json\`, a copy of \`__main__.py\`, TensorBoard events (audio
  samples), \`checkpoint_<data_dir_name>_<step:08d>.pt.gz\` (+ \`checkpoint_latest.pt.gz\`) and
  \`paraphernalia_<data_dir_name>_<step:08d>/\` (official-runtime .bin files + toml) at step 1,
  every \`save_interval\` and at \`n_steps\`. **export_onnx.py only needs the .pt.gz**
  (it contains net_g + phone_extractor + pitch_estimator + hyper-parameters); the toml is read
  (if present next to it) for speaker names / average pitch. The \`.bin\` files are the official
  runtime's format and are not used.

Config keys worth exposing (JSON, all others keep defaults from assets/default_config.json):

| key | default | notes |
|---|---|---|
| \`n_steps\` | 10000 | total steps |
| \`warmup_steps\` | 5000 | linear LR warm-up; scale with n_steps (we used n_steps/2) |
| \`batch_size\` | 8 | ~9 GB VRAM at 8 (README); 4 used here because the GPU was shared |
| \`save_interval\` | 2000 | checkpoint + paraphernalia; also the resume granularity |
| \`evaluation_interval\` | 2000 | runs 8 test conversions + UTMOS (slow on a busy GPU); set = n_steps |
| \`num_workers\` | 16 | must be ≥ 1 (persistent_workers=True); 2–4 on Windows |
| \`use_amp\` | true | |
| \`pretrained_file\` | 151_…pt.gz | fine-tuning base |
| \`record_metrics\` | false | TensorBoard scalars |
| \`data_dir\` / \`out_dir\` | — | may also be given in the config (relative to repo root); CLI wins |

Training pitfalls found on this machine:
* The DataLoader uses \`drop_last=True\`: with fewer files than \`batch_size\` an epoch has zero
  batches → \`StopIteration\` crash. Also every epoch restarts the worker queue, so with a few
  files the GPU idles: 12 files ×(batch 8) ran at 1.3 s/step, the same data replicated to 192
  files ran at ~0.36–0.4 s/step. → split the user's audio into ~5 s chunks (\`split_data.py\`)
  and replicate/copy until there are ≥ ~150 files.
* Windows commit-charge exhaustion (WSL VM + other GPU apps) made DataLoader workers die
  randomly (\`MKL FFT error\`, pyworld C++ exception, \`ptxas fatal: Memory allocation failure\`).
  Fewer workers and a small \`save_interval\` + automatic \`-r\` resume loop made it robust.
