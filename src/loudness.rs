//! Makes the converted voice follow how softly or loudly one speaks (the
//! idea of RVC's rms_mix_rate). Both sides are measured against their own
//! usual speech level, so a quiet microphone doesn't make the voice quiet.

const WINDOW_MS: u32 = 40;
const HOP_MS: u32 = 10;
/// The usual level moves this slowly, so a soft sentence stays soft.
const LEVEL_S: f32 = 15.0;
/// The effect comes in over the first speech heard, while the level settles.
const SETTLE_S: f32 = 1.0;
/// Below this (dBFS) nothing counts as speech.
const SPEECH_DB: f32 = -65.0;
/// Speech is at most this far below the usual level...
const SPEECH_RANGE_DB: f32 = 20.0;
/// ...or gives a converted voice this close to its own: a microphone turned
/// far down still speaks, room noise mostly doesn't.
const VOICE_RANGE_DB: f32 = 6.0;
/// How far below the usual level either side is measured, so silence is safe.
const FLOOR_DB: f32 = -40.0;
const MAX_BOOST_DB: f32 = 6.0;
/// The boost fades out for sound from here to twice as far below the usual
/// level: that is the noise in a pause, not a voice.
const BOOST_RANGE_DB: f32 = 10.0;
/// Speech goes up and down all the time, noise doesn't: the average distance
/// (dB) from the last 100 ms that tells them apart. Each distance counts for
/// at most `SWING_MAX_DB`, so a single step up or down isn't enough.
const SWING_DB: f32 = 2.5;
const SWING_MAX_DB: f32 = 6.0;
/// Both sides together this far above the usual levels, for `JUMP_S`: what
/// was learnt was noise. Levels learnt from speech need far more, or a shout
/// would do it.
const JUMP_DB: f32 = 20.0;
const PROVEN_JUMP_DB: f32 = 35.0;
const JUMP_S: f32 = 0.1;
/// Speech too soft for the learnt levels for this long: they were a bang.
const MISSED_S: f32 = 3.0;

pub struct Loudness {
    sr: f32,
    hop: usize,
    /// The last 40 ms of both sides, squared.
    input: Vec<f32>,
    output: Vec<f32>,
    pos: usize,
    /// The usual speech levels in dB, and the seconds of speech behind them.
    input_level: f32,
    output_level: f32,
    heard: f32,
    /// Some of that was steady sound, which may have been noise.
    steady: bool,
    /// The microphone over the last 100 ms, and how much it moves around it.
    recent: f32,
    swing: f32,
    /// Seconds spent far above the learnt levels, and speaking below them.
    jumped: f32,
    missed: f32,
    gain: f32,
}

/// Squared for measuring; bad or absurd samples can't spoil the sums.
fn square(x: f32) -> f32 {
    if x.is_finite() { x.clamp(-100.0, 100.0).powi(2) } else { 0.0 }
}

fn rms_db(squares: &[f32]) -> f32 {
    let mean = squares.iter().map(|v| *v as f64).sum::<f64>() / squares.len() as f64;
    10.0 * mean.max(1e-12).log10() as f32
}

impl Loudness {
    pub fn new(sr: u32) -> Self {
        let sr = sr.max(1);
        let window = ((sr * WINDOW_MS / 1000) as usize).max(1);
        Self {
            sr: sr as f32,
            hop: ((sr * HOP_MS / 1000) as usize).max(1),
            input: vec![0.0; window],
            output: vec![0.0; window],
            pos: 0,
            input_level: 0.0,
            output_level: 0.0,
            heard: 0.0,
            steady: false,
            recent: SPEECH_DB,
            swing: 0.0,
            jumped: 0.0,
            missed: 0.0,
            gain: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.input.fill(0.0);
        self.output.fill(0.0);
        self.pos = 0;
        self.forget();
        self.recent = SPEECH_DB;
        self.swing = 0.0;
        self.gain = 1.0;
    }

    /// Starts learning the usual levels again.
    fn forget(&mut self) {
        self.input_level = 0.0;
        self.output_level = 0.0;
        self.heard = 0.0;
        self.steady = false;
        self.jumped = 0.0;
        self.missed = 0.0;
    }

    /// `input` and `output` are the same stretch of time. With `amount` 0
    /// the output isn't touched, but the levels are still learnt, so the
    /// effect is ready when it is turned up.
    pub fn apply(&mut self, input: &[f32], output: &mut [f32], amount: f32) {
        let amount = if amount.is_finite() { amount.clamp(0.0, 1.0) } else { 0.0 };
        let n = input.len().min(output.len());
        // Whole steps of about 10 ms in every call: each ramp ends on the
        // level measured at its own end, with nothing left for the next call.
        let steps = n.div_ceil(self.hop);
        for step in 0..steps {
            let (from, to) = (n * step / steps, n * (step + 1) / steps);
            let part = &mut output[from..to];
            for (i, o) in input[from..to].iter().zip(part.iter()) {
                self.input[self.pos] = square(*i);
                self.output[self.pos] = square(*o);
                self.pos = (self.pos + 1) % self.input.len();
            }
            let target = self.measure(part.len() as f32 / self.sr, amount);
            if amount == 0.0 {
                self.gain = 1.0;
                continue;
            }
            let (start, len) = (self.gain, part.len() as f32);
            for (k, o) in part.iter_mut().enumerate() {
                let v = *o * (start + (target - start) * (k + 1) as f32 / len);
                *o = if v.is_finite() { v } else { 0.0 };
            }
            self.gain = target;
        }
    }

    /// Learns the usual levels from the last window and gives its gain.
    fn measure(&mut self, seconds: f32, amount: f32) -> f32 {
        let (input, output) = (rms_db(&self.input), rms_db(&self.output));
        // Silence counts as the floor, or its depth would look like movement.
        let mic = input.max(SPEECH_DB);
        self.recent += (mic - self.recent) * (seconds / 0.1).min(1.0);
        let moved = (mic - self.recent).abs().min(SWING_MAX_DB);
        self.swing += (moved - self.swing) * seconds.min(1.0);
        let varied = self.swing > SWING_DB;

        // Levels learnt from noise are dropped once speech shows it.
        let proven = !self.steady && self.heard >= SETTLE_S;
        let (above, voice_above) = (input - self.input_level, output - self.output_level);
        let limit = if proven { PROVEN_JUMP_DB } else { JUMP_DB };
        let jump = self.heard > 0.0 && above.max(0.0) + voice_above.max(0.0) > limit;
        self.jumped = if jump { self.jumped + seconds } else { (self.jumped - seconds / 2.0).max(0.0) };
        if self.jumped >= JUMP_S || self.missed >= MISSED_S || (self.steady && varied && above > 3.0) {
            self.forget();
        }

        let audible = input > SPEECH_DB && output > SPEECH_DB;
        let near = self.heard == 0.0
            || (input > self.input_level - SPEECH_RANGE_DB && output > self.output_level - SPEECH_RANGE_DB)
            || output > self.output_level - VOICE_RANGE_DB;
        if audible && varied {
            self.missed = if near { 0.0 } else { self.missed + seconds };
        }
        // Steady sound is only a first guess, until there is speech.
        if audible && near && (varied || !proven) && (!jump || self.heard == 0.0) {
            self.steady |= !varied;
            // A plain average at first, then a slow one.
            self.heard = (self.heard + seconds).min(LEVEL_S);
            let weight = (seconds / self.heard).min(1.0);
            self.input_level += (input - self.input_level) * weight;
            self.output_level += (output - self.output_level) * weight;
        }
        // During a jump the levels can't be trusted: the voice stays as it is.
        if self.heard == 0.0 || jump {
            return 1.0;
        }
        let wanted = (input - self.input_level).max(FLOOR_DB);
        let present = (output - self.output_level).max(FLOOR_DB);
        let amount = amount * (self.heard / SETTLE_S).min(1.0);
        let boost = MAX_BOOST_DB * (2.0 + present / BOOST_RANGE_DB).clamp(0.0, 1.0);
        10f32.powf(((wanted - present) * amount).min(boost) / 20.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;
    const BLOCK: usize = 3840;

    /// White noise with the given RMS.
    fn noise(seconds: f32, rms: f32, mut seed: u32) -> Vec<f32> {
        (0..(seconds * SR as f32) as usize)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * rms * 3f32.sqrt()
            })
            .collect()
    }

    fn run(l: &mut Loudness, input: &[f32], output: &[f32], amount: f32, block: usize) -> Vec<f32> {
        let mut out = output.to_vec();
        for (i, o) in input.chunks(block).zip(out.chunks_mut(block)) {
            l.apply(i, o, amount);
        }
        out
    }

    /// How much louder `a` is than `b`, in dB.
    fn change(a: &[f32], b: &[f32]) -> f32 {
        let power = |x: &[f32]| x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        (10.0 * (power(a) / power(b)).log10()) as f32
    }

    fn amp(db: f32) -> f32 {
        10f32.powf(db / 20.0)
    }

    /// Noise that swings like syllables, with a gap after every few words.
    fn speech(seconds: f32, db: f32, swing: f32, seed: u32) -> Vec<f32> {
        let mut v = noise(seconds, 1.0, seed);
        for (i, s) in v.iter_mut().enumerate() {
            let t = i as f32 / SR as f32;
            let gap = if t % 2.5 > 2.1 { -30.0 } else { 0.0 };
            *s *= amp(gap + swing * (t * 3.7 * std::f32::consts::TAU).sin());
        }
        let rms = (v.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32;
        v.iter_mut().for_each(|s| *s *= amp(db) / rms);
        v
    }

    /// Normal speech, -25 dB in and -20 dB out, half a second after it starts.
    fn assert_normal_speech(l: &mut Loudness, varied: bool, case: &str) {
        let (input, voice) = if varied {
            (speech(10.0, -25.0, 10.0, 11), speech(10.0, -20.0, 8.0, 12))
        } else {
            (noise(10.0, amp(-25.0), 11), noise(10.0, amp(-20.0), 12))
        };
        let out = run(l, &input, &voice, 1.0, BLOCK);
        for (from, to) in [(0.5, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 10.0)] {
            let part = (from * SR as f32) as usize..(to * SR as f32) as usize;
            let db = change(&out[part.clone()], &voice[part]);
            assert!(db.abs() < 2.0, "{case}, varied {varied}, from {from} s: {db} dB");
        }
    }

    #[test]
    fn noise_before_the_first_words_is_not_the_usual_level() {
        for varied in [false, true] {
            for (i, o) in [(-50.0, -60.0), (-50.0, -35.0), (-40.0, -60.0), (-40.0, -35.0), (-35.0, -45.0), (-50.0, -22.0)] {
                let mut l = Loudness::new(SR);
                run(&mut l, &noise(15.0, amp(i), 1), &noise(15.0, amp(o), 2), 1.0, BLOCK);
                assert_normal_speech(&mut l, varied, &format!("noise {i} in, {o} out"));
            }
        }
    }

    #[test]
    fn noise_in_a_long_pause_is_not_the_usual_level() {
        for varied in [false, true] {
            for (i, o) in [(-40.0, -60.0), (-50.0, -60.0), (-50.0, -35.0), (-40.0, -35.0)] {
                let mut l = Loudness::new(SR);
                assert_normal_speech(&mut l, varied, "first");
                run(&mut l, &noise(30.0, amp(i), 1), &noise(30.0, amp(o), 2), 1.0, BLOCK);
                assert_normal_speech(&mut l, varied, &format!("pause {i} in, {o} out"));
            }
        }
    }

    #[test]
    fn faint_noise_in_a_pause_is_not_raised() {
        for varied in [false, true] {
            for (i, o) in [(-35.0, -60.0), (-40.0, -60.0), (-50.0, -55.0), (-40.0, -45.0)] {
                let mut l = Loudness::new(SR);
                assert_normal_speech(&mut l, varied, "first");
                let voice = noise(10.0, amp(o), 2);
                let out = run(&mut l, &noise(10.0, amp(i), 1), &voice, 1.0, BLOCK);
                let db = change(&out[BLOCK..], &voice[BLOCK..]);
                assert!(db < 0.5, "{i} in, {o} out, varied {varied}: {db} dB");
            }
        }
    }

    #[test]
    fn soft_and_loud_words_leave_the_usual_level() {
        // The converted voice moves less than the one speaking.
        for (step, out_step, wanted) in [(-12.0, -2.0, -13.0..-5.0), (12.0, 4.0, 2.0..6.1)] {
            let mut l = Loudness::new(SR);
            assert_normal_speech(&mut l, true, "first");
            let voice = speech(3.0, -20.0 + out_step, 8.0, 4);
            let out = run(&mut l, &speech(3.0, -25.0 + step, 10.0, 3), &voice, 1.0, BLOCK);
            let db = change(&out, &voice);
            assert!(wanted.contains(&db), "{step}: {db} dB");
            let voice = speech(2.0, -20.0, 8.0, 6);
            let db = change(&run(&mut l, &speech(2.0, -25.0, 10.0, 5), &voice, 1.0, BLOCK), &voice);
            // The level drifts a little in three seconds, on purpose.
            assert!(db.abs() < 3.5, "after {step}: {db} dB");
        }
    }

    #[test]
    fn a_bang_does_not_leave_the_voice_quiet() {
        for (mic, voice) in [(-5.0, -5.0), (0.0, 0.0)] {
            let mut l = Loudness::new(SR);
            run(&mut l, &noise(0.5, amp(mic), 1), &noise(0.5, amp(voice), 2), 1.0, BLOCK);
            let voice = speech(10.0, -20.0, 8.0, 4);
            let out = run(&mut l, &speech(10.0, -25.0, 10.0, 3), &voice, 1.0, BLOCK);
            let last = 6 * SR as usize;
            assert!(change(&out[last..], &voice[last..]).abs() < 2.0);
        }
    }

    #[test]
    fn microphone_gain_does_not_change_the_voice() {
        let voice = noise(4.0, 0.1, 1);
        for mic in [0.005, 0.03, 0.1, 0.4] {
            let input = noise(4.0, mic, 2);
            for block in [480, 1000, BLOCK] {
                let out = run(&mut Loudness::new(SR), &input, &voice, 1.0, block);
                for (o, v) in out.chunks(SR as usize).zip(voice.chunks(SR as usize)) {
                    let db = change(o, v);
                    assert!(db.abs() < 1.0, "mic {mic}, block {block}: {db} dB");
                }
            }
        }
    }

    #[test]
    fn softer_speech_comes_out_softer() {
        let mut l = Loudness::new(SR);
        let voice = noise(5.0, 0.1, 1);
        run(&mut l, &noise(5.0, 0.05, 2), &voice, 1.0, BLOCK);
        let mut half = Loudness::new(SR);
        run(&mut half, &noise(5.0, 0.05, 2), &voice, 0.5, BLOCK);
        let (soft, voice) = (noise(2.0, 0.0125, 3), noise(2.0, 0.1, 4));
        let full = change(&run(&mut l, &soft, &voice, 1.0, BLOCK), &voice);
        assert!((-13.0..-9.0).contains(&full), "{full} dB");
        let part = change(&run(&mut half, &soft, &voice, 0.5, BLOCK), &voice);
        assert!((-6.5..-4.5).contains(&part), "{part} dB");
    }

    #[test]
    fn boost_is_capped() {
        let mut l = Loudness::new(SR);
        assert_normal_speech(&mut l, true, "first");
        // A shout, 18 dB up, converted no louder than before.
        let voice = speech(1.0, -20.0, 8.0, 4);
        let db = change(&run(&mut l, &speech(1.0, -7.0, 10.0, 3), &voice, 1.0, BLOCK), &voice);
        assert!((5.0..6.05).contains(&db), "{db} dB");
    }

    #[test]
    fn a_pause_does_not_move_the_usual_level() {
        let mut l = Loudness::new(SR);
        let (speech, voice) = (noise(5.0, 0.1, 1), noise(5.0, 0.1, 2));
        run(&mut l, &speech, &voice, 1.0, BLOCK);
        let before = (l.input_level, l.output_level);
        // Room noise, 34 dB below the speech, and next to nothing converted.
        run(&mut l, &noise(20.0, 0.002, 3), &noise(20.0, 0.001, 4), 1.0, BLOCK);
        // The windows across the edge still hold some speech.
        assert!((l.input_level - before.0).abs() < 0.2 && (l.output_level - before.1).abs() < 0.2);
        assert!(change(&run(&mut l, &speech, &voice, 1.0, BLOCK), &voice).abs() < 1.0);
    }

    #[test]
    fn a_microphone_turned_far_down_is_learnt_again() {
        let mut l = Loudness::new(SR);
        let voice = noise(5.0, 0.1, 1);
        run(&mut l, &noise(5.0, 0.3, 2), &voice, 1.0, BLOCK);
        let voice = noise(80.0, 0.1, 3);
        let out = run(&mut l, &noise(80.0, 0.01, 4), &voice, 1.0, BLOCK);
        let last = voice.len() - SR as usize;
        assert!(change(&out[last..], &voice[last..]).abs() < 1.0);
    }

    #[test]
    fn amount_zero_changes_nothing() {
        let mut l = Loudness::new(SR);
        let (input, voice) = (noise(1.0, 0.02, 1), noise(1.0, 0.1, 2));
        run(&mut l, &input, &voice, 1.0, BLOCK);
        let out = run(&mut l, &input, &voice, 0.0, BLOCK);
        assert!(out.iter().zip(&voice).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn gain_has_no_jumps_between_calls() {
        let mut l = Loudness::new(SR);
        // A constant voice shows the gain; the microphone goes loud, soft, silent.
        let mut input = noise(3.0, 0.1, 1);
        input.extend(noise(1.0, 0.01, 2));
        input.extend(vec![0.0; SR as usize]);
        input.extend(noise(1.0, 0.3, 3));
        for block in [1000, BLOCK] {
            l.reset();
            let out = run(&mut l, &input, &vec![0.1; input.len()], 1.0, block);
            let jump = out.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
            // At most the whole range in one step of 10 ms (never under 5 ms here).
            assert!(jump <= 0.2 / 240.0, "{jump}");
        }
    }

    #[test]
    fn silence_and_bad_samples_stay_finite() {
        let mut l = Loudness::new(SR);
        let zeros = vec![0.0; BLOCK];
        assert_eq!(run(&mut l, &zeros, &zeros, 1.0, BLOCK), zeros);
        let voice = noise(1.0, 0.1, 1);
        run(&mut l, &voice, &voice, 1.0, BLOCK);
        let mut bad = voice.clone();
        for (i, v) in bad.iter_mut().enumerate().step_by(7) {
            *v = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN][i % 5];
        }
        for (i, o) in [(&bad, &voice), (&voice, &bad), (&bad, &bad), (&voice, &voice)] {
            assert!(run(&mut l, i, o, 1.0, BLOCK).iter().all(|v| v.is_finite()));
        }
        l.apply(&[], &mut [], 1.0);
        l.apply(&[0.1], &mut [0.1], f32::NAN);
        assert!(l.gain.is_finite() && l.input_level.is_finite());
    }
}
