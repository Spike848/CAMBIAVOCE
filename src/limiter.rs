//! The last step before the outputs: a look-ahead peak limiter, so a loud
//! voice is turned down for a moment instead of being cut flat.

/// The highest peak let through, about -0.3 dBFS.
pub const CEILING: f32 = 0.966;
const LOOKAHEAD_MS: u32 = 2;
const RELEASE_S: f64 = 0.080;
/// Gains are kept as whole numbers (this one is 1.0): the running sum then
/// never drifts, and a quiet signal really is multiplied by exactly 1.
const ONE: u32 = 1 << 30;

pub struct Limiter {
    /// The samples waiting, the gain each one needs, and the released gain.
    /// All three share one position, and are one longer than the delay.
    samples: Vec<f32>,
    needed: Vec<u32>,
    held: Vec<u32>,
    sum: u64,
    pos: usize,
    gain: u32,
    release: f64,
}

impl Limiter {
    pub fn new(sr: u32) -> Self {
        let sr = sr.max(1);
        let n = (sr * LOOKAHEAD_MS / 1000) as usize + 1;
        Self {
            samples: vec![0.0; n],
            needed: vec![ONE; n],
            held: vec![ONE; n],
            sum: ONE as u64 * n as u64,
            pos: 0,
            gain: ONE,
            release: (-1.0 / (RELEASE_S * sr as f64)).exp(),
        }
    }

    pub fn reset(&mut self) {
        self.samples.fill(0.0);
        self.needed.fill(ONE);
        self.held.fill(ONE);
        self.sum = ONE as u64 * self.held.len() as u64;
        self.pos = 0;
        self.gain = ONE;
    }

    /// How many samples later the sound comes out.
    pub fn delay(&self) -> usize {
        self.samples.len() - 1
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        let n = self.samples.len();
        for s in samples {
            let x = if s.is_finite() { *s } else { 0.0 };
            let peak = x.abs();
            // Rounded down, so the ceiling is never passed.
            let need = if peak > CEILING { (CEILING as f64 / peak as f64 * ONE as f64) as u32 } else { ONE };
            self.samples[self.pos] = x;
            self.needed[self.pos] = need;
            // The lowest gain anything still waiting needs: down at once, up slowly.
            let low = self.needed.iter().fold(ONE, |a, b| a.min(*b));
            self.gain = if low <= self.gain {
                low
            } else {
                let left = (low - self.gain) as f64 * self.release;
                // The tail ends at -100 dB, or it would never get back to exactly 1.
                if left < ONE as f64 * 1e-5 { low } else { low - left.ceil() as u32 }
            };
            self.sum = self.sum - self.held[self.pos] as u64 + self.gain as u64;
            self.held[self.pos] = self.gain;
            self.pos = (self.pos + 1) % n;
            // The average turns each step into a ramp that ends exactly when
            // the peak comes out.
            let gain = (self.sum as f64 / (ONE as u64 * n as u64) as f64) as f32;
            *s = (self.samples[self.pos] * gain).clamp(-CEILING, CEILING);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    fn sine(n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|i| amp * (i as f32 * 0.05).sin()).collect()
    }

    #[test]
    fn quiet_sound_is_only_delayed() {
        let mut l = Limiter::new(SR);
        let d = l.delay();
        assert_eq!(d, 96);
        let input = sine(9600, 0.96);
        let mut out = input.clone();
        l.process(&mut out);
        assert!(out[..d].iter().all(|v| *v == 0.0));
        assert_eq!(&out[d..], &input[..input.len() - d]);
    }

    #[test]
    fn loud_sound_stays_under_the_ceiling_smoothly() {
        let mut l = Limiter::new(SR);
        // A constant level shows the gain itself: quiet, then four times too loud.
        let mut out = vec![0.5; 4800];
        out.extend(vec![4.0; 4800]);
        l.process(&mut out);
        assert!(out.iter().all(|v| v.abs() <= CEILING));
        assert!((out[9599] - CEILING).abs() < 1e-3);
        // Going down is spread over the look-ahead, not one jump.
        let start = 4800 + l.delay();
        assert!(out[4800..start].windows(2).all(|w| (w[1] - w[0]).abs() < 0.01));
        // Loud peaks of any shape.
        let mut out: Vec<f32> = sine(48_000, 3.0).iter().enumerate().map(|(i, v)| if i % 977 < 40 { v * 5.0 } else { *v }).collect();
        l.process(&mut out);
        assert!(out.iter().all(|v| v.abs() <= CEILING));
    }

    #[test]
    fn gain_comes_back_in_about_80_ms_and_fully() {
        let mut l = Limiter::new(SR);
        let mut buf = vec![0.5; 96_000];
        buf[0] = 1.932;
        l.process(&mut buf);
        // The peak halves the gain; one release time later 63% is back.
        let after = 2 * l.delay() + (SR as usize * 80 / 1000);
        let gain = buf[after] / 0.5;
        assert!((0.78..0.85).contains(&gain), "{gain}");
        assert_eq!(buf[95_999], 0.5);
    }

    #[test]
    fn block_size_does_not_matter() {
        let input: Vec<f32> = sine(20_000, 1.0).iter().enumerate().map(|(i, v)| v * (1.0 + (i % 5000) as f32 / 2500.0)).collect();
        let mut whole = input.clone();
        Limiter::new(SR).process(&mut whole);
        for size in [1, 7, 480, 3841] {
            let mut l = Limiter::new(SR);
            let mut parts = input.clone();
            parts.chunks_mut(size).for_each(|c| l.process(c));
            assert_eq!(parts, whole, "{size}");
        }
    }

    #[test]
    fn bad_samples_become_silence_and_reset_forgets() {
        let mut l = Limiter::new(SR);
        let mut buf = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        buf.extend(vec![0.25; 500]);
        l.process(&mut buf);
        assert!(buf[..l.delay() + 3].iter().all(|v| *v == 0.0));
        assert_eq!(buf[l.delay() + 3], 0.25);
        let mut huge = vec![f32::MAX, f32::MIN, f32::MIN_POSITIVE];
        huge.extend(vec![0.25; 500]);
        l.process(&mut huge);
        assert!(huge.iter().all(|v| v.is_finite() && v.abs() <= CEILING));
        l.reset();
        let mut a = sine(1000, 2.0);
        let mut b = a.clone();
        l.process(&mut a);
        Limiter::new(SR).process(&mut b);
        assert_eq!(a, b);
    }
}
