//! A streaming rational resampler: a windowed-sinc polyphase filter.

pub struct Resampler {
    pub from: u32,
    pub to: u32,
    up: usize,
    down: usize,
    taps: usize,
    filter: Vec<f32>,
    history: Vec<f32>,
    /// The next output's position, in input samples times `up`, from the
    /// start of `history`.
    position: usize,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        Self::with_taps(from, to, 32)
    }

    /// With `taps` input samples under the filter: more is cleaner and
    /// slower, for files rather than the live voice.
    pub fn with_taps(from: u32, to: u32, taps: usize) -> Self {
        let g = gcd(from as usize, to as usize).max(1);
        let up = to as usize / g;
        let down = from as usize / g;
        let length = up * taps;
        let cutoff = 0.5 * 0.92 * (1.0f64).min(up as f64 / down as f64) / up as f64;
        let middle = (length - 1) as f64 / 2.0;
        let filter = (0..length)
            .map(|i| {
                let x = i as f64 - middle;
                let sinc = if x == 0.0 {
                    2.0 * cutoff
                } else {
                    (2.0 * std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * x)
                };
                let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (length - 1) as f64).cos()
                    + 0.08 * (4.0 * std::f64::consts::PI * i as f64 / (length - 1) as f64).cos();
                (sinc * w * up as f64) as f32
            })
            .collect();
        Self {
            from,
            to,
            up,
            down,
            taps,
            filter,
            history: vec![0.0; taps],
            position: taps * up,
        }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.up == self.down {
            return input.to_vec();
        }
        self.history.extend_from_slice(input);
        let mut out = Vec::with_capacity(input.len() * self.up / self.down + 2);
        loop {
            let index = self.position / self.up;
            let phase = self.position % self.up;
            if index >= self.history.len() {
                break;
            }
            let mut acc = 0f32;
            for k in 0..self.taps {
                let Some(i) = index.checked_sub(k) else { break };
                acc += self.filter[phase + k * self.up] * self.history[i];
            }
            out.push(acc);
            self.position += self.down;
        }
        // Keep the last `taps` samples the filter still needs.
        let index = self.position / self.up;
        let keep_from = index.saturating_sub(self.taps);
        if keep_from > 0 {
            self.history.drain(..keep_from);
            self.position -= keep_from * self.up;
        }
        out
    }
}

/// A whole signal from one rate to another, its filter's delay taken out,
/// as long as the input lasts.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    const TAPS: usize = 64;
    let mut r = Resampler::with_taps(from, to, TAPS);
    let mut out = r.process(input);
    out.extend(r.process(&[0.0; TAPS]));
    let delay = (TAPS / 2) * to as usize / from as usize;
    let want = (input.len() as u64 * u64::from(to) / u64::from(from)) as usize;
    out.drain(..delay.min(out.len()));
    out.resize(want, 0.0);
    out
}
