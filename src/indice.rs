//! Builds a voice's .index as RVC's train_index does, without faiss: the
//! HuBERT features shuffled (and, past 200 000, reduced to 10 000 centres),
//! IVF lists from k-means (min(16·√n, n/39) of them), every feature in its
//! nearest list, written in faiss's own IndexIVFFlat format so RVC and the
//! other tools read it as well as Cambiavoce.

use anyhow::{Result, bail};

use crate::faiss::nearest;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

/// k-means on \`data\` (rows of \`dim\`): \`k\` centres after \`iterations\`.
/// An empty cluster takes half of the biggest, as faiss does. Ends early
/// with the stop error if the training is stopped.
pub fn kmeans(data: &[f32], dim: usize, k: usize, iterations: usize, mut progress: impl FnMut(f32)) -> Result<Vec<f32>> {
    let n = data.len() / dim;
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let mut centres: Vec<f32> = order.iter().take(k).flat_map(|&i| data[i * dim..i * dim + dim].iter().copied()).collect();
    let mut assign = vec![0u32; n];
    for it in 0..iterations {
        crate::addestra::stopped()?;
        nearest(data, dim, &centres, &mut assign);
        let mut sums = vec![0f64; k * dim];
        let mut counts = vec![0usize; k];
        for (i, &c) in assign.iter().enumerate() {
            let c = c as usize;
            counts[c] += 1;
            for (s, x) in sums[c * dim..c * dim + dim].iter_mut().zip(&data[i * dim..i * dim + dim]) {
                *s += f64::from(*x);
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for j in 0..dim {
                    centres[c * dim + j] = (sums[c * dim + j] / counts[c] as f64) as f32;
                }
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                continue;
            }
            let big = (0..k).max_by_key(|&j| counts[j]).unwrap_or(0);
            if counts[big] < 2 {
                continue;
            }
            for j in 0..dim {
                let v = centres[big * dim + j];
                let eps = 1.0 / 1024.0;
                centres[c * dim + j] = v * (1.0 + if j % 2 == 0 { eps } else { -eps });
                centres[big * dim + j] = v * (1.0 + if j % 2 == 0 { -eps } else { eps });
            }
            counts[c] = counts[big] / 2;
            counts[big] -= counts[c];
        }
        progress((it + 1) as f32 / iterations as f32);
    }
    Ok(centres)
}

/// The index's bytes and how many lists it has, from features in rows of
/// `dim`, shuffled in their own `Vec` (no copy).
pub fn build_owned(mut data: Vec<f32>, dim: usize, mut progress: impl FnMut(f32, &str)) -> Result<(usize, Vec<u8>)> {
    data.truncate(data.len() / dim * dim);
    let n = data.len() / dim;
    if n < 64 {
        bail!("troppo pochi dati per l'index ({n} vettori)");
    }
    // The rows shuffled in place, swap by swap as Rng::shuffle would order
    // them: the same order as shuffling the row numbers and copying.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        if i != j {
            let (low, high) = data.split_at_mut(i * dim);
            low[j * dim..j * dim + dim].swap_with_slice(&mut high[..dim]);
        }
    }
    if n > 200_000 {
        progress(0.0, "riduco a 10 000 centri (come RVC)");
        // Trained on a sample, as faiss would, then the centres stand for all.
        let sample = &data[..100_000.min(n) * dim];
        data = kmeans(sample, dim, 10_000, 10, |p| progress(p * 0.5, "riduco a 10 000 centri (come RVC)"))?;
    }
    let n = data.len() / dim;
    let nlist = ((16.0 * (n as f64).sqrt()) as usize).min(n / 39).max(1);
    let train = &data[..(256 * nlist).min(n) * dim];
    let centres = kmeans(train, dim, nlist, 20, |p| progress(0.5 + p * 0.45, "k-means delle liste"))?;
    let mut assign = vec![0u32; n];
    nearest(&data, dim, &centres, &mut assign);
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nlist];
    for (i, &c) in assign.iter().enumerate() {
        lists[c as usize].push(i as u32);
    }
    progress(1.0, "scrivo l'index");
    Ok((nlist, write(dim, &centres, &lists, &data)))
}

fn header(b: &mut Vec<u8>, dim: usize, total: usize) {
    b.extend_from_slice(&(dim as i32).to_le_bytes());
    b.extend_from_slice(&(total as i64).to_le_bytes());
    b.extend_from_slice(&(1i64 << 20).to_le_bytes());
    b.extend_from_slice(&(1i64 << 20).to_le_bytes());
    b.push(1);
    b.extend_from_slice(&1i32.to_le_bytes());
}

/// faiss's write_index for an IndexIVFFlat over an IndexFlatL2, nprobe 1.
fn write(dim: usize, centres: &[f32], lists: &[Vec<u32>], data: &[f32]) -> Vec<u8> {
    let nlist = lists.len();
    let total = data.len() / dim;
    let mut b = Vec::with_capacity(data.len() * 4 + total * 8 + centres.len() * 4 + 1024);
    b.extend_from_slice(b"IwFl");
    header(&mut b, dim, total);
    b.extend_from_slice(&(nlist as u64).to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(b"IxF2");
    header(&mut b, dim, nlist);
    b.extend_from_slice(&((nlist * dim) as u64).to_le_bytes());
    for v in centres {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.push(0);
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(b"ilar");
    b.extend_from_slice(&(nlist as u64).to_le_bytes());
    b.extend_from_slice(&((dim * 4) as u64).to_le_bytes());
    b.extend_from_slice(b"full");
    b.extend_from_slice(&(nlist as u64).to_le_bytes());
    for list in lists {
        b.extend_from_slice(&(list.len() as u64).to_le_bytes());
    }
    for list in lists {
        for &i in list {
            for v in &data[i as usize * dim..i as usize * dim + dim] {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &i in list {
            b.extend_from_slice(&i64::from(i).to_le_bytes());
        }
    }
    b
}
