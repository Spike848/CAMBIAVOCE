//! An RVC .index (faiss IndexIVFFlat) read without faiss, and searched as
//! RVC searches it: the nearest list, then its 8 nearest.

use std::io::Read;
use std::path::Path;

use anyhow::{Result, anyhow, bail};

pub struct Index {
    pub dim: usize,
    centroids: Vec<f32>,
    lists: Vec<Vec<f32>>,
}

/// The dot product, in eight lanes the compiler keeps in vector registers.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            s[i] += ca[i] * cb[i];
        }
    }
    let mut total: f32 = s.iter().sum();
    let tail = a.len() / 8 * 8;
    for (x, y) in a[tail..].iter().zip(&b[tail..]) {
        total += x * y;
    }
    total
}

/// The nearest centre of up to 16 points, each centre read once for all of
/// them: |c|² - 2·p·c, the point's own length being the same for every c.
/// `best` gets, for each point, the nearer of what it had and the centres
/// here (numbered from `first`).
#[inline(always)]
fn best_block_plain(points: &[f32], dim: usize, centres: &[f32], norms: &[f32], first: u32, best: &mut [(f32, u32)]) {
    for (c, row) in centres.chunks_exact(dim).enumerate() {
        for (i, b) in best.iter_mut().enumerate() {
            let d = norms[c] - 2.0 * dot(&points[i * dim..i * dim + dim], row);
            if d < b.0 {
                *b = (d, first + c as u32);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn best_block_avx2(points: &[f32], dim: usize, centres: &[f32], norms: &[f32], first: u32, best: &mut [(f32, u32)]) {
    best_block_plain(points, dim, centres, norms, first, best);
}

fn best_block(points: &[f32], dim: usize, centres: &[f32], norms: &[f32], first: u32, best: &mut [(f32, u32)]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, just checked.
        unsafe { best_block_avx2(points, dim, centres, norms, first, best) };
        return;
    }
    best_block_plain(points, dim, centres, norms, first, best);
}

/// Points and centres a thread takes at a time: these centres stay in its
/// core's cache while all these points go over them. With each centre read
/// from memory for every 16 points, memory couldn't keep up.
const POINTS: usize = 256;
const CENTRES: usize = 256;

/// For each row of `data`, its nearest row of `centres` (L2), on every
/// core.
pub fn nearest(data: &[f32], dim: usize, centres: &[f32], out: &mut [u32]) {
    nearest_with(data, dim, centres, out, true);
}

/// `blood`: in Blood where the processor and the system allow it.
fn nearest_with(data: &[f32], dim: usize, centres: &[f32], out: &mut [u32], blood: bool) {
    let norms: Vec<f32> = centres.chunks_exact(dim).map(|c| dot(c, c)).collect();
    let n = data.len() / dim;
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let per = n.div_ceil(threads).max(16).div_ceil(16) * 16;
    let norms = &norms;
    std::thread::scope(|scope| {
        for (part, part_out) in data.chunks(per * dim).zip(out.chunks_mut(per)) {
            scope.spawn(move || {
                for (points, o) in part.chunks(POINTS * dim).zip(part_out.chunks_mut(POINTS)) {
                    let mut best = vec![(f32::MAX, 0u32); o.len()];
                    for (i, (c, m)) in centres.chunks(CENTRES * dim).zip(norms.chunks(CENTRES)).enumerate() {
                        let first = (i * CENTRES) as u32;
                        let done = if blood { best_in_blood(points, dim, c, m, first, &mut best) } else { 0 };
                        for (p, b) in points[done * dim..].chunks(16 * dim).zip(best[done..].chunks_mut(16)) {
                            best_block(p, dim, c, m, first, b);
                        }
                    }
                    for (o, b) in o.iter_mut().zip(&best) {
                        *o = b.1;
                    }
                }
            });
        }
    });
}

/// `best_block` in Blood, for as many of the points as it takes (fours):
/// how many it did, 0 where it can't run.
fn best_in_blood(points: &[f32], dim: usize, centres: &[f32], norms: &[f32], first: u32, best: &mut [(f32, u32)]) -> usize {
    const NONE: u32 = u32::MAX;
    let n = best.len() / 4 * 4;
    let mut far = [f32::MAX; POINTS];
    let mut which = [NONE; POINTS];
    for (f, b) in far.iter_mut().zip(&best[..n]) {
        *f = b.0;
    }
    if n == 0 || !blood_vicini::nearest(&points[..n * dim], centres, norms, dim, &mut far[..n], &mut which[..n]) {
        return 0;
    }
    for ((b, f), w) in best.iter_mut().zip(&far[..n]).zip(&which[..n]) {
        if *w != NONE {
            *b = (*f, first + w);
        }
    }
    n
}

/// The file read as it goes, never whole in memory: the lists are most of
/// it, and holding the file beside them would double the peak.
struct Reader {
    r: std::io::BufReader<std::fs::File>,
    /// Bytes not read yet.
    left: u64,
}

impl Reader {
    /// `n` items of `size` bytes, checked against what's left of the file.
    fn count(&self, n: usize, size: usize) -> Result<usize> {
        match n.checked_mul(size) {
            Some(bytes) if bytes as u64 <= self.left => Ok(bytes),
            _ => bail!("index troncato"),
        }
    }
    fn fill(&mut self, buf: &mut [u8]) -> Result<()> {
        if buf.len() as u64 > self.left {
            bail!("index troncato");
        }
        self.r.read_exact(buf).map_err(|_| anyhow!("index troncato"))?;
        self.left -= buf.len() as u64;
        Ok(())
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0u8; N];
        self.fill(&mut a)?;
        Ok(a)
    }
    /// Passes over `n` bytes.
    fn skip(&mut self, n: usize) -> Result<()> {
        let n = n as u64;
        if n > self.left {
            bail!("index troncato");
        }
        let skipped = std::io::copy(&mut (&mut self.r).take(n), &mut std::io::sink())?;
        if skipped != n {
            bail!("index troncato");
        }
        self.left -= n;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn four(&mut self) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.array::<4>()?).into_owned())
    }
    fn header(&mut self) -> Result<(usize, u64)> {
        let d = self.i32()? as usize;
        let ntotal = self.u64()?;
        self.u64()?;
        self.u64()?;
        self.u8()?;
        let metric = self.i32()?;
        if metric > 1 {
            self.skip(4)?;
        }
        Ok((d, ntotal))
    }
    fn floats(&mut self, n: usize) -> Result<Vec<f32>> {
        self.count(n, 4)?;
        let mut out = Vec::with_capacity(n);
        let mut buf = vec![0u8; 64 << 10];
        let mut left = n;
        while left > 0 {
            let part = left.min(buf.len() / 4);
            self.fill(&mut buf[..part * 4])?;
            out.extend(buf[..part * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            left -= part;
        }
        Ok(out)
    }
}

impl Index {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        let left = file.metadata()?.len();
        let mut r = Reader { r: std::io::BufReader::new(file), left };
        let kind = r.four()?;
        if kind != "IwFl" {
            bail!("index di tipo {kind}: serve IVF Flat, come lo fa RVC");
        }
        let (dim, _) = r.header()?;
        if dim == 0 || dim > 65_536 {
            bail!("index con dimensione {dim} non valida");
        }
        let _nlist = r.u64()?;
        let _nprobe = r.u64()?;
        let quantizer = r.four()?;
        if quantizer != "IxF2" && quantizer != "IxFI" {
            bail!("quantizzatore {quantizer} non gestito");
        }
        let (qd, qn) = r.header()?;
        let n = r.u64()? as usize;
        let centroids = if Some(n) == qd.checked_mul(qn as usize) {
            r.floats(n)?
        } else {
            r.floats(n / 4)?
        };
        let direct = r.u8()?;
        let n = r.u64()? as usize;
        r.skip(r.count(n, 8)?)?;
        if direct == 2 {
            let n = r.u64()? as usize;
            r.skip(r.count(n, 16)?)?;
        }
        if r.four()? != "ilar" {
            bail!("liste dell'index non gestite");
        }
        let nl = r.u64()? as usize;
        let code_size = r.u64()? as usize;
        let list_type = r.four()?;
        let n = r.u64()? as usize;
        r.count(n, 8)?;
        let mut arr = Vec::with_capacity(n);
        for _ in 0..n {
            arr.push(r.u64()? as usize);
        }
        // Each list takes at least a byte of the file: no more of them.
        r.count(nl, 1)?;
        let sizes = if list_type == "full" {
            arr
        } else {
            let mut sizes = vec![0; nl];
            for pair in arr.chunks_exact(2) {
                if pair[0] < nl {
                    sizes[pair[0]] = pair[1];
                }
            }
            sizes
        };
        if code_size != dim * 4 {
            bail!("codici dell'index non float");
        }
        let mut lists = Vec::with_capacity(nl);
        for size in sizes {
            if size == 0 {
                lists.push(Vec::new());
                continue;
            }
            let codes = r.floats(size.checked_mul(dim).ok_or_else(|| anyhow!("index troncato"))?)?;
            r.skip(r.count(size, 8)?)?;
            lists.push(codes);
        }
        // No lists, nothing to search: blend() would look in a list that
        // isn't there.
        if lists.is_empty() {
            bail!("index senza liste");
        }
        if Some(centroids.len()) != qd.checked_mul(lists.len()) || qd != dim {
            return Err(anyhow!("index incoerente"));
        }
        Ok(Self { dim, centroids, lists })
    }

    /// The blend of the 8 nearest of `v`, weighted by 1/d², as RVC.
    pub fn blend(&self, v: &[f32], out: &mut [f32]) -> bool {
        let d = self.dim;
        let dist = |a: &[f32]| -> f32 {
            let mut s = [0f32; 8];
            for (ca, cb) in a.chunks_exact(8).zip(v.chunks_exact(8)) {
                for i in 0..8 {
                    let x = ca[i] - cb[i];
                    s[i] += x * x;
                }
            }
            s.iter().sum()
        };
        let mut best = (f32::MAX, 0);
        for (i, c) in self.centroids.chunks_exact(d).enumerate() {
            let x = dist(c);
            if x < best.0 {
                best = (x, i);
            }
        }
        let list = &self.lists[best.1];
        if list.is_empty() {
            return false;
        }
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(9);
        for (i, row) in list.chunks_exact(d).enumerate() {
            let x = dist(row);
            if top.len() < 8 || x < top[top.len() - 1].0 {
                let at = top.partition_point(|t| t.0 <= x);
                top.insert(at, (x, i));
                top.truncate(8);
            }
        }
        let weights: Vec<f32> = top.iter().map(|t| 1.0 / (t.0.max(1e-6) * t.0.max(1e-6))).collect();
        let total: f32 = weights.iter().sum();
        out.fill(0.0);
        for ((_, i), w) in top.iter().zip(&weights) {
            let row = &list[i * d..i * d + d];
            let w = w / total;
            for (o, x) in out.iter_mut().zip(row) {
                *o += x * w;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    }

    /// Both ways, whole and odd sizes, against every distance worked out in f64.
    #[test]
    fn nearest_is_the_nearest() {
        for (n, k, dim) in [(1, 1, 768), (70, 7, 30), (67, 300, 768), (533, 521, 48), (3, 9, 5)] {
            let (points, centres) = (rows(7, n * dim), rows(99, k * dim));
            let exact: Vec<u32> = points
                .chunks_exact(dim)
                .map(|p| {
                    let d = |c: &[f32]| p.iter().zip(c).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum::<f64>();
                    let all: Vec<f64> = centres.chunks_exact(dim).map(d).collect();
                    (0..k).min_by(|&a, &b| all[a].total_cmp(&all[b])).unwrap() as u32
                })
                .collect();
            for blood in [false, true] {
                let mut out = vec![u32::MAX; n];
                nearest_with(&points, dim, &centres, &mut out, blood);
                assert_eq!(out, exact, "{n} punti, {k} centri, dimensione {dim}, Blood {blood}");
            }
        }
    }

    /// On Windows with AVX2 Blood does the work, not the way round it.
    #[test]
    fn blood_answers_where_it_can() {
        let (p, c) = (rows(3, 4 * 16), rows(5, 2 * 16));
        let norms: Vec<f32> = c.chunks_exact(16).map(|c| dot(c, c)).collect();
        let done = blood_vicini::nearest(&p, &c, &norms, 16, &mut [f32::MAX; 4], &mut [0; 4]);
        assert_eq!(done, blood_vicini::able());
        // Sizes that don't agree are refused.
        assert!(!blood_vicini::nearest(&p[1..], &c, &norms, 16, &mut [f32::MAX; 4], &mut [0; 4]));
    }

    /// cargo test --release -- --ignored --nocapture tempo
    #[test]
    #[ignore = "misura"]
    fn tempo() {
        let (n, k, dim) = (20_000, 2_000, 768);
        let (points, centres) = (rows(7, n * dim), rows(99, k * dim));
        let mut out = vec![0; n];
        for blood in [false, true, false, true] {
            let t = std::time::Instant::now();
            nearest_with(&points, dim, &centres, &mut out, blood);
            println!("{n} punti, {k} centri, Blood {blood}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}
