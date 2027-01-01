//! Living blood: a film that drips from the top edge, drops, a pool, and a
//! heart as in a chest, that bleeds and beats harder and faster with the sound. The liquid is painted in Blood
//! (`sangue/`), only on Windows with x86-64-v3; elsewhere [`Vein`] draws a
//! heart that stands still. No window and no toolkit here: only cells.

#[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
mod blood {
    unsafe extern "C" {
        pub fn sangue_stato(width: u64) -> u64;
        pub fn sangue_passo(state: *mut f32, len: usize, width: u64, height: u64, dt: f32) -> u32;
        pub fn sangue_schizzo(state: *mut f32, len: usize, width: u64, x: f32, y: f32, many: u32, force: f32) -> u32;
        pub fn sangue_ridipingi(
            state: *mut f32, len: usize, width: u64, height: u64,
            room: *mut f32, room_len: usize, out: *mut u32, out_len: usize,
            boxes: *mut u32, boxes_len: usize,
        ) -> u32;
    }
}

/// Measures in points from the top left corner of the area.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Look {
    /// How thick the film at the top is (0: none).
    pub film: f32,
    /// Drops per second at rest.
    pub drops: f32,
    pub heart: (f32, f32),
    /// Width of the heart (0: none); it reaches 0.7 of it up and 0.5 down.
    pub size: f32,
    /// Depth of the pool along the bottom (0: none).
    pub pool: f32,
    /// Where drops break (0: they fall out of sight).
    pub floor: f32,
    /// Side of a cell.
    pub cell: f32,
    /// Beats per minute at rest.
    pub beats: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self { film: 8.0, drops: 1.0, heart: (0.0, 0.0), size: 0.0, pool: 0.0, floor: 0.0, cell: 2.0, beats: 62.0 }
    }
}

/// Linear peak to 0..1 as the eye wants it: still at -48 dB, full at 0 dB.
pub fn from_peak(peak: f32) -> f32 {
    if peak > 0.004 { ((20.0 * peak.log10() + 48.0) / 48.0).clamp(0.0, 1.0) } else { 0.0 }
}

/// Whether the liquid moves on this processor.
pub fn able() -> bool {
    #[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
    return is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("movbe");
    #[cfg(not(all(windows, target_env = "msvc", target_arch = "x86_64")))]
    false
}

/// One area of blood.
#[derive(Default)]
pub struct Vein {
    width: usize,
    height: usize,
    area: (f32, f32),
    look: Look,
    state: Vec<f32>,
    #[cfg_attr(not(windows), allow(dead_code))]
    room: Vec<f32>,
    /// 0xAARRGGBB, either full or empty.
    cells: Vec<u32>,
    /// Where the cells changed when last painted.
    boxes: Vec<[u32; 4]>,
    dirty: bool,
    /// Steps since then that wouldn't have shown.
    waited: u8,
}

impl Vein {
    /// The area in points and what is in it; cheap when nothing changed.
    pub fn set(&mut self, area: (f32, f32), look: Look) {
        if area == self.area && look == self.look && self.width > 0 {
            return;
        }
        // The painter goes eight cells at a time.
        let w = ((area.0.clamp(1.0, 16384.0) / look.cell).round() as usize + 8) / 8 * 8;
        let h = ((area.1.clamp(1.0, 4096.0) / look.cell).ceil() as usize).max(1);
        let fresh = (w, h) != (self.width, self.height);
        (self.area, self.look, self.width, self.height, self.dirty) = (area, look, w, h, true);
        if fresh {
            self.cells = vec![0; w * h];
        }
        #[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
        if able() {
            if fresh {
                // SAFETY: only reckons a length.
                self.state = vec![0.0; unsafe { blood::sangue_stato(w as u64) } as usize];
                self.room = vec![0.0; 2 * (w + 16) * (h + 2)];
            }
            let k = 1.0 / look.cell;
            let s = &mut self.state;
            s[0] = 1.0 + ((area.0 as usize * 31 + area.1 as usize) % 997) as f32;
            (s[2], s[3], s[4]) = (look.heart.0 * k, look.heart.1 * k, look.size * k * 0.83);
            (s[5], s[6], s[8]) = (look.film * k, look.drops, -1.0);
            (s[9], s[10], s[11]) = (look.floor * k, look.beats, look.pool * k);
            // Paint it all again.
            s[23] = 0.0;
            if fresh {
                // Already wet when it appears.
                for _ in 0..150 {
                    self.step(1.0 / 30.0, 0.0, None);
                }
            }
        }
    }

    /// Goes on by `dt` seconds; `level` 0..1 is how much is going on,
    /// `pointer` where the mouse is, in points of the area.
    pub fn step(&mut self, dt: f32, level: f32, pointer: Option<(f32, f32)>) {
        if self.state.is_empty() {
            return;
        }
        let k = 1.0 / self.look.cell;
        self.state[1] = if level.is_finite() { level.clamp(0.0, 1.0) } else { 0.0 };
        (self.state[7], self.state[8]) = pointer.map_or((0.0, -1.0), |p| (p.0 * k, p.1 * k));
        // SAFETY: the state is the length Blood asked for and is written
        // only during the call.
        #[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
        unsafe {
            blood::sangue_passo(self.state.as_mut_ptr(), self.state.len(), self.width as u64, self.height as u64, dt.clamp(0.0, 0.1));
        }
        // The film alone moves by fractions of a cell.
        self.waited += 1;
        if self.state[24] != 0.0 || self.waited >= 4 {
            (self.dirty, self.waited) = (true, 0);
        }
        #[cfg(not(all(windows, target_env = "msvc", target_arch = "x86_64")))]
        let _ = dt;
    }

    /// Droplets from a point of the area.
    pub fn splash(&mut self, at: (f32, f32), many: u32, force: f32) {
        if self.state.is_empty() {
            return;
        }
        let k = 1.0 / self.look.cell;
        // SAFETY: as in step.
        #[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
        unsafe {
            blood::sangue_schizzo(self.state.as_mut_ptr(), self.state.len(), self.width as u64, at.0 * k, at.1 * k, many, force * k);
        }
        #[cfg(not(all(windows, target_env = "msvc", target_arch = "x86_64")))]
        let _ = (at, many, force, k);
    }

    /// Width and height in cells.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Whether the picture is due: the last steps moved it enough to be seen.
    pub fn due(&self) -> bool {
        self.dirty
    }

    /// The cells as they are now, and the parts that changed since last
    /// asked: left, top, right, bottom.
    pub fn cells(&mut self) -> (&[u32], &[[u32; 4]]) {
        self.boxes.clear();
        if std::mem::take(&mut self.dirty) && !self.cells.is_empty() {
            if self.state.is_empty() {
                still(&mut self.cells, self.width, &self.look);
                self.boxes.push([0, 0, self.width as u32, self.height as u32]);
            }
            // SAFETY: Blood checks the lengths against width and height and
            // that there is a box for every 64 cells; the slices are apart.
            #[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
            if !self.state.is_empty() {
                self.boxes.resize(self.width.div_ceil(64), [0; 4]);
                let many = unsafe {
                    blood::sangue_ridipingi(
                        self.state.as_mut_ptr(), self.state.len(), self.width as u64, self.height as u64,
                        self.room.as_mut_ptr(), self.room.len(), self.cells.as_mut_ptr(), self.cells.len(),
                        self.boxes.as_mut_ptr().cast(), self.boxes.len() * 4,
                    )
                };
                self.boxes.truncate(many as usize);
            }
        }
        (&self.cells, &self.boxes)
    }

    /// The cells as bytes R, G, B, A.
    pub fn rgba(&mut self) -> Vec<u8> {
        self.cells().0.iter().flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, *c as u8, (c >> 24) as u8]).collect()
    }
}

/// The big parts of the heart, as in sangue.blood: from x, y to x, y, and the
/// radius at both ends.
const TUBES: [[f32; 6]; 14] = [
    [-0.07, 0.08, 0.22, 0.43, 0.310, 0.130],
    [0.11, 0.04, 0.29, 0.47, 0.270, 0.100],
    [-0.33, -0.14, -0.32, 0.08, 0.170, 0.150],
    [0.31, -0.16, 0.23, -0.19, 0.090, 0.060],
    [-0.08, -0.10, -0.13, -0.40, 0.115, 0.115],
    [-0.13, -0.40, -0.04, -0.53, 0.115, 0.110],
    [-0.04, -0.53, 0.18, -0.48, 0.110, 0.095],
    [-0.13, -0.52, -0.19, -0.80, 0.056, 0.050],
    [0.00, -0.58, -0.01, -0.84, 0.046, 0.040],
    [0.10, -0.55, 0.15, -0.80, 0.048, 0.042],
    [0.02, -0.04, 0.15, -0.33, 0.125, 0.105],
    [0.17, -0.33, 0.42, -0.43, 0.085, 0.070],
    [-0.32, -0.16, -0.31, -0.66, 0.095, 0.085],
    [-0.30, 0.10, -0.31, 0.45, 0.085, 0.080],
];

/// Without the liquid: a thin film, a flat pool and the outline of the heart.
fn still(cells: &mut [u32], width: usize, look: &Look) {
    let film = look.film * 0.5 / look.cell;
    let dry = (cells.len() / width) as f32 - look.pool / look.cell;
    let (cx, cy) = (look.heart.0 / look.cell, look.heart.1 / look.cell);
    let size = look.size * 0.83 / look.cell;
    for (i, c) in cells.iter_mut().enumerate() {
        let (x, y) = ((i % width) as f32 + 0.5, (i / width) as f32 + 0.5);
        let (u, v) = ((x - cx) / size, (y - cy) / size);
        let heart = size > 0.0
            && TUBES.iter().any(|[ax, ay, bx, by, ra, rb]| {
                let (dx, dy) = (bx - ax, by - ay);
                let t = (((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                (u - ax - t * dx).hypot(v - ay - t * dy) < ra + t * (rb - ra)
            });
        *c = if y < film || y > dry || heart { 0xffdc1f3a } else { 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heart() -> Vein {
        let mut v = Vein::default();
        v.set((160.0, 80.0), Look { film: 6.0, heart: (80.0, 40.0), size: 30.0, ..Look::default() });
        v
    }

    #[test]
    fn heart_and_film_are_there_with_or_without_the_liquid() {
        let mut v = heart();
        let (w, h) = v.size();
        assert_eq!(w % 8, 0);
        let (cells, changed) = v.cells();
        assert!(!changed.is_empty() && cells.len() == w * h);
        assert_eq!(cells[20 * w + 40] >> 24, 255, "cuore");
        assert_eq!(cells[1] >> 24, 255, "strato");
        assert!(cells.iter().all(|c| matches!(c >> 24, 0 | 255)));
        assert!(cells.iter().filter(|c| **c == 0).count() > cells.len() / 2);
        assert!(v.cells().1.is_empty());
        assert_eq!(v.rgba().len(), 4 * w * h);
    }

    #[test]
    fn it_moves_only_where_it_can() {
        let mut v = heart();
        let before = v.cells().0.to_vec();
        for _ in 0..20 {
            v.step(0.033, 0.9, Some((40.0, 10.0)));
        }
        v.splash((80.0, 40.0), 8, 60.0);
        assert_eq!(v.cells().0 != before, able());
    }

    #[test]
    fn what_changed_is_in_the_boxes() {
        let mut v = heart();
        let mut before = v.cells().0.to_vec();
        let (w, _) = v.size();
        for i in 0..200 {
            v.step(0.05, if i > 100 { 0.8 } else { 0.0 }, None);
            let (now, boxes) = v.cells();
            for (at, (a, b)) in before.iter().zip(now).enumerate().filter(|(_, (a, b))| a != b) {
                let (x, y) = ((at % w) as u32, (at / w) as u32);
                assert!(boxes.iter().any(|[l, t, r, d]| (*l..*r).contains(&x) && (*t..*d).contains(&y)), "{a:x} {b:x} a {x},{y}");
            }
            before = now.to_vec();
        }
        // With another look it is all painted anew.
        v.set((160.0, 80.0), Look { film: 6.0, heart: (40.0, 40.0), size: 30.0, ..Look::default() });
        assert!(v.cells().0[20 * w + 20] >> 24 == 255);
    }

    #[test]
    fn late_frames_leave_the_film_smooth() {
        let mut v = Vein::default();
        v.set((640.0, 40.0), Look { film: 10.0, drops: 0.0, cell: 1.0, ..Look::default() });
        for _ in 0..200 {
            v.step(0.1, 0.0, None);
        }
        let (w, _) = v.size();
        for line in v.cells().0.chunks_exact(w) {
            let edges = line.windows(2).filter(|p| (p[0] == 0) != (p[1] == 0)).count();
            assert!(edges < w / 12, "{edges} edges in a row: a comb");
        }
    }

    #[test]
    fn a_pool_lies_along_the_bottom() {
        let mut v = Vein::default();
        v.set((320.0, 60.0), Look { film: 0.0, drops: 0.0, pool: 8.0, cell: 1.0, ..Look::default() });
        let (w, h) = v.size();
        let cells = v.cells().0;
        assert!(cells[(h - 2) * w..(h - 1) * w].iter().all(|c| c >> 24 == 255));
        assert!(cells[..(h - 16) * w].iter().all(|c| *c == 0));
    }

    #[test]
    fn what_changed_with_a_pool_is_in_the_boxes_and_little() {
        let mut v = Vein::default();
        v.set((480.0, 240.0), Look { film: 8.0, drops: 1.0, heart: (240.0, 110.0), size: 70.0, pool: 10.0, cell: 1.0, ..Look::default() });
        let mut before = v.cells().0.to_vec();
        let (w, h) = v.size();
        let mut touched = 0;
        for _ in 0..200 {
            v.step(0.05, 0.0, None);
            let (now, boxes) = v.cells();
            assert!(boxes.len() <= w.div_ceil(64));
            let inside = |x: usize, y: usize| boxes.iter().any(|[l, t, r, d]| (*l as usize..*r as usize).contains(&x) && (*t as usize..*d as usize).contains(&y));
            for (at, _) in before.iter().zip(now).enumerate().filter(|(_, (a, b))| a != b) {
                assert!(inside(at % w, at / w), "{},{}", at % w, at / w);
            }
            touched += (0..w * h).filter(|at| inside(at % w, at / w)).count();
            before = now.to_vec();
        }
        assert!(touched < 200 * w * h / 2, "{touched}");
    }

    #[test]
    fn the_heart_is_no_playing_card() {
        // Vessels stand above it on both sides, and its tip points to the right.
        let mut v = Vein::default();
        v.set((160.0, 200.0), Look { film: 0.0, drops: 0.0, heart: (80.0, 110.0), size: 100.0, cell: 1.0, ..Look::default() });
        let (w, _) = v.size();
        let still_there = |cells: &[u32], x: usize, y: usize| cells[y * w + x] >> 24 == 255;
        let cells = v.cells().0.to_vec();
        assert!(still_there(&cells, 53, 65), "vena cava");
        assert!(still_there(&cells, 80, 48), "aorta");
        assert!(still_there(&cells, 102, 145) && !still_there(&cells, 66, 152), "punta");
    }

    #[test]
    fn odd_areas_are_no_trouble() {
        for a in [(0.0, 0.0), (1.0, 5000.0), (3.7, 2.2), (1919.5, 31.0), (f32::NAN, 10.0)] {
            let mut v = Vein::default();
            v.set(a, Look::default());
            v.step(5.0, f32::NAN, None);
            v.cells();
        }
    }

    #[test]
    fn peak_as_the_eye_wants_it() {
        assert_eq!(from_peak(0.0), 0.0);
        assert_eq!(from_peak(1.0), 1.0);
        assert!((from_peak(0.0631) - 0.5).abs() < 0.01);
    }
}
