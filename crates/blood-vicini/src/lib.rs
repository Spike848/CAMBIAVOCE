//! For each point its nearest centre, in Blood (`vicini/`). Only on Windows
//! with AVX2 and FMA: elsewhere `nearest` says it did nothing.
//! And the window's blood, [`sangue`]: one library, as two of Blood's in a
//! program clash.

pub mod sangue;

#[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
unsafe extern "C" {
    fn suono_vicini(
        points: *const f32, points_len: usize,
        centres: *const f32, centres_len: usize,
        norms: *const f32, norms_len: usize,
        dim: u64,
        far: *mut f32, far_len: usize,
        which: *mut u32, which_len: usize,
    ) -> u32;
}

/// `points` and `centres` are rows of `dim`, `norms` the centres' squared
/// lengths. `far` holds, for each point, the smallest |c|² - 2·p·c so far:
/// where a centre here is nearer, it and `which` (the centre's row) change.
/// The points must be a multiple of 4. False: nothing to be trusted was
/// done, and `far` and `which` are to be made again.
pub fn nearest(points: &[f32], centres: &[f32], norms: &[f32], dim: usize, far: &mut [f32], which: &mut [u32]) -> bool {
    #[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
    {
        if !able() {
            return false;
        }
        // SAFETY: the slices live through the call and the two written ones
        // overlap nothing; Blood checks that their sizes agree and keeps no
        // pointer.
        unsafe {
            suono_vicini(
                points.as_ptr(), points.len(),
                centres.as_ptr(), centres.len(),
                norms.as_ptr(), norms.len(),
                dim as u64,
                far.as_mut_ptr(), far.len(),
                which.as_mut_ptr(), which.len(),
            ) == 1
        }
    }
    #[cfg(not(all(windows, target_env = "msvc", target_arch = "x86_64")))]
    {
        let _ = (points, centres, norms, dim, far, which);
        false
    }
}

/// Blood builds for x86-64-v3.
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
