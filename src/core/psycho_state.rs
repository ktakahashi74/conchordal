use crate::core::density;
use crate::core::float::sanitize_nonnegative_finite;
use crate::core::landscape::LandscapeParams;
use crate::core::log2space::Log2Space;
use crate::core::roughness_kernel::erb_grid;

#[derive(Clone, Copy, Debug)]
pub struct RoughnessRef {
    pub total: f32,
    pub peak: f32,
}

pub use crate::core::float::sanitize01;

/// Normalize a density curve for potential scans, returning (normalized, mass).
pub fn normalize_density(density_vals: &[f32], du: &[f32], eps: f32) -> (Vec<f32>, f32) {
    let mut norm = vec![0.; density_vals.len()];
    let mass = normalize_density_into(density_vals, du, eps, &mut norm);
    (norm, mass)
}

pub(crate) fn normalize_density_into(
    density_vals: &[f32],
    du: &[f32],
    eps: f32,
    norm: &mut [f32],
) -> f32 {
    assert_eq!(density_vals.len(), du.len(), "density/du length mismatch");
    assert_eq!(
        density_vals.len(),
        norm.len(),
        "density/output length mismatch"
    );
    let mass = density_vals
        .iter()
        .zip(du)
        .map(|(&d, &du)| {
            let d = sanitize_nonnegative_finite(d);
            let du = sanitize_nonnegative_finite(du);
            d * du
        })
        .sum::<f32>();
    norm.fill(0.);
    if !mass.is_finite() || mass <= eps {
        return mass;
    }
    let inv = 1.0 / (mass + eps);
    for (out, &value) in norm.iter_mut().zip(density_vals) {
        let scaled = sanitize_nonnegative_finite(value) * inv;
        // Flush negligible normalized bins (21 orders below f32::EPSILON of unit mass)
        // to eliminate sustained subnormals in the production roughness kernel at large mass.
        *out = if scaled >= 1e-28 { scaled } else { 0.0 };
    }
    mass
}

/// Convert roughness ratio (relative to reference) into normalized state [0, 1].
pub fn roughness_ratio_to_state01(ratio: f32, k: f32) -> f32 {
    if ratio.is_nan() {
        return 0.0;
    }
    if ratio.is_infinite() {
        return if ratio.is_sign_positive() { 1.0 } else { 0.0 };
    }
    let ratio = ratio.max(0.0);
    let k = if k.is_finite() { k.max(1e-6) } else { 1e-6 };
    let r_ref = 1.0 / (1.0 + k);
    if ratio <= 0.0 {
        0.0
    } else if ratio < 1.0 {
        (ratio * r_ref).clamp(0.0, 1.0)
    } else {
        let denom = ratio + k;
        if denom <= 0.0 {
            return 1.0;
        }
        (1.0 - k / denom).clamp(0.0, 1.0)
    }
}

pub fn r_pot_scan_to_r_state01_scan(r_pot_scan: &[f32], r_ref_peak: f32, k: f32, out: &mut [f32]) {
    assert_eq!(out.len(), r_pot_scan.len(), "r scan length mismatch");
    let denom = if r_ref_peak.is_finite() && r_ref_peak > 0.0 {
        r_ref_peak
    } else {
        1.0
    };
    for i in 0..out.len() {
        let ratio = r_pot_scan[i] / denom;
        out[i] = roughness_ratio_to_state01(ratio, k);
    }
}

pub fn h_pot_scan_to_h_state01_scan(h_pot_scan: &[f32], h_ref_max: f32, out: &mut [f32]) {
    assert_eq!(out.len(), h_pot_scan.len(), "h scan length mismatch");
    let denom = if h_ref_max.is_finite() && h_ref_max > 0.0 {
        h_ref_max
    } else {
        1.0
    };
    for i in 0..out.len() {
        out[i] = sanitize01(h_pot_scan[i] / denom);
    }
}

fn roughness_ref_from_r_pot_scan(r_pot_scan: &[f32], du: &[f32]) -> RoughnessRef {
    assert_eq!(r_pot_scan.len(), du.len(), "roughness/du length mismatch");
    let peak = r_pot_scan.iter().copied().fold(0.0f32, f32::max);
    let total = density::density_to_mass(r_pot_scan, du);
    RoughnessRef { total, peak }
}

pub fn build_roughness_reference_density(params: &LandscapeParams, space: &Log2Space) -> Vec<f32> {
    let (erb, du) = erb_grid(space);
    if erb.is_empty() {
        return Vec::new();
    }
    let f0 = params.roughness_ref_f0_hz.max(1.0);
    // Intentionally use Log2Space-aligned nearest-bin mapping so the reference
    // anchor stays consistent with terrain binning.
    let a = space.nearest_index(f0);
    let target_erb = erb[a] + params.roughness_ref_sep_erb;
    let mut b = nearest_bin_by_erb(&erb, target_erb);
    if b == a && erb.len() > 1 {
        b = if a + 1 < erb.len() {
            a + 1
        } else {
            a.saturating_sub(1)
        };
    }

    let mut ref_density = vec![0.0f32; erb.len()];
    let m_a = params.roughness_ref_mass_split.clamp(0.0, 1.0);
    let m_b = 1.0 - m_a;
    if du[a] > 0.0 {
        ref_density[a] += m_a / du[a];
    }
    if b != a && du[b] > 0.0 {
        ref_density[b] += m_b / du[b];
    } else if b == a && du[a] > 0.0 {
        ref_density[a] += m_b / du[a];
    }

    ref_density
}

pub fn compute_roughness_reference(params: &LandscapeParams, space: &Log2Space) -> RoughnessRef {
    let eps = params.roughness_ref_eps.max(1e-12);
    let ref_density = build_roughness_reference_density(params, space);
    let (r_pot_scan, r_total) = params
        .roughness_kernel
        .potential_r_from_log2_spectrum_density(&ref_density, space);
    let (_erb, du) = erb_grid(space);
    let mut ref_vals = roughness_ref_from_r_pot_scan(&r_pot_scan, &du);
    ref_vals.total = r_total.max(eps);
    ref_vals.peak = ref_vals.peak.max(eps);
    ref_vals
}

fn nearest_bin_by_erb(erb: &[f32], target: f32) -> usize {
    let mut best = 0;
    let mut best_diff = f32::MAX;
    for (i, &u) in erb.iter().enumerate() {
        let diff = (u - target).abs();
        if diff < best_diff {
            best_diff = diff;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::consonance_kernel::{ConsonanceKernel, ConsonanceRepresentationParams};
    use crate::core::harmonicity_kernel::{HarmonicityKernel, HarmonicityParams};
    use crate::core::roughness_kernel::{KernelParams, RoughnessKernel};

    fn build_params(space: &Log2Space) -> LandscapeParams {
        LandscapeParams {
            fs: 48_000.0,
            roughness_kernel: RoughnessKernel::new(KernelParams::default(), 0.005),
            harmonicity_kernel: HarmonicityKernel::new(space, HarmonicityParams::default()),
            consonance_kernel: ConsonanceKernel::default(),
            consonance_representation: ConsonanceRepresentationParams::default(),
            consonance_density_roughness_gain: 1.0,
            roughness_aversion: 1.0,
            harmonicity_preference: 1.0,
            habituation: crate::core::habituation::HabituationParams::default(),
            loudness_exp: 1.0,
            ref_power: 1.0,
            tau_ms: 1.0,
            roughness_k: 1.0,
            roughness_ref_f0_hz: 1000.0,
            roughness_ref_sep_erb: 0.25,
            roughness_ref_mass_split: 0.5,
            roughness_ref_eps: 1e-12,
        }
    }

    #[test]
    fn roughness_ref_matches_reference_scan() {
        let space = Log2Space::new(80.0, 8000.0, 96);
        let params = build_params(&space);
        let ref_density = build_roughness_reference_density(&params, &space);
        let (r_pot_scan, r_total) = params
            .roughness_kernel
            .potential_r_from_log2_spectrum_density(&ref_density, &space);
        let (_erb, du) = erb_grid(&space);
        let ref_vals = roughness_ref_from_r_pot_scan(&r_pot_scan, &du);
        let legacy_total = density::density_to_mass(&r_pot_scan, &du);
        let legacy_peak = r_pot_scan.iter().copied().fold(0.0f32, f32::max);
        assert!((ref_vals.total - legacy_total).abs() < 1e-6);
        assert!((ref_vals.peak - legacy_peak).abs() < 1e-6);
        let ref_from_kernel = compute_roughness_reference(&params, &space);
        assert!((ref_from_kernel.total - r_total).abs() < 1e-6);
    }

    #[test]
    fn roughness_reference_anchor_uses_log2space_nearest_index() {
        let space = Log2Space::new(80.0, 8000.0, 96);
        let mut params = build_params(&space);
        params.roughness_ref_f0_hz = 997.0;
        params.roughness_ref_mass_split = 1.0;
        let ref_density = build_roughness_reference_density(&params, &space);
        let peak_idx = ref_density
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .expect("non-empty density");
        assert_eq!(peak_idx, space.nearest_index(params.roughness_ref_f0_hz));
    }

    #[test]
    fn roughness_ratio_state01_matches() {
        let k: f32 = 0.3;
        let legacy = |ratio: f32| {
            if ratio.is_nan() {
                return 0.0;
            }
            if ratio.is_infinite() {
                return if ratio.is_sign_positive() { 1.0 } else { 0.0 };
            }
            let ratio = ratio.max(0.0);
            let k = k.max(1e-6);
            let r_ref = 1.0 / (1.0 + k);
            if ratio <= 0.0 {
                0.0
            } else if ratio < 1.0 {
                (ratio * r_ref).clamp(0.0, 1.0)
            } else {
                let denom = ratio + k;
                if denom <= 0.0 {
                    return 1.0;
                }
                (1.0 - k / denom).clamp(0.0, 1.0)
            }
        };
        for &ratio in &[0.0, 0.5, 1.0, 10.0, f32::INFINITY] {
            let new_val = roughness_ratio_to_state01(ratio, k);
            let old_val = legacy(ratio);
            assert!((new_val - old_val).abs() < 1e-6);
        }
    }

    #[test]
    fn normalize_density_sanitizes_non_finite_values() {
        let density = [1.0, f32::NAN, -2.0, 3.0];
        let du = [0.5, 0.5, 0.5, 0.5];

        let (norm, mass) = normalize_density(&density, &du, 1e-12);

        assert!((mass - 2.0).abs() < 1e-6);
        assert_eq!(norm[1], 0.0);
        assert_eq!(norm[2], 0.0);
        assert!(norm.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    #[should_panic]
    fn r_state_conversion_panics_on_len_mismatch() {
        let r_pot = [0.1f32, 0.2];
        let mut out = [0.0f32; 1];
        r_pot_scan_to_r_state01_scan(&r_pot, 1.0, 1.0, &mut out);
    }
    #[test]
    fn roughness_shape_invariant_to_level() {
        let space = Log2Space::new(80.0, 8000.0, 96);
        let params = build_params(&space);
        let (_erb, du) = erb_grid(&space);

        let mut density = vec![0.0f32; space.n_bins()];
        let mid = density.len() / 2;
        density[mid] = 0.8;
        if mid + 8 < density.len() {
            density[mid + 8] = 0.5;
        }

        let (p1, _) = normalize_density(&density, &du, params.roughness_ref_eps);
        let (r1, _) = params
            .roughness_kernel
            .potential_r_from_log2_spectrum_density(&p1, &space);

        let scaled: Vec<f32> = density.iter().map(|&v| v * 5.0).collect();
        let (p2, _) = normalize_density(&scaled, &du, params.roughness_ref_eps);
        let (r2, _) = params
            .roughness_kernel
            .potential_r_from_log2_spectrum_density(&p2, &space);

        for (a, b) in r1.iter().zip(r2.iter()) {
            assert!((a - b).abs() < 1e-6, "shape changed: {a} vs {b}");
        }
    }

    #[test]
    fn reference_maps_to_expected() {
        let space = Log2Space::new(80.0, 8000.0, 96);
        let params = build_params(&space);
        let ref_density = build_roughness_reference_density(&params, &space);
        let (r_shape, r_total) = params
            .roughness_kernel
            .potential_r_from_log2_spectrum_density(&ref_density, &space);
        let ref_vals = compute_roughness_reference(&params, &space);

        let peak = r_shape.iter().copied().fold(0.0f32, f32::max);
        let r01_peak = roughness_ratio_to_state01(peak / ref_vals.peak, params.roughness_k);
        let r01_scalar = roughness_ratio_to_state01(r_total / ref_vals.total, params.roughness_k);
        let expected = 1.0 / (1.0 + params.roughness_k.max(1e-6));

        assert!((r01_scalar - expected).abs() < 1e-5, "scalar {r01_scalar}");
        assert!((r01_peak - expected).abs() < 1e-5, "peak {r01_peak}");
    }

    #[test]
    fn roughness_ratio_handles_nan_and_inf() {
        let k = 0.3;
        assert_eq!(roughness_ratio_to_state01(f32::NAN, k), 0.0);
        assert_eq!(roughness_ratio_to_state01(f32::INFINITY, k), 1.0);
        assert_eq!(roughness_ratio_to_state01(f32::NEG_INFINITY, k), 0.0);
    }
}
