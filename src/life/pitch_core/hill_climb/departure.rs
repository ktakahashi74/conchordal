//! Leaving a settled pitch for another well-fitting one.
//!
//! The search moves a settled Voice only by accepting a worse pitch, so one
//! temperature sets both how often it moves and how badly it lands. Here whether
//! to leave is one draw and where to go is another, among the score's own peaks.

use super::cents_to_log2;
use crate::core::log2space::Log2Space;
use rand::{Rng, RngExt};

/// Pitches closer than this count as the same place.
const SAME_PLACE_CENTS: f32 = 50.0;

pub(super) fn same_place(a_log2: f32, b_log2: f32) -> bool {
    (a_log2 - b_log2).abs() < cents_to_log2(SAME_PLACE_CENTS)
}

/// Draw one of the other local maxima of `score` around `pitch_log2`, weighted by
/// `exp(score / temperature)`; zero temperature takes the highest.
pub(super) fn another_peak<R: Rng>(
    space: &Log2Space,
    pitch_log2: f32,
    window_bins: usize,
    temperature: f32,
    peaks: &mut Vec<(f32, f32)>,
    mut score: impl FnMut(f32) -> f32,
    rng: &mut R,
) -> Option<f32> {
    let center = space.index_of_log2(pitch_log2)?;
    let start = center.saturating_sub(window_bins);
    let end = (center + window_bins).min(space.n_bins() - 1);
    let (lo, hi) = space.voice_pitch_bounds_log2();
    peaks.clear();
    let mut before = f32::NAN;
    let mut here = f32::NAN;
    for i in start..=end {
        let after = score(space.centers_log2[i]);
        // A plateau counts once, at its upper edge. An unknown neighbor is no peak.
        if here >= before && here > after {
            let bend = before - 2.0 * here + after;
            let shift = (0.5 * (before - after) / bend).clamp(-0.5, 0.5);
            let at = space.centers_log2[i - 1];
            let peak = at + shift * (space.centers_log2[i] - at);
            if (lo..=hi).contains(&peak) && !same_place(peak, pitch_log2) {
                peaks.push((peak, here));
            }
        }
        (before, here) = (here, after);
    }
    let best = peaks.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
    if temperature <= 0.0 {
        return Some(best.0);
    }
    let weight = |s: f32| ((s - best.1) / temperature).exp();
    let total: f32 = peaks.iter().map(|p| weight(p.1)).sum();
    let mut left = rng.random_range(0.0..1.0) * total;
    for &(pitch, s) in peaks.iter() {
        left -= weight(s);
        if left < 0.0 {
            return Some(pitch);
        }
    }
    Some(best.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::SmallRng};

    fn draw(temperature: f32, hills: &[(f32, f32)], n: usize) -> Vec<Option<f32>> {
        let space = Log2Space::new(55.0, 8000.0, 96);
        let from = 440.0_f32.log2();
        let mut rng = SmallRng::seed_from_u64(7);
        let score = |x: f32| {
            hills
                .iter()
                .map(|&(cents, top)| top - (1200.0 * (x - from) - cents).abs() / 100.0)
                .fold(-9.0, f32::max)
        };
        let mut peaks = Vec::new();
        (0..n)
            .map(|_| another_peak(&space, from, 64, temperature, &mut peaks, score, &mut rng))
            .map(|p| p.map(|p| 1200.0 * (p - from)))
            .collect()
    }

    #[test]
    fn a_departure_lands_on_another_peak_and_prefers_the_better_one() {
        let hills = [(0.0, 1.0), (30.0, 1.1), (498.0, 0.9), (-316.0, 0.6)];
        for p in draw(0.0, &hills, 8) {
            assert!((p.unwrap() - 498.0).abs() < 7.0, "{p:?}");
        }
        let many = draw(0.3, &hills, 4000);
        let near = |c: f32| many.iter().filter(|p| (p.unwrap() - c).abs() < 7.0).count();
        assert_eq!(near(498.0) + near(-316.0), many.len());
        // The two differ by 0.3, one temperature, so the odds are e to 1.
        let odds = near(498.0) as f32 / near(-316.0) as f32;
        assert!((odds - std::f32::consts::E).abs() < 0.35, "{odds}");
    }

    #[test]
    fn with_nowhere_to_go_the_voice_stays() {
        assert_eq!(draw(0.1, &[(10.0, 1.0)], 1), [None]);
    }
}
