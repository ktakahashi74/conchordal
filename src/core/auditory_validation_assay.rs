//! AUD-M1 addendum 5: 47-hop Flora and unchanged eight-hop consumers.
use super::*;
use crate::life::{community::Community, flora::Flora};
use std::io::Write;

#[path = "auditory_consumer_assay.rs"]
mod current;

fn assess(actual: &Landscape, truth: &Landscape, anchors: &[f32]) -> Value {
    let space = &truth.acoustic.space;
    let hill: Vec<_> = anchors.iter().map(|&a| {
        let (correct, margin) = crate::life::voice::pitch_core::aud_m1_hill_choice(truth, a, anchors);
        let (chosen, _) = crate::life::voice::pitch_core::aud_m1_hill_choice(actual, a, anchors);
        let distance = 1200.0 * (chosen - correct).abs();
        let moved = chosen.to_bits() != a.to_bits();
        let truth_moved = correct.to_bits() != a.to_bits();
        json!({"anchor_hz":a.exp2(),"chosen_hz":chosen.exp2(),"truth_hz":correct.exp2(),"distance_cent":distance,
            "moved":moved,"truth_moved":truth_moved,"truth_margin":margin,"mismatch":distance>6.25 || moved!=truth_moved})
    }).collect();
    let pitch = hill.iter().filter(|v| v["mismatch"] == true).count();
    let ranges = [(space.fmin, space.fmax), (110.0, 880.0), (440.0, 3520.0)];
    let birth = ranges.map(|range| {
        let a = Community::aud_m1_range_mass(actual, range);
        let b = Community::aud_m1_range_mass(truth, range);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>()
    });
    let peaks = Community::aud_m1_respawn(actual);
    let targets = Community::aud_m1_respawn(truth);
    let respawn = targets
        .iter()
        .filter(|&&i| {
            !peaks
                .iter()
                .any(|&j| 1200.0 * (space.centers_log2[i] - space.centers_log2[j]).abs() <= 6.25)
        })
        .count();
    let a = Flora::aud_m1_cell_signs(actual);
    let b = Flora::aud_m1_cell_signs(truth);
    let flora = a
        .iter()
        .zip(&b)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count())
        .sum::<usize>();
    json!({"pitch_errors":pitch,"hill":hill,"birth_l1":birth,"flora_errors":flora,"respawn_errors":respawn,
        "respawn_peaks":peaks,"respawn_targets":targets.len(),"fields":field_errors(actual,truth)})
}
