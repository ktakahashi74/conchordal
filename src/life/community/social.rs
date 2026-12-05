use super::Community;
use crate::life::phonation_engine::PhonationClock;

pub(super) fn kuramoto_order_from_phases(phases: &[f32]) -> Option<f32> {
    let mut sum_cos = 0.0f32;
    let mut sum_sin = 0.0f32;
    let mut count = 0u32;
    for &phase in phases {
        if !phase.is_finite() {
            continue;
        }
        sum_cos += phase.cos();
        sum_sin += phase.sin();
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let n = count as f32;
    let r = (sum_cos * sum_cos + sum_sin * sum_sin).sqrt() / n;
    Some(r.clamp(0.0, 1.0))
}

impl Community {
    /// Beat phases of live metric voices, in radians.
    /// Used for the Kuramoto order parameter and the GUI phase circle.
    pub fn entrain_aligned_phases(&self) -> Vec<f32> {
        let mut phases = Vec::with_capacity(self.voices.len());
        for voice in &self.voices {
            if !voice.is_alive() {
                continue;
            }
            let PhonationClock::Coupling(clock) = &voice.phonation_engine.clock else {
                continue;
            };
            let aligned_phase = (clock.beat.phase.fract() * std::f64::consts::TAU) as f32;
            if aligned_phase.is_finite() {
                phases.push(aligned_phase);
            }
        }
        phases
    }

    pub fn kuramoto_order_parameter(&self) -> Option<(f32, usize)> {
        let phases = self.entrain_aligned_phases();
        let r = kuramoto_order_from_phases(&phases)?;
        Some((r, phases.len()))
    }

    /// Entrainment phases plus their Kuramoto order in a single voice scan, for
    /// the UI frame (avoids scanning + allocating twice per frame).
    pub fn entrain_phases_and_order(&self) -> (Vec<f32>, Option<f32>) {
        let phases = self.entrain_aligned_phases();
        let r = kuramoto_order_from_phases(&phases);
        (phases, r)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{spawn_spec_with_freq, test_pop};
    use super::*;
    use crate::core::landscape::Landscape;
    use crate::scenario::Action;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn kuramoto_order_parameter_is_bounded() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(4242);
        let phases: Vec<f32> = (0..256)
            .map(|_| rng.random_range(0.0..std::f32::consts::TAU))
            .collect();
        let r = kuramoto_order_from_phases(&phases).expect("non-empty");
        assert!((0.0..=1.0).contains(&r));
    }

    #[test]
    fn kuramoto_order_parameter_high_for_aligned_low_for_random() {
        let aligned = vec![0.0f32; 128];
        let aligned_r = kuramoto_order_from_phases(&aligned).expect("non-empty");
        assert!(aligned_r > 0.99, "aligned phase set should have high order");

        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        let random: Vec<f32> = (0..128)
            .map(|_| rng.random_range(0.0..std::f32::consts::TAU))
            .collect();
        let random_r = kuramoto_order_from_phases(&random).expect("non-empty");
        assert!(
            random_r < 0.35,
            "random phase set should have low order (got {random_r})"
        );
    }

    #[test]
    fn kuramoto_order_parameter_reads_live_metric_clocks() {
        let mut pop = test_pop();
        let landscape = Landscape::default();
        let untimed = spawn_spec_with_freq(220.0);
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 2,
                ids: vec![4].into(),
                spec: untimed.clone(),
                strategy: None,
            },
            &landscape,
        );
        assert_eq!(pop.entrain_phases_and_order(), (Vec::new(), None));
        let mut spec = untimed;
        spec.control.phonation.spec.timing = crate::scenario::PhonationTiming::Coupled(
            crate::scenario::CoupledTimingSpec::default(),
        );
        spec.control.phonation.spec.duration = crate::scenario::DurationSpec::Gates(1);
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1, 2, 3].into(),
                spec,
                strategy: None,
            },
            &landscape,
        );
        for (idx, voice) in pop.voices.iter_mut().enumerate() {
            if let PhonationClock::Coupling(clock) = &mut voice.phonation_engine.clock {
                clock.beat.phase = idx as f64 + 0.75;
            }
        }

        let (order, count) = pop.kuramoto_order_parameter().expect("order");

        assert_eq!(count, 3);
        assert!(order > 0.99);
    }
}
