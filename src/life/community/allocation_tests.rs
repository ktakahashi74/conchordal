use super::tests::{runtime_landscape, spawn_spec_with_freq, test_pop};
use super::*;
use crate::scenario::{Action, ControlUpdateMode};

#[test]
fn community_steady_hops_reuse_respawn_social_and_sequential_storage() {
    let landscape = runtime_landscape();
    let mut community = test_pop();
    community.control_update_mode = ControlUpdateMode::SequentialRotating;
    community.apply_action(
        Action::Spawn {
            origin: None,
            population_id: 7,
            ids: vec![70, 71, 72].into(),
            spec: spawn_spec_with_freq(330.0),
            strategy: None,
        },
        &landscape,
    );
    let mut model = GeneratorModel::new(community.time, landscape.acoustic.space.clone());
    let mut batches = Vec::new();
    let dt = community.time.hop as f32 / community.time.fs;
    for frame in 0..4 {
        community.advance(64, frame, dt, &landscape);
        community.collect_phonation_batches_into(
            &mut model,
            &landscape,
            frame * 64,
            &Default::default(),
            &mut batches,
        );
        community.cleanup_dead(frame, dt, false, &landscape);
    }
    crate::runtime_profile::begin_allocations();
    for frame in 4..104 {
        community.advance(64, frame, dt, &landscape);
        community.collect_phonation_batches_into(
            &mut model,
            &landscape,
            frame * 64,
            &Default::default(),
            &mut batches,
        );
        community.cleanup_dead(frame, dt, false, &landscape);
    }
    let counts = crate::runtime_profile::finish_allocations().unwrap();
    assert_eq!((counts.count, counts.bytes), (0, 0));
    assert_eq!(community.voices.len(), 3);
}

#[test]
fn loo_observation_delivery_steady_state_allocates_nothing() {
    let mut landscape = runtime_landscape();
    let mut community = test_pop();
    community.apply_action(
        Action::Spawn {
            origin: None,
            population_id: 7,
            ids: vec![70, 71, 72].into(),
            spec: spawn_spec_with_freq(330.0),
            strategy: None,
        },
        &landscape,
    );
    for voice in &community.voices {
        landscape
            .ecology
            .observations
            .push(crate::core::stream::loo::Observation {
                owner: crate::life::owner::voice(voice.id(), voice.metadata.generation),
                perception: Some(crate::core::stream::loo::Perception {
                    support: None,
                    h_scan: vec![0.; landscape.acoustic.space.n_bins()],
                    r_scan: vec![0.; landscape.acoustic.space.n_bins()],
                    score_scan: vec![0.; landscape.acoustic.space.n_bins()].into(),
                    onset_habituation_state_scan: None,
                    onset_habituation_end: 0,
                    onset_habituation_known: false,
                }),
                power_scan: None,
                mass_scan: None,
                level_scan: None,
            });
    }
    community.update_loo_ownership(&landscape);
    crate::runtime_profile::begin_allocations();
    let start = crate::clock::Instant::now();
    for _ in 0..300 {
        community.update_loo_ownership(std::hint::black_box(&landscape));
        for voice in &mut community.voices {
            assert_eq!(voice.pitch_ctl.environment_score(&landscape, 330.), 0.);
        }
    }
    let elapsed = start.elapsed();
    let counts = crate::runtime_profile::finish_allocations().unwrap();
    println!("L1_CONSUMER_ALLOC counts={counts:?} iterations=300 voices=3 elapsed={elapsed:?}");
    assert_eq!((counts.count, counts.bytes), (0, 0));
}
