//! B-7 deterministic, bounded offline rendering on actual Voice and PCM paths.

use super::*;
use serde_json::json;

#[derive(PartialEq)]
struct FlagSnapshot {
    sample: Tick,
    voices: serde_json::Value,
    slots: serde_json::Value,
    pcm: [Vec<u32>; 2],
}

fn render_metabolism_flags(metabolism: Option<bool>, prototype: bool) -> Vec<FlagSnapshot> {
    let path = "tests/scripts/body_birth_metabolism_flags.rhai";
    let mut config = AppConfig {
        body_metabolism: metabolism.map(|enabled| crate::config::BodyMetabolismConfig {
            enabled,
            updates_per_hop: 2,
            observation_frames: 8,
            representative_hold_sec: 1.0,
        }),
        render_prototype: prototype,
        ..Default::default()
    };
    config.analysis.nfft = 2048;
    config.dcc.coupling_strength = 0.0;
    let scenario = compile_scenario_from_script(std::path::Path::new(path), Some(42)).unwrap();
    assert_eq!(scenario.seed, 42);
    let snapshots = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = Arc::clone(&snapshots);
    let probe: OfflineBodyProbe = Box::new(move |state, now, _, pcm| {
        let voices: Vec<_> = state
            .pop
            .voices
            .iter()
            .map(|voice| {
                let energy = voice.life.assay_energy().map(|e| {
                    assert!((0.0..=1.0).contains(&e));
                    e.to_bits()
                });
                let frequency = voice.body.base_freq_hz();
                assert!(frequency.is_finite() && frequency > 0.0);
                json!({"id":voice.id(),"generation":voice.metadata.generation,
                "alive":voice.is_alive(),"energy":energy,"freq":frequency.to_bits(),
                "target":voice.pitch_ctl.target_pitch_log2().to_bits()})
            })
            .collect();
        let slots = state.pop.body_metabolism.as_ref().map_or_else(
            || json!([]),
            crate::life::body_metabolism::assay::slot_snapshot,
        );
        let pcm = pcm.map(|bus| {
            bus.iter()
                .map(|sample| {
                    assert!(sample.is_finite());
                    sample.to_bits()
                })
                .collect()
        });
        captured.lock().unwrap().push(FlagSnapshot {
            sample: now,
            voices: json!(voices),
            slots,
            pcm,
        });
    });
    let (wav_tx, _wav_rx) = crate::handoff::unbounded();
    let wiring = wire_runtime(
        &config,
        48_000,
        "body flag regression".into(),
        scenario,
        Arc::new(AtomicBool::new(false)),
        WiringOptions {
            score: None,
            end_request: Arc::new(AtomicBool::new(false)),
            duration_sec: None,
            offline_body_probe: Some(probe),
            #[cfg(test)]
            raw_t2_delay: std::time::Duration::ZERO,
            ui_tx: None,
            listener_forced: false,
            wait_user_exit: false,
            start_playing: true,
            audio_prod: None,
            pcm_output: if prototype {
                PcmOutput::Render(wav_tx)
            } else {
                PcmOutput::Disabled
            },
            reporter: None,
            deterministic_analysis: true,
            deterministic_footprints: true,
            guard_meter: None,
            underrun_frames: None,
            reserve_runtime_ids_through: 0,
            profile: None,
            telemetry: false,
            audio_counters: None,
        },
    )
    .unwrap();
    join_thread("worker", wiring.worker_handle)
        .unwrap()
        .unwrap();
    join_thread("analysis", wiring.analysis_handle).unwrap();
    if let Some(handle) = wiring.listener_analysis_handle {
        join_thread("listener", handle).unwrap();
    }
    Arc::try_unwrap(snapshots)
        .ok()
        .unwrap()
        .into_inner()
        .unwrap()
}

fn check_metabolism_flags(prototype: bool) {
    let mut runs = Vec::new();
    for metabolism in [false, true] {
        let enabled = metabolism.then_some(true);
        let first = render_metabolism_flags(enabled, prototype);
        let second = render_metabolism_flags(enabled, prototype);
        assert!(
            first == second,
            "non-deterministic metabolism={metabolism}, render_prototype={prototype}"
        );
        assert!(!first.is_empty());
        assert!(
            first.iter().any(|row| row
                .voices
                .as_array()
                .unwrap()
                .iter()
                .any(|voice| voice["id"].as_u64().unwrap() > 7)),
            "missing respawn"
        );
        if metabolism {
            assert!(
                first.iter().any(|row| row
                    .slots
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|slot| slot["last"].is_null() && slot["id"].as_u64().unwrap() >= 2)),
                "missing pending newborn"
            );
            assert!(
                first.iter().any(|row| row
                    .slots
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|slot| !slot["held"].is_null())),
                "missing body fitness"
            );
        } else {
            assert!(
                first
                    .iter()
                    .all(|row| row.slots.as_array().unwrap().is_empty())
            );
            let disabled = render_metabolism_flags(Some(false), prototype);
            assert!(
                first == disabled,
                "explicitly disabled metabolism changed the run"
            );
        }
        println!(
            "body flags render_prototype={prototype} metabolism={metabolism}: {} deterministic hops",
            first.len()
        );
        runs.push(first);
    }
    let first_field_birth = |run: &Vec<FlagSnapshot>| {
        let row = run
            .iter()
            .find(|row| {
                row.voices
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|voice| voice["id"] == 5)
            })
            .unwrap();
        (
            row.sample,
            row.voices
                .as_array()
                .unwrap()
                .iter()
                .filter(|voice| (2..=5).contains(&voice["id"].as_u64().unwrap()))
                .cloned()
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        first_field_birth(&runs[0]),
        first_field_birth(&runs[1]),
        "newborn energy or Field birth changed before its first body evaluation"
    );
    assert!(
        runs[0]
            .iter()
            .zip(&runs[1])
            .any(|(point, body)| point.voices != body.voices),
        "fixture did not exercise body metabolism's energy input"
    );
}

#[test]
fn body_birth_and_metabolism_flags_are_deterministic_and_keep_unknown_births() {
    check_metabolism_flags(false);
}

#[test]
fn phase3_body_flags_are_deterministic_and_keep_unknown_births() {
    check_metabolism_flags(true);
}
