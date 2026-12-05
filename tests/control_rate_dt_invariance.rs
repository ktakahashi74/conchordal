use conchordal::core::MeterState;
use conchordal::core::landscape::Landscape;
use conchordal::life::voice::VoiceMetadata;
use conchordal::scenario::control::VoiceControl;
use conchordal::scenario::{LifecycleConfig, VoiceSpec};

#[test]
fn control_rate_dt_invariance() {
    let spec = VoiceSpec {
        control: VoiceControl::default(),
        lifecycle: LifecycleConfig {
            endurance_sec: Some(1.0),
            ..Default::default()
        },
    };
    let mut fine = spec.spawn(1, 0, VoiceMetadata::default(), 48_000.0, 0);
    let mut coarse = spec.spawn(1, 0, VoiceMetadata::default(), 48_000.0, 0);
    let landscape = Landscape::default();
    let meter = MeterState::default();

    let total = 0.05;
    for _ in 0..10 {
        fine.tick_articulation_lifecycle(total / 10.0, &meter, &landscape);
    }
    coarse.tick_articulation_lifecycle(total, &meter, &landscape);

    assert!((fine.energy() - coarse.energy()).abs() < 1e-6);
    assert!((coarse.energy() - (1.0 - total)).abs() < 1e-6);
}
