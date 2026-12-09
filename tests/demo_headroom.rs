use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use conchordal::{Limiter, LimiterMode, StepEngine, StepStatus};
use serde::Deserialize;

#[derive(Deserialize)]
struct DemoPiece {
    id: String,
    score: String,
}

fn limiter_ceiling(mode: LimiterMode) -> f32 {
    match mode {
        LimiterMode::PeakLimiter(params) => params.ceiling,
        LimiterMode::SoftClip(params) => params.ceiling,
        LimiterMode::None => 1.0,
    }
}

fn check_piece_headroom(id: &str, mode_label: &str, script: &str, seed: u64) {
    let mut engine = StepEngine::new(script, "", Some(seed), 48_000)
        .unwrap_or_else(|e| panic!("{id} ({mode_label}, seed={seed}) failed to init: {e}"));
    let channels = engine.output_channels();
    let hop_len = engine.hop_len();
    let gain = engine.output_gain();
    let limiter_mode = engine.limiter_mode();
    let ceiling = limiter_ceiling(limiter_mode);
    let mut limiter = Limiter::new(limiter_mode, 48_000, channels).with_input_gain(gain);
    let mut pcm = vec![0.0f32; hop_len * channels];

    let mut max_pre = 0.0f32;
    let mut max_post = 0.0f32;
    let mut num_over = 0u64;
    let mut hops = 0u64;

    while !engine.finished() {
        match engine.step(&mut pcm) {
            StepStatus::Running | StepStatus::Finished => {}
            StepStatus::Error(err) => {
                panic!("{id} ({mode_label}, seed={seed}) errored at hop {hops}: {err}")
            }
        }
        for (idx, &sample) in pcm.iter().enumerate() {
            assert!(
                sample.is_finite(),
                "{id} ({mode_label}, seed={seed}) non-finite raw sample at hop {hops}[{idx}]"
            );
            let scaled = sample * gain;
            assert!(
                scaled.is_finite(),
                "{id} ({mode_label}, seed={seed}) non-finite scaled sample at hop {hops}[{idx}]"
            );
            let abs = scaled.abs();
            if abs > max_pre {
                max_pre = abs;
            }
            if abs > ceiling {
                num_over += 1;
            }
        }
        limiter.process_interleaved(&mut pcm, channels);
        for (idx, &sample) in pcm.iter().enumerate() {
            assert!(
                sample.is_finite(),
                "{id} ({mode_label}, seed={seed}) non-finite limiter output at hop {hops}[{idx}]"
            );
            max_post = max_post.max(sample.abs());
        }
        hops += 1;
    }

    assert!(
        max_pre > 0.0,
        "{id} ({mode_label}, seed={seed}) produced silence over {hops} hops"
    );
    assert!(
        max_post <= ceiling + 1e-6,
        "{id} ({mode_label}, seed={seed}) limiter output {max_post:.4} exceeded ceiling {ceiling}"
    );
    assert_eq!(
        num_over, 0,
        "{id} ({mode_label}, seed={seed}) exceeded ceiling {ceiling} on {num_over} pre-limiter samples (max_pre={max_pre:.4}, gain={gain:.4}, hops={hops})"
    );
}

fn run_demo_headroom_matrix(seeds: &[u64]) {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("samples/demo");
    let pieces: Vec<DemoPiece> = serde_json::from_str(
        &fs::read_to_string(manifest_dir.join("pieces.json")).expect("read pieces.json"),
    )
    .expect("parse pieces.json");
    assert!(!pieces.is_empty(), "samples/demo/pieces.json is empty");

    let mut tasks = Vec::new();
    for piece in pieces {
        let script = fs::read_to_string(manifest_dir.join(&piece.score))
            .unwrap_or_else(|e| panic!("read {}: {e}", piece.score));
        let dry_script = format!("{script}\nroom(\"off\");\n");
        for &seed in seeds {
            tasks.push((piece.id.clone(), "default", script.clone(), seed));
            tasks.push((piece.id.clone(), "room_off", dry_script.clone(), seed));
        }
    }

    // Cap outer concurrency because each StepEngine spawns a native analysis worker.
    let workers = thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(4)
        .min(tasks.len());
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some((id, mode, script, seed)) = tasks.get(idx) else {
                        break;
                    };
                    check_piece_headroom(id, mode, script, *seed);
                }
            }));
        }
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

#[test]
fn demo_pieces_keep_pre_limiter_headroom_with_and_without_room() {
    // Bounded CI regression guard; seed 2 covers both the Line room peak and Rain density peak.
    run_demo_headroom_matrix(&[2]);
}

#[test]
#[ignore = "multi-seed demo headroom sweep; run in release"]
fn demo_pieces_keep_pre_limiter_headroom_multi_seed() {
    let seeds: Vec<u64> = (1..=20).collect();
    run_demo_headroom_matrix(&seeds);
}
