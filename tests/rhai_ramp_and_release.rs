use conchordal::scenario::Action;
use conchordal::scripting::ScriptHost;

#[test]
fn release_array_releases_mixed_handles_and_rejects_invalid_elements() {
    let (scenario, warnings) = ScriptHost::compile_source(
        r#"
        let p = place(sine().amp(0.1).sustain().anchor(), at(220.0));
        let f = place(flora().amp(0.04).fade(1.0), random(100.0, 800.0));
        let r = place(rain().amp(0.02).fade(1.0), consonance(150.0, 1200.0));
        wait(1.0);
        release([p, f, r]);
        wait(1.0);
        "#,
        Some(1),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let released: Vec<&str> = scenario
        .events
        .iter()
        .filter(|e| (e.time - 1.0).abs() < 1e-9)
        .flat_map(|e| &e.actions)
        .filter_map(|action| match action {
            Action::ReleasePopulation { .. } => Some("pop"),
            Action::ReleaseFlora { .. } => Some("flora"),
            Action::ReleaseRain { .. } => Some("rain"),
            _ => None,
        })
        .collect();
    assert_eq!(released, vec!["pop", "flora", "rain"]);

    let err = ScriptHost::compile_source(
        r#"
        let p = place(sine().amp(0.1).sustain().anchor(), at(220.0));
        release([p, 42]);
        "#,
        Some(1),
    )
    .unwrap_err();
    assert!(err.message.contains("release() array elements"), "{err:?}");
}

#[test]
fn ramp_linear_exp_and_step_emit_expected_updates() {
    let (scenario, warnings) = ScriptHost::compile_source(
        r#"
        let v = place(sine().amp(0.1).sustain().anchor(), at(220.0));
        let f = place(flora().amp(0.02).fade(1.0), random(100.0, 800.0));
        let r = place(rain().amp(0.01).rate(0.5).fade(1.0), consonance(150.0, 1200.0));
        v.amp(ramp(0.1, 0.5, 2.0).step(0.5));
        f.amp(ramp(0.02, 0.06, 2.0));
        r.rate(ramp(0.5, 2.0, 2.0).exp());
        wait(2.5);
        release([v, f, r]);
        wait(0.5);
        "#,
        Some(1),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let pop_amps: Vec<(f64, f32)> = scenario
        .events
        .iter()
        .flat_map(|e| {
            e.actions.iter().filter_map(move |a| match a {
                Action::UpdatePopulation { patch, .. } => patch.amp.map(|v| (e.time, v)),
                _ => None,
            })
        })
        .collect();
    assert_eq!(pop_amps.len(), 4);
    assert_eq!(pop_amps[0], (0.5, 0.2));
    assert_eq!(pop_amps[1], (1.0, 0.3));
    assert_eq!(pop_amps[2], (1.5, 0.4));
    assert_eq!(pop_amps[3], (2.0, 0.5));

    let flora_amps: Vec<(f64, f32)> = scenario
        .events
        .iter()
        .flat_map(|e| {
            e.actions.iter().filter_map(move |a| match a {
                Action::UpdateFlora { patch, .. } => patch.amp.map(|v| (e.time, v)),
                _ => None,
            })
        })
        .collect();
    assert_eq!(flora_amps, vec![(1.0, 0.04), (2.0, 0.06)]);

    let rain_rates: Vec<(f64, f32)> = scenario
        .events
        .iter()
        .flat_map(|e| {
            e.actions.iter().filter_map(move |a| match a {
                Action::UpdateRain { patch, .. } => patch.rate.map(|v| (e.time, v)),
                _ => None,
            })
        })
        .collect();
    assert_eq!(rain_rates.len(), 2);
    assert!((rain_rates[0].0 - 1.0).abs() < 1e-12);
    assert!((rain_rates[0].1 - 1.0).abs() < 1e-6);
    assert!((rain_rates[1].0 - 2.0).abs() < 1e-12);
    assert!((rain_rates[1].1 - 2.0).abs() < 1e-6);
}

#[test]
fn ramp_cancels_on_manual_override_and_release_and_warns_on_truncation() {
    let (scenario, warnings) = ScriptHost::compile_source(
        r#"
        let a = place(sine().amp(0.1).sustain().anchor(), at(220.0));
        let b = place(sine().amp(0.1).sustain().anchor(), at(330.0));
        let c = place(sine().amp(0.1).sustain().anchor(), at(440.0));
        a.amp(ramp(0.1, 0.5, 4.0));
        b.amp(ramp(0.1, 0.5, 4.0));
        c.amp(ramp(0.1, 0.5, 10.0));
        wait(1.5);
        a.amp(0.9);
        release(b);
        wait(3.0);
        "#,
        Some(1),
    )
    .unwrap();
    assert!(
        warnings.iter().any(|w| w.kind == "ramp_truncated"),
        "{warnings:?}"
    );

    let updates_for = |id: u64| -> Vec<(f64, f32)> {
        scenario
            .events
            .iter()
            .flat_map(|e| {
                e.actions.iter().filter_map(move |a| match a {
                    Action::UpdatePopulation {
                        population_id,
                        patch,
                    } if *population_id == id => patch.amp.map(|v| (e.time, v)),
                    _ => None,
                })
            })
            .collect()
    };
    assert_eq!(updates_for(1), vec![(1.0, 0.2), (1.5, 0.9)]);
    assert_eq!(updates_for(2), vec![(1.0, 0.2)]);
    assert_eq!(updates_for(3).len(), 4);
}

#[test]
fn ramp_validation_rejects_bad_curves_and_ranges() {
    for bad in [
        "ramp(0.1, 0.5, 0.0);",
        "ramp(0.1, 0.5, -1.0);",
        "ramp(0.0, 1.0, 2.0).exp();",
        "ramp(0.1, 0.5, 2.0).step(0.0);",
        r#"
        let r = place(rain().amp(0.01).rate(0.5), consonance(150.0, 1200.0));
        r.amp(ramp(0.1, 2.0, 2.0));
        "#,
        r#"
        let p = place(sine().amp(0.1).sustain().anchor(), at(220.0));
        p.amp(ramp(0.1, 0.5, 100000.0));
        "#,
    ] {
        assert!(
            ScriptHost::compile_source(bad, Some(1)).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn ramp_cancels_when_section_scope_closes() {
    let (scenario, warnings) = ScriptHost::compile_source(
        r#"
        section("inner", || {
            let v = place(sine().amp(0.1).sustain().anchor(), at(220.0));
            v.amp(ramp(0.1, 0.5, 4.0));
            wait(1.5);
        });
        wait(4.0);
        "#,
        Some(1),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let amps: Vec<(f64, f32)> = scenario
        .events
        .iter()
        .flat_map(|e| {
            e.actions.iter().filter_map(move |a| match a {
                Action::UpdatePopulation { patch, .. } => patch.amp.map(|v| (e.time, v)),
                _ => None,
            })
        })
        .collect();
    assert_eq!(amps, vec![(1.0, 0.2)]);
}

#[test]
fn parallel_isolates_branch_ramps_and_preserves_or_cancels_outer_ramps() {
    let (scenario, warnings) = ScriptHost::compile_source(
        r#"
        let outer = place(sine().amp(0.1).sustain().anchor(), at(220.0));
        let overridden = place(sine().amp(0.1).sustain().anchor(), at(330.0));
        outer.amp(ramp(0.1, 0.5, 4.0));
        overridden.amp(ramp(0.1, 0.5, 4.0));
        parallel([
            || {
                let local = place(sine().amp(0.1).sustain().anchor(), at(440.0));
                local.amp(ramp(0.1, 0.3, 2.0));
                wait(2.0);
            },
            || {
                wait(1.0);
                overridden.amp(0.8);
                wait(2.0);
            },
        ]);
        wait(1.0);
        release([outer, overridden]);
        wait(0.5);
        "#,
        Some(1),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let updates_for = |id: u64| -> Vec<(f64, f32)> {
        let mut out: Vec<(f64, f32)> = scenario
            .events
            .iter()
            .flat_map(|e| {
                e.actions.iter().filter_map(move |a| match a {
                    Action::UpdatePopulation {
                        population_id,
                        patch,
                    } if *population_id == id => patch.amp.map(|v| (e.time, v)),
                    _ => None,
                })
            })
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    };
    assert_eq!(
        updates_for(1),
        vec![(1.0, 0.2), (2.0, 0.3), (3.0, 0.4), (4.0, 0.5)]
    );
    assert_eq!(updates_for(2), vec![(1.0, 0.8)]);
    assert_eq!(updates_for(3), vec![(1.0, 0.2), (2.0, 0.3)]);
}

#[test]
fn ramp_supports_avoid_neighbors_and_reattack_above() {
    let (scenario, warnings) = ScriptHost::compile_source(
        r#"
        let p = place(
            harmonic().seek_consonance().reattack_above(0).sustain(),
            consonance(110.0, 440.0),
        );
        p.avoid_neighbors(ramp(0.2, 0.6, 2.0));
        p.reattack_above(ramp(10.0, 30.0, 2.0));
        wait(2.5);
        release(p);
        wait(0.5);
        "#,
        Some(1),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let crowding: Vec<(f64, f32)> = scenario
        .events
        .iter()
        .flat_map(|e| {
            e.actions.iter().filter_map(move |a| match a {
                Action::UpdatePopulation { patch, .. } => {
                    patch.crowding_strength.map(|v| (e.time, v))
                }
                _ => None,
            })
        })
        .collect();
    assert_eq!(crowding, vec![(1.0, 0.4), (2.0, 0.6)]);

    let reart: Vec<(f64, f32)> = scenario
        .events
        .iter()
        .flat_map(|e| {
            e.actions.iter().filter_map(move |a| match a {
                Action::UpdatePopulation { patch, .. } => {
                    patch.rearticulate_above_cents.map(|v| (e.time, v))
                }
                _ => None,
            })
        })
        .collect();
    assert_eq!(reart, vec![(1.0, 20.0), (2.0, 30.0)]);
}

#[test]
fn zero_arg_boolean_methods_match_explicit_true() {
    let shorthand = ScriptHost::compile_source(
        r#"
        let p = place(harmonic().leave_self_out().sustain(), at(220.0));
        let f = place(flora().residual().leave_self_out().fade(1.0), random(110.0, 880.0));
        let r = place(rain().leave_drops_out().objects_follow_drops().fade(1.0), consonance(150.0, 1200.0));
        wait(1.0);
        p.leave_self_out();
        wait(1.0);
        release([p, f, r]);
        "#,
        Some(7),
    )
    .unwrap()
    .0;
    let explicit = ScriptHost::compile_source(
        r#"
        let p = place(harmonic().leave_self_out(true).sustain(), at(220.0));
        let f = place(flora().residual(true).leave_self_out(true).fade(1.0), random(110.0, 880.0));
        let r = place(rain().leave_drops_out(true).objects_follow_drops(true).fade(1.0), consonance(150.0, 1200.0));
        wait(1.0);
        p.leave_self_out(true);
        wait(1.0);
        release([p, f, r]);
        "#,
        Some(7),
    )
    .unwrap()
    .0;
    assert_eq!(format!("{shorthand:?}"), format!("{explicit:?}"));
}

#[test]
fn ramp_prefix_survives_later_parallel_overrides_and_release() {
    for body in [
        "parallel([|| { wait(2.5); v.amp(0.04); }, || { wait(4.0); }]);",
        "parallel([|| { wait(4.0); }, || { wait(2.5); v.amp(0.04); }]);",
        "parallel([|| { wait(2.5); release(v); }, || { wait(4.0); }]);",
        "parallel([|| { parallel([|| { wait(2.5); v.amp(0.04); }]); }, || { wait(4.0); }]);",
    ] {
        let (scenario, warnings) = ScriptHost::compile_source(
            &format!("let v=place(sine().amp(0.02).sustain(), at(220.0)); v.amp(ramp(0.02,0.12,4.0)); {body}"),
            Some(1)).unwrap();
        assert!(warnings.is_empty(), "{body}: {warnings:?}");
        let mut updates: Vec<_> = scenario
            .events
            .iter()
            .flat_map(|e| {
                e.actions.iter().filter_map(move |action| {
                    if let Action::UpdatePopulation { patch, .. } = action {
                        patch.amp.map(|v| (e.time, v))
                    } else {
                        None
                    }
                })
            })
            .collect();
        updates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut expected = vec![(1.0, 0.045), (2.0, 0.07)];
        if !body.contains("release") {
            expected.push((2.5, 0.04));
        }
        assert_eq!(updates, expected, "{body}");
    }
}

#[test]
fn ramp_ends_at_requested_time_including_partial_intervals() {
    for (duration, expected) in [
        (0.25, vec![(0.25, 0.36)]),
        (2.6, vec![(1.0, 0.2), (2.0, 0.3), (2.6, 0.36)]),
    ] {
        let (scenario,warnings)=ScriptHost::compile_source(&format!(
            "let v=place(sine().amp(0.1).sustain(), at(220.0)); v.amp(ramp(0.1,0.36,{duration})); wait(3.0);"),Some(1)).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let updates: Vec<_> = scenario
            .events
            .iter()
            .flat_map(|e| {
                e.actions.iter().filter_map(move |action| {
                    if let Action::UpdatePopulation { patch, .. } = action {
                        patch.amp.map(|v| (e.time, v))
                    } else {
                        None
                    }
                })
            })
            .collect();
        assert_eq!(updates, expected);
    }
}

#[test]
fn parallel_edits_follow_score_time_across_sibling_branches() {
    for (a, b, expected) in [
        (
            "wait(0.30); release(v);",
            "wait(0.10); v.amp(0.12); wait(0.30);",
            vec![(100, 0.12)],
        ),
        (
            "v.amp(ramp(0.02,0.12,0.5).step(0.1)); wait(0.55);",
            "wait(0.25); v.amp(0.06);",
            vec![(100, 0.04), (200, 0.06), (250, 0.06)],
        ),
    ] {
        for (first, second) in [(a, b), (b, a)] {
            let source = format!(
                "let v=place(sine().sustain().amp(0.02),at(220)); parallel([|| {{ {first} }}, || {{ {second} }}]); wait(0.1);"
            );
            let (score, warnings) = ScriptHost::compile_source(&source, Some(21)).unwrap();
            assert!(warnings.is_empty(), "{warnings:?}");
            assert!(score.events.windows(2).all(|w| w[0].order < w[1].order));
            let mut actual = Vec::new();
            for event in score.events {
                for action in event.actions {
                    if let Action::UpdatePopulation { patch, .. } = action
                        && let Some(amp) = patch.amp
                    {
                        actual.push(((1000. * event.time).round() as i32, amp));
                    }
                }
            }
            actual.sort_by_key(|e| e.0);
            assert_eq!(actual, expected, "{source}");
        }
    }
}

#[test]
fn nested_parallel_keeps_only_edits_before_the_first_shared_release() {
    let (score, warnings) = ScriptHost::compile_source(
        r#"
        let f=place(flora().amp(0.02).fade(0.1), random(110,880));
        let r=place(rain().amp(0.01).fade(0.1), consonance(150,1200));
        parallel([
            || { parallel([|| { wait(0.25); release([f,r]); }]); },
            || { wait(0.1); f.amp(0.05); r.amp(0.03); wait(0.3); f.amp(0.01); r.amp(0.01); }
        ]);
        wait(0.1);
    "#,
        Some(21),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let mut edits = Vec::new();
    for e in score.events {
        for a in e.actions {
            match a {
                Action::UpdateFlora { .. } | Action::UpdateRain { .. } => {
                    edits.push((e.time, "edit"))
                }
                Action::ReleaseFlora { .. } | Action::ReleaseRain { .. } => {
                    edits.push((e.time, "release"))
                }
                _ => {}
            }
        }
    }
    edits.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(
        edits,
        [
            (0.1, "edit"),
            (0.1, "edit"),
            (0.25, "release"),
            (0.25, "release")
        ]
    );
}
