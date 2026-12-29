use super::*;

#[test]
fn harmonicity_preference_is_a_cursor_event_with_integer_and_float_overloads() {
    let scenario = run_script(
        "wait(0.25); set_harmonicity_preference(0); wait(0.5); set_harmonicity_preference(2.5);",
    )
    .0;
    let controls: Vec<_> = action_times(&scenario)
        .into_iter()
        .filter_map(|(time, action)| {
            if let Action::SetHarmonicityPreference { value } = action {
                Some((time, *value))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(controls, vec![(0.25, 0.0), (0.75, 2.5)]);
}

#[test]
fn harmonicity_preference_script_weights_are_validated_at_dispatch() {
    use crate::core::landscape::HARMONICITY_PREFERENCE_MAX;
    for (value, expected) in [
        (-3.0, 0.0),
        (0.0, 0.0),
        (2.5, 2.5),
        (1e9, HARMONICITY_PREFERENCE_MAX),
    ] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx.clone());
        let mut scope = rhai::Scope::new();
        scope.push("weight", value);
        let _ = engine
            .eval_with_scope::<Dynamic>(
                &mut scope,
                "wait(0.25); set_harmonicity_preference(weight);",
            )
            .unwrap();
        let scenario = ctx.lock().unwrap().scenario.clone();
        let (_, mut params) = crate::runtime::body_metabolism_test_core();
        let landscape = Landscape::new(crate::core::log2space::Log2Space::new(100.0, 400.0, 12));
        let mut community = Community::new(Timebase {
            fs: 48_000.0,
            hop: 256,
        });
        let event = scenario
            .events
            .iter()
            .find(|event| {
                event
                    .actions
                    .iter()
                    .any(|a| matches!(a, Action::SetHarmonicityPreference { .. }))
            })
            .unwrap();
        assert_eq!(event.time, 0.25);
        for action in &event.actions {
            community.apply_action(action.clone(), &landscape);
        }
        let update = community.take_pending_update().unwrap();
        params.set_harmonicity_preference(update.harmonicity_preference.unwrap());
        assert_eq!(params.harmonicity_preference.to_bits(), expected.to_bits());
    }
}

#[test]
fn output_gain_is_scene_global_and_last_declaration_wins() {
    assert_eq!(run_script("").0.output_gain_db, 0.0);
    assert_eq!(run_script("output_gain(6);").0.output_gain_db, 6.0);
    let scenario = run_script("output_gain(3.5); wait(1); play(|| { output_gain(-2.5); });").0;
    assert_eq!(scenario.output_gain_db, -2.5);
    assert!(scenario.output_gain_position.is_some());
    assert!(scenario.events.iter().all(|event| {
        event
            .actions
            .iter()
            .all(|action| matches!(action, Action::Finish))
    }));
}

#[test]
fn output_gain_errors_preserve_declaration_positions() {
    for db in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e300,
        1000.0,
        -1000.0,
    ] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx.clone());
        let mut scope = rhai::Scope::new();
        scope.push("db", db);
        let error = engine
            .eval_with_scope::<Dynamic>(&mut scope, "\noutput_gain(db);")
            .expect_err("invalid gain");
        assert_eq!(error.position().line(), Some(2), "{error}");
        assert!(
            error.to_string().contains("finite, positive f32"),
            "{error}"
        );
        assert_eq!(ctx.lock().unwrap().scenario.output_gain_db, 0.0);
    }
}

#[test]
fn temporal_mode_is_a_single_pre_performance_setting() {
    use crate::scenario::TemporalMode;
    assert_eq!(run_script("").0.temporal_mode, TemporalMode::Off);
    assert_eq!(
        run_script("temporal_mode(\"off\");").0.temporal_mode,
        TemporalMode::Off
    );
    #[cfg(feature = "research")]
    assert_eq!(
        run_script("temporal_mode(\"observe\"); create(sine(), 1);")
            .0
            .temporal_mode,
        TemporalMode::Observe
    );
    for script in [
        #[cfg(feature = "research")]
        "temporal_mode(\"observe\"); temporal_mode(\"observe\");",
        "temporal_mode(\"off\"); temporal_mode(\"off\");",
        "wait(1.0); temporal_mode(\"observe\");",
        "create(sine(), 1); temporal_mode(\"observe\");",
        "section(\"a\", || { temporal_mode(\"observe\"); });",
        "parallel([|| { temporal_mode(\"observe\"); }]);",
        "fn mode() { temporal_mode(\"observe\"); } mode();",
    ] {
        assert!(
            run_script_err(script)
                .to_string()
                .contains("temporal_mode must be declared"),
            "{script}"
        );
    }
    assert!(
        run_script_err("temporal_mode(\"participate\");")
            .to_string()
            .contains("temporal_mode expects off or observe")
    );
    assert!(
        run_script_err("temporal_mode(\"unknown\");")
            .to_string()
            .contains("expects off or observe")
    );

    let ctx = Arc::new(Mutex::new(ScriptContext::default()));
    let engine = ScriptHost::create_engine(ctx.clone());
    assert!(
        engine
            .eval::<Dynamic>("temporal_mode(\"participate\");")
            .is_err()
    );
    assert_eq!(
        ctx.lock().unwrap().scenario.temporal_mode,
        TemporalMode::Off
    );
    #[cfg(feature = "research")]
    let _ = engine
        .eval::<Dynamic>("temporal_mode(\"observe\");")
        .unwrap();
    #[cfg(not(feature = "research"))]
    {
        let err = engine
            .eval::<Dynamic>("temporal_mode(\"observe\");")
            .unwrap_err();
        assert!(err.to_string().contains("requires the research feature"));
        assert_eq!(
            ctx.lock().unwrap().scenario.temporal_mode,
            TemporalMode::Off
        );
        let _ = engine.eval::<Dynamic>("temporal_mode(\"off\");").unwrap();
    }
}

#[test]
fn intrinsic_rate_resolves_at_creation_independent_of_builder_order() {
    for body in ["sine", "harmonic", "modal"] {
        for preset in ["entrained()", "flow()"] {
            for chain in [
                format!("intrinsic_rate(1.0/2.128).sustain().{preset}"),
                format!("sustain().intrinsic_rate(1.0/2.128).{preset}"),
                format!("sustain().{preset}.intrinsic_rate(1.0/2.128)"),
            ] {
                for script in [
                    format!("create({body}().{chain},1);"),
                    format!("place({body}().{chain},at(330.0));"),
                ] {
                    let spec = first_spawn_spec_for_script(&script);
                    let PhonationTiming::Coupled(timing) = spec.control.phonation.spec.timing
                    else {
                        panic!("{script}")
                    };
                    assert_eq!(timing.relation, RhythmRelation::Participating);
                    assert_eq!(timing.base_rate_hz, (1.0 / 2.128) as f32);
                    assert!(spec.control.phonation.spec.is_sustained_participation());
                }
            }
        }
    }
}

#[test]
fn cli_seed_is_used_when_script_has_no_seed_call() {
    let (scenario, _warnings) = run_script_with_seed(
        r#"
            create(sine(), 1);
            flush();
        "#,
        123_456_789,
    );
    assert_eq!(scenario.seed, 123_456_789);
}

#[test]
fn script_seed_call_overrides_cli_seed() {
    let (scenario, _warnings) = run_script_with_seed(
        r#"
            seed(42);
            create(sine(), 1);
            flush();
        "#,
        123_456_789,
    );
    assert_eq!(scenario.seed, 42);
}

#[test]
fn population_is_spawned_without_wait_or_flush() {
    let (scenario, _warnings) = run_script(
        r#"
            create(sine(), 1);
        "#,
    );
    let has_spawn = scenario
        .events
        .iter()
        .any(|ev| ev.actions.iter().any(|a| matches!(a, Action::Spawn { .. })));
    assert!(has_spawn, "place/create is the population boundary");
}

#[test]
fn flush_does_not_delay_or_advance_immediate_spawn() {
    let (scenario, _warnings) = run_script(
        r#"
            create(sine(), 1);
            flush();
            wait(1.0);
        "#,
    );
    let mut spawn_time = None;
    let mut finish_time = None;
    for (time, action) in action_times(&scenario) {
        match action {
            Action::Spawn { .. } => spawn_time = Some(time),
            Action::Finish => finish_time = Some(time),
            _ => {}
        }
    }
    assert_eq!(spawn_time, Some(0.0));
    assert_eq!(finish_time, Some(1.0));
}

#[test]
fn scene_scope_releases_live_populations() {
    let (scenario, _warnings) = run_script(
        r#"
            section("alpha", || {
                let population = create(sine(), 1);
                flush();
                wait(0.5);
            });
        "#,
    );
    let mut release_time = None;
    for (time, action) in action_times(&scenario) {
        if matches!(action, Action::ReleasePopulation { .. }) {
            release_time = Some(time);
        }
    }
    assert_eq!(release_time, Some(0.5));
}

#[test]
fn scope_releases_population_even_without_wait() {
    let (scenario, _warnings) = run_script(
        r#"
            section("alpha", || { create(sine(), 1); });
        "#,
    );
    assert!(scenario.events.iter().any(|event| {
        event
            .actions
            .iter()
            .any(|action| matches!(action, Action::ReleasePopulation { .. }))
    }));
}

#[test]
fn scope_emits_pending_patch_before_automatic_release() {
    let (scenario, _warnings) = run_script(
        r#"
            section("alpha", || {
                let population = place(sine().amp(0.1), at(220.0));
                wait(0.5);
                population.amp(0.3);
            });
        "#,
    );
    let actions: Vec<&Action> = scenario
        .events
        .iter()
        .filter(|event| (event.time - 0.5).abs() <= f64::EPSILON)
        .flat_map(|event| event.actions.iter())
        .collect();
    let update_idx = actions
        .iter()
        .position(|action| {
            matches!(
                action,
                Action::UpdatePopulation { patch, .. } if patch.amp == Some(0.3)
            )
        })
        .expect("scope should emit its pending patch");
    let release_idx = actions
        .iter()
        .position(|action| matches!(action, Action::ReleasePopulation { .. }))
        .expect("scope should release its population");
    assert!(update_idx < release_idx);
}

#[test]
fn release_is_terminal_for_live_patches() {
    let (scenario, _warnings) = run_script(
        r#"
            let population = place(sine(), at(220.0));
            release(population);
            population.amp(0.5);
            flush();
        "#,
    );
    assert!(!scenario.events.iter().any(|event| {
        event
            .actions
            .iter()
            .any(|action| matches!(action, Action::UpdatePopulation { .. }))
    }));
    assert!(scenario.events.iter().any(|event| {
        event
            .actions
            .iter()
            .any(|action| matches!(action, Action::ReleasePopulation { .. }))
    }));
}

#[test]
fn spawn_order_is_population_id_order() {
    let (scenario, _warnings) = run_script(
        r#"
            let a = create(sine(), 1);
            let b = create(sine(), 1);
            flush();
        "#,
    );
    let mut spawns = Vec::new();
    for event in &scenario.events {
        for action in &event.actions {
            if let Action::Spawn {
                population_id, ids, ..
            } = action
            {
                spawns.push((event.time, *population_id, ids.clone()));
            }
        }
    }
    assert_eq!(spawns.len(), 2);
    assert_eq!(spawns[0].0, 0.0);
    assert_eq!(spawns[0].1, 1);
    assert_eq!(spawns[0].2, vec![1].into());
    assert_eq!(spawns[1].0, 0.0);
    assert_eq!(spawns[1].1, 2);
    assert_eq!(spawns[1].2, vec![2].into());
}

#[test]
fn handles_in_an_array_patch_their_own_population_in_placement_order() {
    let (scenario, _warnings) = run_script(
        r#"
            let populations = [];
            for i in 0..3 {
                populations.push(place(sine(), at(220.0 + i * 30.0)));
            }
            wait(0.1);
            for i in 0..3 {
                populations[i].amp(0.1 * (i + 1));
            }
            wait(0.1);
        "#,
    );
    let mut spawns = Vec::new();
    let mut patches = Vec::new();
    for (_, action) in action_times(&scenario) {
        match action {
            Action::Spawn {
                population_id,
                spec,
                ..
            } => spawns.push((*population_id, spec.control.pitch.freq)),
            Action::UpdatePopulation {
                population_id,
                patch,
                ..
            } => patches.push((*population_id, patch.amp)),
            _ => {}
        }
    }
    assert_eq!(spawns, [(1, 220.0), (2, 250.0), (3, 280.0)]);
    assert_eq!(patches, [(1, Some(0.1)), (2, Some(0.2)), (3, Some(0.3))]);
}

#[test]
fn place_spawns_population_and_same_time_patch_is_separate() {
    let (scenario, _warnings) = run_script(
        r#"
            let p = place(
                harmonic().amp(0.04).send(habitat_bus | presentation_bus),
                consonance(90.0, 900.0).count(3).spacing(0.8)
            );
            p.amp(0.02);
            flush();
        "#,
    );
    let mut spawn = None;
    let mut patch = None;
    for event in &scenario.events {
        for action in &event.actions {
            match action {
                Action::Spawn {
                    ids,
                    spec,
                    strategy,
                    ..
                } => {
                    spawn = Some((
                        event.time,
                        ids.len(),
                        spec.control.clone(),
                        strategy.clone(),
                    ));
                }
                Action::UpdatePopulation { patch: update, .. } => {
                    patch = update.amp;
                }
                _ => {}
            }
        }
    }
    let (time, count, control, strategy) = spawn.expect("spawn action");
    assert_eq!(time, 0.0);
    assert_eq!(count, 3);
    assert_eq!(control.body.amp, 0.04);
    assert_eq!(patch, Some(0.02));
    assert!(control.body.routing.to_habitat);
    assert!(control.body.routing.to_presentation);
    assert!(matches!(
        strategy,
        Some(SpawnStrategy::Field {
            target: FieldTarget::Consonance,
            ..
        })
    ));
}

#[test]
fn flush_events_have_increasing_order_at_same_time() {
    let (scenario, _warnings) = run_script(
        r#"
            create(sine(), 1);
            flush();
            create(sine(), 1);
            flush();
        "#,
    );
    let mut orders = Vec::new();
    for event in &scenario.events {
        if (event.time - 0.0).abs() <= f64::EPSILON {
            orders.push(event.order);
        }
    }
    assert!(orders.len() >= 2);
    for pair in orders.windows(2) {
        assert!(pair[0] < pair[1]);
    }
}

#[test]
fn explicit_glide_is_order_independent() {
    for script in [
        r#"create(sine().glide().metric().seek_consonance(), 1); flush();"#,
        r#"create(sine().metric().seek_consonance().glide(), 1); flush();"#,
    ] {
        let spec = first_spawn_spec_for_script(script);
        assert_eq!(
            spec.control.pitch.pitch_apply_mode,
            PitchApplyMode::Glide,
            "explicit glide() must win regardless of call order"
        );
    }
}

#[test]
fn population_live_update_last_write_wins_within_flush() {
    let (scenario, _warnings) = run_script(
        r#"
            let g = create(sine(), 1);
            flush();
            let g = g.amp(0.2).amp(0.8);
            flush();
            let g = g.avoid_neighbors(1.0, 35.0).avoid_neighbors(1.0);
            flush();
            let g = g.avoid_neighbors(1.0).avoid_neighbors(1.0, 35.0);
            flush();
        "#,
    );

    let updates = scenario
        .events
        .iter()
        .flat_map(|event| event.actions.iter())
        .filter_map(|action| match action {
            Action::UpdatePopulation { patch, .. } => Some(patch.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(updates.len(), 3, "expected three live update flushes");
    assert_eq!(updates[0].amp, Some(0.8));
    assert_eq!(updates[1].crowding_strength, Some(1.0));
    assert_eq!(updates[1].crowding_sigma_cents, Some(35.0));
    assert_eq!(updates[2].crowding_strength, Some(1.0));
    assert_eq!(updates[2].crowding_sigma_cents, Some(35.0));
}

#[test]
fn flush_emits_update_before_release_for_same_population() {
    let (scenario, _warnings) = run_script(
        r#"
            let g = create(sine(), 1);
            flush();
            let g = g.amp(0.25);
            release(g);
            flush();
        "#,
    );

    let event = scenario
        .events
        .iter()
        .find(|event| {
            event
                .actions
                .iter()
                .any(|action| matches!(action, Action::UpdatePopulation { .. }))
                && event
                    .actions
                    .iter()
                    .any(|action| matches!(action, Action::ReleasePopulation { .. }))
        })
        .expect("event with both update and release");

    let update_idx = event
        .actions
        .iter()
        .position(|action| matches!(action, Action::UpdatePopulation { .. }))
        .expect("update action");
    let release_idx = event
        .actions
        .iter()
        .position(|action| matches!(action, Action::ReleasePopulation { .. }))
        .expect("release action");
    assert!(
        update_idx < release_idx,
        "flush must emit update before release within same event"
    );
}

#[test]
fn set_control_update_mode_updates_scenario() {
    let (scenario, _warnings) = run_script(
        r#"
            control_update_mode("sequential_rotating");
        "#,
    );
    assert_eq!(
        scenario.control_update_mode,
        ControlUpdateMode::SequentialRotating
    );
}

#[test]
fn set_scaffold_shared_updates_scenario() {
    let (scenario, _warnings) = run_script(
        r#"
            scaffold_shared(2.5);
        "#,
    );
    assert!(matches!(
        scenario.scaffold,
        ScaffoldConfig::Shared { freq_hz } if (freq_hz - 2.5).abs() <= 1e-6
    ));
}

#[test]
fn set_scaffold_scrambled_updates_scenario() {
    let (scenario, _warnings) = run_script(
        r#"
            scaffold_scrambled(3.0, 17);
        "#,
    );
    assert!(matches!(
        scenario.scaffold,
        ScaffoldConfig::Scrambled { freq_hz, seed }
            if (freq_hz - 3.0).abs() <= 1e-6 && seed == 17
    ));
}

#[test]
fn viability_scope_total_overrides_environment_default() {
    let (scenario, _warnings) = run_script(
        r#"
            create(
                harmonic()                    .endurance(10.0)
                    .consonance_viability(0.3, 0.8)
                    .viability_scope("total"),
                1
            );
            flush();
        "#,
    );
    let spawn = scenario
        .events
        .iter()
        .flat_map(|event| &event.actions)
        .find_map(|action| match action {
            Action::Spawn { spec, .. } => Some(spec.clone()),
            _ => None,
        })
        .expect("spawn action");
    let lifecycle = spawn.lifecycle;
    let LifecycleConfig {
        selection_environment,
        ..
    } = lifecycle;
    assert!(!selection_environment);
}

#[test]
fn population_spec_viability_scope_total_overrides_environment_default() {
    let (scenario, _warnings) = run_script(
        r#"
            create(
                harmonic()
                    .endurance(10.0)
                    .consonance_viability(0.3, 0.8)
                    .viability_scope("total"),
                1
            );
        "#,
    );
    let spawn = scenario
        .events
        .iter()
        .flat_map(|event| &event.actions)
        .find_map(|action| match action {
            Action::Spawn { spec, .. } => Some(spec.clone()),
            _ => None,
        })
        .expect("spawn action");
    let lifecycle = spawn.lifecycle;
    let LifecycleConfig {
        selection_environment,
        ..
    } = lifecycle;
    assert!(!selection_environment);
}

#[test]
fn live_population_brightness_emits_timbre_patch() {
    let (scenario, _warnings) = run_script(
        r#"
            let g = create(harmonic(), 1);
            flush();
            g.brightness(0.25);
            flush();
        "#,
    );
    let patch = scenario
        .events
        .iter()
        .flat_map(|event| &event.actions)
        .find_map(|action| match action {
            Action::UpdatePopulation { patch, .. } => Some(patch.clone()),
            _ => None,
        })
        .expect("update action");
    assert_eq!(patch.timbre_brightness, Some(0.25));
}

#[test]
fn live_population_spread_and_unison_emit_timbre_patch() {
    let (scenario, _warnings) = run_script(
        r#"
            let g = create(harmonic(), 1);
            flush();
            g.spread(0.3).unison(4);
            flush();
        "#,
    );
    let patch = scenario
        .events
        .iter()
        .flat_map(|event| &event.actions)
        .find_map(|action| match action {
            Action::UpdatePopulation { patch, .. } => Some(patch.clone()),
            _ => None,
        })
        .expect("update action");
    assert_eq!(patch.timbre_spread, Some(0.3));
    assert_eq!(patch.timbre_unison, Some(4));
}

#[test]
fn measure_accent_tuning_is_bounded_and_order_independent() {
    for preset in ["metric", "entrained", "flow"] {
        for chain in [
            format!("{preset}().measure_accent(0.6)"),
            format!("measure_accent(0.6).{preset}()"),
        ] {
            let spawn = first_spawn_spec_for_script(&format!(
                "create(sine().{chain}.cycles(1), 1); flush();"
            ));
            let PhonationTiming::Coupled(spec) = spawn.control.phonation.spec.timing else {
                panic!("expected coupled timing");
            };
            assert!((spec.measure_accent - 0.6).abs() < 1e-6);
        }
    }
    for (amount, expected) in [("-1.0", 0.0), ("2.0", 1.0)] {
        let spawn = first_spawn_spec_for_script(&format!(
            "create(sine().measure_accent({amount}), 1); flush();"
        ));
        let PhonationTiming::Coupled(spec) = spawn.control.phonation.spec.timing else {
            panic!("expected coupled timing");
        };
        assert_eq!(spec.measure_accent, expected);
    }
}

#[test]
fn metric_and_pulse_tuning_are_order_independent() {
    for (label, script) in [
        (
            "metric then tuning",
            r#"
                create(sine().metric().entrainment(0.8).rhythm_role("accent").cycles(2), 1);
                flush();
            "#,
        ),
        (
            "tuning then metric",
            r#"
                create(sine().entrainment(0.8).rhythm_role("accent").metric().cycles(2), 1);
                flush();
            "#,
        ),
    ] {
        let spawn = first_spawn_spec_for_script(script);
        let PhonationTiming::Coupled(spec) = spawn.control.phonation.spec.timing else {
            panic!("{label}: expected coupled timing intent");
        };
        assert!((spec.coupling - 0.8).abs() <= 1e-6, "{label}");
        assert_eq!(spec.role, RhythmRole::Accent, "{label}");
    }
}

#[test]
fn rearticulate_live_error_preserves_spec_pending_patch_and_future_template() {
    let ctx = Arc::new(Mutex::new(ScriptContext::with_seed(21)));
    let engine = ScriptHost::create_engine(ctx.clone());
    let mut scope = rhai::Scope::new();
    let _ = engine
        .eval_with_scope::<Dynamic>(
            &mut scope,
            "let p = place(sine().metric().seek_consonance(), line(330.0, 330.0)); p.amp(0.2);",
        )
        .unwrap();
    let (mode, patch, event_count) = {
        let state = ctx.lock().unwrap();
        let population = state.populations.values().next().unwrap();
        (
            population.spec.control.pitch.pitch_apply_mode,
            population.pending_patch.clone(),
            state.scenario.events.len(),
        )
    };
    let error = engine
        .eval_with_scope::<Dynamic>(&mut scope, "p.reattack_above(0);")
        .expect_err("incompatible live designation");
    assert!(error.to_string().contains("Gated"));
    let state = ctx.lock().unwrap();
    let population = state.populations.values().next().unwrap();
    assert_eq!(population.spec.control.pitch.pitch_apply_mode, mode);
    assert_eq!(population.pending_patch, patch);
    assert_eq!(state.scenario.events.len(), event_count);
}

#[test]
fn rearticulate_native_invalid_patch_keeps_voice_and_respawn_template() {
    let (scenario, _) = run_script_with_seed(
        "create(sine().metric().seek_consonance().respawn_random().respawn_background_death_rate(10000.0), 1);",
        21,
    );
    let mut community = Community::new(Timebase {
        fs: 48_000.0,
        hop: 64,
    });
    community.set_seed(scenario.seed);
    let landscape = Landscape::default();
    for action in scenario.events.iter().flat_map(|e| &e.actions) {
        if matches!(
            action,
            Action::Spawn { .. } | Action::SetRespawnPolicy { .. }
        ) {
            community.apply_action(action.clone(), &landscape);
        }
    }
    let patch = ControlUpdate {
        pitch_apply_mode: Some(PitchApplyMode::Rearticulate),
        ..Default::default()
    };
    let v = &mut community.voices[0];
    assert!(v.apply_patch(&patch).is_err());
    assert_eq!(
        v.base_control.pitch.pitch_apply_mode,
        PitchApplyMode::GateSnap
    );
    assert_eq!(
        v.effective_control.pitch.pitch_apply_mode,
        PitchApplyMode::GateSnap
    );
    let population_id = v.metadata.population_id;
    let founder = v.id();
    community.apply_action(
        Action::UpdatePopulation {
            population_id,
            patch,
        },
        &landscape,
    );
    assert_eq!(
        community.voices[0].effective_control.pitch.pitch_apply_mode,
        PitchApplyMode::GateSnap
    );
    community.advance(64, 0, 64.0 / 48_000.0, &landscape);
    community.cleanup_dead(0, 64.0 / 48_000.0, false, &landscape);
    assert!(community.voices.iter().any(|v| v.id() != founder));
    for child in community.voices.iter().filter(|v| v.id() != founder) {
        assert_eq!(
            child.effective_control.pitch.pitch_apply_mode,
            PitchApplyMode::GateSnap
        );
    }
}

#[test]
fn sustained_participation_explicit_builders_are_order_independent() {
    use crate::life::phonation_engine::PhonationEngine;
    for preset in ["entrained()", "flow()"] {
        for pitch in ["", ".seek_consonance()"] {
            let a = first_spawn_spec_for_script(&format!(
                "create(harmonic().sustain().{preset}{pitch}, 1);"
            ));
            let b = first_spawn_spec_for_script(&format!(
                "create(harmonic().{preset}.sustain(){pitch}, 1);"
            ));
            assert_eq!(a.control.phonation.spec, b.control.phonation.spec);
            assert_eq!(format!("{:?}", a.lifecycle), format!("{:?}", b.lifecycle));
            assert!(a.control.phonation.spec.is_sustained_participation());
            assert_eq!(a.control.pitch.pitch_apply_mode, PitchApplyMode::Glide);
            assert_eq!(b.control.pitch.pitch_apply_mode, PitchApplyMode::Glide);
            let config = PhonationEngine::from_spec(&a.control.phonation.spec, 21);
            assert_eq!(config.mode, crate::scenario::PhonationMode::Hold);
            assert!(config.uses_participation());
        }
    }
    for (chain, hold) in [
        ("", true),
        (".sustain()", true),
        (".entrained()", false),
        (".flow()", false),
    ] {
        let spec = first_spawn_spec_for_script(&format!("create(sine(){chain}, 1);"));
        assert!(!spec.control.phonation.spec.is_sustained_participation());
        let config = PhonationEngine::from_spec(&spec.control.phonation.spec, 21);
        assert_eq!(config.mode == crate::scenario::PhonationMode::Hold, hold);
        assert_eq!(
            spec.control.pitch.pitch_apply_mode,
            PitchApplyMode::GateSnap
        );
    }
}

#[test]
fn synchronized_explicit_builders_and_finite_rest_are_order_independent() {
    use crate::life::phonation_engine::PhonationEngine;
    for chain in ["sustain().metric()", "metric().sustain()"] {
        for pitch in [
            "",
            ".gate_snap().tie(1)",
            ".reattack_above(50).articulation_persistence(0.5)",
        ] {
            let spec = first_spawn_spec_for_script(&format!("create(sine().{chain}{pitch},1);"));
            assert!(spec.control.phonation.spec.is_sustained_participation());
            let engine = PhonationEngine::from_spec(&spec.control.phonation.spec, 21);
            assert_eq!(engine.mode, crate::scenario::PhonationMode::Hold);
            assert!(!engine.uses_participation());
        }
    }
    let words = ["sustain()", "metric()", "cycles(1)", "rest()"];
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    if [a, b, c, d]
                        .iter()
                        .enumerate()
                        .any(|(i, v)| [a, b, c, d][..i].contains(v))
                    {
                        continue;
                    }
                    let chain = [words[a], words[b], words[c], words[d]].join(".");
                    let spec = first_spawn_spec_for_script(&format!(
                        "create(sine().{chain}.reattack_above(0),1);"
                    ));
                    assert!(
                        spec.control.phonation.spec.is_sustained_participation(),
                        "{chain}"
                    );
                    assert_eq!(spec.control.phonation.rest_periods, Some(1.));
                    assert_eq!(
                        spec.control.phonation.finite_duration,
                        Some(crate::scenario::DurationSpec::Gates(1))
                    );
                }
            }
        }
    }
}

#[test]
fn sustained_participation_rearticulate_order_live_and_respawn_are_valid() {
    for preset in ["entrained()", "flow()"] {
        for chain in [
            format!("sustain().{preset}.reattack_above(50)"),
            format!("reattack_above(50).{preset}.sustain()"),
            format!("{preset}.reattack_above(0).sustain().reattack_above(50)"),
        ] {
            let spec = first_spawn_spec_for_script(&format!("create(sine().{chain}, 1);"));
            assert!(spec.control.phonation.spec.is_sustained_participation());
            assert_eq!(
                spec.control.pitch.pitch_apply_mode,
                PitchApplyMode::Rearticulate
            );
            assert_eq!(spec.control.pitch.rearticulate_above_cents, 50.);
        }
        let (scenario, _) = run_script_with_seed(
            &format!(
                "let p = create(sine().sustain().{preset}.seek_consonance().respawn_random().respawn_background_death_rate(10000.0),1); p.reattack_above(100); flush();"
            ),
            21,
        );
        let mut community = Community::new(Timebase {
            fs: 48000.,
            hop: 257,
        });
        community.set_seed(scenario.seed);
        let landscape = Landscape::default();
        for action in scenario.events.iter().flat_map(|e| &e.actions) {
            if matches!(
                action,
                Action::Spawn { .. }
                    | Action::SetRespawnPolicy { .. }
                    | Action::UpdatePopulation { .. }
            ) {
                community.apply_action(action.clone(), &landscape);
            }
        }
        let founder = community.voices[0].id();
        community.advance(257, 0, 257. / 48000., &landscape);
        community.cleanup_dead(0, 257. / 48000., false, &landscape);
        let children: Vec<_> = community
            .voices
            .iter()
            .filter(|v| v.id() != founder)
            .collect();
        assert!(!children.is_empty());
        for child in children {
            assert_eq!(
                child.effective_control.pitch.pitch_apply_mode,
                PitchApplyMode::Rearticulate
            );
            assert_eq!(child.effective_control.pitch.rearticulate_above_cents, 100.);
            assert!(
                child
                    .effective_control
                    .phonation
                    .spec
                    .is_sustained_participation()
            );
        }
    }
}

#[test]
fn deferred_participation_script_order_and_live_gate_snap_are_valid() {
    for preset in ["entrained()", "flow()"] {
        for chain in [
            format!("sustain().{preset}.gate_snap()"),
            format!("gate_snap().{preset}.sustain()"),
            format!("{preset}.gate_snap().sustain()"),
        ] {
            let (scenario, _) =
                run_script(&format!("create(sine().{chain}.seek_consonance(), 1);"));
            let spec = scenario
                .events
                .iter()
                .flat_map(|e| &e.actions)
                .find_map(|a| match a {
                    Action::Spawn { spec, .. } => Some(spec),
                    _ => None,
                })
                .unwrap();
            assert_eq!(
                spec.control.pitch.pitch_apply_mode,
                PitchApplyMode::GateSnap
            );
            assert!(spec.control.phonation.spec.is_sustained_participation());
        }
        run_script(&format!(
            "let p = create(sine().sustain().{preset}.seek_consonance(), 1); p.gate_snap(); wait(0.1); p.glide(); flush();"
        ));
    }
}

#[test]
fn rest_builder_order_preserves_duration_and_participation() {
    for preset in ["entrained()", "flow()"] {
        let words = ["sustain()", preset, "cycles(2)", "rest()"];
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        if [a, b, c, d]
                            .iter()
                            .enumerate()
                            .any(|(i, n)| [a, b, c, d][..i].contains(n))
                        {
                            continue;
                        }
                        let chain = [words[a], words[b], words[c], words[d]].join(".");
                        let spec =
                            first_spawn_spec_for_script(&format!("create(harmonic().{chain},1);"));
                        assert!(
                            spec.control.phonation.spec.is_sustained_participation(),
                            "{chain}"
                        );
                        assert_eq!(spec.control.phonation.rest_periods, Some(1.));
                        assert!(
                            spec.control.phonation.finite_duration == Some(DurationSpec::Gates(2)),
                            "{chain}"
                        );
                        assert_eq!(spec.control.pitch.pitch_apply_mode, PitchApplyMode::Glide);
                    }
                }
            }
        }
        for chain in [
            format!("cycles(2).sustain().{preset}.rest(0.5)"),
            format!("rest(0.5).sustain().{preset}.cycles(2)"),
        ] {
            let spec = first_spawn_spec_for_script(&format!("create(sine().{chain},1);"));
            assert!(spec.control.phonation.spec.is_sustained_participation());
            assert_eq!(
                spec.control.phonation.finite_duration,
                Some(DurationSpec::Gates(2))
            );
        }
    }
}

#[test]
fn articulation_persistence_builder_order_and_common_creation_point() {
    fn permutations(parts: &[&str]) -> Vec<String> {
        if parts.is_empty() {
            return vec![String::new()];
        }
        let mut result = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            let remaining: Vec<_> = parts
                .iter()
                .enumerate()
                .filter_map(|(i, p)| (i != index).then_some(*p))
                .collect();
            for tail in permutations(&remaining) {
                result.push(format!(".{part}{tail}"));
            }
        }
        result
    }
    for timing in ["entrained()", "flow()"] {
        for chain in permutations(&[
            "sustain()",
            timing,
            "reattack_above(50)",
            "articulation_persistence(0.75)",
        ]) {
            for script in [
                format!("create(sine(){chain},1);"),
                format!("place(sine(){chain},line(330.0,330.0));"),
            ] {
                let spec = first_spawn_spec_for_script(&script);
                assert!(spec.control.supports_articulation_persistence(), "{script}");
                assert_eq!(spec.control.phonation.articulation_persistence, 0.75);
            }
        }
    }
}

#[test]
fn articulation_persistence_respawn_during_suspension_can_reenter_scope() {
    use crate::life::phonation_engine::PhonationClock;
    use crate::life::shape_policy::Shape;
    use crate::life::voice::PhonationBatch;
    for suspend in ["p.glide();", "p.reattack_above(0);"] {
        let (scenario, _) = run_script_with_seed(
            &format!(
                "let p=create(sine().sustain().entrained().reattack_above(50).articulation_persistence(0.75).respawn_random().respawn_background_death_rate(10000.0),1); {suspend} flush();"
            ),
            21,
        );
        let tb = Timebase {
            fs: 48000.,
            hop: 257,
        };
        let mut community = Community::new(tb);
        community.set_seed(scenario.seed);
        let landscape = Landscape::default();
        for action in scenario.events.iter().flat_map(|event| &event.actions) {
            if matches!(
                action,
                Action::Spawn { .. }
                    | Action::SetRespawnPolicy { .. }
                    | Action::UpdatePopulation { .. }
            ) {
                community.apply_action(action.clone(), &landscape);
            }
        }
        let parent = community.voices[0].id();
        assert!(matches!(
            &community.voices[0].phonation_engine.clock,
            PhonationClock::Participation(_)
        ));
        community.voices[0]
            .phonation_engine
            .shape
            .as_mut()
            .unwrap()
            .state = Shape::Connect;
        community.advance(257, 0, 257. / 48000., &landscape);
        community.cleanup_dead(0, 257. / 48000., false, &landscape);
        assert!(community.voices.iter().any(|v| v.id() != parent));
        for child in community.voices.iter_mut().filter(|v| v.id() != parent) {
            assert_eq!(
                child.effective_control.phonation.articulation_persistence,
                0.75
            );
            assert!(!child.effective_control.supports_articulation_persistence());
            assert!(matches!(
                &child.phonation_engine.clock,
                PhonationClock::Participation(_)
            ));
            let shape = child
                .phonation_engine
                .shape
                .as_ref()
                .expect("inherited persistence must survive temporary suspension");
            assert_eq!(shape.state, Shape::Base);
            assert!(!shape.enabled && !shape.veto_plan && !shape.has_tone);
            child
                .apply_patch(&crate::scenario::control::ControlUpdate {
                    pitch_apply_mode: Some(crate::scenario::control::PitchApplyMode::Rearticulate),
                    rearticulate_above_cents: Some(50.),
                    ..Default::default()
                })
                .unwrap();
            let mut out = PhonationBatch::default();
            child.prepare_phonation_batch(&mut out);
            child.tick_phonation_into_with_arrival(
                &tb,
                257,
                &landscape.rhythm,
                0.,
                None,
                None,
                Default::default(),
                &mut out,
            );
            assert!(matches!(
                &child.phonation_engine.clock,
                PhonationClock::Participation(_)
            ));
            assert!(child.phonation_engine.shape.as_ref().unwrap().enabled);
            assert_eq!(out.tones.len(), 1);
        }
    }
}

#[test]
fn tie_builder_order_values_scope_and_no_live_setter() {
    for timing in ["entrained()", "flow()"] {
        for verb in ["gate_snap()", "reattack_above(0)"] {
            for chain in [
                format!("tie(0.5).sustain().{timing}.{verb}"),
                format!("sustain().{timing}.{verb}.tie(0.5)"),
            ] {
                for script in [
                    format!("create(sine().{chain},1);"),
                    format!("place(sine().{chain},line(330.0,330.0));"),
                ] {
                    let spec = first_spawn_spec_for_script(&script);
                    assert_eq!(spec.control.phonation.tie, 0.5, "{script}");
                    assert!(spec.control.supports_tie());
                }
            }
        }
    }
    for (value, expected) in [(0., 0.), (1., 1.), (-1., 0.), (2., 1.)] {
        let spec = first_spawn_spec_for_script(&format!(
            "create(sine().sustain().entrained().gate_snap().tie({value:?}),1);"
        ));
        assert_eq!(spec.control.phonation.tie, expected);
    }
    for chain in [
        "sustain()",
        "sustain().entrained()",
        "metric().cycles(1)",
        "sustain().entrained().anchor().gate_snap()",
    ] {
        assert_eq!(
            first_spawn_spec_for_script(&format!("create(sine().{chain}.tie(1),1);"))
                .control
                .phonation
                .tie,
            0.0
        );
    }
    assert!(
        run_script_err(
            "let p=create(sine().sustain().entrained().gate_snap().tie(1),1); p.tie(0.5);"
        )
        .to_string()
        .contains("tie")
    );
}

#[test]
fn tie_repeats_selects_one_policy_for_the_fully_resolved_voice() {
    for timing in ["metric", "entrained", "flow"] {
        for p in ["0", "0.5", "1"] {
            let src =
                format!("create(sine().tie_repeats({p}).{timing}().sustain().gate_snap(),1);");
            let control = first_spawn_spec_for_script(&src).control;
            assert!(control.phonation.tie_repeats);
            assert_eq!(control.phonation.tie, p.parse::<f32>().unwrap());
        }
    }
    for pair in ["tie(0).tie_repeats(1)", "tie_repeats(1).tie(0)"] {
        let src = format!("create(sine().sustain().flow().gate_snap().{pair},1);");
        assert!(run_script_err(&src).to_string().contains("tie_repeats"));
    }
}

#[test]
fn a_moving_body_needs_a_followed_rhythm_and_gathering_needs_the_body() {
    let voice = "harmonic().sustain().entrained()";
    let s = first_spawn_spec_for_script(&format!(
        "place({voice}.follow_rhythm(1).move_along(0.5).gather_moves(0.75),at(220)); wait(1);"
    ));
    assert_eq!(s.control.phonation.move_along, Some(0.5));
    assert_eq!(s.control.phonation.gather_moves, 0.75);
    let s = first_spawn_spec_for_script(&format!("place({voice},at(220)); wait(1);"));
    assert_eq!(s.control.phonation.move_along, None);
    assert_eq!(s.control.phonation.gather_moves, 0.0);
    for (voice, chain, word) in [
        (voice, "move_along(1).gather_moves(1)", "move_along"),
        (voice, "follow_rhythm(1).gather_moves(1)", "gather_moves"),
        (
            "harmonic().sustain().flow()",
            "follow_rhythm(1).move_along(1)",
            "move_along",
        ),
    ] {
        let (s, warnings) = run_script(&format!("place({voice}.{chain},at(220)); wait(1);"));
        assert!(
            (warnings.lock().unwrap().iter()).any(|w| w.message.contains(word)),
            "{chain}"
        );
        for a in s.events.iter().flat_map(|e| &e.actions) {
            if let Action::Spawn { spec, .. } = a {
                assert_eq!(spec.control.phonation.move_along, None);
                assert_eq!(spec.control.phonation.gather_moves, 0.0);
            }
        }
    }
    let s = first_spawn_spec_for_script(&format!(
        "place({voice}.follow_rhythm(1).move_along(1.5).gather_moves(2),at(220)); wait(1);"
    ));
    assert_eq!(s.control.phonation.move_along, Some(1.0));
    assert_eq!(s.control.phonation.gather_moves, 1.0);
}

#[test]
fn ignored_controls_are_collected_with_their_input_positions() {
    for (expression, label) in [
        ("sine().tie(0.5)", "tie()"),
        ("sine().tie_repeats(1)", "tie_repeats()"),
        ("sine().follow_rhythm(1)", "follow_rhythm()"),
        ("sine().metric().follow_rhythm(1)", "follow_rhythm()"),
        ("sine().move_on(1)", "move_on()"),
        ("sine().tie(0)", "tie()"),
        (
            "sine().articulation_persistence(0)",
            "articulation_persistence()",
        ),
        (
            "sine().articulation_persistence(0.5)",
            "articulation_persistence()",
        ),
        ("sine().intrinsic_rate(2)", "intrinsic_rate()"),
        ("sine().sustain().entrainment(1)", "entrainment()"),
        ("sine().sustain().rhythm_role(\"beat\")", "rhythm_role()"),
        ("sine().sustain().microtiming(0.1)", "microtiming()"),
        ("sine().sustain().measure_accent(1)", "measure_accent()"),
        ("sine().respawn_capacity(2)", "respawn_capacity()"),
        (
            "sine().respawn_min_consonance(0.2)",
            "respawn_min_consonance()",
        ),
        (
            "sine().respawn_background_death_rate(1)",
            "respawn_background_death_rate()",
        ),
        (
            "sine().respawn_settle(random(100, 200))",
            "respawn_settle()",
        ),
        (
            "sine().respawn_random().respawn_spacing(50)",
            "respawn_spacing()",
        ),
        ("sine().phonate_when_viable()", "phonate_when_viable()"),
        ("sine().temperature(0.5)", "temperature()"),
        ("sine().modes(odd_modes())", "modes()"),
    ] {
        let (_, warnings) = run_script(&format!(
            "\nlet spec = {expression};\nplace(spec, at(220));"
        ));
        let warnings = warnings.lock().unwrap();
        let warning = warnings
            .iter()
            .find(|warning| warning.message.contains(label))
            .unwrap_or_else(|| panic!("missing {label}: {warnings:?}"));
        assert_eq!(warning.position.line(), Some(2), "{expression}");
    }
    for effective in [
        "sine().entrainment(1).microtiming(0.1)",
        "sine().sustain().flow().entrainment(1)",
        "sine().respawn_consonance().respawn_spacing(50).respawn_capacity(2)",
        "sine().seek_consonance().temperature(0.5)",
        "harmonic().modes(odd_modes())",
    ] {
        let (_, warnings) = run_script(&format!("place({effective}, at(220));"));
        let warnings = warnings.lock().unwrap();
        assert!(warnings.is_empty(), "{effective}: {warnings:?}");
    }
    for expression in [
        "random(110, 220).peak()",
        "at(220).peak()",
        "at(220).tension(0.5)",
        "dissonance(220, 330).tension(0.5)",
        "at(220).density()",
        "at(220).range(1, 2)",
        "at(220).spacing(1)",
        "harmonic_modes().range(1, 2)",
        "harmonic_modes().spacing(1)",
        "harmonic_modes().gamma(2)",
    ] {
        let (_, warnings) = run_script(&format!("\nlet unused = {expression};"));
        let warnings = warnings.lock().unwrap();
        assert_eq!(warnings.len(), 1, "{expression}: {warnings:?}");
        assert_eq!(warnings.iter().next().unwrap().position.line(), Some(2));
    }
}

#[test]
fn invalid_enum_names_stop_before_writes_and_show_one_position() {
    for (function, canonical, aliases) in [
        (
            "pitch_core",
            "hill_climb",
            vec!["hill", "peak", "hillclimb"],
        ),
        (
            "move_cost_time_scale",
            "proposal_interval",
            vec!["proposal", "integration", "integration_window"],
        ),
        ("viability_scope", "environment", vec!["off"]),
        ("rhythm_role", "beat", vec!["beats"]),
    ] {
        for bad in aliases.into_iter().map(str::to_string).chain([
            canonical.to_uppercase(),
            format!(" {canonical}"),
            "unknown".into(),
        ]) {
            let error = run_script_err(&format!("\nlet spec = harmonic().{function}(\"{bad}\");"));
            assert!(error.to_string().starts_with("2:"), "{error}");
            assert!(!error.message.contains("line 2"), "{error}");
            assert!(error.message.contains(function));
        }
    }
    for call in [
        "rhythm_reward(1, \"phase_match\")",
        "rhythm_reward(1, \"off\")",
        "rhythm_reward(1, \"disabled\")",
    ] {
        assert!(
            run_script_err(&format!("harmonic().{call};"))
                .message
                .contains("rhythm_reward")
        );
    }
    for call in [
        "set_pitch_objective(\"negative\")",
        "set_pitch_objective(\"positive\")",
        "control_update_mode(\"snapshot\")",
        "modal_table(\"wineglass\")",
        "temporal_mode(\"OBSERVE\")",
    ] {
        assert!(run_script_err(&format!("\n{call};")).position.is_some());
    }
    let ctx = Arc::new(Mutex::new(ScriptContext::default()));
    let engine = ScriptHost::create_engine(ctx.clone());
    assert!(
        engine
            .eval::<Dynamic>(
                "let p = place(harmonic(), at(220)); p.move_cost_time_scale(\"unknown\");"
            )
            .is_err()
    );
    let ctx = ctx.lock().unwrap();
    let population = ctx.populations.values().next().unwrap();
    assert_eq!(population.pending_patch, ControlUpdate::default());
}

#[test]
fn removed_loo_mode_is_not_a_script_control() {
    for source in [
        r#"harmonic().leave_self_out_mode("approx");"#,
        r#"let p = place(harmonic(), at(220)); p.leave_self_out_mode("exact");"#,
    ] {
        assert!(
            run_script_err(source)
                .message
                .contains("leave_self_out_mode")
        );
    }
}

#[test]
fn flora_specs_emit_placement_actions_and_route_buses() {
    let (scenario, _) = run_script(
        r#"
        let moss = flora().amp(0.1).fade(0.25)
            .resonant().residual(false).send(presentation_bus);
        place(moss, consonance(110).range(1, 16));
        place(flora().residual(true).leave_self_out(false).send(habitat_bus), random(220, 880));
        place(flora().leave_self_out(true).send(habitat_bus | presentation_bus), consonance(110, 880));
        place(flora(), random(110, 880));
        wait(0.5);
        "#,
    );
    let placed: Vec<_> = action_times(&scenario)
        .into_iter()
        .filter_map(|(time, action)| match action {
            Action::PlaceFlora {
                flora_id,
                spec,
                extent_hz,
                seeding,
                ..
            } => Some((time, *flora_id, spec, *extent_hz, seeding)),
            _ => None,
        })
        .collect();
    assert_eq!(placed.len(), 4);
    let (time, id, spec, extent, seeding) = placed[0];
    assert_eq!((time, id, extent), (0.0, 1, (110.0, 1760.0)));
    assert!(matches!(seeding, FloraSeeding::Consonance));
    assert_eq!((spec.amp, spec.fade_sec), (0.1, 0.25));
    assert_eq!(spec.tone, FloraTone::Resonant);
    assert!(!spec.residual);
    assert!(spec.leave_self_out);
    assert!(!spec.routing.to_habitat && spec.routing.to_presentation);
    assert_eq!(placed[1].1, 2);
    assert_eq!(placed[1].3, (220.0, 880.0));
    assert!(matches!(placed[1].4, FloraSeeding::Uniform));
    assert!(placed[1].2.residual);
    assert!(!placed[1].2.leave_self_out);
    assert!(placed[1].2.routing.to_habitat && !placed[1].2.routing.to_presentation);
    for (_, _, spec, _, _) in &placed[2..] {
        assert!(spec.routing.to_habitat && spec.routing.to_presentation);
        assert_eq!((spec.amp, spec.fade_sec), (0.03, 2.0));
        assert_eq!(spec.tone, FloraTone::Sine);
        assert!(!spec.residual);
        assert!(spec.leave_self_out);
    }
    assert!(
        !action_times(&scenario)
            .iter()
            .any(|(_, a)| matches!(a, Action::ReleaseFlora { .. }))
    );
    assert_eq!(scenario.end.duration_sec().unwrap(), 0.5);
}

#[test]
fn flora_leave_self_out_is_boolean_and_initial_only() {
    for script in [
        "flora().leave_self_out(0);",
        "let f = place(flora(), random(110, 880)); f.leave_self_out(false);",
    ] {
        assert!(
            run_script_err(script)
                .to_string()
                .contains("leave_self_out")
        );
    }
}

#[test]
fn flora_accepts_value_based_placement_defaults() {
    for placement in [
        "consonance(110, 1760)",
        "consonance(110).range(1, 16)",
        "consonance(110, 1760).count(1).density().tension(0).spacing(1)",
        "random(110, 1760).count(1).density().tension(0).spacing(0)",
        "random(1, 20000)",
        "random(110, 880).tension(1)",
        "consonance(110, 880).tension(-1)",
    ] {
        let (scenario, _) = run_script(&format!("place(flora(), {placement});"));
        assert!(
            matches!(scenario.events[0].actions[0], Action::PlaceFlora { .. }),
            "{placement}"
        );
    }
}

#[test]
fn flora_rejects_each_unsupported_placement_component() {
    for (placement, message) in [
        ("at(220)", "at placement"),
        ("line(110, 880)", "line placement"),
        ("dissonance(110, 880)", "Dissonance placement target"),
        ("edge(110, 880)", "Edge placement target"),
        ("gap(110, 880)", "Gap placement target"),
        ("consonance(110, 880).count(0)", "count must be 1"),
        ("consonance(110, 880).count(-1)", "count must be 1"),
        ("random(110, 880).count(2)", "count must be 1"),
        ("consonance(110, 880).peak()", "peak sampling"),
        ("random(110, 880).peak()", "peak sampling"),
        ("consonance(110, 880).tension(0.5)", "tension must be 0"),
        ("consonance(110, 880).spacing(0)", "spacing must be 1"),
        ("random(110, 880).spacing(1)", "spacing must be 0"),
        ("consonance(110, 110.1)", "at least one Log2Space bin"),
        ("consonance(110, 110)", "at least one Log2Space bin"),
        ("random(880, 110)", "at least one Log2Space bin"),
        ("consonance(0, 880)", "field placement bounds"),
        ("random(110, 20001)", "field placement bounds"),
        ("consonance(1e100, 880)", "field placement bounds"),
    ] {
        let error = run_script_err(&format!("place(flora(), {placement});")).to_string();
        assert!(error.contains(message), "{placement}: {error}");
    }
    // Bounds are already f32 in a Placement; exercise NaN and both infinities.
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e100] {
        for placement in ["consonance(value, 880)", "random(110, value)"] {
            let ctx = Arc::new(Mutex::new(ScriptContext::default()));
            let engine = ScriptHost::create_engine(ctx);
            let mut scope = rhai::Scope::new();
            scope.push("value", value);
            let error = engine
                .eval_with_scope::<Dynamic>(&mut scope, &format!("place(flora(), {placement});"))
                .expect_err("invalid extent")
                .to_string();
            assert!(
                error.contains("field placement bounds"),
                "{placement}: {error}"
            );
        }
    }
}

#[test]
fn flora_numeric_validation_covers_specs_and_patches() {
    for (name, min, max) in [("amp", 0.0, 1.0), ("fade", 0.0, 60.0)] {
        for patch in [false, true] {
            if patch && name == "fade" {
                continue;
            }
            let script = if patch {
                format!("let m = place(flora(), random(110, 880)); m.{name}(value);")
            } else {
                format!("flora().{name}(value);")
            };
            for value in [min, max] {
                let ctx = Arc::new(Mutex::new(ScriptContext::default()));
                let engine = ScriptHost::create_engine(ctx);
                let mut scope = rhai::Scope::new();
                scope.push("value", value);
                let _ = engine
                    .eval_with_scope::<Dynamic>(&mut scope, &script)
                    .expect("inclusive boundary accepted");
            }
            for value in [
                min - 0.001,
                max + 0.001,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1e100,
                -1e100,
            ] {
                let ctx = Arc::new(Mutex::new(ScriptContext::default()));
                let engine = ScriptHost::create_engine(ctx);
                let mut scope = rhai::Scope::new();
                scope.push("value", value);
                let error = engine
                    .eval_with_scope::<Dynamic>(&mut scope, &script)
                    .expect_err("invalid Flora numeric argument")
                    .to_string();
                let expected = if !value.is_finite() {
                    format!("Flora {name} must be finite before and after f32 conversion")
                } else {
                    format!("Flora {name} must be within [{min}, {max}]")
                };
                assert!(
                    error.contains(&expected),
                    "{script}, value={value}: {error}"
                );
            }
            for value in [-1_i64, max as i64 + 1] {
                let script = script.replace("value", &value.to_string());
                let error = run_script_err(&script).to_string();
                assert!(
                    error.contains(&format!("Flora {name} must be within")),
                    "{script}: {error}"
                );
            }
        }
    }
    for conflict in ["flora().sine().resonant();", "flora().resonant().sine();"] {
        let error = run_script_err(conflict).to_string();
        assert!(
            error.contains("Flora tone conflict: sine() and resonant() cannot be combined"),
            "{conflict}: {error}"
        );
    }
    assert!(
        run_script_err("flora().tone(\"sine\");")
            .to_string()
            .contains("Function not found: tone")
    );
    run_script("flora().amp(1).fade(60).sine();");
    run_script("flora().amp(1).fade(60).resonant();");
}

#[test]
fn flora_patches_are_pending_until_wait_flush_or_finish() {
    for boundary in ["wait(0.5);", "flush();", ""] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx.clone());
        let mut scope = rhai::Scope::new();
        let _ = engine
            .eval_with_scope::<Dynamic>(
                &mut scope,
                r#"
            let m = place(flora(), random(110, 880));
            wait(0.25);
            m.amp(0.1).pace(2).amp(0.2).pace(4);
        "#,
            )
            .unwrap();
        assert_eq!(ctx.lock().unwrap().scenario.events.len(), 1);
        let _ = engine
            .eval_with_scope::<Dynamic>(&mut scope, boundary)
            .unwrap();
        let mut ctx = ctx.lock().unwrap();
        ctx.finish();
        let updates: Vec<_> = action_times(&ctx.scenario)
            .into_iter()
            .filter_map(|(time, action)| match action {
                Action::UpdateFlora { flora_id, patch } => Some((time, *flora_id, patch)),
                _ => None,
            })
            .collect();
        assert_eq!(updates.len(), 1);
        assert_eq!((updates[0].0, updates[0].1), (0.25, 1));
        let patch = updates[0].2;
        assert_eq!(patch.amp, Some(0.2));
        assert_eq!(patch.pace, Some(4.0));
    }
}

#[test]
fn flora_pending_patch_precedes_release_in_one_event_and_extends_finish() {
    for boundary in ["wait(0.1);", "flush();", ""] {
        let (scenario, _) = run_script(&format!(
            r#"
            let m = place(flora().fade(3), consonance(110, 880));
            wait(2);
            m.amp(0.015);
            release(m);
            {boundary}
        "#
        ));
        let event = scenario
            .events
            .iter()
            .find(|e| {
                e.actions
                    .iter()
                    .any(|a| matches!(a, Action::ReleaseFlora { .. }))
            })
            .unwrap();
        assert_eq!(event.time, 2.0);
        assert!(matches!(event.actions.as_slice(), [
            Action::UpdateFlora { flora_id: 1, patch: FloraPatch { amp: Some(amp), .. } },
            Action::ReleaseFlora { flora_id: 1, fade_sec: 3.0 }
        ] if *amp == 0.015));
        assert_eq!(scenario.end.duration_sec().unwrap(), 5.0);
        assert!(matches!(
            scenario.events.last().unwrap().actions.as_slice(),
            [Action::Finish]
        ));
        assert_eq!(scenario.events.last().unwrap().time, 5.0);
    }
}

#[test]
fn flora_nested_scopes_release_inner_at_inner_end_with_patches_first() {
    let (scenario, _) = run_script(
        r#"
        section("outer", || {
            let outer = place(flora().fade(0.5), random(110, 880));
            let voices = place(sine(), at(220));
            play(|| {
                let inner = place(flora().fade(0.25), consonance(110, 880));
                wait(1);
                inner.amp(0.1);
            });
            wait(1);
            voices.amp(0.05);
            outer.amp(0.1);
        });
    "#,
    );
    let releases: Vec<_> = scenario
        .events
        .iter()
        .filter(|e| {
            e.actions
                .iter()
                .any(|a| matches!(a, Action::ReleaseFlora { .. }))
        })
        .collect();
    assert_eq!(releases.len(), 2);
    assert_eq!(releases[0].time, 1.0);
    assert!(matches!(
        releases[0].actions.as_slice(),
        [
            Action::UpdateFlora { flora_id: 2, .. },
            Action::ReleaseFlora {
                flora_id: 2,
                fade_sec: 0.25
            }
        ]
    ));
    assert_eq!(releases[1].time, 2.0);
    assert!(matches!(
        releases[1].actions.as_slice(),
        [
            Action::UpdatePopulation { .. },
            Action::UpdateFlora { flora_id: 1, .. },
            Action::ReleasePopulation { .. },
            Action::ReleaseFlora {
                flora_id: 1,
                fade_sec: 0.5
            }
        ]
    ));
    assert_eq!(scenario.end.duration_sec().unwrap(), 2.5);
}

#[test]
fn flora_all_scoped_verbs_release_owned_flora() {
    for script in [
        "section(\"flora\", || { let m = place(flora(), random(110, 880)); m.amp(0.1); release(m); });",
        "play(|| { place(flora(), random(110, 880)); });",
        "play(|a| { place(flora(), random(110, 880)); }, 1);",
        "play(|a, b| { place(flora(), random(110, 880)); }, 1, 2);",
        "play(|a, b, c| { place(flora(), random(110, 880)); }, 1, 2, 3);",
        "play(|a, b, c, d| { place(flora(), random(110, 880)); }, [1, 2, 3, 4]);",
        "parallel([|| { place(flora(), random(110, 880)); }, || { place(flora(), consonance(110, 880)); }]);",
    ] {
        let (scenario, _) = run_script(script);
        let actions = action_times(&scenario);
        let placed = actions
            .iter()
            .filter(|(_, a)| matches!(a, Action::PlaceFlora { .. }))
            .count();
        let released = actions
            .iter()
            .filter(|(_, a)| matches!(a, Action::ReleaseFlora { .. }))
            .count();
        assert_eq!(placed, released, "{script}");
    }
}

#[test]
fn flora_warnings_are_collected_with_call_positions() {
    let (scenario, warnings) = run_script(
        r#"
        let m = place(flora(), random(110, 880));
        release(m); release(m); flush(); release(m); m.amp(0.5);
        let scoped = ();
        play(|| { scoped = place(flora(), random(110, 880)); });
        release(scoped); scoped.amp(0.5);
    "#,
    );
    let warnings = warnings.lock().unwrap();
    for message in [
        "release already pending",
        "release ignored for inactive Flora 1",
        "amp ignored for inactive Flora 1",
        "release ignored for inactive Flora 2",
        "amp ignored for inactive Flora 2",
    ] {
        let warning = warnings
            .iter()
            .find(|w| w.message.contains(message))
            .expect(message);
        assert_ne!(warning.position, Position::NONE, "{warning:?}");
    }
    assert_eq!(
        action_times(&scenario)
            .iter()
            .filter(|(_, a)| matches!(a, Action::ReleaseFlora { .. }))
            .count(),
        2
    );
    assert!(
        !action_times(&scenario)
            .iter()
            .any(|(_, a)| matches!(a, Action::UpdateFlora { .. }))
    );
}

#[test]
fn flora_errors_preserve_native_call_positions() {
    for source in [
        "\nflora().amp(1.00000001);",
        "\nflora().sine().resonant();",
        "\nplace(flora(), at(220));",
        "\nlet m = place(flora(), random(110, 880)); m.amp(1.00000001);",
    ] {
        let error = run_script_err(source);
        assert!(
            error.position.is_some_and(|p| p != Position::NONE),
            "{error:?}"
        );
    }
}

#[test]
fn flora_timing_is_implicit_and_population_metric_remains_available() {
    let (scenario, _) =
        run_script("place(flora(), random(110,880)); place(sine().metric(), at(220));");
    assert!(
        scenario
            .events
            .iter()
            .flat_map(|e| &e.actions)
            .any(|a| matches!(a, Action::PlaceFlora { .. }))
    );
    for source in [
        "flora().metric();",
        "let f=place(flora(),random(110,880)); f.metric();",
    ] {
        assert!(run_script_err(source).to_string().contains("metric"));
    }
}

#[test]
fn flora_uses_scene_tempo_and_removes_local_rate_overrides() {
    for script in [
        "flora().rate(4);",
        "flora().renewal(20);",
        "let f = place(flora(), random(110, 1760)); f.rate(4);",
        "let f = place(flora(), random(110, 1760)); f.renewal(20);",
    ] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx);
        let error = engine
            .eval::<Dynamic>(script)
            .expect_err("metric time override");
        assert!(error.to_string().contains("Function not found"), "{error}");
    }
    let scenario =
        run_script("temporal_basin(2, 4); place(flora(), random(110, 1760)); wait(1);").0;
    assert_eq!(scenario.meter_shaping.basin_hz, Some((2.0, 4.0)));
}

#[test]
fn flora_pace_clamps_specs_and_live_patches_with_positioned_warnings() {
    use crate::scenario::FLORA_PACE_MIN;
    for value in [
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        1e-100,
        f64::NAN,
        f64::INFINITY,
        1e100,
        f64::from(FLORA_PACE_MIN),
        0.1,
        1.0,
        2.0,
        4.0,
        64.0,
        f64::from(f32::MAX),
    ] {
        let expected = if value.is_nan() {
            FLORA_PACE_MIN
        } else {
            value.clamp(FLORA_PACE_MIN as f64, f32::MAX as f64) as f32
        };
        for live in [false, true] {
            let ctx = Arc::new(Mutex::new(ScriptContext::default()));
            let engine = ScriptHost::create_engine(ctx.clone());
            let mut scope = rhai::Scope::new();
            scope.push("value", value);
            let script = if live {
                "let m = place(flora(), random(110, 880));\nm.pace(value);\nwait(0.1);"
            } else {
                "\nlet m = place(flora().pace(value), random(110, 880));\nwait(0.1);"
            };
            let _ = engine
                .eval_with_scope::<Dynamic>(&mut scope, script)
                .unwrap();
            let ctx = ctx.lock().unwrap();
            let actual = action_times(&ctx.scenario)
                .iter()
                .find_map(|(_, action)| match action {
                    Action::PlaceFlora { spec, .. } if !live => Some(spec.pace),
                    Action::UpdateFlora { patch, .. } if live => patch.pace,
                    _ => None,
                })
                .unwrap();
            assert_eq!(actual, expected);
            let warnings = ctx.warnings.lock().unwrap();
            assert_eq!(
                warnings.len(),
                usize::from(!(f64::from(FLORA_PACE_MIN)..=f64::from(f32::MAX)).contains(&value))
            );
            if let Some(warning) = warnings.iter().next() {
                assert_eq!(warning.position.line(), Some(2));
                assert!(warning.message.contains("Flora pace"));
            }
        }
    }
}

#[test]
fn flora_pitch_modes_apply_at_placement_and_live() {
    let (scenario, warnings) = run_script(
        r#"
        let f = place(flora().reattack(), random(220, 880));
        f.glide(); wait(0.1);
        f.reattack(); wait(0.1);
        place(flora().glide(), random(220, 880));
        place(flora(), random(220, 880));
        release(f); f.glide(); wait(0.1);
    "#,
    );
    let placements: Vec<_> = action_times(&scenario)
        .into_iter()
        .filter_map(|(_, a)| match a {
            Action::PlaceFlora { spec, .. } => Some(spec.pitch_apply_mode),
            _ => None,
        })
        .collect();
    assert_eq!(
        placements,
        [
            PitchApplyMode::Rearticulate,
            PitchApplyMode::Glide,
            PitchApplyMode::Glide
        ]
    );
    let patches: Vec<_> = action_times(&scenario)
        .into_iter()
        .filter_map(|(_, a)| match a {
            Action::UpdateFlora { patch, .. } => patch.pitch_apply_mode,
            _ => None,
        })
        .collect();
    assert_eq!(
        patches,
        [PitchApplyMode::Glide, PitchApplyMode::Rearticulate]
    );
    let warnings = warnings.lock().unwrap();
    assert_eq!(warnings.len(), 1);
    assert!(warnings.iter().all(|w| w.position.line().is_some()));
}

#[test]
fn flora_respond_to_onsets_is_initial_only_and_invalid_values_warn_to_zero() {
    for value in [
        0.,
        1.,
        16.,
        f32::MAX as f64,
        -1.,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e100,
    ] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx.clone());
        let mut scope = rhai::Scope::new();
        scope.push("value", value);
        let _ = engine
            .eval_with_scope::<Dynamic>(
                &mut scope,
                "\nplace(flora().respond_to_onsets(value), random(220,880)); wait(0.1);",
            )
            .unwrap();
        let ctx = ctx.lock().unwrap();
        let invalid = !(value as f32).is_finite() || value < 0.;
        let weight = action_times(&ctx.scenario)
            .into_iter()
            .find_map(|(_, a)| match a {
                Action::PlaceFlora { spec, .. } => Some(spec.respond_to_onsets),
                _ => None,
            })
            .unwrap();
        assert_eq!(weight, if invalid { 0. } else { value as f32 });
        let warnings = ctx.warnings.lock().unwrap();
        assert_eq!(warnings.len(), usize::from(invalid));
        if invalid {
            let warning = &warnings.snapshot()[0];
            assert_eq!(warning.position.line(), Some(2));
            assert!(warning.message.contains("respond_to_onsets"));
        }
    }
    let (scene, warnings) = run_script("place(flora().respond_to_onsets(4), random(220,880));");
    assert!(warnings.lock().unwrap().is_empty());
    assert!(action_times(&scene).iter().any(
        |(_, a)| matches!(a, Action::PlaceFlora { spec, .. } if spec.respond_to_onsets == 4.)
    ));
    assert!(
        run_script_err("let f=place(flora(),random(220,880)); f.respond_to_onsets(1);")
            .to_string()
            .contains("Function not found")
    );
}

#[test]
fn flora_rest_on_habituation_is_initial_only_and_uses_cap_one_range() {
    for value in [
        0.,
        0.25,
        4.,
        f32::MAX as f64,
        -1.,
        f64::NAN,
        f64::INFINITY,
        1e100,
    ] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx.clone());
        let mut scope = rhai::Scope::new();
        scope.push("value", value);
        let _ = engine
            .eval_with_scope::<Dynamic>(
                &mut scope,
                "\nplace(flora().rest_on_habituation(value), random(220,880)); wait(0.1);",
            )
            .unwrap();
        let ctx = ctx.lock().unwrap();
        let invalid = !(value as f32).is_finite() || value < 0.;
        let weight = action_times(&ctx.scenario)
            .into_iter()
            .find_map(|(_, a)| match a {
                Action::PlaceFlora { spec, .. } => Some(spec.rest_on_habituation),
                _ => None,
            })
            .unwrap();
        assert_eq!(weight, if invalid { 0. } else { value as f32 });
        let warnings = ctx.warnings.lock().unwrap();
        assert_eq!(warnings.len(), usize::from(invalid));
        if invalid {
            assert_eq!(warnings.snapshot()[0].position.line(), Some(2));
        }
    }
    let (scene, warnings) = run_script("place(flora().rest_on_habituation(4), random(220,880));");
    assert!(warnings.lock().unwrap().is_empty());
    assert!(action_times(&scene).iter().any(
        |(_, a)| matches!(a, Action::PlaceFlora { spec, .. } if spec.rest_on_habituation == 4.)
    ));
    assert!(
        run_script_err("let f=place(flora(),random(220,880)); f.rest_on_habituation(1);")
            .to_string()
            .contains("Function not found")
    );
}

#[test]
fn rain_specs_emit_placements_for_every_field_target() {
    let (scenario, _) = run_script(
        r#"
        let drops = rain().amp(0.2).fade(0.5).rate(80).sway(1).hit(0.3).width(0.1).ring(4).objects(5)
            .object_modes(modal_table("xylophone")).object_decay(1.5).send(habitat_bus)
            .impact_modes(modal_table("uniform_wooden_bar")).anchor();
        place(drops, random(300, 6000));
        place(rain(), consonance(110, 880));
        place(rain(), dissonance(110, 880));
        place(rain(), edge(110, 880));
        place(rain(), gap(110, 880));
        wait(0.5);
        "#,
    );
    let placed: Vec<_> = action_times(&scenario)
        .into_iter()
        .filter_map(|(_, action)| match action {
            Action::PlaceRain {
                rain_id,
                spec,
                extent_hz,
                target,
                ..
            } => Some((*rain_id, spec.clone(), *extent_hz, *target)),
            _ => None,
        })
        .collect();
    let targets: Vec<_> = placed.iter().map(|p| p.3).collect();
    assert_eq!(
        targets,
        [
            FieldTarget::Uniform,
            FieldTarget::Consonance,
            FieldTarget::Dissonance,
            FieldTarget::Edge,
            FieldTarget::Gap
        ]
    );
    let (id, spec, extent, _) = &placed[0];
    assert_eq!((*id, *extent), (1, (300.0, 6000.0)));
    assert_eq!(
        (
            spec.amp,
            spec.fade_sec,
            spec.rate,
            spec.sway,
            spec.hit,
            spec.width,
            spec.ring,
            spec.objects,
            spec.object_decay
        ),
        (0.2, 0.5, 80.0, 1.0, 0.3, 0.1, 4.0, 5, 1.5)
    );
    assert_eq!(
        spec.object_modes,
        ModePattern::modal_table("xylophone").unwrap()
    );
    assert_eq!(
        spec.impact_modes,
        ModePattern::modal_table("uniform_wooden_bar").unwrap()
    );
    assert!(spec.anchored);
    assert!(spec.routing.to_habitat && !spec.routing.to_presentation);
    let defaults = &placed[1].1;
    assert_eq!(
        (
            defaults.rate,
            defaults.hit,
            defaults.width,
            defaults.ring,
            defaults.objects,
            defaults.anchored
        ),
        (40.0, 0.06, 0.05, 0.0, 3, false)
    );
    let (scenario, _) = run_script("place(rain().ring(0), random(300, 6000)); wait(0.5);");
    assert!(
        action_times(&scenario).iter().any(
            |(_, action)| matches!(action, Action::PlaceRain { spec, .. } if spec.ring == 0.0)
        )
    );
}

#[test]
fn rain_leave_drops_out_is_boolean_initial_only_and_warns_without_habitat() {
    let (scenario, warnings) = run_script(
        "place(rain().leave_drops_out(true), consonance(150, 5000)); place(rain(), random(300, 6000)); wait(0.5);",
    );
    assert!(warnings.lock().unwrap().is_empty());
    let placed: Vec<bool> = action_times(&scenario)
        .into_iter()
        .filter_map(|(_, action)| match action {
            Action::PlaceRain { spec, .. } => Some(spec.leave_drops_out),
            _ => None,
        })
        .collect();
    assert_eq!(placed, [true, false]);
    for script in [
        "rain().leave_drops_out(1);",
        "\nlet r = place(rain(), random(300, 6000)); r.leave_drops_out(true);",
    ] {
        let error = run_script_err(script);
        assert!(error.to_string().contains("leave_drops_out"), "{error}");
        assert!(
            error.position.is_some_and(|p| p.line().is_some()),
            "{script}: {error}"
        );
    }
    let (_, warnings) = run_script(
        "\nplace(rain().leave_drops_out(true).send(presentation_bus), random(300, 6000)); wait(0.5);",
    );
    let warnings = warnings.lock().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let warning = warnings.iter().next().unwrap();
    assert_eq!(warning.kind, "rain_leave_drops_out_unrouted");
    assert_eq!(warning.position.line(), Some(2));
}

#[test]
fn rain_objects_follow_drops_is_boolean_initial_only_and_warns_when_anchored() {
    let (scenario, warnings) = run_script(
        "place(rain().objects_follow_drops(true), consonance(150, 5000)); place(rain(), random(300, 6000)); wait(0.5);",
    );
    assert!(warnings.lock().unwrap().is_empty());
    let placed: Vec<bool> = action_times(&scenario)
        .into_iter()
        .filter_map(|(_, action)| match action {
            Action::PlaceRain { spec, .. } => Some(spec.objects_follow_drops),
            _ => None,
        })
        .collect();
    assert_eq!(placed, [true, false]);
    for script in [
        "rain().objects_follow_drops(1);",
        "\nlet r = place(rain(), random(300, 6000)); r.objects_follow_drops(true);",
    ] {
        let error = run_script_err(script);
        assert!(
            error.to_string().contains("objects_follow_drops"),
            "{error}"
        );
        assert!(
            error.position.is_some_and(|p| p.line().is_some()),
            "{script}: {error}"
        );
    }
    let (_, warnings) = run_script(
        "\nplace(rain().objects_follow_drops(true).anchor(), random(300, 6000));\nplace(rain().objects(0).objects_follow_drops(true), random(300, 6000)); wait(0.5);",
    );
    let warnings = warnings.lock().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let warning = warnings.iter().next().unwrap();
    assert_eq!(warning.kind, "rain_objects_follow_drops_anchored");
    assert_eq!(warning.position.line(), Some(2));
}

#[test]
fn rain_rejects_unsupported_placements_and_values() {
    for (script, message) in [
        ("place(rain(), at(220));", "field or random extent"),
        ("place(rain(), line(110, 880));", "field or random extent"),
        (
            "place(rain(), random(110, 880).count(2));",
            "count must be 1",
        ),
        (
            "place(rain(), consonance(110, 880).peak());",
            "peak sampling",
        ),
        (
            "place(rain(), consonance(110, 880).tension(0.5));",
            "tension must be 0",
        ),
        (
            "place(rain(), random(110, 880).spacing(1));",
            "spacing must be 0",
        ),
        (
            "place(rain(), gap(110, 880).spacing(2));",
            "spacing must be 1",
        ),
        (
            "place(rain(), random(110, 110));",
            "at least one Log2Space bin",
        ),
        ("rain().objects(17);", "objects must be within"),
        ("rain().rate(-1);", "rate must be finite"),
        ("rain().sway(5);", "sway must be finite"),
        ("rain().hit(1.5);", "hit must be finite"),
        ("rain().width(6);", "width must be finite"),
        ("rain().ring(-1);", "ring must be finite"),
        ("rain().ring(4.5);", "ring must be finite"),
        (
            "let r = place(rain(), random(300, 6000)); r.ring(5);",
            "ring must be finite",
        ),
        ("rain().object_decay(0);", "object_decay must be finite"),
    ] {
        let error = run_script_err(script).to_string();
        assert!(error.contains(message), "{script}: {error}");
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let ctx = Arc::new(Mutex::new(ScriptContext::default()));
        let engine = ScriptHost::create_engine(ctx);
        let mut scope = rhai::Scope::new();
        scope.push("value", value);
        let error = engine
            .eval_with_scope::<Dynamic>(&mut scope, "\nrain().ring(value);")
            .expect_err("non-finite ring");
        assert_eq!(error.position().line(), Some(2), "{error}");
        assert!(error.to_string().contains("ring must be finite"), "{error}");
    }
}

#[test]
fn rain_patches_wait_for_boundaries_and_release_extends_finish() {
    let (scenario, _) = run_script(
        r#"
        let r = place(rain().fade(3), random(300, 6000));
        wait(1);
        r.amp(0.1).rate(10).sway(0.5).hit(0.5).width(0).ring(2);
        wait(1);
        release(r);
        "#,
    );
    let actions = action_times(&scenario);
    let update = actions
        .iter()
        .find_map(|(time, action)| match action {
            Action::UpdateRain { rain_id, patch } => Some((*time, *rain_id, *patch)),
            _ => None,
        })
        .expect("rain patch");
    assert_eq!((update.0, update.1), (1.0, 1));
    assert_eq!(
        (
            update.2.amp,
            update.2.rate,
            update.2.sway,
            update.2.hit,
            update.2.width,
            update.2.ring
        ),
        (
            Some(0.1),
            Some(10.0),
            Some(0.5),
            Some(0.5),
            Some(0.0),
            Some(2.0)
        )
    );
    assert!(actions.iter().any(|(time, action)| *time == 2.0
        && matches!(action, Action::ReleaseRain { rain_id: 1, fade_sec } if *fade_sec == 3.0)));
    assert_eq!(scenario.end.duration_sec().unwrap(), 5.0);
}

#[test]
fn indefinite_script_cursor_retains_f64_wait_precision() {
    let n = 100_000u32;
    let scenario = run_script(&format!("for i in 0..{n} {{ wait(60.0/97.0); }}")).0;
    let expected = n as f64 * 60.0 / 97.0;
    // The bound is the accumulated f64 rounding error of n additions.
    let bound = n as f64 * f64::EPSILON * expected;
    assert!(
        (scenario.end.duration_sec().unwrap() - expected).abs() <= bound,
        "{} != {expected} (bound {bound})",
        scenario.end.duration_sec().unwrap()
    );
}

#[test]
fn endless_declaration_rules_and_pending_actions() {
    let scenario = run_script("seed(21); endless(); let p = place(sine(), at(220)); p.amp(0.2);").0;
    assert_eq!(scenario.end, ScenarioEnd::Open);
    assert!(matches!(
        scenario.events.last().unwrap().actions[0],
        Action::UpdatePopulation { .. }
    ));
    assert!(
        !scenario
            .events
            .iter()
            .flat_map(|e| &e.actions)
            .any(|a| matches!(a, Action::Finish))
    );
    for source in [
        "endless(); endless();",
        "wait(0.1); endless();",
        "place(sine(), at(220)); endless();",
        "set_global_coupling(0); endless();",
        "play(|| endless());",
        "section(\"nested\", || endless());",
        "fn declare() { endless(); } declare();",
    ] {
        assert!(
            run_script_err(source)
                .to_string()
                .contains("endless must be declared"),
            "{source}"
        );
    }
}

#[test]
fn endless_headers_precede_time_and_parallel_is_rejected() {
    for declaration in [
        "seed(21)",
        "output_gain(0)",
        "output_gain(0.5)",
        "temporal_mode(\"off\")",
        "scaffold_off()",
        "scaffold_shared(2)",
        "scaffold_shared(2.5)",
        "scaffold_scrambled(2, 21)",
        "scaffold_scrambled(2.5, 21)",
        "control_update_mode(\"snapshot_phased\")",
        "meter_stability(1)",
        "meter_stability(0.5)",
        "temporal_basin(1, 2)",
        "temporal_basin(1.0, 2)",
        "temporal_basin(1, 2.0)",
        "temporal_basin(1.0, 2.0)",
    ] {
        run_script(&format!(
            "endless(); {declaration}; place(sine(), at(220));"
        ));
        let error = run_script_err(&format!("endless(); wait(1); {declaration};"));
        for source in ["parallel([]); endless();", "parallel([|| endless()]);"] {
            assert!(
                run_script_err(source)
                    .to_string()
                    .contains("parallel is not available")
            );
        }
        assert!(
            error
                .to_string()
                .contains("must be declared before time advances in an endless scenario"),
            "{declaration}: {error}"
        );
    }
    assert!(
        run_script_err("endless(); parallel([]);")
            .to_string()
            .contains("parallel is not available")
    );
}

#[test]
fn endless_loo_capability_is_fixed_at_placement() {
    let error =
        run_script_err("endless(); let p = place(sine(), at(220)); p.leave_self_out(true);");
    assert!(
        error
            .to_string()
            .contains("enable leave_self_out at placement in an endless scenario")
    );
    run_script(
        "endless(); let p = place(sine().leave_self_out(true), at(220)); p.leave_self_out(false); wait(1); p.leave_self_out(true);",
    );
    run_script("let p = place(sine(), at(220)); wait(1); p.leave_self_out(true);");
}

#[test]
fn scenario_capabilities_override_standard_package_functions() {
    let standard = Engine::new();
    let _ = standard
        .eval::<Dynamic>("sleep(0); sleep(0.0); timestamp();")
        .unwrap();
    for source in ["sleep(0);", "sleep(0.0);", "timestamp();"] {
        let error = run_script_err(source);
        assert!(
            error
                .to_string()
                .contains("not available in scenarios; use wait() for score time"),
            "{source}: {error}"
        );
    }
    assert!(
        run_script_err("eval(\"wait(1);\");")
            .to_string()
            .contains("eval")
    );
    let path = std::env::temp_dir().join(format!("conchordal-import-{}.rhai", std::process::id()));
    std::fs::write(&path, "const value = 1;").unwrap();
    // Windows temp paths contain backslashes, which Rhai string literals treat as escapes.
    let literal = path.display().to_string().replace('\\', "\\\\");
    let source = format!("import \"{literal}\" as external;");
    let _ = standard.eval::<Dynamic>(&source).unwrap();
    let error = run_script_err(&source);
    assert!(error.to_string().contains("Module not found"), "{error}");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn scenario_functions_resolve_global_bus_constants() {
    run_script("fn bus() { habitat_bus } place(sine().send(bus()), at(220)); wait(0.01);");
}

#[test]
fn endless_allows_top_level_conditionals_before_events_and_time() {
    for declaration in [
        "if true { endless(); }",
        "let open = true; if open { endless(); }",
    ] {
        let scenario = run_script(&format!("{declaration} place(sine(), at(220));")).0;
        assert_eq!(scenario.end, ScenarioEnd::Open);
    }
}

#[test]
fn parallel_branch_emits_outer_handle_actions_at_its_own_end() {
    let event_time = |scenario: &Scenario, f: &dyn Fn(&Action) -> bool| {
        scenario
            .events
            .iter()
            .find(|event| event.actions.iter().any(f))
            .map(|event| event.time)
    };
    let is_patch =
        |a: &Action| matches!(a, Action::UpdatePopulation { patch, .. } if patch.amp == Some(0.4));
    let is_release = |a: &Action| matches!(a, Action::ReleasePopulation { .. });
    for (script, expected) in [
        (
            "let p = place(sine(), at(220)); parallel([|| { wait(4); p.amp(0.4); }, || { wait(1); }]); wait(1);",
            4.,
        ),
        (
            "let p = place(sine(), at(220)); parallel([|| { wait(4); }, || { wait(1); p.amp(0.4); }]); wait(1);",
            1.,
        ),
    ] {
        let (scenario, _) = run_script(script);
        assert_eq!(event_time(&scenario, &is_patch), Some(expected), "{script}");
    }
    let (scenario, _) = run_script(
        "let p = place(sine(), at(220)); parallel([|| { wait(1); release(p); }, || { wait(4); }]); wait(1);",
    );
    assert_eq!(event_time(&scenario, &is_release), Some(1.));
}

#[test]
fn listen_first_on_a_moving_voice_is_research_only() {
    let script = |w: f32| {
        format!(
            "place(harmonic().listen_first({w}).entrained().follow_rhythm(1).move_along(1),at(220)); wait(1);"
        )
    };
    let (scenario, warnings) = run_script(&script(1.0));
    let expected = if cfg!(feature = "research") { 1.0 } else { 0.0 };
    assert_eq!(warnings.lock().unwrap().is_empty(), expected == 1.0);
    assert!(scenario.events.iter().flat_map(|e| &e.actions).any(|a| {
        matches!(a, Action::Spawn { spec, .. } if spec.control.phonation.listen_first == expected)
    }));
    for w in [0.5, 0.9] {
        let (scenario, warnings) = run_script(&script(w));
        let warning = if cfg!(feature = "research") {
            "endpoints"
        } else {
            "requires metric()"
        };
        assert!(
            warnings
                .lock()
                .unwrap()
                .iter()
                .any(|w| w.message.contains(warning))
        );
        assert!(scenario.events.iter().flat_map(|e| &e.actions).any(|a| {
            matches!(a, Action::Spawn { spec, .. } if spec.control.phonation.listen_first == 0.0)
        }));
    }
}

#[test]
fn listen_first_is_initial_only_and_requires_metric_without_a_body() {
    for (chain, weight) in [
        ("metric()", 0.0),
        ("listen_first(1).metric().microtiming(0.5)", 1.0),
        ("metric().listen_first(0.5)", 0.5),
        ("metric().listen_first(2)", 1.0),
        ("metric().listen_first(-1)", 0.0),
        ("entrained().listen_first(1)", 0.0),
        ("flow().listen_first(1)", 0.0),
    ] {
        let spec =
            first_spawn_spec_for_script(&format!("place(harmonic().{chain},at(220)); wait(1);"));
        assert_eq!(spec.control.phonation.listen_first, weight, "{chain}");
    }
    assert!(
        run_script_err("let p=place(harmonic().metric(),at(220)); p.listen_first(1);")
            .to_string()
            .contains("listen_first")
    );
}

#[test]
#[cfg(not(feature = "research"))]
fn felt_words_require_research_except_at_zero_weight() {
    for (script, word) in [
        ("observe_felt_beat();", "observe_felt_beat"),
        ("let spec = sine().syncopate(1);", "syncopate"),
        ("let spec = sine().syncopate(-0.25);", "syncopate"),
        ("let spec = sine().syncopate(1e-100);", "syncopate"),
    ] {
        let error = run_script_err(script);
        assert!(
            error
                .to_string()
                .contains(&format!("{word} requires the research feature")),
            "{script}: {error}"
        );
    }
    run_script("place(sine().metric().syncopate(0).syncopate(0.0), at(220)); wait(1);");
}

// Each call runs in a fresh scene so headers and scopes can be checked independently.
const ISOLATED_CALLS: &[(&str, &str)] = &[
    ("listener_profile", r#"listener_profile("sensory");"#),
    (
        "expressive_section",
        r#"expressive_section("ending", 0.0, 0.0, || { wait(1); });"#,
    ),
    ("dwell", "sine().dwell(0.5);"),
    ("phrase_boundary", "sine().phrase_boundary(0.5);"),
    ("follow_tonal_context", "sine().follow_tonal_context(0.5);"),
    ("observe_tonal_context", "observe_tonal_context();"),
    ("melodic_continuity", "sine().melodic_continuity(0.5);"),
    ("follow_own_sequence", "sine().follow_own_sequence(0.5);"),
    ("remember_pitch_set", "remember_pitch_set(0.5);"),
    (
        "set_support_focus_preference",
        "set_support_focus_preference(0.5);",
    ),
    (
        "set_support_conflict_preference",
        "set_support_conflict_preference(0.5);",
    ),
    (
        "set_related_novelty_preference",
        "set_related_novelty_preference(0.5);",
    ),
    (
        "follow_harmonic_relations",
        "follow_harmonic_relations(0.5);",
    ),
    (
        "follow_harmonic_continuation",
        "follow_harmonic_continuation(0.5);",
    ),
    (
        "observe_harmonic_relations",
        "observe_harmonic_relations(4);",
    ),
    (
        "tail_roughness_aversion",
        "sine().tail_roughness_aversion(0.5);",
    ),
];

#[cfg(not(feature = "research"))]
#[test]
fn isolated_words_are_unknown_in_the_default_engine() {
    for &(name, source) in ISOLATED_CALLS {
        let engine = ScriptHost::create_engine(Arc::new(Mutex::new(ScriptContext::default())));
        let error = engine.eval::<Dynamic>(source).expect_err(name);
        assert!(
            matches!(*error, EvalAltResult::ErrorFunctionNotFound(ref signature, _) if signature.starts_with(name)),
            "{source}: {error}"
        );
    }
}

#[cfg(feature = "research")]
mod research {
    use super::*;

    #[test]
    fn expressive_section_zero_preserves_scope_events_and_unsupported_scenes() {
        let body = r#"let p = place(modal().sustain().metric(), at(330)); wait(1);"#;
        let regular = format!("section(\"last\", || {{ {body} }});");
        let neutral = format!("expressive_section(\"last\", 0, 0.0, || {{ {body} }});");
        let (a, _) = run_script_with_seed(&regular, 21);
        let (b, warnings) = run_script_with_seed(&neutral, 21);
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert!(warnings.lock().unwrap().is_empty());
    }

    #[test]
    fn expressive_section_weights_are_finite_nonnegative_and_saturate_at_full_application() {
        for value in [
            0.0,
            1e-30,
            0.5,
            1.0,
            f64::MAX,
            -1.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            let ctx = Arc::new(Mutex::new(ScriptContext::default()));
            let engine = ScriptHost::create_engine(ctx.clone());
            let mut scope = rhai::Scope::new();
            scope.push("weight", value);
            let _ = engine
                .eval_with_scope::<Dynamic>(
                    &mut scope,
                    "expressive_section(\"last\",weight,weight,|| {wait(1);});",
                )
                .unwrap();
            let ctx = ctx.lock().unwrap();
            let valid = value.is_finite() && value >= 0.0;
            assert_eq!(ctx.warnings.lock().unwrap().len(), usize::from(!valid));
            assert_eq!(
                ctx.research.expression_sections.len(),
                usize::from(valid && value != 0.0)
            );
            if let Some((expression, _)) = ctx.research.expression_sections.first() {
                assert_eq!(expression.arch, value.min(1.0));
                assert_eq!(expression.ritard, value.min(1.0));
            }
        }
    }

    #[test]
    fn expressive_section_validates_final_shapes_and_global_release() {
        for body in [
            "modal().sustain().metric()",
            "harmonic().sustain().seek_consonance().reattack_above(0)",
            "modal().entrained()",
            "modal().phonate_when_viable()",
            "modal().sustain().metric().cycles(1).rest(0.5)",
            "modal().sustain().metric().seek_consonance().reattack_above(0).follow_own_sequence(1)",
        ] {
            let script = format!(
                "expressive_section(\"last\", 1, 1, || {{ place({body}, at(330)); wait(2); }});"
            );
            let (scene, warnings) = run_script(&script);
            assert!(scene.research.expression.is_none(), "{body}");
            if body.contains("follow_own_sequence") {
                assert!(scene.events.iter().flat_map(|e| &e.actions).any(|a| {
                    matches!(a, Action::Spawn { spec, .. } if spec.control.pitch.research.follow_own_sequence == 1.0)
                }));
            }
            assert!(
                warnings
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|w| w.message.contains("expressive_section ignored"))
            );
        }
        for script in [
            "let p = place(modal().metric(),at(330)); expressive_section(\"last\",1,1,|| {wait(2);});",
            "expressive_section(\"last\",1,1,|| {place(flora(),random(100,800));wait(2);});",
            "expressive_section(\"last\",1,1,|| {wait(2);});place(modal(),at(330));wait(1);",
            "expressive_section(\"last\",1,1,|| {});",
            "expressive_section(\"last\",1,1,|| {wait(2);});wait(1);",
            "expressive_section(\"a\",1,0,|| {wait(1);});expressive_section(\"b\",1,0,|| {wait(1);});",
            "expressive_section(\"last\",1,1,|| {let p=place(modal(),at(330));wait(1);p.glide();wait(1);});",
        ] {
            let (scene, warnings) = run_script(script);
            assert!(scene.research.expression.is_none(), "{script}");
            assert!(!warnings.lock().unwrap().is_empty());
        }
        let (mut scene, warnings) = run_script(
            "let p=place(modal().metric(),at(330));section(\"first\",|| {wait(2);});expressive_section(\"last\",1,1,|| {wait(4);release(p);});",
        );
        assert!(warnings.lock().unwrap().is_empty());
        let e = scene.research.expression.unwrap();
        let tail = scene.end.duration_sec().unwrap() - 6.0;
        scene.prepare_expression(48000.0, 512);
        assert!(scene.research.expression.is_some());
        assert!((scene.end.duration_sec().unwrap() - (e.performance(6.0) + tail)).abs() < 1e-6);
        assert!(scene.end.duration_sec().unwrap() > 6.0 + tail);
    }

    #[test]
    fn expressive_section_same_hop_once_is_disabled_before_any_transform() {
        let (mut scene, _) = run_script(
            "expressive_section(\"last\",1,1,|| {place(modal(),at(330));wait(0.001);});",
        );
        assert!(scene.research.expression.is_some());
        let events = format!("{:?}", scene.events);
        scene.prepare_expression(48000.0, 512);
        // At score zero delivery is hop zero, positive release is the next hop.
        assert!(scene.research.expression.is_some());
        assert_ne!(format!("{:?}", scene.events), events);
        let (mut scene, _) = run_script(
            "wait(0.001);expressive_section(\"last\",1,1,|| {place(modal(),at(330));wait(0.001);});",
        );
        let events = format!("{:?}", scene.events);
        scene.prepare_expression(48000.0, 512);
        assert!(scene.research.expression.is_none());
        assert_eq!(format!("{:?}", scene.events), events);
    }

    #[test]
    fn expressive_section_maps_parallel_once_events_without_stealing_release_ownership() {
        let script = r#"
            let outer = place(sine().anchor(),at(220));
            wait(1);
            expressive_section("ending",1,1,|| {
                parallel([
                    || {place(modal().metric().respawn_random(),at(330));wait(2);},
                    || {wait(1);place(sine().anchor(),at(440));wait(3);}
                ]);
                release(outer);
            });
        "#;
        let (mut scene, warnings) = run_script(script);
        assert!(warnings.lock().unwrap().is_empty());
        let e = scene.research.expression.unwrap();
        assert_eq!((e.start, e.end), (1.0, 5.0));
        let before = scene.events.clone();
        scene.prepare_expression(48000.0, 512);
        assert!(scene.research.expression.is_some());
        for (old, new) in before.iter().zip(&scene.events) {
            assert_eq!(format!("{:?}", old.actions), format!("{:?}", new.actions));
            assert_eq!(old.order, new.order);
            if !old.actions.iter().any(|a| matches!(a, Action::Finish)) {
                assert_eq!(new.time, e.performance(old.time));
            }
        }
        let releases: Vec<_> = before
            .iter()
            .flat_map(|event| {
                event.actions.iter().filter_map(move |a| {
                    if let Action::ReleasePopulation { population_id, .. } = a {
                        Some((*population_id, event.time))
                    } else {
                        None
                    }
                })
            })
            .collect();
        assert!(releases.contains(&(1, 5.0)));
        assert!(releases.contains(&(2, 3.0)));
        assert!(releases.contains(&(3, 5.0)));
        let renamed = run_script(&script.replace("ending", "renamed")).0;
        assert_eq!(format!("{:?}", before), format!("{:?}", renamed.events));
    }

    #[test]
    fn expressive_section_respawn_keeps_global_weights_with_a_fresh_clock() {
        use crate::life::phonation_engine::PhonationClock;
        let (scene, warnings) = run_script_with_seed(
            "expressive_section(\"last\",0.5,1,|| {place(sine().metric().respawn_random().respawn_background_death_rate(10000),at(220));wait(2);});",
            21,
        );
        assert!(warnings.lock().unwrap().is_empty());
        let expression = scene.research.expression.unwrap();
        let mut community = Community::new(Timebase {
            fs: 48000.0,
            hop: 512,
        });
        community.research.expression = Some(expression);
        community.set_seed(scene.seed);
        let landscape = Landscape::default();
        for action in scene.events.iter().flat_map(|e| &e.actions) {
            if matches!(
                action,
                Action::Spawn { .. } | Action::SetRespawnPolicy { .. }
            ) {
                community.apply_action(action.clone(), &landscape);
            }
        }
        let parent = community.voices[0].id();
        let PhonationClock::Coupling(clock) = &mut community.voices[0].phonation_engine.clock
        else {
            panic!()
        };
        clock.research.expression = Some(expression);
        clock.gather_rhythm(
            48000.0,
            0,
            512,
            &crate::core::meter::MeterState::default(),
            &mut Vec::new(),
        );
        assert!(clock.expression_gate_tick(0.0, 48000.0).is_some());
        community.advance(512, 0, 512.0 / 48000.0, &landscape);
        community.cleanup_dead(0, 512.0 / 48000.0, false, &landscape);
        let children: Vec<_> = community
            .voices
            .iter()
            .filter(|v| v.id() != parent)
            .collect();
        assert!(!children.is_empty());
        for child in children {
            let PhonationClock::Coupling(clock) = &child.phonation_engine.clock else {
                panic!()
            };
            assert!(clock.research.expression.is_none());
            assert!(clock.expression_gate_tick(0.0, 48000.0).is_none());
        }
        assert_eq!(community.research.expression, Some(expression));
    }

    #[test]
    fn listener_profile_resolves_final_forms_and_explicit_zero_into_voices() {
        let base = r#"sine().sustain().metric().seek_consonance()"#;
        for (tail, expected) in [
            (".reattack_above(0)", (0.05, 1.0, 0.00076066292)),
            (
                ".reattack_above(0).follow_own_sequence(0).phrase_boundary(0).melodic_continuity(0)",
                (0.0, 0.0, 0.0),
            ),
            (
                ".reattack_above(0).follow_own_sequence(0.2).phrase_boundary(0.4).melodic_continuity(0.7)",
                (0.2, 0.4, 0.7),
            ),
            (".reattack_above(50)", (0.0, 1.0, 0.0)),
            (".glide()", (0.0, 0.0, 0.0)),
        ] {
            let (scenario, warnings) = run_script_with_seed(
                &format!("listener_profile(\"tonal\"); place({base}{tail}, at(220)); wait(1);"),
                21,
            );
            let warnings = warnings.lock().unwrap();
            assert!(warnings.is_empty(), "{tail}: {warnings:?}");
            let mut community = Community::new(Timebase {
                fs: 48000.0,
                hop: 512,
            });
            let landscape = Landscape::default();
            for (_, action) in action_times(&scenario) {
                if matches!(action, Action::Spawn { .. }) {
                    community.apply_action(action.clone(), &landscape);
                }
            }
            let voice = &community.voices[0];
            let control = &voice.effective_control;
            assert_eq!(
                (
                    control.pitch.research.follow_own_sequence,
                    control.phonation.research.phrase_boundary,
                    control.pitch.research.melodic_continuity
                ),
                expected
            );
            assert_eq!(voice.pitch_ctl.research.melodic.is_some(), expected.2 > 0.0);
            assert_eq!(control.pitch.research.follow_tonal_context, 0.0);
            if let Some(me) = &voice.pitch_ctl.research.melodic {
                let mut observed = me.clone();
                for pitch in [96., 96., 98., 96.] {
                    observed.prefix.push(pitch);
                }
                assert_eq!(observed.predict(0).unwrap().weight, expected.2);
            }
            assert_eq!(
                voice.pitch_ctl.research.own_sequence.is_some(),
                expected.0 > 0.0
            );
            assert_eq!(
                voice.phonation_engine.research.phrase_boundary.is_some(),
                expected.1 > 0.0
            );
        }
        let (scene, warnings) = run_script(
            r#"listener_profile("tonal");
            place(modal().sustain().entrained().seek_consonance().gate_snap(),at(220));"#,
        );
        assert!(warnings.lock().unwrap().is_empty());
        for (_, action) in action_times(&scene) {
            if let Action::Spawn { spec, .. } = action {
                assert_eq!(spec.control.pitch.research.follow_own_sequence, 0.05);
                assert_eq!(
                    spec.control.pitch.research.melodic_continuity,
                    0.00076066292
                );
                assert_eq!(spec.control.phonation.research.phrase_boundary, 0.0);
            }
        }
        // Cloned builders retain explicit zero regardless of method order.
        let spec = first_spawn_spec_for_script(
            "listener_profile(\"tonal\"); let p=sine().follow_own_sequence(0).phrase_boundary(0).melodic_continuity(0); place(p.sustain().entrained().seek_consonance().gate_snap(),at(220));",
        );
        assert_eq!(spec.control.pitch.research.follow_own_sequence, 0.0);
        assert_eq!(spec.control.pitch.research.melodic_continuity, 0.0);
        assert_eq!(spec.control.phonation.research.phrase_boundary, 0.0);
    }

    #[test]
    fn listener_profile_unsupported_is_silent_but_explicit_warnings_remain() {
        for body in ["sine()", "modal()", "sine().sustain().metric()"] {
            let (scenario, warnings) = run_script(&format!(
                "listener_profile(\"tonal\"); place({body},at(220)); wait(1);"
            ));
            assert!(warnings.lock().unwrap().is_empty());
            for (_, action) in action_times(&scenario) {
                if let Action::Spawn { spec, .. } = action {
                    assert_eq!(spec.control.pitch.research.follow_own_sequence, 0.0);
                    assert_eq!(spec.control.pitch.research.melodic_continuity, 0.0);
                    assert_eq!(spec.control.phonation.research.phrase_boundary, 0.0);
                }
            }
        }
        let (_, warnings) = run_script(
            r#"listener_profile("tonal");
            place(modal().follow_own_sequence(1).phrase_boundary(1).melodic_continuity(1),at(220));"#,
        );
        assert_eq!(warnings.lock().unwrap().len(), 3);
    }

    #[test]
    fn listener_profile_sensory_and_omission_keep_scenario_identical() {
        let body = r#"seed(21); section("end", || {
            place(sine().sustain().metric().seek_consonance().gate_snap(),at(220)); wait(2);
        });"#;
        let (implicit, _) = run_script(body);
        let (explicit, _) = run_script(&format!("listener_profile(\"sensory\"); {body}"));
        assert_eq!(format!("{implicit:?}"), format!("{explicit:?}"));
        assert!(implicit.research.expression.is_none());
    }

    #[test]
    fn listener_profile_section_uses_existing_expression_support_and_explicit_override() {
        let body = r#"section("first", || { place(sine().metric(),at(220)); wait(2); });
            section("last", || { place(sine().metric(),at(330)); wait(4); });"#;
        let (mut scenario, warnings) = run_script(&format!("listener_profile(\"tonal\"); {body}"));
        assert!(warnings.lock().unwrap().is_empty());
        let e = scenario.research.expression.unwrap();
        assert_eq!((e.start, e.end, e.arch, e.ritard), (2.0, 6.0, 1.0, 1.0));
        assert!(e.from_profile);
        scenario.prepare_expression(48000.0, 512);
        assert!(scenario.research.expression.is_some());
        assert!(scenario.end.duration_sec().unwrap() > 6.0);
        for script in [
            "place(sine().metric(),at(220)); wait(2);",
            "section(\"end\", || {place(sine().sustain().metric(),at(220)); wait(2);});",
            "section(\"end\", || {place(flora(),random(220,880)); wait(2);});",
            "section(\"end\", || {place(sine().metric(),at(220)); wait(2);}); wait(1);",
            "section(\"end\", || {expressive_section(\"zero\",0,0,|| {place(sine().metric(),at(220)); wait(2);});});",
        ] {
            let (scenario, warnings) =
                run_script(&format!("listener_profile(\"tonal\"); {script}"));
            assert!(scenario.research.expression.is_none(), "{script}");
            assert!(warnings.lock().unwrap().is_empty(), "{script}");
        }
        let (scenario, _) = run_script(
            r#"listener_profile("tonal"); expressive_section("end",0.2,0.3,|| {
            place(sine().metric(),at(220)); wait(2);
        });"#,
        );
        let e = scenario.research.expression.unwrap();
        assert_eq!((e.arch, e.ritard, e.from_profile), (0.2, 0.3, false));
        let (scenario, warnings) = run_script(
            r#"listener_profile("tonal"); play(|| {
            section("end", || { place(sine().metric(),at(220)); wait(2); });
        });"#,
        );
        assert!(warnings.lock().unwrap().is_empty());
        assert!(scenario.research.expression.unwrap().from_profile);
    }

    #[test]
    fn listener_profile_rejects_unknown_and_late_selection() {
        for script in [
            "listener_profile(\"unknown\");",
            "wait(1); listener_profile(\"tonal\");",
            "section(\"x\", || {}); listener_profile(\"tonal\");",
            "place(sine(),at(220)); listener_profile(\"tonal\");",
            "section(\"x\", || { listener_profile(\"tonal\"); });",
        ] {
            assert!(run_script_err(script).message.contains("listener_profile"));
        }
    }

    #[test]
    fn support_preferences_are_signed_cursor_events_and_novelty_is_nonnegative() {
        let scenario = run_script("wait(0.25); set_support_focus_preference(-2); set_support_conflict_preference(1.5); wait(0.5); set_related_novelty_preference(3);").0;
        let actual: Vec<_> = action_times(&scenario)
            .into_iter()
            .filter_map(|(time, action)| {
                if let Action::SetSupportPreference { axis, value } = action {
                    Some((time, *axis, *value))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(actual, vec![(0.25, 0, -2.), (0.25, 1, 1.5), (0.75, 2, 3.)]);
        let mut pop = Community::new(Timebase {
            fs: 48000.,
            hop: 512,
        });
        let landscape = Landscape::new(crate::core::log2space::Log2Space::new(55., 880., 24));
        for (axis, value) in [
            (0, -5.),
            (1, f64::MAX),
            (2, 1.),
            (2, -1.),
            (0, f64::NAN),
            (1, f64::INFINITY),
        ] {
            pop.apply_action(Action::SetSupportPreference { axis, value }, &landscape);
        }
        assert_eq!(
            pop.take_pending_update()
                .unwrap()
                .research
                .support_preference,
            [Some(-5.), Some(f64::MAX), Some(1.)]
        );
    }

    #[test]
    fn harmonic_relations_weights_are_cursor_events_and_reject_invalid_updates() {
        let scenario = run_script(
            "wait(0.25); follow_harmonic_relations(1); wait(0.5); follow_harmonic_relations(0.5); follow_harmonic_relations(0);",
        ).0;
        let actual: Vec<_> = action_times(&scenario)
            .into_iter()
            .filter_map(|(time, action)| match action {
                Action::FollowHarmonicRelations { weight } => Some((time, *weight)),
                _ => None,
            })
            .collect();
        assert_eq!(actual, [(0.25, 1.), (0.75, 0.5), (0.75, 0.)]);

        let mut pop = Community::new(Timebase {
            fs: 48000.,
            hop: 512,
        });
        let landscape = Landscape::default();
        assert_eq!(landscape.harmonic.research.relations_weight, 0.);
        assert!(pop.take_pending_update().is_none());
        pop.apply_action(Action::FollowHarmonicRelations { weight: 0.5 }, &landscape);
        pop.apply_action(
            Action::SetSupportPreference { axis: 0, value: 2. },
            &landscape,
        );
        for weight in [-1.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            pop.apply_action(Action::FollowHarmonicRelations { weight }, &landscape);
        }
        let update = pop.take_pending_update().unwrap();
        assert_eq!(update.research.harmonic_relations_weight, Some(0.5));
        assert_eq!(update.research.support_preference[0], Some(2.));
        for weight in [-1., 0., 1.] {
            pop.apply_action(Action::FollowHarmonicRelations { weight }, &landscape);
            assert_eq!(
                pop.take_pending_update()
                    .unwrap()
                    .research
                    .harmonic_relations_weight,
                Some(weight)
            );
        }
        pop.apply_action(
            Action::FollowHarmonicRelations { weight: f64::MAX },
            &landscape,
        );
        assert!(pop.take_pending_update().is_none());
    }

    #[test]
    fn harmonic_continuation_is_an_independent_signed_cursor_event() {
        let scenario = run_script("wait(0.25); follow_harmonic_relations(-1); follow_harmonic_continuation(1); wait(0.5); follow_harmonic_continuation(-0.5);").0;
        let values: Vec<_> = action_times(&scenario)
            .into_iter()
            .filter_map(|(t, a)| match a {
                Action::FollowHarmonicContinuation { weight } => Some((t, *weight)),
                _ => None,
            })
            .collect();
        assert_eq!(values, [(0.25, 1.), (0.75, -0.5)]);
        let mut pop = Community::new(Timebase {
            fs: 48000.,
            hop: 512,
        });
        let landscape = Landscape::default();
        for weight in [-1., 0., 1.] {
            pop.apply_action(Action::FollowHarmonicContinuation { weight }, &landscape);
            let update = pop.take_pending_update().unwrap();
            assert_eq!(update.research.harmonic_continuation_weight, Some(weight));
            assert_eq!(update.research.harmonic_relations_weight, None);
        }
        for weight in [-1.01, 1.01, f64::NAN, f64::INFINITY] {
            pop.apply_action(Action::FollowHarmonicContinuation { weight }, &landscape);
            assert!(pop.take_pending_update().is_none());
        }
    }

    #[test]
    fn tail_roughness_aversion_initial_live_validation_and_once_warning() {
        for (value, expected, invalid) in [
            (0., 0., false),
            (0.5, 0.5, false),
            (1., 1., false),
            (-1., 0., true),
            (2., 1., true),
            (f64::NAN, 0., true),
            (f64::INFINITY, 1., true),
            (f64::NEG_INFINITY, 0., true),
        ] {
            let ctx = Arc::new(Mutex::new(ScriptContext::with_seed(21)));
            let mut engine = ScriptHost::create_engine(ctx.clone());
            engine.register_fn("test_weight", move || value);
            let mut scope = rhai::Scope::new();
            let _ = engine.eval_with_scope::<Dynamic>(&mut scope,
                "let p=create(sine().leave_self_out(true).tail_roughness_aversion(test_weight()),1); flush();").unwrap();
            {
                let state = ctx.lock().unwrap();
                assert_eq!(
                    state.populations[&1]
                        .spec
                        .control
                        .pitch
                        .research
                        .tail_roughness_aversion,
                    expected
                );
                assert_eq!(
                    state
                        .warnings
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|w| w.message.contains("expects a finite weight"))
                        .count(),
                    usize::from(invalid)
                );
            }
            let _ = engine
                .eval_with_scope::<Dynamic>(
                    &mut scope,
                    "p.tail_roughness_aversion(test_weight()); flush();",
                )
                .unwrap();
            let state = ctx.lock().unwrap();
            let patch = state
                .scenario
                .events
                .iter()
                .flat_map(|e| &e.actions)
                .find_map(|a| match a {
                    Action::UpdatePopulation { patch, .. } => Some(patch),
                    _ => None,
                })
                .unwrap();
            assert_eq!(patch.tail_roughness_aversion, Some(expected));
            let mut control = crate::scenario::control::PitchControl::default();
            control.apply_update(patch);
            assert_eq!(control.research.tail_roughness_aversion, expected);
            assert_eq!(
                state
                    .warnings
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|w| w.message.contains("expects a finite weight"))
                    .count(),
                2 * usize::from(invalid)
            );
        }
        for initial in [
            "tail_roughness_aversion(1)",
            "leave_self_out(true).tail_roughness_aversion(1)",
            "tail_roughness_aversion(1).leave_self_out(true)",
        ] {
            let (_, warnings) = run_script(&format!(
                "let p=create(sine().{initial},1); p.leave_self_out(false); flush(); p.tail_roughness_aversion(0.5); flush(); p.leave_self_out(true); flush(); p.leave_self_out(false); flush();"
            ));
            let warnings = warnings.lock().unwrap();
            let count: u64 = warnings
                .iter()
                .filter(|w| {
                    w.message
                        .contains("has no effect with leave_self_out(false)")
                })
                .map(|w| w.count)
                .sum();
            assert_eq!(count, 1, "{initial}");
        }
        for initial in [
            "",
            ".tail_roughness_aversion(0)",
            ".tail_roughness_aversion(1).leave_self_out(true)",
        ] {
            let (_, warnings) = run_script(&format!("create(sine(){initial},1);"));
            assert!(
                !warnings
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|w| w.message.contains("tail_roughness_aversion"))
            );
        }
    }

    #[test]
    fn felt_generation_is_initial_only_validated_and_inherited_by_templates() {
        for chain in ["metric().syncopate(2)", "syncopate(2).metric()"] {
            let s = first_spawn_spec_for_script(&format!(
                "let t=harmonic().{chain}; place(t,at(220)); place(t,at(330)); wait(1);"
            ));
            assert_eq!(s.control.phonation.research.syncopate, 2.0);
        }
        for chain in [
            "entrained().syncopate(1)",
            "metric().microtiming(0.1).syncopate(1)",
        ] {
            let (s, warnings) = run_script(&format!("place(harmonic().{chain},at(220)); wait(1);"));
            assert!(!warnings.lock().unwrap().is_empty());
            for a in s.events.iter().flat_map(|e| &e.actions) {
                if let Action::Spawn { spec, .. } = a {
                    assert_eq!(spec.control.phonation.research.syncopate, 0.0);
                }
            }
        }
        let s = first_spawn_spec_for_script(
            "place(harmonic().metric().syncopate(-1),at(220)); wait(1);",
        );
        assert_eq!(s.control.phonation.research.syncopate, 0.0);
        assert!(
            run_script_err("let p=place(harmonic().metric(),at(220)); p.syncopate(1);")
                .to_string()
                .contains("syncopate")
        );
    }

    #[test]
    fn felt_observation_header_reserves_endless_and_is_ignored_for_finite_scenes() {
        let (s, warnings) = run_script(
            "observe_felt_beat(); place(harmonic().metric().syncopate(1),at(220)); wait(1);",
        );
        assert!(!s.research.observe_felt_beat);
        assert!(
            warnings
                .lock()
                .unwrap()
                .iter()
                .any(|w| w.kind == "finite_felt_observation")
        );
        assert!(
            run_script_err("endless(); wait(1); observe_felt_beat();")
                .to_string()
                .contains("observe_felt_beat")
        );
        let err =
            run_script_err("endless(); place(harmonic().metric().syncopate(1),at(220)); wait(1);");
        assert!(
            err.to_string().contains("declare observe_felt_beat"),
            "{err}"
        );
        let (s, _) = run_script(
            "endless(); observe_felt_beat(); place(harmonic().metric().syncopate(1),at(220)); wait(1);",
        );
        assert!(s.research.observe_felt_beat);
    }

    #[test]
    fn isolated_words_are_callable_in_the_research_engine() {
        for &(name, source) in ISOLATED_CALLS {
            let engine = ScriptHost::create_engine(Arc::new(Mutex::new(ScriptContext::default())));
            assert!(engine.eval::<Dynamic>(source).is_ok(), "{name}: {source}");
        }
    }
}
