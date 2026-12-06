use super::*;

pub(super) fn register_timeline(engine: &mut Engine, ctx: &Arc<Mutex<ScriptContext>>) {
    let ctx_for_tonal_observation = ctx.clone();
    engine.register_fn(
        "observe_tonal_context",
        move |call: NativeCallContext| -> Result<(), Box<EvalAltResult>> {
            let mut ctx = ctx_for_tonal_observation
                .lock()
                .expect("lock script context");
            ctx.check_header("observe_tonal_context", call.call_position())?;
            ctx.scenario.research.observe_tonal_context = true;
            ctx.research.tonal_observation_position = Some(call.call_position());
            Ok(())
        },
    );

    let ctx_for_harmonic_observation = ctx.clone();
    engine.register_fn(
        "observe_harmonic_relations",
        move |call: NativeCallContext, max_sources: INT| -> Result<(), Box<EvalAltResult>> {
            let mut ctx = ctx_for_harmonic_observation.lock().expect("lock script context");
            let position = call.call_position();
            ctx.check_header("observe_harmonic_relations", position)?;
            if max_sources <= 0 || max_sources as u64 > crate::temporal_cognition::harmonic_relations::UMAX as u64 {
                return Err(EvalAltResult::ErrorRuntime(
                    "observe_harmonic_relations requires a positive source bound no larger than the structural-record capacity (38400)".into(), position).into());
            }
            ctx.scenario.research.harmonic_relation_sources = Some(max_sources as usize);
            ctx.research.harmonic_observation_position = Some(position);
            Ok(())
        },
    );

    let ctx_for_profile = ctx.clone();
    engine.register_fn(
        "listener_profile",
        move |call: NativeCallContext, name: &str| -> Result<(), Box<EvalAltResult>> {
            let mut ctx = ctx_for_profile.lock().expect("lock script context");
            let position = call.call_position();
            if ctx.cursor != 0.0
                || ctx.emitted_any_event
                || !ctx.scenario.scene_markers.is_empty()
                || !ctx.scopes.is_empty()
            {
                return Err(Box::new(EvalAltResult::ErrorRuntime(
                    "listener_profile must precede scene actions and scopes".into(),
                    position,
                )));
            }
            ctx.research.listener_profile = parse_enum(
                "listener_profile",
                name,
                position,
                &[("sensory", "sensory"), ("tonal", "tonal")],
            )?;
            Ok(())
        },
    );

    let ctx_for_expression = ctx.clone();
    engine.register_fn(
        "expressive_section",
        move |call_ctx: NativeCallContext,
              name: &str,
              arch: Dynamic,
              ritard: Dynamic,
              callback: FnPtr| {
            let start = {
                let mut ctx = ctx_for_expression.lock().expect("lock script context");
                ctx.research.explicit_expression = true;
                ctx.push_scene_marker(name, call_ctx.call_position());
                ctx.push_scope();
                ctx.cursor
            };
            let result = callback.call_within_context::<Dynamic>(&call_ctx, ());
            let mut ctx = ctx_for_expression.lock().expect("lock script context");
            ctx.pop_scope(call_ctx.call_position());
            ctx.check_emission()?;
            let weight = |value: Dynamic| {
                value
                    .as_float()
                    .ok()
                    .or_else(|| value.as_int().ok().map(|n| n as f64))
            };
            let weights = weight(arch).zip(weight(ritard));
            let position = call_ctx.call_position();
            if let Some((arch, ritard)) =
                weights.filter(|(a, r)| a.is_finite() && r.is_finite() && *a >= 0.0 && *r >= 0.0)
            {
                if (arch != 0.0 || ritard != 0.0) && ctx.scenario.end == ScenarioEnd::Open {
                    ctx.warn(
                        "expression_open",
                        "expressive_section ignored: requires a finite final section".into(),
                        position,
                    );
                } else if arch != 0.0 || ritard != 0.0 {
                    let end = ctx.cursor;
                    ctx.research.expression_sections.push((
                        crate::scenario::expression::Expression {
                            start,
                            end,
                            from_profile: false,
                            arch: arch.min(1.0),
                            ritard: ritard.min(1.0),
                            position: (
                                position.line().unwrap_or(0),
                                position.position().unwrap_or(0),
                            ),
                        },
                        position,
                    ));
                }
            } else {
                ctx.warn(
                    "expression_weights",
                    "expressive_section ignored: weights must be finite and nonnegative".into(),
                    position,
                );
            }
            result.map(|_| ())
        },
    );
}

pub(super) fn register_director(engine: &mut Engine, ctx: &Arc<Mutex<ScriptContext>>) {
    let ctx_for_pitch_set = ctx.clone();
    let pitch_set_operation = move |call: NativeCallContext, value: f64| {
        let mut ctx = ctx_for_pitch_set.lock().expect("lock script context");
        let position = call.call_position();
        if ctx.cursor != 0.0
            || ctx.emitted_any_event
            || !ctx.scenario.scene_markers.is_empty()
            || !ctx.scopes.is_empty()
        {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "remember_pitch_set must precede scene actions and scopes".into(),
                position,
            )));
        }
        if !value.is_finite() || value < 0. {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "remember_pitch_set requires a finite nonnegative weight".into(),
                position,
            )));
        }
        ctx.scenario.research.remember_pitch_set = value;
        ctx.scenario.research.pitch_set_position = position.line().zip(position.position());
        Ok::<_, Box<EvalAltResult>>(())
    };
    engine.register_fn("remember_pitch_set", pitch_set_operation.clone());
    engine.register_fn(
        "remember_pitch_set",
        move |call: NativeCallContext, value: INT| pitch_set_operation(call, value as f64),
    );
    {
        for (continuation, name) in ["follow_harmonic_relations", "follow_harmonic_continuation"]
            .into_iter()
            .enumerate()
        {
            let ctx_harmonic = ctx.clone();
            let operation = move |call: NativeCallContext,
                                  weight: FLOAT|
                  -> Result<(), Box<EvalAltResult>> {
                let mut ctx = ctx_harmonic.lock().expect("lock script context");
                let position = call.call_position();
                if ctx.scenario.end == ScenarioEnd::Open
                    && weight.is_finite()
                    && weight != 0.
                    && (-1. ..=1.).contains(&weight)
                    && ctx.scenario.research.harmonic_relation_sources.is_none()
                {
                    return Err(EvalAltResult::ErrorRuntime(
                        "declare observe_harmonic_relations(max_sources) before time advances to use a nonzero harmonic relation or continuation weight in an endless scenario".into(), position).into());
                }
                let action = if continuation == 0 {
                    Action::FollowHarmonicRelations { weight }
                } else {
                    Action::FollowHarmonicContinuation { weight }
                };
                let cursor = ctx.cursor;
                ctx.push_event(cursor, vec![action], position);
                ctx.check_emission()
            };
            engine.register_fn(name, operation.clone());
            engine.register_fn(name, move |call: NativeCallContext, weight: INT| {
                operation(call, weight as FLOAT)
            });
        }

        for (axis, name) in [
            "set_support_focus_preference",
            "set_support_conflict_preference",
            "set_related_novelty_preference",
        ]
        .into_iter()
        .enumerate()
        {
            let ctx_support = ctx.clone();
            let operation =
                move |call: NativeCallContext, value: FLOAT| -> Result<(), Box<EvalAltResult>> {
                    let mut ctx = ctx_support.lock().expect("lock script context");
                    let cursor = ctx.cursor;
                    ctx.push_event(
                        cursor,
                        vec![Action::SetSupportPreference { axis, value }],
                        call.call_position(),
                    );
                    ctx.check_emission()
                };
            engine.register_fn(name, operation.clone());
            engine.register_fn(name, move |call: NativeCallContext, value: INT| {
                operation(call, value as FLOAT)
            });
        }
    }
}
