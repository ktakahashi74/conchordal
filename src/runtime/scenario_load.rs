use super::*;

#[cfg(feature = "native")]
#[inline]
pub(super) fn cmp_time_order(
    a_time: f64,
    a_order: u64,
    b_time: f64,
    b_order: u64,
) -> std::cmp::Ordering {
    a_time
        .partial_cmp(&b_time)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| a_order.cmp(&b_order))
}

#[cfg(feature = "native")]
pub(super) fn validate_scenario_script_extension(script_path: &Path) -> Result<(), String> {
    let ext = script_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "rhai" {
        return Err(format!(
            "Scenario must be a .rhai script: {}",
            script_path.display()
        ));
    }
    Ok(())
}

#[cfg(feature = "native")]
pub fn compile_scenario_from_script(
    script_path: &Path,
    seed: Option<u64>,
) -> Result<Scenario, String> {
    crate::life::modal::register_modal();
    validate_scenario_script_extension(script_path)?;
    let path_str = script_path.to_string_lossy();
    let scenario = ScriptHost::load_script(&path_str, seed).map_err(|error| error.to_string())?;
    validate_scenario(&scenario)?;
    Ok(scenario)
}

pub(crate) fn validate_scenario(scenario: &Scenario) -> Result<(), String> {
    if !super::temporal_ports::TemporalConfig::supports_observe()
        && scenario.temporal_mode == crate::scenario::TemporalMode::Observe
    {
        return Err("temporal_mode observe requires the research feature".into());
    }
    if scenario.events.is_empty() {
        return Err("Scenario has no events".to_string());
    }

    let mut has_finish = false;
    for event in &scenario.events {
        for action in &event.actions {
            match action {
                Action::Finish => {
                    has_finish = true;
                }
                Action::PlaceFlora { .. }
                | Action::UpdateFlora { .. }
                | Action::ReleaseFlora { .. }
                | Action::PlaceRain { .. }
                | Action::UpdateRain { .. }
                | Action::ReleaseRain { .. }
                | Action::Spawn { .. }
                | Action::UpdatePopulation { .. }
                | Action::ReleasePopulation { .. }
                | Action::SetRespawnPolicy { .. }
                | Action::SetPopulationCrowdingTarget { .. } => {}
                Action::UpdateLandscape { .. }
                | Action::SetGlobalCoupling { .. }
                | Action::SetRoughnessAversion { .. }
                | Action::SetHarmonicityPreference { .. } => {}
                #[cfg(feature = "research")]
                Action::FollowHarmonicRelations { .. }
                | Action::FollowHarmonicContinuation { .. }
                | Action::SetSupportPreference { .. } => {}
            }
        }
    }

    match scenario.end {
        crate::scenario::ScenarioEnd::Open => {
            if has_finish {
                return Err("Open scenario must not contain a Finish action".into());
            }
        }
        crate::scenario::ScenarioEnd::Finite { duration_sec } => {
            if !has_finish {
                return Err("Scenario has no Finish action".into());
            }
            if duration_sec <= 0.0 {
                return Err("Scenario duration_sec must be > 0".into());
            }
            if let Some(max_time) = scenario
                .events
                .iter()
                .map(|ev| ev.time)
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                && duration_sec + f64::EPSILON < max_time
            {
                return Err("Scenario duration_sec is before last event".into());
            }
        }
    }

    let mut prev_order = None;
    for event in &scenario.events {
        let order = event.order;
        if let Some(prev) = prev_order
            && order <= prev
        {
            return Err("Event order is not strictly increasing".to_string());
        }
        prev_order = Some(order);
    }

    Ok(())
}

#[derive(Debug)]
pub(super) struct ResolvedRoom {
    pub(super) output_gain: f32,
    pub(super) diagnostic: String,
}

pub(super) fn check_site_host(scenario: &Scenario) -> Result<(), step::ScriptDiagnostics> {
    if let Some(site) = scenario.sites.first() {
        return Err(step::ScriptDiagnostics {
            message: "site requires finite offline rendering with conchordal-render".into(),
            line: site.position.line(),
            column: site.position.position(),
        });
    }
    Ok(())
}

/// Apply the whole-score declaration before choosing a device layout or preparing a pool.
pub(super) fn resolve_effective_room(
    config: &mut AppConfig,
    scenario: &Scenario,
    label: &str,
) -> Result<ResolvedRoom, step::ScriptDiagnostics> {
    use crate::config::{RoomConfig, RoomMode};
    let diagnostic = |message: &str, position: Option<(usize, usize)>| {
        let at = position
            .map(|(l, c)| format!(":{l}:{c}"))
            .unwrap_or_default();
        step::ScriptDiagnostics {
            message: format!("{label}{at}: {message}"),
            line: position.map(|p| p.0),
            column: position.map(|p| p.1),
        }
    };
    if let Some(first) = scenario.sites.first() {
        for (i, site) in scenario.sites.iter().enumerate() {
            site.check(&scenario.sites[..i]).map_err(|msg| {
                diagnostic(msg, site.position.line().zip(site.position.position()))
            })?;
        }
        #[cfg(feature = "research")]
        for action in scenario.events.iter().flat_map(|e| &e.actions) {
            let name = match action {
                Action::FollowHarmonicRelations { weight } if *weight != 0. => {
                    "follow_harmonic_relations"
                }
                Action::FollowHarmonicContinuation { weight } if *weight != 0. => {
                    "follow_harmonic_continuation"
                }
                Action::UpdateLandscape { update }
                    if update
                        .research
                        .harmonic_relations_weight
                        .is_some_and(|w| w != 0.) =>
                {
                    "follow_harmonic_relations"
                }
                Action::UpdateLandscape { update }
                    if update
                        .research
                        .harmonic_continuation_weight
                        .is_some_and(|w| w != 0.) =>
                {
                    "follow_harmonic_continuation"
                }
                _ => continue,
            };
            return Err(diagnostic(
                &format!("site cannot be combined with nonzero {name}"),
                first.position.line().zip(first.position.position()),
            ));
        }
        if scenario.end == crate::scenario::ScenarioEnd::Open {
            return Err(diagnostic(
                "site requires a finite score",
                first.position.line().zip(first.position.position()),
            ));
        }
    }
    let mode = scenario.room.unwrap_or_else(|| config.room_mode());
    let source = if scenario.room.is_some() {
        "script"
    } else if config.room.is_some() {
        "TOML"
    } else {
        "default"
    };
    let strategy = config.room.and_then(|room| room.self_return);
    if scenario.room.is_none() && mode == RoomMode::Off && strategy.is_some() {
        return Err(diagnostic(
            "room.self_return requires an enabled room.mode",
            None,
        ));
    }
    if mode == RoomMode::Both && scenario.end == crate::scenario::ScenarioEnd::Open {
        return Err(diagnostic(
            "strict room needs a pre-scannable score to bound Voice, Flora and Rain generations",
            None,
        ));
    }
    if scenario.room.is_some() {
        config.room = Some(RoomConfig {
            mode,
            kind: scenario
                .room_kind
                .or_else(|| config.room.and_then(|room| room.kind)),
            self_return: strategy.filter(|_| mode == RoomMode::Both),
        });
    }
    let gain = config.output_gain(scenario.output_gain_db, !scenario.sites.is_empty());
    if !gain.is_finite() || gain <= 0.0 {
        return Err(diagnostic(
            "output_gain + audio.output_gain_db must yield a finite, positive f32 amplitude gain",
            scenario.output_gain_position,
        ));
    }
    let strategy = match (mode, strategy) {
        (RoomMode::Both, Some(_)) => "strict (TOML)",
        (RoomMode::Both, None) => "strict (default)",
        (_, Some(_)) => "inactive (TOML strict)",
        (_, None) => "inactive",
    };
    let diagnostic = format!(
        "room: {} ({source}), self_return: {strategy}, output gain: {gain}, kind: {}",
        mode.as_str(),
        config.room_kind().as_str()
    );
    #[cfg(feature = "native")]
    eprintln!("{diagnostic}");
    Ok(ResolvedRoom {
        output_gain: gain,
        diagnostic,
    })
}

#[cfg(feature = "native")]
pub fn run_compile_only(args: crate::cli::Args) -> Result<(), String> {
    let path = Path::new(&args.scenario_path);
    crate::life::modal::register_modal();
    validate_scenario_script_extension(path)?;
    let mut config =
        AppConfig::load_for_compile(args.config.as_deref()).map_err(|err| format!("{err:#}"))?;
    let stop = AtomicBool::new(false);
    let (scenario, session, warnings) = ScriptHost::load_incremental(
        &path.to_string_lossy(),
        args.seed,
        args.duration,
        &stop,
        &args.end_request,
    )
    .map_err(|error| error.to_string())?;
    resolve_effective_room(&mut config, &scenario, &path.to_string_lossy())
        .map_err(|e| e.message)?;
    config.validate_runtime().map_err(|e| format!("{e:#}"))?;
    if let Some(session) = session {
        if args.duration.is_none() {
            return Err("compile-only of an endless scenario requires --duration".into());
        }
        let tb = crate::core::timebase::Timebase {
            fs: config.audio.sample_rate as f32,
            hop: config.analysis.hop_size,
        };
        let (mut events, mut actions, mut markers) = (0, 0, 0);
        let result = session.drain(tb, &args.end_request, |item| match item {
            crate::scripting::score::ScoreItem::Event(event) => {
                events += 1;
                actions += event.actions.len();
                eprint!("event t={:.3} order={}", event.time, event.order);
                for action in event.actions {
                    eprint!(" | {action}");
                }
                eprintln!();
            }
            crate::scripting::score::ScoreItem::Marker(marker) => {
                markers += 1;
                eprintln!(
                    "scene t={:.3} order={} name={}",
                    marker.time, marker.order, marker.name
                );
            }
        });
        let status = session.stream.status();
        eprintln!(
            "end: open (evaluated through t={:.9})",
            status.evaluated_through
        );
        for warning in &status.warnings {
            eprintln!(
                "{}:{:?}: warning: {} ({} occurrences)",
                path.display(),
                warning.position,
                warning.message,
                warning.count
            );
        }
        result?;
        eprintln!("Warnings: {}", status.warnings.len());
        eprintln!(
            "OK compile-only: {} (events={events}, actions={actions}, markers={markers})",
            path.display()
        );
        return Ok(());
    }
    validate_scenario(&scenario)?;
    if let Err(diagnostic) = check_site_host(&scenario) {
        eprintln!(
            "{}:{}:{}: {}",
            path.display(),
            diagnostic.line.unwrap_or(0),
            diagnostic.column.unwrap_or(0),
            diagnostic.message
        );
    }
    match scenario.end {
        crate::scenario::ScenarioEnd::Open => eprintln!("end: open"),
        crate::scenario::ScenarioEnd::Finite { duration_sec } => {
            eprintln!("end: {duration_sec:.3}s")
        }
    }
    let mut markers = scenario.scene_markers.clone();
    markers.sort_by(|a, b| cmp_time_order(a.time, a.order, b.time, b.order));
    for marker in &markers {
        eprintln!(
            "scene t={:.3} order={} name={}",
            marker.time, marker.order, marker.name
        );
    }
    let mut events = scenario.events.clone();
    events.sort_by(|a, b| cmp_time_order(a.time, a.order, b.time, b.order));
    for event in &events {
        let action_descs: Vec<String> = event.actions.iter().map(ToString::to_string).collect();
        eprintln!(
            "event t={:.3} order={} {}",
            event.time,
            event.order,
            action_descs.join(" | ")
        );
    }
    let event_count = scenario.events.len();
    let action_count: usize = scenario
        .events
        .iter()
        .map(|event| event.actions.len())
        .sum();
    let marker_count = scenario.scene_markers.len();
    for warning in &warnings {
        eprintln!(
            "{}:{:?}: warning: {}",
            path.display(),
            warning.position,
            warning.message
        );
    }
    eprintln!("Warnings: {}", warnings.len());
    eprintln!(
        "OK compile-only: {} (events={}, actions={}, markers={})",
        path.display(),
        event_count,
        action_count,
        marker_count
    );
    Ok(())
}

#[cfg(feature = "native")]
pub(super) fn load_scenario(
    path: &Path,
    seed: Option<u64>,
    bound: Option<f64>,
    exiting: &AtomicBool,
    end_request: &AtomicBool,
) -> Result<
    (
        String,
        Scenario,
        Option<crate::scripting::score::ScriptSession>,
    ),
    String,
> {
    let scenario_label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scenario")
        .to_string();
    crate::life::modal::register_modal();
    validate_scenario_script_extension(path)?;
    let (scenario, score, warnings) =
        ScriptHost::load_incremental(&path.to_string_lossy(), seed, bound, exiting, end_request)
            .map_err(|error| error.to_string())?;
    if score.is_none() {
        validate_scenario(&scenario)?;
    }
    for warning in warnings {
        eprintln!(
            "{}:{:?}: warning: {} ({} occurrences)",
            path.display(),
            warning.position,
            warning.message,
            warning.count
        );
    }
    info!(
        "scenario seed: {} (replay with --seed {})",
        scenario.seed, scenario.seed
    );
    Ok((scenario_label, scenario, score))
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "native")]
pub(super) fn validate_run_bounds(
    scenario: &Scenario,
    duration: Option<f64>,
    sample_rate: u32,
    hop: usize,
    wav_channels: Option<usize>,
    report: bool,
    profile: bool,
) -> Result<(), String> {
    if scenario.end == crate::scenario::ScenarioEnd::Open && duration.is_none() {
        if wav_channels.is_some() {
            return Err("Open scenarios require --duration for render".into());
        }
        if report {
            return Err("--report with an open scenario requires --duration".into());
        }
        if profile {
            return Err("--profile with an open scenario requires --duration".into());
        }
    }
    if let Some(seconds) = duration {
        let samples = seconds * f64::from(sample_rate);
        if !seconds.is_finite() || seconds < 0.0 || samples >= u64::MAX as f64 {
            return Err("--duration must be finite, non-negative and fit the runtime clock".into());
        }
        if profile
            && (samples.round() as u64).div_ceil(hop as u64)
                > crate::runtime_profile::PROFILE_HOP_CAPACITY as u64
        {
            return Err("--duration exceeds PROFILE_HOP_CAPACITY; leave room for end fades".into());
        }
    }
    if let Some(channels) = wav_channels {
        use crate::scenario::ScenarioEnd;
        let (seconds, source) = match (scenario.end, duration) {
            (ScenarioEnd::Finite { duration_sec }, Some(limit)) if limit < duration_sec => {
                (limit, "--duration")
            }
            (ScenarioEnd::Finite { duration_sec }, _) => (duration_sec, "scenario duration"),
            (ScenarioEnd::Open, Some(limit)) => (limit, "--duration"),
            (ScenarioEnd::Open, None) => unreachable!("open renders require a duration"),
        };
        let max = crate::audio::writer::WavOutput::max_frames(channels, u32::MAX);
        if (seconds * f64::from(sample_rate)).round() > max as f64 {
            return Err(format!("{source} alone exceeds the WAV size limit"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod end_tests {
    use super::*;
    use crate::scenario::{ScenarioEnd, TimedEvent};

    #[test]
    fn open_validation_keeps_nonempty_rule_and_forbids_finish() {
        let mut scenario = crate::scripting::ScriptContext::default().scenario;
        scenario.end = ScenarioEnd::Open;
        assert_eq!(
            validate_scenario(&scenario).unwrap_err(),
            "Scenario has no events"
        );
        scenario.events.push(TimedEvent {
            time: 0.0,
            order: 1,
            actions: vec![Action::SetGlobalCoupling { value: 0.0 }],
        });
        validate_scenario(&scenario).unwrap();
        scenario.events[0].actions.push(Action::Finish);
        assert!(
            validate_scenario(&scenario)
                .unwrap_err()
                .contains("must not contain a Finish")
        );
        scenario.end = ScenarioEnd::Finite { duration_sec: 0.1 };
        validate_scenario(&scenario).unwrap();
        scenario.events[0].actions.pop();
        assert_eq!(
            validate_scenario(&scenario).unwrap_err(),
            "Scenario has no Finish action"
        );
    }

    #[test]
    fn duration_bounds_protect_the_actual_output_consumers() {
        let mut scenario = crate::scripting::ScriptContext::default().scenario;
        scenario.end = ScenarioEnd::Open;
        for (render, report, profile, error) in [
            (Some(1), false, false, "for render"),
            (None, true, false, "--report"),
            (None, false, true, "--profile"),
        ] {
            assert!(
                validate_run_bounds(&scenario, None, 48000, 512, render, report, profile)
                    .unwrap_err()
                    .contains(error)
            );
            validate_run_bounds(&scenario, Some(1.0), 48000, 512, render, report, profile).unwrap();
        }
        validate_run_bounds(&scenario, None, 48000, 512, None, false, false).unwrap();
        let capacity = crate::runtime_profile::PROFILE_HOP_CAPACITY as f64;
        let last = capacity * 512.0 / 48000.0;
        validate_run_bounds(&scenario, Some(last), 48000, 512, None, false, true).unwrap();
        assert!(
            validate_run_bounds(
                &scenario,
                Some(last + 512.0 / 48000.0),
                48000,
                512,
                None,
                false,
                true
            )
            .unwrap_err()
            .contains("PROFILE_HOP_CAPACITY")
        );
        for channels in [1, 2] {
            let max_wav = f64::from((u32::MAX - 36) / (2 * channels as u32)) / 48000.0;
            validate_run_bounds(
                &scenario,
                Some(max_wav),
                48000,
                512,
                Some(channels),
                false,
                false,
            )
            .unwrap();
            let too_long = max_wav + 1.0 / 48000.0;
            assert!(
                validate_run_bounds(
                    &scenario,
                    Some(too_long),
                    48000,
                    512,
                    Some(channels),
                    false,
                    false
                )
                .unwrap_err()
                .contains("WAV size limit")
            );
            scenario.end = ScenarioEnd::Finite {
                duration_sec: too_long,
            };
            assert!(
                validate_run_bounds(&scenario, None, 48000, 512, Some(channels), false, false)
                    .unwrap_err()
                    .contains("scenario duration")
            );
            validate_run_bounds(
                &scenario,
                Some(0.125),
                48000,
                512,
                Some(channels),
                false,
                false,
            )
            .unwrap();
            scenario.end = ScenarioEnd::Open;
        }
        for invalid in [f64::NAN, f64::INFINITY, -1.0, f64::MAX] {
            assert!(
                validate_run_bounds(&scenario, Some(invalid), 48000, 512, None, false, false)
                    .is_err()
            );
        }
        scenario.end = ScenarioEnd::Finite { duration_sec: 1.0 };
        validate_run_bounds(&scenario, None, 48000, 512, Some(1), true, true).unwrap();
    }
}
