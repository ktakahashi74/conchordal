use super::*;

// Change only after author adoption of the bundled audition.
#[cfg(feature = "research")]
const DEFAULT_LISTENER_PROFILE: &str = "sensory";
const MAX_RAMP_STEPS: usize = 65_536;

// A finite score is evaluated in full before it sounds, so one that never ends
// would fill the memory in silence. Both limits lie far above any real score:
// the largest bundled one has 49 actions. Two million make 23 a second for a
// whole day and take about 3 GB. A billion operations take 2 to 50 s.
pub(super) const MAX_FINITE_ACTIONS: usize = 2_000_000;
pub(super) const MAX_FINITE_OPERATIONS: u64 = 1_000_000_000;
pub(super) const ENDLESS_HINT: &str =
    "for a performance without a fixed end, call endless() at the top of the script";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RampResident {
    Population,
    Flora,
    Rain,
}

type RampKey = (RampResident, u64, &'static str);

#[derive(Clone, Copy, Debug)]
pub(super) enum RampPatch {
    Population {
        spec_setter: fn(&mut PopulationSpec, f32),
        patch_setter: fn(&mut ControlUpdate, f32),
    },
    PopulationCrowding,
    PopulationReattackAbove,
    Flora,
    Rain,
}

#[derive(Clone, Debug)]
pub(super) struct PendingRamp {
    patch: RampPatch,
    start: f64,
    step: f64,
    duration: f64,
    from: f64,
    to: f64,
    exp: bool,
    index: usize,
    count: usize,
    order: u64,
    position: Position,
}

impl PendingRamp {
    fn next_time(&self) -> f64 {
        self.start
            + if self.index == self.count {
                self.duration
            } else {
                self.index as f64 * self.step
            }
    }

    fn value(&self) -> f64 {
        if self.index == self.count {
            return self.to;
        }
        let fraction = self.index as f64 * self.step / self.duration;
        if self.exp {
            self.from * (self.to / self.from).powf(fraction)
        } else {
            self.from + (self.to - self.from) * fraction
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum PopulationStatus {
    Live,
    ReleasePending,
    Released,
}

#[derive(Clone, Debug)]
pub(super) struct PopulationState {
    pub(super) spec: PopulationSpec,
    pub(super) respawn_policy: RespawnPolicy,
    pub(super) loo_at_placement: bool,
    #[cfg(feature = "research")]
    tail_roughness_warned: bool,
    pub(super) status: PopulationStatus,
    pub(super) spawned: bool,
    harmonic_supported: bool,
    depth: usize,
    pub(super) pending_patch: ControlUpdate,
    pub(super) pending_release: bool,
}

#[derive(Clone, Debug)]
struct FloraState {
    depth: usize,
    spec: FloraSpec,
    status: PopulationStatus,
    pending_patch: Option<FloraPatch>,
}

#[derive(Clone, Debug)]
struct RainState {
    depth: usize,
    fade_sec: f32,
    status: PopulationStatus,
    pending_patch: Option<RainPatch>,
}

#[derive(Clone, Debug)]
pub struct ScriptWarning {
    pub kind: &'static str,
    pub count: u64,
    pub message: String,
    pub position: Position,
}

#[cfg(feature = "native")]
impl ScriptWarning {
    pub(crate) fn describe(&self, path: &str) -> String {
        let count = if self.count > 1 {
            format!(" ({} occurrences)", self.count)
        } else {
            String::new()
        };
        super::locate(
            Some(path),
            self.position.line(),
            self.position.position(),
            &format!("warning: {}{count}", self.message),
        )
    }
}

pub(super) type ScriptWarnings = Arc<Mutex<super::diagnostics::WarningStore>>;

#[derive(Debug, Clone)]
pub(super) struct ScopeFrame {}

#[derive(Debug, Clone)]
enum ParallelEdit {
    Ramp(RampKey, Option<PendingRamp>),
    Release(RampResident, u64),
}

#[derive(Debug, Clone)]
struct ParallelTimeline {
    depth: usize,
    first_event: usize,
    ramps: BTreeMap<RampKey, PendingRamp>,
    edits: Vec<(f64, ParallelEdit)>,
}

/// Placed handles by id. Advancing score time visits only the changed ones, so
/// a score that keeps placing does not slow down with every Population it made.
#[derive(Debug, Clone)]
pub(super) struct Residents<T> {
    by_id: BTreeMap<u64, T>,
    changed: std::collections::BTreeSet<u64>,
}

impl<T> Default for Residents<T> {
    fn default() -> Self {
        Self {
            by_id: BTreeMap::new(),
            changed: Default::default(),
        }
    }
}

impl<T> std::ops::Deref for Residents<T> {
    type Target = BTreeMap<u64, T>;

    fn deref(&self) -> &Self::Target {
        &self.by_id
    }
}

impl<T> Residents<T> {
    pub(super) fn get_mut(&mut self, id: &u64) -> Option<&mut T> {
        let resident = self.by_id.get_mut(id)?;
        self.changed.insert(*id);
        Some(resident)
    }

    /// Changed residents, or every resident of a scope that ends.
    fn take_due(&mut self, scope: Option<usize>, depth: impl Fn(&T) -> usize) -> Vec<u64> {
        match scope {
            None => std::mem::take(&mut self.changed).into_iter().collect(),
            Some(scope) => (self.by_id.iter())
                .filter(|(_, resident)| depth(resident) == scope)
                .map(|(&id, _)| id)
                .collect(),
        }
    }

    fn remove_if(&mut self, ids: &[u64], remove: impl Fn(&T) -> bool) {
        for id in ids {
            if self.by_id.get(id).is_some_and(&remove) {
                self.by_id.remove(id);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScriptContext {
    pub(super) placement_names: BTreeMap<Position, [u8; 16]>,
    placement_sites: BTreeMap<(u8, Position), crate::scenario::PlacementOrigin>,
    #[cfg(feature = "research")]
    pub(super) research: ResearchScriptContext,
    #[cfg(feature = "native")]
    pub(super) stream: Option<Arc<score::ScoreStream>>,
    pub(super) emission_error: Option<ScriptError>,
    /// Set by endless(), for a progress callback that cannot lock the context.
    pub(super) endless: Arc<std::sync::atomic::AtomicBool>,
    finite_actions: usize,
    pub(super) emitted_any_event: bool,
    pub(super) harmonic_position: Position,
    pub(super) harmonic_sites: Vec<(u64, f64, &'static str, Position)>,
    pub cursor: f64,
    pub scenario: Scenario,
    pub seed: u64,
    pub next_event_order: u64,
    pub(super) next_population_id: u64,
    next_flora_id: u64,
    flora: Residents<FloraState>,
    next_rain_id: u64,
    rain: Residents<RainState>,
    pub(super) next_voice_id: u64,
    pub(super) populations: Residents<PopulationState>,
    ramps: BTreeMap<RampKey, PendingRamp>,
    parallel: Vec<ParallelTimeline>,
    pub(super) scopes: Vec<ScopeFrame>,
    pub(super) temporal_mode_declared: bool,
    pub(super) parallel_used: bool,
    pub(super) warnings: ScriptWarnings,
}

#[cfg(feature = "research")]
#[derive(Debug, Clone, Default)]
pub(super) struct ResearchScriptContext {
    pub(super) tonal_observation_position: Option<Position>,
    pub(super) felt_observation_position: Option<Position>,
    pub(super) harmonic_observation_position: Option<Position>,
    pub(super) expression_sections: Vec<(crate::scenario::expression::Expression, Position)>,
    pub(super) listener_profile: &'static str,
    pub(super) profile_section: Option<crate::scenario::expression::Expression>,
    pub(super) explicit_expression: bool,
}

impl Default for ScriptContext {
    fn default() -> Self {
        #[cfg(feature = "native")]
        let seed = random::<u64>();
        #[cfg(not(feature = "native"))]
        let seed = 0;
        Self::with_seed(seed)
    }
}

impl ScriptContext {
    pub(super) fn warn(&self, kind: &'static str, message: String, position: Position) {
        self.warnings
            .lock()
            .expect("lock script warnings")
            .push(ScriptWarning {
                kind,
                count: 1,
                message,
                position,
            });
    }

    pub(super) fn number_check(&self, word: &'static str, position: Position) -> NumberCheck<'_> {
        NumberCheck {
            word,
            diagnostics: &self.warnings,
            position,
        }
    }

    /// A fresh context seeded with `seed`. Scripts still override this via a
    /// `seed()` call, which wins because it runs during evaluation.
    fn empty_scenario(seed: u64) -> Scenario {
        Scenario {
            #[cfg(feature = "research")]
            research: Default::default(),

            seed,
            output_gain_db: 0.0,
            room: None,
            room_kind: None,
            sites: Vec::new(),
            output_gain_position: None,
            temporal_mode: crate::scenario::TemporalMode::Off,
            control_update_mode: ControlUpdateMode::SnapshotPhased,
            scaffold: ScaffoldConfig::Off,
            harmonic_rhythm: 0,

            meter_shaping: MeterShaping::default(),
            score_end_sec: None,
            scene_markers: Vec::new(),
            events: Vec::new(),
            end: ScenarioEnd::Finite { duration_sec: 0.0 },
        }
    }

    pub(super) fn take_scenario(&mut self) -> Scenario {
        std::mem::replace(&mut self.scenario, Self::empty_scenario(self.seed))
    }

    pub(super) fn with_seed(seed: u64) -> Self {
        Self {
            placement_names: BTreeMap::new(),
            placement_sites: BTreeMap::new(),
            #[cfg(feature = "research")]
            research: ResearchScriptContext {
                tonal_observation_position: None,
                felt_observation_position: None,
                harmonic_observation_position: None,
                listener_profile: DEFAULT_LISTENER_PROFILE,
                profile_section: None,
                explicit_expression: false,
                expression_sections: Vec::new(),
            },

            harmonic_position: Position::NONE,
            harmonic_sites: Vec::new(),

            #[cfg(feature = "native")]
            stream: None,
            emission_error: None,
            endless: Arc::default(),
            finite_actions: 0,
            emitted_any_event: false,
            cursor: 0.0,

            scenario: Self::empty_scenario(seed),
            seed,
            next_event_order: 1,
            next_population_id: 1,
            next_flora_id: 1,
            flora: Residents::default(),
            next_rain_id: 1,
            rain: Residents::default(),
            next_voice_id: 1,
            populations: Residents::default(),
            ramps: BTreeMap::new(),
            parallel: Vec::new(),
            scopes: Vec::new(),
            temporal_mode_declared: false,
            parallel_used: false,
            warnings: Arc::default(),
        }
    }

    fn placement_origin(
        &mut self,
        namespace: u8,
        position: Position,
    ) -> Option<crate::scenario::PlacementOrigin> {
        let name = *self.placement_names.get(&position)?;
        let next = self.placement_sites.len() as u32;
        Some(
            *self.placement_sites.entry((namespace, position)).or_insert(
                crate::scenario::PlacementOrigin {
                    site_index: next,
                    line: position.line()? as u32,
                    column: position.position()? as u32,
                    name,
                },
            ),
        )
    }

    fn register_site(
        &mut self,
        site: Option<crate::scenario::Site>,
    ) -> Result<u32, Box<EvalAltResult>> {
        if let Some(site) = &site
            && self.scenario.end == ScenarioEnd::Open
        {
            return Err(EvalAltResult::ErrorRuntime(
                "site requires a finite score".into(),
                site.position,
            )
            .into());
        }
        Ok(crate::scenario::Site::register(
            &mut self.scenario.sites,
            site,
        ))
    }

    pub(super) fn place_flora(
        &mut self,
        mut spec: FloraSpecHandle,
        placement: Placement,
        position: Position,
    ) -> Result<FloraHandle, Box<EvalAltResult>> {
        if let Some(tone) = spec.tone {
            spec.spec.tone = tone;
        }
        if let Some(change) = spec.pitch_change {
            spec.spec.pitch_apply_mode = change.into();
        }
        spec.spec.site_id = self.register_site(placement.site)?;
        let error =
            |message: String| Box::new(EvalAltResult::ErrorRuntime(message.into(), position));
        let (target, sampling, min_freq, max_freq, min_dist_erb, tension) = match placement.strategy
        {
            Some(SpawnStrategy::Field {
                target,
                sampling,
                min_freq,
                max_freq,
                min_dist_erb,
                tension,
            }) => (target, sampling, min_freq, max_freq, min_dist_erb, tension),
            Some(SpawnStrategy::Linear { .. }) => {
                return Err(error("Flora rejects line placement".into()));
            }
            None => return Err(error("Flora rejects at placement".into())),
        };
        let (seeding, default_spacing) = match target {
            FieldTarget::Consonance => (FloraSeeding::Consonance, 1.0),
            FieldTarget::Uniform => (FloraSeeding::Uniform, 0.0),
            other => return Err(error(format!("Flora rejects {other:?} placement target"))),
        };
        if placement.count != 1 {
            return Err(error("Flora placement count must be 1".into()));
        }
        if sampling != FieldSampling::Density {
            return Err(error("Flora rejects peak sampling; use density".into()));
        }
        if tension != 0.0 {
            return Err(error("Flora placement tension must be 0".into()));
        }
        if min_dist_erb != default_spacing {
            return Err(error(format!(
                "Flora placement spacing must be {default_spacing}"
            )));
        }
        if [min_freq, max_freq]
            .iter()
            .any(|freq| !(MIN_FREQ_HZ..=MAX_FREQ_HZ).contains(freq))
        {
            return Err(error(format!(
                "field placement bounds must be finite and within {MIN_FREQ_HZ}..={MAX_FREQ_HZ} Hz"
            )));
        }
        // Scripts have no runtime space; use the initial grid's 96 bins/octave.
        if (f64::from(max_freq) / f64::from(min_freq)).log2() < 1.0 / 96.0 {
            return Err(error(
                "Flora extent must span at least one Log2Space bin (1/96 octave)".into(),
            ));
        }
        let id = self.next_flora_id;
        self.next_flora_id = self.next_flora_id.wrapping_add(1);
        self.flora.by_id.insert(
            id,
            FloraState {
                depth: self.scopes.len(),
                spec: spec.spec,
                status: PopulationStatus::Live,
                pending_patch: None,
            },
        );
        let origin = self.placement_origin(crate::life::owner::FLORA, position);
        self.push_event(
            self.cursor,
            vec![Action::PlaceFlora {
                origin,
                flora_id: id,
                spec: spec.spec,
                extent_hz: (min_freq, max_freq),
                seeding,
            }],
            position,
        );
        Ok(FloraHandle { id })
    }

    pub(super) fn release_flora(&mut self, flora_id: u64, position: Position) {
        let Some(flora) = self.flora.get_mut(&flora_id) else {
            self.warn(
                "flora_release_absent",
                if flora_id < self.next_flora_id {
                    format!("release ignored for inactive Flora {flora_id}")
                } else {
                    format!("release on unknown Flora {flora_id}")
                },
                position,
            );
            return;
        };
        match flora.status {
            PopulationStatus::Live => {
                flora.status = PopulationStatus::ReleasePending;
                self.cancel_resident_ramps(RampResident::Flora, flora_id);
            }
            PopulationStatus::ReleasePending => {
                self.warn(
                    "flora_release_pending",
                    format!("release ignored for Flora {flora_id}: release already pending"),
                    position,
                );
            }
            PopulationStatus::Released => self.warn(
                "flora_release_inactive",
                format!("release ignored for inactive Flora {flora_id}"),
                position,
            ),
        }
    }

    pub(super) fn place_rain(
        &mut self,
        mut spec: RainSpecHandle,
        placement: Placement,
        position: Position,
    ) -> Result<RainHandle, Box<EvalAltResult>> {
        spec.spec.site_id = self.register_site(placement.site)?;
        let error =
            |message: String| Box::new(EvalAltResult::ErrorRuntime(message.into(), position));
        let Some(SpawnStrategy::Field {
            target,
            sampling,
            min_freq,
            max_freq,
            min_dist_erb,
            tension,
        }) = placement.strategy
        else {
            return Err(error(
                "Rain needs a field or random extent placement".into(),
            ));
        };
        let default_spacing = if target == FieldTarget::Uniform {
            0.0
        } else {
            1.0
        };
        if placement.count != 1 {
            return Err(error("Rain placement count must be 1".into()));
        }
        if sampling != FieldSampling::Density {
            return Err(error("Rain rejects peak sampling; use density".into()));
        }
        if tension != 0.0 {
            return Err(error("Rain placement tension must be 0".into()));
        }
        if min_dist_erb != default_spacing {
            return Err(error(format!(
                "Rain placement spacing must be {default_spacing}"
            )));
        }
        if [min_freq, max_freq]
            .iter()
            .any(|freq| !(MIN_FREQ_HZ..=MAX_FREQ_HZ).contains(freq))
        {
            return Err(error(format!(
                "field placement bounds must be finite and within {MIN_FREQ_HZ}..={MAX_FREQ_HZ} Hz"
            )));
        }
        if (f64::from(max_freq) / f64::from(min_freq)).log2() < 1.0 / 96.0 {
            return Err(error(
                "Rain extent must span at least one Log2Space bin (1/96 octave)".into(),
            ));
        }
        let id = self.next_rain_id;
        self.next_rain_id = self.next_rain_id.wrapping_add(1);
        if spec.spec.leave_drops_out && !spec.spec.routing.to_habitat {
            self.warn(
                "rain_leave_drops_out_unrouted",
                format!(
                    "leave_drops_out has no effect on Rain {id}: its impacts are not sent to the habitat bus"
                ),
                position,
            );
        }
        if spec.spec.objects_follow_drops && spec.spec.anchored {
            self.warn(
                "rain_objects_follow_drops_anchored",
                format!(
                    "objects_follow_drops has no effect on Rain {id}: anchor() holds its objects"
                ),
                position,
            );
        }
        self.rain.by_id.insert(
            id,
            RainState {
                depth: self.scopes.len(),
                fade_sec: spec.spec.fade_sec,
                status: PopulationStatus::Live,
                pending_patch: None,
            },
        );
        let origin = self.placement_origin(crate::life::owner::RAIN, position);
        self.push_event(
            self.cursor,
            vec![Action::PlaceRain {
                origin,
                rain_id: id,
                spec: spec.spec,
                extent_hz: (min_freq, max_freq),
                target,
            }],
            position,
        );
        self.check_emission()?;
        Ok(RainHandle { id })
    }

    pub(super) fn release_rain(&mut self, rain_id: u64, position: Position) {
        let Some(rain) = self.rain.get_mut(&rain_id) else {
            self.warn(
                "rain_release_absent",
                format!("release on unknown Rain {rain_id}"),
                position,
            );
            return;
        };
        match rain.status {
            PopulationStatus::Live => {
                rain.status = PopulationStatus::ReleasePending;
                self.cancel_resident_ramps(RampResident::Rain, rain_id);
            }
            PopulationStatus::ReleasePending => self.warn(
                "rain_release_pending",
                format!("release ignored for Rain {rain_id}: release already pending"),
                position,
            ),
            PopulationStatus::Released => self.warn(
                "rain_release_inactive",
                format!("release ignored for inactive Rain {rain_id}"),
                position,
            ),
        }
    }

    /// Bound the score that a finite script accumulates.
    fn count_finite(&mut self, actions: usize, position: Position) {
        self.finite_actions += actions;
        #[cfg(feature = "native")]
        if let Some(stream) = &self.stream
            && stream.cut_past_bound(self.finite_actions as f64 / MAX_FINITE_ACTIONS as f64)
        {
            return;
        }
        if self.finite_actions > MAX_FINITE_ACTIONS {
            self.fail_emission(ScriptError::new(
                format!(
                    "the score has not ended after {MAX_FINITE_ACTIONS} actions; {ENDLESS_HINT}"
                ),
                Some(position),
            ));
        }
    }

    fn fail_emission(&mut self, error: ScriptError) {
        if self.emission_error.is_none() {
            self.emission_error = Some(error.clone());
            #[cfg(feature = "native")]
            if let Some(stream) = &self.stream {
                stream.finish(Some(error));
                stream
                    .script_stop
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    pub(super) fn push_event(
        &mut self,
        time_sec: f64,
        mut actions: Vec<Action>,
        position: Position,
    ) {
        if actions.is_empty() || self.emission_error.is_some() {
            return;
        }
        if self.scenario.end == ScenarioEnd::Open && self.scenario.harmonic_rhythm > 0 {
            for action in &mut actions {
                if let Action::UpdatePopulation {
                    population_id,
                    patch,
                } = action
                    && self
                        .populations
                        .get(population_id)
                        .is_some_and(|p| p.harmonic_supported)
                {
                    for label in filter_harmonic_patch(patch).into_iter().flatten() {
                        let at = self
                            .harmonic_sites
                            .iter()
                            .rev()
                            .find(|(id, time, name, _)| {
                                id == population_id && *time == time_sec && *name == label
                            })
                            .map_or(position, |s| s.3);
                        self.warn(label, format!("harmonic_rhythm: {label} would remove birth-time participation; previous value retained"), at);
                    }
                }
            }
        }
        if self.scenario.end == ScenarioEnd::Open {
            self.harmonic_sites.clear();
        }
        self.emitted_any_event = true;
        let order = self.next_event_order;
        self.next_event_order += 1;
        #[cfg(feature = "native")]
        if self.scenario.end == ScenarioEnd::Open && self.stream.is_some() {
            if let Some((a, b)) = self.scenario.meter_shaping.basin_hz {
                let (lo, hi) = sane_basin(a, b);
                for action in &mut actions {
                    action.set_founder_basin(0.5 * (lo + hi));
                }
            }
            let event = TimedEvent {
                time: time_sec,
                order,
                actions,
            };
            if let Err(mut error) = self
                .stream
                .as_ref()
                .unwrap()
                .push(score::ScoreItem::Event(event))
            {
                error.position = Some(position);
                self.fail_emission(error);
            }
            return;
        }
        {
            self.count_finite(actions.len(), position);
            self.scenario.events.push(TimedEvent {
                time: time_sec,
                order,
                actions,
            });
        }
    }

    pub(super) fn push_scene_marker(&mut self, name: &str, position: Position) {
        let order = self.next_event_order;
        self.next_event_order += 1;
        #[cfg(feature = "native")]
        if self.scenario.end == ScenarioEnd::Open
            && let Some(stream) = &self.stream
        {
            if name.len() > stream.capacity.bytes {
                self.fail_emission(ScriptError::new(
                    "score item exceeds the ring capacity",
                    Some(position),
                ));
                return;
            }
            if let Err(mut error) = stream.push(score::ScoreItem::Marker(SceneMarker {
                name: name.to_string(),
                time: self.cursor,
                order,
            })) {
                error.position = Some(position);
                self.fail_emission(error);
            }
            return;
        }
        {
            self.count_finite(1, position);
            self.scenario.scene_markers.push(SceneMarker {
                name: name.to_string(),
                time: self.cursor,
                order,
            });
        }
    }

    pub(super) fn record_harmonic_site(
        &mut self,
        id: u64,
        label: &'static str,
        position: Position,
    ) {
        if self.scenario.end == ScenarioEnd::Open {
            if !self.populations.contains_key(&id) {
                return;
            }
            self.harmonic_sites
                .retain(|(old, _, name, _)| *old != id || *name != label);
        }
        self.harmonic_sites.push((id, self.cursor, label, position));
    }

    pub(super) fn push_scope(&mut self) {
        self.scopes.push(ScopeFrame {});
    }

    pub(super) fn pop_scope(&mut self, position: Position) {
        let depth = self.scopes.len();
        if self.scopes.pop().is_none() {
            return;
        }
        self.collect_actions(Some(depth), position);
    }

    pub(super) fn finalize_duration(&mut self) -> f64 {
        let mut duration = self.cursor.max(0.0);
        if duration <= 0.0 {
            duration = 0.01;
            self.cursor = duration;
        }
        self.scenario.end = ScenarioEnd::Finite {
            duration_sec: duration,
        };
        duration
    }

    pub(super) fn max_release_tail(&self) -> f64 {
        let mut max_end: f64 = 0.0;
        for event in &self.scenario.events {
            for action in &event.actions {
                if let Action::ReleasePopulation { fade_sec, .. }
                | Action::ReleaseFlora { fade_sec, .. }
                | Action::ReleaseRain { fade_sec, .. } = action
                {
                    let fade = fade_sec.max(0.0);
                    max_end = max_end.max(event.time + fade as f64);
                }
            }
        }
        max_end
    }

    pub(super) fn emit_pending_actions(&mut self, position: Position) {
        self.collect_actions(None, position);
    }

    fn collect_actions(&mut self, depth: Option<usize>, position: Position) {
        #[cfg(feature = "native")]
        let capacity = if self.scenario.end == ScenarioEnd::Open {
            self.stream.as_ref().map(|stream| stream.capacity)
        } else {
            None
        };
        #[cfg(not(feature = "native"))]
        let capacity: Option<super::diagnostics::Credit> = None;
        let mut actions = Vec::new();
        let mut payload = 0;
        let mut append = |action: Action| -> Result<(), ScriptError> {
            let bytes = action.heap_bytes();
            let next_capacity = if actions.len() == actions.capacity() {
                (actions.capacity().max(2) * 2).min(capacity.map_or(usize::MAX, |c| c.actions))
            } else {
                actions.capacity()
            };
            if capacity.is_some_and(|c| {
                actions.len() + 1 > c.actions
                    || next_capacity * size_of::<Action>() + payload + bytes > c.bytes
            }) {
                return Err(ScriptError::new(
                    "score item exceeds the ring capacity",
                    Some(position),
                ));
            }
            if next_capacity > actions.capacity() {
                actions.reserve_exact(next_capacity - actions.len());
            }
            payload += bytes;
            actions.push(action);
            Ok(())
        };
        let shared_depth = self.parallel.last().map(|scope| scope.depth);
        let populations = self.populations.take_due(depth, |p| p.depth);
        let flora = self.flora.take_due(depth, |f| f.depth);
        let rain_ids = self.rain.take_due(depth, |r| r.depth);
        let result = (|| -> Result<(), ScriptError> {
            for &id in &populations {
                let Some(p) = self.populations.by_id.get_mut(&id) else {
                    continue;
                };
                if p.pending_patch != ControlUpdate::default() && p.spawned {
                    #[cfg(feature = "research")]
                    if !p.tail_roughness_warned
                        && p.spec.control.pitch.research.tail_roughness_aversion > 0.0
                        && !p.spec.control.pitch.leave_self_out
                    {
                        p.spec.warn(
                            "tail_roughness_aversion() has no effect with leave_self_out(false)"
                                .into(),
                        );
                        p.tail_roughness_warned = true;
                    }
                    append(Action::UpdatePopulation {
                        population_id: id,
                        patch: std::mem::take(&mut p.pending_patch),
                    })?;
                }
            }
            for &id in &flora {
                let Some(f) = self.flora.by_id.get_mut(&id) else {
                    continue;
                };
                if let Some(patch) = f.pending_patch.take() {
                    append(Action::UpdateFlora {
                        flora_id: id,
                        patch,
                    })?;
                }
            }
            for &id in &rain_ids {
                let Some(rain) = self.rain.by_id.get_mut(&id) else {
                    continue;
                };
                if let Some(patch) = rain.pending_patch.take() {
                    append(Action::UpdateRain { rain_id: id, patch })?;
                }
            }
            for &id in &populations {
                let Some(p) = self.populations.by_id.get_mut(&id) else {
                    continue;
                };
                if (depth.is_some() || p.pending_release) && p.spawned {
                    append(Action::ReleasePopulation {
                        population_id: id,
                        fade_sec: p.spec.release_sec(),
                    })?;
                    p.pending_release = false;
                    p.status = if shared_depth.is_some_and(|d| p.depth <= d) {
                        // Siblings still need this handle at earlier score times.
                        PopulationStatus::Live
                    } else {
                        PopulationStatus::Released
                    };
                }
            }
            for &id in &flora {
                let Some(f) = self.flora.by_id.get_mut(&id) else {
                    continue;
                };
                if depth.is_some() || f.status == PopulationStatus::ReleasePending {
                    append(Action::ReleaseFlora {
                        flora_id: id,
                        fade_sec: f.spec.fade_sec,
                    })?;
                    f.status = if shared_depth.is_some_and(|d| f.depth <= d) {
                        // Siblings still need this handle at earlier score times.
                        PopulationStatus::Live
                    } else {
                        PopulationStatus::Released
                    };
                }
            }
            for &id in &rain_ids {
                let Some(rain) = self.rain.by_id.get_mut(&id) else {
                    continue;
                };
                if depth.is_some() || rain.status == PopulationStatus::ReleasePending {
                    append(Action::ReleaseRain {
                        rain_id: id,
                        fade_sec: rain.fade_sec,
                    })?;
                    rain.status = if shared_depth.is_some_and(|d| rain.depth <= d) {
                        // Siblings still need this handle at earlier score times.
                        PopulationStatus::Live
                    } else {
                        PopulationStatus::Released
                    };
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.fail_emission(error);
            return;
        }
        self.push_event(self.cursor, actions, position);
        self.populations
            .remove_if(&populations, |p| p.status == PopulationStatus::Released);
        self.flora
            .remove_if(&flora, |f| f.status == PopulationStatus::Released);
        self.rain
            .remove_if(&rain_ids, |r| r.status == PopulationStatus::Released);
        self.cancel_inactive_ramps();
    }

    pub(super) fn finish(&mut self) {
        if !self.ramps.is_empty() {
            if self.scenario.end != ScenarioEnd::Open {
                self.warn(
                    "ramp_truncated",
                    "ramp steps after the final score cursor were discarded".into(),
                    Position::NONE,
                );
            }
            self.ramps.clear();
        }
        self.emit_pending_actions(Position::NONE);
        if self.scenario.end != ScenarioEnd::Open && self.scenario.harmonic_rhythm > 0 {
            let mut members = BTreeMap::new();
            let mut targets = 0;
            let mut warnings = Vec::new();
            // Replacements of a respawning population enter on the shared opportunities.
            let respawning: Vec<u64> = self
                .scenario
                .events
                .iter()
                .flat_map(|event| &event.actions)
                .filter_map(|action| match action {
                    Action::SetRespawnPolicy {
                        population_id,
                        policy,
                        ..
                    } if !matches!(policy, RespawnPolicy::None) => Some(*population_id),
                    _ => None,
                })
                .collect();
            for event in &mut self.scenario.events {
                for action in &mut event.actions {
                    match action {
                        Action::PlaceFlora { .. } => targets += 1,
                        Action::Spawn {
                            population_id,
                            spec,
                            ..
                        } => {
                            let supported = spec.control.supports_harmonic_rhythm();
                            let respawns = respawning.contains(population_id);
                            targets += usize::from(supported || respawns);
                            members.insert(*population_id, supported);
                            if !supported
                                && !respawns
                                && spec.control.pitch.mode == PitchMode::Free
                                && matches!(
                                    spec.control.phonation.spec.timing,
                                    PhonationTiming::None
                                )
                                && matches!(
                                    spec.control.phonation.spec.duration,
                                    DurationSpec::WhileAlive
                                )
                            {
                                warnings.push((format!("harmonic_rhythm: population {population_id} excluded; requires rearticulate with zero threshold"), self.harmonic_position));
                            }
                        }
                        Action::UpdatePopulation {
                            population_id,
                            patch,
                        } if members.get(population_id) == Some(&true) => {
                            let rejected = filter_harmonic_patch(patch);
                            for label in rejected.into_iter().flatten() {
                                let position = self
                                    .harmonic_sites
                                    .iter()
                                    .rev()
                                    .find(|(id, time, name, _)| {
                                        id == population_id && *time == event.time && *name == label
                                    })
                                    .map_or(self.harmonic_position, |s| s.3);
                                warnings.push((format!("harmonic_rhythm: {label} would remove birth-time participation; previous value retained"), position));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if targets == 0 {
                warnings.push((
                    "harmonic_rhythm has no supported Flora or Voice placements".into(),
                    self.harmonic_position,
                ));
            }
            for (message, position) in warnings {
                self.warn("harmonic_membership", message, position);
            }
        }
        // Listener, metric founders and Flora read the scene's final basin.
        if let Some((a, b)) = self.scenario.meter_shaping.basin_hz {
            let (lo, hi) = sane_basin(a, b);
            let rate = 0.5 * (lo + hi);
            for event in &mut self.scenario.events {
                for action in &mut event.actions {
                    if let Action::Spawn { spec, .. } = action
                        && let PhonationTiming::Coupled(timing) =
                            &mut spec.control.phonation.spec.timing
                        && timing.relation == RhythmRelation::Synchronized
                    {
                        timing.base_rate_hz = rate;
                    }
                }
            }
        }
        if self.scenario.end == ScenarioEnd::Open {
            #[cfg(feature = "research")]
            if let Some((_, position)) = self.research.expression_sections.first() {
                self.warn(
                    "expression_open",
                    "expressive_section ignored: requires a finite final section".into(),
                    *position,
                );
            }
            return;
        }
        #[cfg(feature = "research")]
        {
            if let Some(position) = self.research.harmonic_observation_position {
                self.warn("finite_harmonic_observation", "observe_harmonic_relations ignored in a finite scenario; events determine observation and source capacity".into(), position);
                self.scenario.research.harmonic_relation_sources = None;
            }
            if let Some(position) = self.research.felt_observation_position {
                self.warn(
                    "finite_felt_observation",
                    "observe_felt_beat ignored in a finite scenario; placements determine observation"
                        .into(),
                    position,
                );
                self.scenario.research.observe_felt_beat = false;
            }
            if let Some(position) = self.research.tonal_observation_position {
                self.warn("finite_tonal_observation", "observe_tonal_context ignored in a finite scenario; placements determine observation".into(), position);
                self.scenario.research.observe_tonal_context = false;
            }
        }
        let mut end_time = self.finalize_duration();
        self.scenario.score_end_sec = Some(end_time);
        #[cfg(feature = "research")]
        {
            if !self.research.expression_sections.is_empty() {
                let (expression, position) = self.research.expression_sections[0];
                let result = if self.research.expression_sections.len() != 1 {
                    Err("only one nonzero expressive section is supported")
                } else if self.cursor > expression.end {
                    Err("requires the final section, without a later score cursor")
                } else {
                    expression.validate(&self.scenario)
                };
                match result {
                    Ok(()) => {
                        self.scenario.research.expression = Some(expression);
                    }
                    Err(reason) => self.warn(
                        "expression_unsupported",
                        format!("expressive_section ignored: {reason}"),
                        position,
                    ),
                }
            }
            if self.research.listener_profile == "tonal"
                && !self.research.explicit_expression
                && let Some(expression) = self.research.profile_section
                && expression.end == self.cursor
                && expression.validate(&self.scenario).is_ok()
            {
                self.scenario.research.expression = Some(expression);
            }
        }
        let release_tail = self.max_release_tail();
        if release_tail > end_time {
            end_time = release_tail;
            self.scenario.end = ScenarioEnd::Finite {
                duration_sec: end_time,
            };
            self.cursor = end_time;
        }
        self.push_event(end_time, vec![Action::Finish], Position::NONE);
    }

    pub(super) fn create_population(
        &mut self,
        mut population_spec: PopulationSpecHandle,
        count: i64,
        strategy: Option<SpawnStrategy>,
        position: Position,
    ) -> Result<PopulationHandle, Box<EvalAltResult>> {
        if count <= 0 {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "population count must be >= 1".into(),
                position,
            )));
        }
        for strategy in [
            strategy.as_ref(),
            population_spec.spec.respawn_settle_strategy.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if let SpawnStrategy::Field {
                min_freq, max_freq, ..
            } = strategy
                && [min_freq, max_freq]
                    .iter()
                    .any(|&&freq| !(MIN_FREQ_HZ..=MAX_FREQ_HZ).contains(&freq))
            {
                return Err(Box::new(EvalAltResult::ErrorRuntime(
                    format!(
                        "field placement bounds must be finite and within {MIN_FREQ_HZ}..={MAX_FREQ_HZ} Hz"
                    )
                    .into(),
                    position,
                )));
            }
        }
        #[cfg(feature = "research")]
        if self.scenario.end == ScenarioEnd::Open
            && population_spec
                .spec
                .control
                .pitch
                .research
                .follow_tonal_context
                > 0.0
            && !self.scenario.research.observe_tonal_context
        {
            return Err(EvalAltResult::ErrorRuntime(
                "declare observe_tonal_context() before time advances to use follow_tonal_context in an endless scenario".into(), position).into());
        }
        population_spec.spec.control = population_spec
            .spec
            .resolve_control()
            .map_err(|message| Box::new(EvalAltResult::ErrorRuntime(message.into(), position)))?;
        let control = &mut population_spec.spec.control;
        let specified = population_spec.spec.specified.clone();
        let warn_at = |label: &str, message: &str| {
            self.warn(
                "population_spec_ignored",
                message.to_string(),
                specified.get(label).copied().unwrap_or(position),
            );
        };
        #[cfg(not(feature = "research"))]
        if control.phonation.listen_first > 0.0
            && population_spec.spec.timing != Some(TimingAxis::Metric)
        {
            warn_at("listen_first", "listen_first() requires metric(); ignored");
            control.phonation.listen_first = 0.0;
        }
        #[cfg(feature = "research")]
        {
            if control.phonation.research.syncopate > 0.0
                && (population_spec.spec.timing != Some(TimingAxis::Metric)
                    || population_spec.spec.microtiming.unwrap_or(0.0) != 0.0)
            {
                warn_at(
                    "syncopate",
                    "felt-beat generation requires metric() with microtiming(0); ignored",
                );
                control.phonation.research.syncopate = 0.0;
            }
            if self.scenario.end == ScenarioEnd::Open
                && control.phonation.research.syncopate > 0.0
                && !self.scenario.research.observe_felt_beat
            {
                return Err(EvalAltResult::ErrorRuntime("declare observe_felt_beat() before time advances to use syncopate in an endless scenario".into(), position).into());
            }
        }
        let count = count as usize;
        if let Some(capacity) = population_spec.spec.respawn_capacity
            && count > capacity
        {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "respawn_capacity must be >= founder count".into(),
                position,
            )));
        }
        if population_spec.spec.intrinsic_rate.is_some()
            && !matches!(control.phonation.spec.timing, PhonationTiming::Coupled(timing)
                if timing.relation == RhythmRelation::Participating)
        {
            warn_at(
                "intrinsic_rate",
                "intrinsic_rate() ignored outside entrained()/flow()",
            );
        }
        for (ineffective, words, unless) in [
            (
                control.phonation.spec.timing == PhonationTiming::None,
                &[
                    "entrainment",
                    "rhythm_role",
                    "microtiming",
                    "measure_accent",
                ][..],
                "without metric(), entrained() or flow()",
            ),
            (
                matches!(population_spec.spec.respawn_policy, RespawnPolicy::None),
                &[
                    "respawn_capacity",
                    "respawn_min_consonance",
                    "respawn_background_death_rate",
                    "respawn_settle",
                ],
                "without respawn_random(), respawn_hereditary() or respawn_consonance()",
            ),
            (
                !matches!(
                    population_spec.spec.respawn_policy,
                    RespawnPolicy::PeakBiased { .. }
                ),
                &["respawn_spacing"],
                "without respawn_consonance()",
            ),
            (
                population_spec.spec.continuous_recharge_score_low.is_none(),
                &["phonate_when_viable"],
                "without consonance_viability()",
            ),
            (
                control.pitch.mode == PitchMode::Lock,
                &[
                    "temperature",
                    "move_cost",
                    "move_cost_time_scale",
                    "proposal_interval",
                    "global_peaks",
                    "ratio_candidates",
                    "pitch_core",
                    "avoid_neighbors",
                ],
                "on a fixed pitch; use seek_consonance() for a voice that moves",
            ),
        ] {
            for word in words {
                if ineffective && specified.contains_key(word) {
                    warn_at(word, &format!("{word}() has no effect {unless}"));
                }
            }
        }
        if specified.contains_key("articulation_persistence")
            && !control.supports_articulation_persistence()
        {
            warn_at(
                "articulation_persistence",
                "articulation_persistence() ignored outside free-pitch sustain() with metric()/entrained()/flow() and a positive reattack_above()",
            );
            control.phonation.articulation_persistence = 0.0;
        }
        #[cfg(feature = "research")]
        {
            if control.phonation.research.phrase_boundary > 0.0
                && !control.supports_phrase_boundary()
            {
                warn_at(
                    "phrase_boundary",
                    "phrase_boundary() requires Sine, sustained metric/entrained/flow and discrete pitch; ignored",
                );
                control.phonation.research.phrase_boundary = 0.0;
            }
            if control.pitch.research.follow_own_sequence > 0.0
                && (!population_spec.spec.consonance_movement || !control.supports_own_sequence())
            {
                warn_at(
                    "follow_own_sequence",
                    "follow_own_sequence() requires free seek_consonance(), stepwise sustained participation, no glide or articulation persistence; ignored",
                );
                control.pitch.research.follow_own_sequence = 0.0;
            }
            if control.pitch.research.follow_tonal_context > 0.0
                && (!population_spec.spec.consonance_movement || !control.supports_own_sequence())
            {
                warn_at(
                    "follow_tonal_context",
                    "follow_tonal_context() requires free seek_consonance(), stepwise sustained participation, no glide or articulation persistence; ignored",
                );
                control.pitch.research.follow_tonal_context = 0.0;
            }
            if control.pitch.research.melodic_continuity > 0.0
                && (!population_spec.spec.consonance_movement || !control.supports_own_sequence())
            {
                warn_at(
                    "melodic_continuity",
                    "melodic_continuity() requires free seek_consonance(), stepwise sustained participation, no glide or articulation persistence; ignored",
                );
                control.pitch.research.melodic_continuity = 0.0;
            }
            if control.pitch.research.dwell > 0.0
                && (!population_spec.spec.consonance_movement
                    || control.pitch.mode != PitchMode::Free)
            {
                warn_at(
                    "dwell",
                    "dwell() requires free pitch with seek_consonance(); ignored",
                );
                control.pitch.research.dwell = 0.0;
            }
        }
        let weight = control.phonation.rest_on_habituation;
        if !weight.is_finite()
            || weight < 0.0
            || (weight > 0.0 && !control.phonation.spec.is_sustained_participation())
        {
            warn_at(
                "rest_on_habituation",
                "rest_on_habituation() requires a finite nonnegative f32 weight and explicit sustain() with metric()/entrained()/flow(); ignored",
            );
            control.phonation.rest_on_habituation = 0.0;
        }
        if let Some(word) = ["tie", "tie_repeats"]
            .into_iter()
            .find(|word| specified.contains_key(word))
            && !control.supports_tie()
        {
            warn_at(
                word,
                &format!(
                    "{word}() ignored outside free-pitch sustain() with metric()/entrained()/flow() and gate_snap()/reattack_above()"
                ),
            );
            control.phonation.tie = 0.0;
        }
        if control.phonation.follow_rhythm > 0.0
            && !matches!(control.phonation.spec.timing, PhonationTiming::Coupled(timing)
                if timing.relation == RhythmRelation::Participating)
        {
            warn_at(
                "follow_rhythm",
                "follow_rhythm() needs entrained() or flow(); ignored",
            );
            control.phonation.follow_rhythm = 0.0;
        }
        // The body gives turns to a clock that keeps a cycle, which `flow()` does not.
        let keeps_a_cycle = matches!(control.phonation.spec.timing, PhonationTiming::Coupled(timing)
            if timing.flow_depth == 0.0);
        if control.phonation.move_along.is_some()
            && !(control.phonation.follow_rhythm > 0.0 && keeps_a_cycle)
        {
            warn_at(
                "move_along",
                "move_along() needs entrained() with follow_rhythm(); ignored",
            );
            control.phonation.move_along = None;
        }
        #[cfg(feature = "research")]
        if control.phonation.listen_first > 0.0
            && population_spec.spec.timing != Some(TimingAxis::Metric)
        {
            if population_spec.spec.timing != Some(TimingAxis::Entrained)
                || control.phonation.move_along.is_none()
            {
                warn_at(
                    "listen_first",
                    "listen_first() needs metric() or entrained() with follow_rhythm() and move_along(); ignored",
                );
                control.phonation.listen_first = 0.0;
            } else if 1.0 - f64::from(control.phonation.listen_first)
                >= crate::core::body_meter::STILL
            {
                warn_at(
                    "listen_first",
                    "listen_first() on entrained() supports only the endpoints 0 and 1; using 0",
                );
                control.phonation.listen_first = 0.0;
            }
        }
        if control.phonation.gather_moves > 0.0 && control.phonation.move_along.is_none() {
            warn_at("gather_moves", "gather_moves() needs move_along(); ignored");
            control.phonation.gather_moves = 0.0;
        }
        let pitch = &control.pitch;
        let chooses_by_field = population_spec.spec.consonance_movement
            && pitch.mode == PitchMode::Free
            && pitch.core_kind == PitchCoreKind::HillClimb;
        // Those words choose the next pitch by evidence that a departure would skip.
        #[cfg(feature = "research")]
        let chooses_by_field = chooses_by_field
            && pitch.research.follow_own_sequence == 0.0
            && pitch.research.melodic_continuity == 0.0
            && pitch.research.follow_tonal_context == 0.0;
        if pitch.move_on > 0.0 && !chooses_by_field {
            warn_at(
                "move_on",
                "move_on() needs seek_consonance() without another word that chooses the next pitch; ignored",
            );
            control.pitch.move_on = 0.0;
        }
        // Resolve the preset after final-form validation; explicit zero also wins.
        #[cfg(feature = "research")]
        if self.research.listener_profile == "tonal" {
            if control.supports_phrase_boundary() && !specified.contains_key("phrase_boundary") {
                control.phonation.research.phrase_boundary = 1.0;
            }
            if population_spec.spec.consonance_movement && control.supports_own_sequence() {
                if !specified.contains_key("follow_own_sequence") {
                    control.pitch.research.follow_own_sequence = 0.05;
                }
                if !specified.contains_key("melodic_continuity") {
                    control.pitch.research.melodic_continuity = 0.00076066292;
                }
            }
        }
        #[cfg(feature = "research")]
        let immediate_pitch = control.pitch.research.follow_own_sequence == 0.0
            && control.pitch.research.melodic_continuity == 0.0;
        #[cfg(not(feature = "research"))]
        let immediate_pitch = true;
        if control.pitch.respond_to_onsets > 0.0
            && !(population_spec.spec.consonance_movement
                && control.pitch.mode == PitchMode::Free
                && control.pitch.core_kind == PitchCoreKind::HillClimb
                && control.pitch.pitch_apply_mode == PitchApplyMode::Rearticulate
                && control.pitch.rearticulate_above_cents == 0.0
                && matches!(control.phonation.spec.duration, DurationSpec::WhileAlive)
                && immediate_pitch)
        {
            warn_at(
                "respond_to_onsets",
                "respond_to_onsets() requires free seek_consonance() with sustain(), reattack_above(0), and no follow_own_sequence() or melodic_continuity(); ignored",
            );
            control.pitch.respond_to_onsets = 0.0;
        } else if control.pitch.respond_to_onsets > 0.0 && !control.pitch.leave_self_out {
            warn_at(
                "respond_to_onsets",
                "respond_to_onsets() has no effect without leave_self_out(true)",
            );
        }
        #[cfg(feature = "research")]
        let tail_roughness_warned =
            control.pitch.research.tail_roughness_aversion > 0.0 && !control.pitch.leave_self_out;
        #[cfg(feature = "research")]
        if tail_roughness_warned {
            warn_at(
                "tail_roughness_aversion",
                "tail_roughness_aversion() has no effect with leave_self_out(false)",
            );
        }
        let id = self.next_population_id;
        self.next_population_id = self.next_population_id.wrapping_add(1);
        let ids = if self.scenario.end == ScenarioEnd::Open {
            crate::scenario::SpawnIds::Allocate(count)
        } else {
            let ids = (self.next_voice_id..self.next_voice_id + count as u64).collect();
            self.next_voice_id += count as u64;
            crate::scenario::SpawnIds::Assigned(ids)
        };
        let population = PopulationState {
            harmonic_supported: control.supports_harmonic_rhythm(),
            respawn_policy: population_spec.spec.respawn_policy,
            loo_at_placement: population_spec.spec.control.pitch.leave_self_out,
            #[cfg(feature = "research")]
            tail_roughness_warned,
            spec: population_spec.spec,
            status: PopulationStatus::Live,
            spawned: true,
            depth: self.scopes.len(),
            pending_patch: ControlUpdate::default(),
            pending_release: false,
        };
        self.populations.by_id.insert(id, population);
        if !ids.is_empty() {
            let population = self.populations.get(&id).expect("inserted population");
            let respawn = !matches!(population.respawn_policy, RespawnPolicy::None);
            let action_count = if respawn { 3 } else { 2 };
            #[cfg(feature = "native")]
            if let Some(stream) = &self.stream
                && self.scenario.end == ScenarioEnd::Open
                && (action_count > stream.capacity.actions
                    || action_count * size_of::<Action>()
                        + population
                            .spec
                            .control
                            .body
                            .modes
                            .as_ref()
                            .map_or(0, |m| m.heap_bytes())
                        > stream.capacity.bytes)
            {
                self.fail_emission(ScriptError::new(
                    "score item exceeds the ring capacity",
                    Some(position),
                ));
                self.check_emission()?;
            }
            let origin = self.placement_origin(crate::life::owner::VOICE, position);
            let population = self.populations.get(&id).expect("inserted population");
            let mut actions = Vec::with_capacity(action_count);
            actions.push(Action::Spawn {
                origin,
                population_id: id,
                ids,
                spec: VoiceSpec {
                    control: population.spec.control.clone(),
                    lifecycle: population.spec.lifecycle_config(),
                },
                strategy,
            });
            actions.push(Action::SetPopulationCrowdingTarget {
                population_id: id,
                same_population_visible: true,
                other_population_visible: false,
            });
            if !matches!(population.respawn_policy, RespawnPolicy::None) {
                actions.push(Action::SetRespawnPolicy {
                    population_id: id,
                    policy: population.respawn_policy,
                    settle_strategy: population.spec.respawn_settle_strategy.clone(),
                    capacity: population.spec.respawn_capacity.unwrap_or(count).max(1),
                    min_c_level: population.spec.respawn_min_c_level,
                    background_death_rate_per_sec: population
                        .spec
                        .respawn_background_death_rate_per_sec,
                });
            }
            self.push_event(self.cursor, actions, position);
            self.check_emission()?;
        }
        Ok(PopulationHandle { id })
    }

    pub(super) fn place_population_spec(
        &mut self,
        mut population_spec: PopulationSpecHandle,
        mut placement: Placement,
        position: Position,
    ) -> Result<PopulationHandle, Box<EvalAltResult>> {
        population_spec.spec.control.body.site_id = self.register_site(placement.site)?;
        if let Some(freq_hz) = placement.freq_hz {
            if population_spec.spec.consonance_movement
                && population_spec.spec.control.pitch.mode == PitchMode::Free
            {
                // Explicit movers start here; their final pitch policy stays intact.
                placement = Placement::line(freq_hz, freq_hz).with_count(placement.count);
            } else {
                population_spec.spec.set_freq(freq_hz);
            }
        }
        self.create_population(
            population_spec,
            placement.count,
            placement.strategy,
            position,
        )
    }

    pub(super) fn check_header(
        &self,
        name: &str,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        if self.scenario.end == ScenarioEnd::Open && self.cursor > 0.0 {
            return Err(EvalAltResult::ErrorRuntime(
                format!("{name} must be declared before time advances in an endless scenario")
                    .into(),
                position,
            )
            .into());
        }
        Ok(())
    }

    pub(super) fn set_output_gain(
        &mut self,
        db: f64,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        self.check_header("output_gain", position)?;
        let db_f32 = db as f32;
        let gain = 10.0f32.powf(db_f32 / 20.0);
        if !db.is_finite() || !db_f32.is_finite() || !gain.is_finite() || gain <= 0.0 {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "output_gain must be finite and yield a finite, positive f32 amplitude gain".into(),
                position,
            )));
        }
        self.scenario.output_gain_db = db_f32;
        self.scenario.output_gain_position = position.line().zip(position.position());
        Ok(())
    }

    pub(super) fn set_seed(
        &mut self,
        seed: i64,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        self.check_header("seed", position)?;
        if seed < 0 {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "seed must be >= 0".into(),
                position,
            )));
        }
        let seed = seed as u64;
        self.seed = seed;
        self.scenario.seed = seed;
        Ok(())
    }

    // Defer only operations on handles shared by siblings. Branch-local ramps
    // still run on the branch clock and expire with the branch's own scope.
    fn parallel_for(&mut self, kind: RampResident, id: u64) -> Option<&mut ParallelTimeline> {
        if self.parallel.is_empty() {
            return None;
        }
        let depth = match kind {
            RampResident::Population => self.populations.get(&id)?.depth,
            RampResident::Flora => self.flora.get(&id)?.depth,
            RampResident::Rain => self.rain.get(&id)?.depth,
        };
        self.parallel.iter_mut().find(|p| depth <= p.depth)
    }

    fn change_ramp(&mut self, key: RampKey, ramp: Option<PendingRamp>) {
        let at = self.cursor;
        if let Some(scope) = self.parallel_for(key.0, key.1) {
            scope.edits.push((at, ParallelEdit::Ramp(key, ramp)));
        } else if let Some(ramp) = ramp {
            self.ramps.insert(key, ramp);
        } else {
            self.ramps.remove(&key);
        }
    }

    pub(super) fn cancel_ramp(&mut self, resident: RampResident, id: u64, name: &'static str) {
        self.change_ramp((resident, id, name), None);
    }

    pub(super) fn begin_parallel(&mut self, position: Position) {
        self.emit_pending_actions(position);
        self.parallel.push(ParallelTimeline {
            depth: self.scopes.len(),
            first_event: self.scenario.events.len(),
            ramps: std::mem::take(&mut self.ramps),
            edits: Vec::new(),
        });
    }

    pub(super) fn finish_parallel(
        &mut self,
        end: f64,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        let mut scope = self.parallel.pop().expect("matched parallel scope");
        self.ramps = scope.ramps;
        scope.edits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut released = std::collections::BTreeSet::new();
        for (time, edit) in scope.edits {
            // An explicit edit at a step boundary takes precedence over the step.
            self.materialize_ramps_to(time, position, false)?;
            match edit {
                ParallelEdit::Ramp(key, ramp) => {
                    if !released.contains(&(key.0, key.1)) {
                        self.change_ramp(key, ramp);
                    }
                }
                ParallelEdit::Release(kind, id) => {
                    self.cancel_resident_ramps(kind, id);
                    released.insert((kind, id));
                    match kind {
                        RampResident::Population => {
                            self.populations.by_id.remove(&id);
                        }
                        RampResident::Flora => {
                            self.flora.by_id.remove(&id);
                        }
                        RampResident::Rain => {
                            self.rain.by_id.remove(&id);
                        }
                    }
                }
            }
        }
        if !self.materialize_ramps_to(end, position, true)? {
            self.advance_cursor_to(end, position)?;
        }
        if !released.is_empty() {
            // The event order breaks ties at equal score times. Never retract
            // earlier edits when the release branch happened to run first.
            let events = &mut self.scenario.events;
            // The stored score must retain monotonically increasing emission IDs.
            let mut timeline: Vec<_> = events[scope.first_event..].iter_mut().collect();
            timeline.sort_unstable_by(|a, b| a.time.total_cmp(&b.time).then(a.order.cmp(&b.order)));
            released.clear();
            for event in timeline {
                event.actions.retain(|action| match action {
                    Action::ReleasePopulation { population_id, .. } => {
                        released.insert((RampResident::Population, *population_id))
                    }
                    Action::ReleaseFlora { flora_id, .. } => {
                        released.insert((RampResident::Flora, *flora_id))
                    }
                    Action::ReleaseRain { rain_id, .. } => {
                        released.insert((RampResident::Rain, *rain_id))
                    }
                    Action::UpdatePopulation { population_id, .. } => {
                        !released.contains(&(RampResident::Population, *population_id))
                    }
                    Action::UpdateFlora { flora_id, .. } => {
                        !released.contains(&(RampResident::Flora, *flora_id))
                    }
                    Action::UpdateRain { rain_id, .. } => {
                        !released.contains(&(RampResident::Rain, *rain_id))
                    }
                    _ => true,
                });
            }
            events.retain(|e| !e.actions.is_empty());
        }
        Ok(())
    }

    fn cancel_resident_ramps(&mut self, resident: RampResident, id: u64) {
        let at = self.cursor;
        if let Some(scope) = self.parallel_for(resident, id) {
            scope.edits.push((at, ParallelEdit::Release(resident, id)));
        } else {
            self.ramps
                .retain(|&(kind, target_id, _), _| kind != resident || target_id != id);
        }
    }

    fn cancel_inactive_ramps(&mut self) {
        self.ramps.retain(|&(kind, id, _), _| match kind {
            RampResident::Population => self
                .populations
                .get(&id)
                .is_some_and(|p| p.status == PopulationStatus::Live),
            RampResident::Flora => self
                .flora
                .get(&id)
                .is_some_and(|f| f.status == PopulationStatus::Live),
            RampResident::Rain => self
                .rain
                .get(&id)
                .is_some_and(|r| r.status == PopulationStatus::Live),
        });
    }

    fn schedule_ramp(
        &mut self,
        resident: RampResident,
        id: u64,
        name: &'static str,
        ramp: Ramp,
        patch: RampPatch,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        let start = self.cursor;
        let step = ramp.step_sec;
        let steps = ramp.over_sec / step;
        // A decimal multiple such as 0.07 / 0.01 can round just above an integer.
        let count = (steps - f64::EPSILON * steps).ceil().max(1.0) as usize;
        if start + step.min(ramp.over_sec) <= start
            || !(start + ramp.over_sec).is_finite()
            || !steps.is_finite()
        {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "ramp step or end falls outside representable score time".into(),
                position,
            )));
        }
        if count > MAX_RAMP_STEPS {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                format!("ramp exceeds maximum of {MAX_RAMP_STEPS} steps").into(),
                position,
            )));
        }
        let order = self.next_event_order;
        self.next_event_order += 1;
        self.change_ramp(
            (resident, id, name),
            Some(PendingRamp {
                patch,
                start,
                step,
                duration: ramp.over_sec,
                from: ramp.from,
                to: ramp.to,
                exp: ramp.curve == RampCurve::Exp,
                index: 1,
                count,
                order,
                position,
            }),
        );
        Ok(())
    }

    pub(super) fn schedule_population_ramp_patch(
        &mut self,
        handle: PopulationHandle,
        name: &'static str,
        ramp: Ramp,
        patch: RampPatch,
        position: Position,
    ) -> Result<PopulationHandle, Box<EvalAltResult>> {
        // Steps are clamped as the ramp advances; report its endpoints once, here.
        for endpoint in [ramp.from, ramp.to] {
            self.number_check(name, position)
                .population(endpoint as f32)?;
        }
        self.record_harmonic_site(handle.id, name, position);
        let Some(population) = self.populations.get(&handle.id) else {
            self.warn(
                "population_patch",
                format!(
                    "{name} ignored for {} population {}",
                    self.population_absence(handle.id),
                    handle.id
                ),
                position,
            );
            return Ok(handle);
        };
        if population.status != PopulationStatus::Live {
            self.warn(
                "population_patch",
                format!("{name} ignored for inactive population {}", handle.id),
                position,
            );
            return Ok(handle);
        }
        self.schedule_ramp(
            RampResident::Population,
            handle.id,
            name,
            ramp,
            patch,
            position,
        )?;
        Ok(handle)
    }

    pub(super) fn schedule_flora_ramp(
        &mut self,
        handle: FloraHandle,
        name: &'static str,
        ramp: Ramp,
        position: Position,
    ) -> Result<FloraHandle, Box<EvalAltResult>> {
        for endpoint in [ramp.from, ramp.to] {
            validate_flora_numeric(name, endpoint, position, &self.warnings)?;
        }
        let Some(flora) = self.flora.get(&handle.id) else {
            self.warn(
                "flora_update_absent",
                format!(
                    "{name} ignored for {} Flora {}",
                    if handle.id < self.next_flora_id {
                        "inactive"
                    } else {
                        "unknown"
                    },
                    handle.id
                ),
                position,
            );
            return Ok(handle);
        };
        if flora.status != PopulationStatus::Live {
            self.warn(
                "flora_update_inactive",
                format!("{name} ignored for inactive Flora {}", handle.id),
                position,
            );
            return Ok(handle);
        }
        self.schedule_ramp(
            RampResident::Flora,
            handle.id,
            name,
            ramp,
            RampPatch::Flora,
            position,
        )?;
        Ok(handle)
    }

    pub(super) fn schedule_rain_ramp(
        &mut self,
        handle: RainHandle,
        name: &'static str,
        ramp: Ramp,
        position: Position,
    ) -> Result<RainHandle, Box<EvalAltResult>> {
        for endpoint in [ramp.from, ramp.to] {
            super::spec::validate_rain_numeric(name, endpoint, position)?;
        }
        let Some(rain) = self.rain.get(&handle.id) else {
            self.warn(
                "rain_update_absent",
                format!("{name} ignored for unknown Rain {}", handle.id),
                position,
            );
            return Ok(handle);
        };
        if rain.status != PopulationStatus::Live {
            self.warn(
                "rain_update_inactive",
                format!("{name} ignored for inactive Rain {}", handle.id),
                position,
            );
            return Ok(handle);
        }
        self.schedule_ramp(
            RampResident::Rain,
            handle.id,
            name,
            ramp,
            RampPatch::Rain,
            position,
        )?;
        Ok(handle)
    }

    fn advance_cursor_to(
        &mut self,
        next: f64,
        _position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        #[cfg(feature = "native")]
        use std::sync::atomic::Ordering;
        #[cfg(feature = "native")]
        if self.scenario.end == ScenarioEnd::Open
            && let Some(stream) = &self.stream
        {
            #[cfg(test)]
            {
                stream.state.lock().unwrap().script_sizes =
                    (self.populations.len(), self.flora.len(), self.scopes.len());
            }
            if stream.bound_reached.load(Ordering::Acquire) {
                return Err(Self::bound_token());
            }
            let crossed = stream.bound.is_some_and(|bound| next > bound);
            self.cursor = if crossed { stream.bound.unwrap() } else { next };
            if self.cursor > 0.0 {
                stream.set_header(|| self.scenario.clone());
            }
            stream.advance(self.cursor, !crossed);
            if crossed {
                stream.bound_reached.store(true, Ordering::Release);
                return Err(Self::bound_token());
            }
            if stream.script_stop.load(Ordering::Acquire) {
                return Err(
                    EvalAltResult::ErrorTerminated("stopped".into(), Position::NONE).into(),
                );
            }
            return Ok(());
        }
        #[cfg(feature = "native")]
        if let Some(stream) = &self.stream
            && stream.bound.is_some_and(|bound| next > bound)
        {
            stream.past_bound.store(true, Ordering::Release);
        }
        self.cursor = next;
        Ok(())
    }

    fn materialize_ramps_to(
        &mut self,
        target: f64,
        position: Position,
        inclusive: bool,
    ) -> Result<bool, Box<EvalAltResult>> {
        let mut advanced_to_target = false;
        while let Some(step_time) = self
            .ramps
            .values()
            .map(PendingRamp::next_time)
            .min_by(f64::total_cmp)
        {
            if step_time > target || (!inclusive && step_time == target) {
                break;
            }
            #[cfg(feature = "native")]
            if self.scenario.end == ScenarioEnd::Open
                && self
                    .stream
                    .as_ref()
                    .and_then(|s| s.bound)
                    .is_some_and(|bound| step_time > bound)
            {
                break;
            }
            self.advance_cursor_to(step_time, position)?;
            if step_time == target {
                advanced_to_target = true;
            }
            let mut due: Vec<(RampKey, PendingRamp)> = self
                .ramps
                .iter()
                .filter(|(_, r)| r.next_time() == step_time)
                .map(|(&k, r)| (k, r.clone()))
                .collect();
            due.sort_unstable_by_key(|(_, r)| r.order);
            for (key, mut ramp) in due {
                let value = ramp.value();
                ramp.index += 1;
                if ramp.index <= ramp.count {
                    self.ramps.insert(key, ramp.clone());
                } else {
                    self.ramps.remove(&key);
                }
                let (_, id, name) = key;
                match ramp.patch {
                    RampPatch::Population {
                        spec_setter,
                        patch_setter,
                    } => {
                        super::engine::population_live::apply_population_numeric_patch(
                            self,
                            PopulationHandle { id },
                            name,
                            value as f32,
                            spec_setter,
                            patch_setter,
                            ramp.position,
                        )?;
                    }
                    RampPatch::PopulationCrowding => {
                        super::engine::population_live::apply_population_crowding(
                            self,
                            PopulationHandle { id },
                            name,
                            value as f32,
                            None,
                            ramp.position,
                        )?;
                    }
                    RampPatch::PopulationReattackAbove => {
                        super::engine::population_live::apply_population_reattack_above(
                            self,
                            PopulationHandle { id },
                            value as f32,
                            ramp.position,
                        )?;
                    }
                    RampPatch::Flora => {
                        update_flora_numeric(self, FloraHandle { id }, name, value, ramp.position)?;
                    }
                    RampPatch::Rain => {
                        update_rain_numeric(self, RainHandle { id }, name, value, ramp.position)?;
                    }
                }
            }
            if step_time < target {
                self.emit_pending_actions(position);
                self.check_emission()?;
            }
        }
        Ok(advanced_to_target)
    }

    pub(super) fn wait(&mut self, sec: f64, position: Position) -> Result<(), Box<EvalAltResult>> {
        if !sec.is_finite() {
            return Err(EvalAltResult::ErrorRuntime(
                format!("wait() expects a finite number; got {sec}").into(),
                position,
            )
            .into());
        }
        // A difference of times that rounds to just below zero is an ordinary zero.
        if sec < -1e-6 {
            self.warn(
                "number_replaced",
                format!("wait() got {sec}; using 0"),
                position,
            );
        }
        self.emit_pending_actions(position);
        self.check_emission()?;
        let target = self.cursor + sec.max(0.0);
        let advanced_to_target = self.materialize_ramps_to(target, position, true)?;
        if !advanced_to_target {
            self.advance_cursor_to(target, position)?;
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    pub(super) fn bound_token() -> Box<EvalAltResult> {
        EvalAltResult::ErrorTerminated("score bound reached".into(), Position::NONE).into()
    }

    pub(super) fn check_emission(&self) -> Result<(), Box<EvalAltResult>> {
        if let Some(error) = &self.emission_error {
            Err(EvalAltResult::ErrorTerminated(
                error.message.clone().into(),
                error.position.unwrap_or(Position::NONE),
            )
            .into())
        } else {
            Ok(())
        }
    }

    pub(super) fn flush(&mut self, position: Position) {
        self.emit_pending_actions(position);
    }

    pub(super) fn release_population(&mut self, population_id: u64, position: Position) {
        let Some(population) = self.populations.get_mut(&population_id) else {
            self.warn(
                "release_absent",
                if population_id < self.next_population_id {
                    format!("release ignored for inactive population {population_id}")
                } else {
                    format!("release on unknown population {population_id}")
                },
                position,
            );
            return;
        };
        match population.status {
            PopulationStatus::Live => {
                population.pending_release = true;
                population.status = PopulationStatus::ReleasePending;
                self.cancel_resident_ramps(RampResident::Population, population_id);
            }
            PopulationStatus::ReleasePending => {
                self.warn(
                    "release_pending",
                    format!(
                        "release ignored for population {population_id}: release already pending"
                    ),
                    position,
                );
            }
            PopulationStatus::Released => {
                self.warn(
                    "release_inactive",
                    format!("release ignored for inactive population {population_id}"),
                    position,
                );
            }
        }
    }

    pub(super) fn population_absence(&self, id: u64) -> &'static str {
        if id < self.next_population_id {
            "inactive"
        } else {
            "unknown"
        }
    }

    pub(super) fn warn_population_inactive(
        &self,
        population_id: u64,
        label: &str,
        position: Position,
    ) {
        self.warn(
            "population_update_inactive",
            format!("{label} ignored for inactive population {population_id}"),
            position,
        );
    }
}

pub(super) fn filter_harmonic_patch(patch: &mut ControlUpdate) -> [Option<&'static str>; 3] {
    let mut rejected = [None; 3];
    match patch.pitch_apply_mode {
        Some(PitchApplyMode::Glide) => {
            rejected[0] = Some("glide");
            patch.pitch_glide_tau_sec = None;
        }
        Some(PitchApplyMode::GateSnap) => rejected[0] = Some("gate_snap"),
        _ => {}
    }
    if rejected[0].is_some() {
        patch.pitch_apply_mode = None;
    }
    if patch.rearticulate_above_cents.is_some_and(|v| v > 0.0) {
        patch.rearticulate_above_cents = None;
        rejected[1] = Some("reattack_above");
    }
    if patch.freq.take().is_some() {
        rejected[2] = Some("freq");
    }
    rejected
}

pub(super) fn update_rain_numeric(
    ctx: &mut ScriptContext,
    handle: RainHandle,
    name: &'static str,
    value: FLOAT,
    position: Position,
) -> Result<RainHandle, Box<EvalAltResult>> {
    let value = super::spec::validate_rain_numeric(name, value, position)?;
    let Some(rain) = ctx.rain.get_mut(&handle.id) else {
        ctx.warn(
            "rain_update_absent",
            format!("{name} ignored for unknown Rain {}", handle.id),
            position,
        );
        return Ok(handle);
    };
    if rain.status == PopulationStatus::Live {
        let patch = rain.pending_patch.get_or_insert_with(RainPatch::default);
        match name {
            "amp" => patch.amp = Some(value),
            "rate" => patch.rate = Some(value),
            "sway" => patch.sway = Some(value),
            "hit" => patch.hit = Some(value),
            "width" => patch.width = Some(value),
            "ring" => patch.ring = Some(value),
            "follow_meter" => patch.follow_meter = Some(value),
            _ => unreachable!("registered Rain patch parameter"),
        }
    } else {
        ctx.warn(
            "rain_update_inactive",
            format!("{name} ignored for inactive Rain {}", handle.id),
            position,
        );
    }
    Ok(handle)
}

pub(super) fn update_flora_numeric(
    ctx: &mut ScriptContext,
    handle: FloraHandle,
    name: &'static str,
    value: FLOAT,
    position: Position,
) -> Result<FloraHandle, Box<EvalAltResult>> {
    let value = validate_flora_numeric(name, value, position, &ctx.warnings)?;
    let Some(flora) = ctx.flora.get_mut(&handle.id) else {
        ctx.warn(
            "flora_update_absent",
            format!(
                "{name} ignored for {} Flora {}",
                if handle.id < ctx.next_flora_id {
                    "inactive"
                } else {
                    "unknown"
                },
                handle.id
            ),
            position,
        );
        return Ok(handle);
    };
    if flora.status == PopulationStatus::Live {
        let patch = flora.pending_patch.get_or_insert_with(FloraPatch::default);
        match name {
            "pace" => patch.pace = Some(value),
            "amp" => patch.amp = Some(value),
            _ => unreachable!("registered Flora patch parameter"),
        }
    } else {
        ctx.warn(
            "flora_update_inactive",
            format!("{name} ignored for inactive Flora {}", handle.id),
            position,
        );
    }
    Ok(handle)
}

pub(super) fn update_flora_pitch(
    ctx: &mut ScriptContext,
    handle: FloraHandle,
    name: &str,
    mode: PitchApplyMode,
    position: Position,
) -> FloraHandle {
    let Some(flora) = ctx.flora.get_mut(&handle.id) else {
        ctx.warn(
            "flora_pitch_mode_absent",
            format!("{name} ignored for unknown Flora {}", handle.id),
            position,
        );
        return handle;
    };
    if flora.status == PopulationStatus::Live {
        flora
            .pending_patch
            .get_or_insert_with(FloraPatch::default)
            .pitch_apply_mode = Some(mode);
    } else {
        ctx.warn(
            "flora_pitch_mode_inactive",
            format!("{name} ignored for inactive Flora {}", handle.id),
            position,
        );
    }
    handle
}
