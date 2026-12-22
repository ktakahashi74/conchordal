use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TimingAxis {
    Metric,
    Entrained,
    Flow,
}

impl TimingAxis {
    pub(super) fn verb(self) -> &'static str {
        match self {
            Self::Metric => "metric",
            Self::Entrained => "entrained",
            Self::Flow => "flow",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PitchChange {
    GateSnap,
    Glide,
    ReattackAbove(f32),
}

#[derive(Clone, Debug)]
pub(super) struct PopulationSpec {
    pub(super) control: VoiceControl,
    pub(super) respawn_policy: RespawnPolicy,
    pub(super) respawn_settle_strategy: Option<SpawnStrategy>,
    pub(super) respawn_capacity: Option<usize>,
    pub(super) respawn_min_c_level: Option<f32>,
    pub(super) respawn_spacing_cents: f32,
    pub(super) respawn_background_death_rate_per_sec: f32,
    pub(super) timing: Option<TimingAxis>,
    pub(super) sustain: bool,
    pub(super) cycles: Option<u32>,
    pub(super) rest: Option<f32>,
    pub(super) phonation_gate: PhonationGate,
    pub(super) entrainment: Option<f32>,
    pub(super) intrinsic_rate: Option<FLOAT>,
    pub(super) rhythm_role: Option<RhythmRole>,
    pub(super) microtiming: Option<f32>,
    pub(super) measure_accent: Option<f32>,
    pub(super) endurance_sec: Option<f32>,
    pub(super) recovery_sec: Option<f32>,
    pub(super) attack_cost_fraction: Option<f32>,
    pub(super) attack_recharge_fraction: Option<f32>,
    pub(super) continuous_recharge_score_low: Option<f32>,
    pub(super) continuous_recharge_score_high: Option<f32>,
    pub(super) selection_environment: bool,
    pub(super) dissonance_penalty: Option<f32>,
    pub(super) consonance_movement: bool,
    pub(super) pitch_change: Option<PitchChange>,
    pub(super) pitch_core_user_set: bool,
    pub(super) glide_tau: Option<f32>,
    pub(super) viability_scope_user_set: bool,
    pub(super) specified: BTreeMap<&'static str, Position>,
    pub(super) diagnostics: ScriptWarnings,
    pub(super) position: Position,
}

impl PopulationSpec {
    pub(super) fn record_call(
        &mut self,
        name: &'static str,
        position: Position,
        diagnostics: &ScriptWarnings,
    ) {
        self.diagnostics = diagnostics.clone();
        self.position = position;
        self.specified.insert(name, position);
    }

    pub(super) fn warn(&self, message: String) {
        self.diagnostics
            .lock()
            .expect("lock script warnings")
            .push(ScriptWarning {
                kind: "invalid_or_ignored_spec",
                count: 1,
                message,
                position: self.position,
            });
    }

    pub(super) fn preset(body: BodyMethod) -> Self {
        let mut control = VoiceControl::default();
        control.body.method = body;
        control.body.envelope = EnvelopeConfig::for_body_method(body);
        Self {
            control,
            respawn_policy: RespawnPolicy::None,
            respawn_settle_strategy: None,
            respawn_capacity: None,
            respawn_min_c_level: None,
            respawn_spacing_cents: 0.0,
            respawn_background_death_rate_per_sec: 0.0,
            timing: None,
            sustain: false,
            cycles: None,
            rest: None,
            phonation_gate: PhonationGate::default(),
            entrainment: None,
            intrinsic_rate: None,
            rhythm_role: None,
            microtiming: None,
            measure_accent: None,
            endurance_sec: None,
            recovery_sec: None,
            attack_cost_fraction: None,
            attack_recharge_fraction: None,
            continuous_recharge_score_low: None,
            continuous_recharge_score_high: None,
            selection_environment: false,
            dissonance_penalty: None,
            consonance_movement: false,
            pitch_change: None,
            pitch_core_user_set: false,
            glide_tau: None,
            viability_scope_user_set: false,
            specified: BTreeMap::new(),
            diagnostics: Arc::default(),
            position: Position::NONE,
        }
    }

    pub(super) fn release_sec(&self) -> f32 {
        self.control.body.envelope.release_sec.max(0.0)
    }

    pub(super) fn lifecycle_config(&self) -> LifecycleConfig {
        let selection_environment = if self.viability_scope_user_set {
            self.selection_environment
        } else {
            self.continuous_recharge_score_low.is_some()
        };
        LifecycleConfig {
            endurance_sec: self.endurance_sec,
            recovery_sec: self.recovery_sec,
            attack_cost_fraction: self.attack_cost_fraction,
            attack_recharge_fraction: self.attack_recharge_fraction,
            continuous_recharge_score_low: self.continuous_recharge_score_low,
            continuous_recharge_score_high: self.continuous_recharge_score_high,
            selection_environment,
            dissonance_penalty: self.dissonance_penalty.unwrap_or(0.0),
        }
    }

    fn resolve_phonation(&self, control: &mut VoiceControl) -> Result<(), String> {
        if self.rest.is_some() && !(self.sustain && self.cycles.is_some()) {
            return Err(
                "rest() requires sustain() and an explicit finite duration with cycles()".into(),
            );
        }

        let implicit_timing = self.entrainment.is_some()
            || self.rhythm_role.is_some()
            || self.microtiming.is_some()
            || self.measure_accent.is_some();
        let axis = self.timing.or_else(|| {
            if implicit_timing && (!self.sustain || self.rest.is_some()) {
                Some(TimingAxis::Metric)
            } else if self.rest.is_some() {
                Some(TimingAxis::Entrained)
            } else {
                None
            }
        });
        let phonation = &mut control.phonation;
        phonation.gate = self.phonation_gate;
        let Some(axis) = axis else {
            if self.sustain && self.cycles.is_some() {
                return Err(
                    "sustain() with cycles() requires rest() or participation timing".into(),
                );
            }
            if let Some(cycles) = self.cycles {
                phonation.spec.duration = DurationSpec::Gates(cycles);
            }
            return Ok(());
        };

        let (relation, coupling, role, flow_depth, gates) = match axis {
            TimingAxis::Metric => (
                RhythmRelation::Synchronized,
                if self.timing.is_some() { 0.95 } else { 0.5 },
                RhythmRole::Beat,
                0.0,
                DEFAULT_GATE_COUNT,
            ),
            TimingAxis::Entrained => (
                RhythmRelation::Participating,
                0.5,
                RhythmRole::Beat,
                0.0,
                DEFAULT_GATE_COUNT,
            ),
            TimingAxis::Flow => (
                RhythmRelation::Participating,
                0.05,
                RhythmRole::Texture,
                0.65,
                1,
            ),
        };
        let mut timing = CoupledTimingSpec {
            relation,
            coupling: self.entrainment.unwrap_or(coupling),
            role: self.rhythm_role.unwrap_or(role),
            microtiming: self.microtiming.unwrap_or(0.0),
            measure_accent: self.measure_accent.unwrap_or(0.0),
            flow_depth,
            ..CoupledTimingSpec::default()
        };
        if let Some(rate) = self.intrinsic_rate
            && relation == RhythmRelation::Participating
        {
            let max = crate::life::phonation_engine::MAX_ONSET_RATE_HZ as FLOAT;
            if !rate.is_finite() || !(0.01..=max).contains(&rate) {
                return Err(format!(
                    "intrinsic_rate(hz) requires a finite value within 0.01..={max} Hz; these are execution protection limits, not a musically recommended range"
                ));
            }
            timing.base_rate_hz = rate as f32;
        }

        phonation.spec = PhonationSpec {
            timing: PhonationTiming::Coupled(timing.sanitized()),
            duration: if self.sustain {
                DurationSpec::WhileAlive
            } else {
                DurationSpec::Gates(self.cycles.unwrap_or(gates))
            },
            sustain_participation: self.sustain,
        };
        if self.sustain
            && let Some(cycles) = self.cycles
        {
            phonation.finite_duration = Some(DurationSpec::Gates(cycles));
            phonation.rest_periods = Some(self.rest.unwrap_or(0.0));
        }
        if !self.specified.contains_key("tie")
            && self.timing == Some(TimingAxis::Metric)
            && self.sustain
            && control.pitch.mode == PitchMode::Free
        {
            // Keep the existing policy dormant in Glide for a later mode switch.
            phonation.tie = 1.0;
        }
        Ok(())
    }

    pub(super) fn resolve_control(&self) -> Result<VoiceControl, String> {
        let mut control = self.control.clone();
        self.resolve_phonation(&mut control)?;
        if self.consonance_movement && !self.pitch_core_user_set {
            control.pitch.core_kind = PitchCoreKind::HillClimb;
        }
        if let Some(tau) = self.glide_tau.or_else(|| {
            self.consonance_movement
                .then_some(DEFAULT_CONSONANCE_MOVEMENT_GLIDE_TAU_SEC)
        }) {
            control.pitch.set_pitch_glide_tau_sec_clamped(tau);
        }
        let phonation = &control.phonation.spec;
        let mode = match self.pitch_change {
            Some(PitchChange::ReattackAbove(cents)) => {
                control.pitch.set_rearticulate_above_cents_clamped(cents);
                PitchApplyMode::Rearticulate
            }
            Some(PitchChange::GateSnap) => PitchApplyMode::GateSnap,
            Some(PitchChange::Glide) => PitchApplyMode::Glide,
            None if self.glide_tau.is_some()
                || phonation.is_sustained_participation()
                || (self.consonance_movement && phonation.timing == PhonationTiming::None) =>
            {
                PitchApplyMode::Glide
            }
            None => PitchApplyMode::GateSnap,
        };
        control.validate_pitch_mode(mode)?;
        control.pitch.set_pitch_apply_mode(mode);
        Ok(control)
    }

    pub(super) fn set_amp(&mut self, amp: f32) {
        self.control.set_amp_clamped(amp);
    }

    pub(super) fn set_freq(&mut self, freq: f32) {
        self.control.pitch.set_freq_lock_clamped(freq);
    }

    pub(super) fn set_continuous_drive(&mut self, value: f32) {
        self.control.set_continuous_drive_clamped(value);
    }

    pub(super) fn set_crowding(&mut self, strength: f32, sigma_cents: f32) {
        self.control.pitch.set_crowding_strength_clamped(strength);
        self.control
            .pitch
            .set_crowding_sigma_cents_clamped(sigma_cents);
    }

    pub(super) fn set_crowding_strength_only(&mut self, strength: f32) {
        self.control.pitch.set_crowding_strength_clamped(strength);
    }

    pub(super) fn set_routing(&mut self, routing: Routing) {
        self.control.body.routing = routing;
    }

    pub(super) fn set_leave_self_out(&mut self, enabled: bool) {
        self.control.pitch.set_leave_self_out(enabled);
    }

    pub(super) fn set_move_cost_coeff(&mut self, value: f32) {
        self.control.pitch.set_move_cost_coeff_clamped(value);
    }

    pub(super) fn set_respond_to_onsets(&mut self, value: FLOAT) {
        self.control.pitch.respond_to_onsets = if (value as f32).is_finite() && value >= 0.0 {
            value as f32
        } else {
            self.warn(
                "respond_to_onsets() expects a finite nonnegative f32 weight; using 0".into(),
            );
            0.0
        };
    }

    pub(super) fn set_proposal_interval_sec(&mut self, value: f32) {
        self.control.pitch.set_proposal_interval_sec_clamped(value);
    }

    pub(super) fn set_global_peaks(&mut self, count: i64, min_sep_cents: f32) {
        self.control.pitch.set_global_peak_count_clamped(count);
        self.control
            .pitch
            .set_global_peak_min_sep_cents_clamped(min_sep_cents);
    }

    pub(super) fn set_ratio_candidates(&mut self, count: i64) {
        self.control.pitch.set_ratio_candidate_count_clamped(count);
        self.control.pitch.set_use_ratio_candidates(count > 0);
    }

    pub(super) fn set_temperature(&mut self, value: f32) {
        self.control.pitch.set_temperature_clamped(value);
    }

    pub(super) fn set_move_cost_time_scale(
        &mut self,
        name: &str,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        let value = parse_enum(
            "move_cost_time_scale",
            name,
            position,
            &[
                ("legacy", MoveCostTimeScale::LegacyIntegrationWindow),
                ("proposal_interval", MoveCostTimeScale::ProposalInterval),
            ],
        )?;
        self.control.pitch.set_move_cost_time_scale(value);
        Ok(())
    }

    pub(super) fn with_pitch_change(
        mut self,
        change: PitchChange,
        position: Position,
    ) -> Result<Self, Box<EvalAltResult>> {
        let conflict = match (self.pitch_change, change) {
            (Some(PitchChange::GateSnap), PitchChange::Glide)
            | (Some(PitchChange::Glide), PitchChange::GateSnap) => Some("gate_snap() and glide()"),
            (Some(PitchChange::GateSnap), PitchChange::ReattackAbove(_))
            | (Some(PitchChange::ReattackAbove(_)), PitchChange::GateSnap) => {
                Some("gate_snap() and reattack_above()")
            }
            (Some(PitchChange::Glide), PitchChange::ReattackAbove(_))
            | (Some(PitchChange::ReattackAbove(_)), PitchChange::Glide) => {
                Some("zero-argument glide() and reattack_above()")
            }
            _ if matches!(change, PitchChange::GateSnap) && self.glide_tau.is_some() => {
                Some("gate_snap() and glide(tau)")
            }
            _ => None,
        };
        if let Some(conflict) = conflict {
            return Err(EvalAltResult::ErrorRuntime(
                format!("pitch change conflict: {conflict} cannot be combined").into(),
                position,
            )
            .into());
        }
        self.pitch_change = Some(change);
        Ok(self)
    }

    pub(super) fn set_tie(&mut self, value: f32) {
        self.control.phonation.tie = crate::core::float::sanitize01(value);
    }

    pub(super) fn set_articulation_persistence(&mut self, value: f32) {
        self.control.phonation.articulation_persistence = crate::core::float::sanitize01(value);
    }

    pub(super) fn set_consonance_movement(&mut self) {
        self.consonance_movement = true;
        self.control.pitch.mode = PitchMode::Free;
    }

    pub(super) fn set_anchor(&mut self) {
        self.consonance_movement = false;
        self.control.pitch.mode = PitchMode::Lock;
    }

    pub(super) fn set_pitch_core(
        &mut self,
        name: &str,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        let value = parse_enum(
            "pitch_core",
            name,
            position,
            &[
                ("hill_climb", PitchCoreKind::HillClimb),
                ("peak_sampler", PitchCoreKind::PeakSampler),
            ],
        )?;
        self.pitch_core_user_set = true;
        self.control.pitch.core_kind = value;
        Ok(())
    }

    pub(super) fn warn_timbre_noop_if_needed(&self, label: &str) {
        if matches!(self.control.body.method, BodyMethod::Sine) {
            self.warn(format!("{label}() is a no-op for sine bodies"));
        }
    }

    pub(super) fn set_brightness(&mut self, brightness: f32) {
        self.control.set_timbre_brightness_clamped(brightness);
        self.warn_timbre_noop_if_needed("brightness");
    }

    pub(super) fn set_attack_noise(&mut self, db: f32) {
        if self.control.body.method != BodyMethod::Harmonic {
            self.warn("attack_noise() applies to harmonic bodies".into());
            return;
        }
        if !(-80. ..=0.).contains(&db) {
            self.warn("attack_noise() clamps to -80..0 dB; -80 dB and NaN switch it off".into());
        }
        let gain = if db.is_nan() || db <= -80. {
            0.
        } else {
            10f32.powf(db.min(0.) / 20.)
        };
        self.control.body.timbre.attack_noise = gain;
    }

    pub(super) fn set_spread(&mut self, spread: f32) {
        self.control.set_timbre_spread_clamped(spread);
        self.warn_timbre_noop_if_needed("spread");
    }

    pub(super) fn set_motion(&mut self, cents: f32) {
        if self.control.body.method != BodyMethod::Harmonic {
            self.warn("motion() applies to harmonic bodies".into());
            return;
        }
        if !(0.0..=crate::scenario::control::MAX_TIMBRE_MOTION_CENTS).contains(&cents) {
            self.warn(
                "motion() clamps to 0..200 cents RMS; negative or NaN values switch it off".into(),
            );
        }
        self.control.set_timbre_motion_clamped(cents);
    }

    pub(super) fn set_unison(&mut self, value: INT) {
        self.control.set_timbre_unison_clamped(value);
        self.warn_timbre_noop_if_needed("unison");
    }

    pub(super) fn set_modes(&mut self, pattern: ModePattern) {
        self.control.body.modes = Some(pattern);
        self.warn_timbre_noop_if_needed("modes");
    }

    pub(super) fn set_entrainment(&mut self, strength: f32) {
        self.entrainment = Some(sanitize01(strength));
    }

    pub(super) fn set_rhythm_role(
        &mut self,
        name: &str,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        let value = parse_enum(
            "rhythm_role",
            name,
            position,
            &[
                ("beat", RhythmRole::Beat),
                ("subdivision", RhythmRole::Subdivision),
                ("accent", RhythmRole::Accent),
                ("texture", RhythmRole::Texture),
            ],
        )?;
        self.rhythm_role = Some(value);
        Ok(())
    }

    pub(super) fn set_microtiming(&mut self, amount: f32) {
        let amount = if amount.is_finite() {
            amount.clamp(-0.5, 0.5)
        } else {
            0.0
        };
        self.microtiming = Some(amount);
    }

    pub(super) fn set_measure_accent(&mut self, amount: f32) {
        self.measure_accent = Some(sanitize01(amount));
    }

    /// Withhold the voice's first onset until perceived consonance reaches the
    /// low bound of its consonance-viability window (`consonance_viability()`,
    /// or 0.0 -- always viable -- if that window was never set), then latch
    /// open for good.
    pub(super) fn set_phonate_when_viable(&mut self) {
        self.phonation_gate = PhonationGate::WhenViable;
    }

    pub(super) fn set_rest_on_habituation(&mut self, value: f32) {
        self.control.phonation.rest_on_habituation = value;
    }

    pub(super) fn set_sway(&mut self, value: f32) {
        let clamped = if value.is_finite() {
            value.clamp(0.0, 4.0)
        } else {
            0.0
        };
        if clamped != value {
            self.warn("sway() expects octaves in [0, 4]; clamped (non-finite becomes 0)".into());
        }
        self.control.phonation.sway = clamped;
    }

    pub(super) fn set_rest(&mut self, periods: f32) {
        self.rest = Some(crate::core::float::sanitize_nonnegative_finite(periods));
    }

    pub(super) fn set_endurance(&mut self, sec: f32) {
        if sec.is_finite() && sec > 0.0 {
            self.endurance_sec = Some(sec);
        } else {
            self.warn("endurance() expects finite seconds greater than zero".to_string());
        }
    }

    pub(super) fn set_recovery(&mut self, sec: f32) {
        if sec.is_finite() && sec > 0.0 {
            self.recovery_sec = Some(sec);
        } else {
            self.warn("recovery() expects finite seconds greater than zero".to_string());
        }
    }

    pub(super) fn set_attack_cost_fraction(&mut self, value: f32) {
        if value.is_finite() && value >= 0.0 {
            self.attack_cost_fraction = Some(value);
        } else {
            self.warn("attack_cost_fraction() expects a finite non-negative value".to_string());
        }
    }

    pub(super) fn set_attack_recharge_fraction(&mut self, value: f32) {
        if value.is_finite() && value >= 0.0 {
            self.attack_recharge_fraction = Some(value);
        } else {
            self.warn("attack_recharge_fraction() expects a finite non-negative value".to_string());
        }
    }

    pub(super) fn set_consonance_viability(&mut self, low: f32, high: f32) {
        if !low.is_finite() || !high.is_finite() {
            self.warn("consonance_viability() expects finite thresholds".to_string());
            return;
        }
        self.continuous_recharge_score_low = Some(low);
        self.continuous_recharge_score_high = Some(high);
    }

    pub(super) fn set_viability_scope(
        &mut self,
        name: &str,
        position: Position,
    ) -> Result<(), Box<EvalAltResult>> {
        let value = parse_enum(
            "viability_scope",
            name,
            position,
            &[("environment", true), ("total", false)],
        )?;
        self.viability_scope_user_set = true;
        self.selection_environment = value;
        Ok(())
    }

    pub(super) fn set_dissonance_penalty(&mut self, value: f32) {
        if value.is_finite() && value >= 0.0 {
            self.dissonance_penalty = Some(value);
        } else {
            self.warn("dissonance_penalty() expects a finite non-negative value".to_string());
        }
    }

    pub(super) fn set_adsr(&mut self, a: f32, d: f32, s: f32, r: f32) {
        self.control.body.envelope = EnvelopeConfig {
            attack_sec: a.max(0.0),
            decay_sec: d.max(0.0),
            sustain_level: sanitize01(s),
            release_sec: r.max(0.0),
        };
    }

    pub(super) fn set_respawn_random(&mut self) {
        self.respawn_policy = RespawnPolicy::Random;
    }

    pub(super) fn set_respawn_hereditary(&mut self, sigma_oct: f32) {
        let sigma_oct = if sigma_oct.is_finite() {
            sigma_oct.max(0.0)
        } else {
            0.0
        };
        self.respawn_policy = RespawnPolicy::Hereditary { sigma_oct };
    }

    pub(super) fn set_respawn_consonance(&mut self) {
        self.respawn_policy = RespawnPolicy::PeakBiased {
            config: RespawnPeakBiasConfig {
                min_separation_cents: self.respawn_spacing_cents,
                ..RespawnPeakBiasConfig::default()
            },
        };
    }

    pub(super) fn set_respawn_spacing(&mut self, cents: f32) {
        self.respawn_spacing_cents = if cents.is_finite() {
            cents.max(0.0)
        } else {
            0.0
        };
        if let RespawnPolicy::PeakBiased { config } = &mut self.respawn_policy {
            config.min_separation_cents = self.respawn_spacing_cents;
        }
    }

    pub(super) fn set_respawn_settle_strategy(&mut self, strategy: SpawnStrategy) {
        self.respawn_settle_strategy = Some(strategy);
    }

    pub(super) fn set_respawn_capacity(&mut self, value: INT) {
        self.respawn_capacity = Some(value.max(1) as usize);
    }

    pub(super) fn set_respawn_min_c_level(&mut self, value: f32) {
        self.respawn_min_c_level = Some(sanitize01(value));
    }

    pub(super) fn set_respawn_background_death_rate(&mut self, value: f32) {
        self.respawn_background_death_rate_per_sec = value.max(0.0);
    }
}

#[cfg(feature = "research")]
impl PopulationSpec {
    pub(super) fn set_phrase_boundary(&mut self, value: FLOAT) {
        self.control.phonation.research.phrase_boundary = if value.is_finite() && value >= 0.0 {
            value
        } else {
            self.warn("phrase_boundary() expects a finite nonnegative weight; using 0".into());
            0.0
        };
    }

    pub(super) fn set_follow_own_sequence(&mut self, value: FLOAT) {
        self.control.pitch.research.follow_own_sequence = if value.is_finite() && value >= 0.0 {
            value
        } else {
            self.warn("follow_own_sequence() expects a finite nonnegative weight; using 0".into());
            0.0
        };
    }

    pub(super) fn set_melodic_continuity(&mut self, value: FLOAT) {
        self.control.pitch.research.melodic_continuity = if value.is_finite() && value >= 0.0 {
            value
        } else {
            self.warn("melodic_continuity() expects a finite nonnegative weight; using 0".into());
            0.0
        };
    }

    pub(super) fn set_follow_tonal_context(&mut self, value: FLOAT) {
        self.control.pitch.research.follow_tonal_context = if value.is_finite() && value >= 0.0 {
            value
        } else {
            self.warn("follow_tonal_context() expects a finite nonnegative weight; using 0".into());
            0.0
        };
    }

    pub(super) fn set_dwell(&mut self, value: FLOAT) {
        if !(value as f32).is_finite() || value < 0.0 {
            self.warn(
                "dwell() expects a finite nonnegative f32 weight; clamped (non-finite becomes 0)"
                    .into(),
            );
        }
        self.control.pitch.research.dwell = if (value as f32).is_finite() {
            value.max(0.0) as f32
        } else {
            0.0
        };
    }

    pub(super) fn set_tail_roughness_aversion(&mut self, value: f32) {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            self.warn("tail_roughness_aversion() expects a finite weight in [0, 1]; clamped (infinities saturate, NaN becomes 0)".into());
        }
        self.control.pitch.research.tail_roughness_aversion = crate::core::float::sanitize01(value);
    }

    pub(super) fn set_syncopate(&mut self, amount: f32) {
        self.control.phonation.research.syncopate = if amount.is_finite() && amount >= 0.0 {
            amount
        } else {
            self.warn("syncopate() expects a finite nonnegative weight; ignored".into());
            0.0
        };
    }
}

#[derive(Clone, Debug)]
pub struct PopulationSpecHandle {
    pub(super) spec: PopulationSpec,
}

#[derive(Clone, Debug)]
pub struct PopulationHandle {
    pub(super) id: u64,
}

#[derive(Clone, Debug, Default)]
pub(super) struct FloraSpecHandle {
    pub(super) spec: FloraSpec,
    pub(super) tone: Option<FloraTone>,
    pub(super) pitch_change: Option<FloraPitchChange>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloraPitchChange {
    Glide,
    Reattack,
}

impl From<FloraPitchChange> for PitchApplyMode {
    fn from(change: FloraPitchChange) -> Self {
        match change {
            FloraPitchChange::Glide => Self::Glide,
            FloraPitchChange::Reattack => Self::Rearticulate,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct FloraHandle {
    pub(super) id: u64,
}

#[derive(Clone, Debug)]
pub(super) struct RainSpecHandle {
    pub(super) spec: RainSpec,
}

#[derive(Clone, Debug)]
pub(super) struct RainHandle {
    pub(super) id: u64,
}

pub(super) fn validate_rain_numeric(
    name: &str,
    value: FLOAT,
    position: Position,
) -> Result<f32, Box<EvalAltResult>> {
    if name == "follow_meter" {
        // No upper bound: the focus saturates inside the Rain (MAX_METER_KAPPA).
        if !value.is_finite() || value < 0.0 || !(value as f32).is_finite() {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "Rain follow_meter must be finite and non-negative".into(),
                position,
            )));
        }
        return Ok(value as f32);
    }
    let (min, max) = match name {
        "amp" | "hit" => (0.0, 1.0),
        "fade" => (0.0, 60.0),
        "rate" => (0.0, crate::life::rain::MAX_RAIN_RATE as FLOAT),
        // Beyond four octaves the swayed rate spends most of its time at zero or at the
        // work bound.
        "sway" => (0.0, 4.0),
        // Five octaves either side of a centre covers the audible band from any centre.
        "width" => (0.0, 5.0),
        // At 16x the longest decay (20 Hz, 6 sd) stays near 56 s, far below the ~350 s
        // where the f32 decay factor rounds to 1.
        "ring" => (0.0, 4.0),
        "object_decay" => (0.01, 30.0),
        _ => unreachable!("registered Rain parameter"),
    };
    if !value.is_finite() || !(min..=max).contains(&value) {
        return Err(Box::new(EvalAltResult::ErrorRuntime(
            format!("Rain {name} must be finite and within [{min}, {max}]").into(),
            position,
        )));
    }
    Ok(value as f32)
}

impl RainSpecHandle {
    pub(super) fn with_numeric(
        mut self,
        name: &str,
        value: FLOAT,
        position: Position,
    ) -> Result<Self, Box<EvalAltResult>> {
        let value = validate_rain_numeric(name, value, position)?;
        match name {
            "amp" => self.spec.amp = value,
            "fade" => self.spec.fade_sec = value,
            "rate" => self.spec.rate = value,
            "sway" => self.spec.sway = value,
            "hit" => self.spec.hit = value,
            "width" => self.spec.width = value,
            "ring" => self.spec.ring = value,
            "follow_meter" => self.spec.follow_meter = value,
            "object_decay" => self.spec.object_decay = value,
            _ => unreachable!("registered Rain spec parameter"),
        }
        Ok(self)
    }
}

pub(super) fn validate_flora_numeric(
    name: &str,
    value: FLOAT,
    position: Position,
    diagnostics: &ScriptWarnings,
) -> Result<f32, Box<EvalAltResult>> {
    if name == "rest_on_habituation" || name == "respond_to_onsets" {
        let converted = value as f32;
        if !converted.is_finite() || value < 0.0 {
            diagnostics
                .lock()
                .expect("lock script warnings")
                .push(ScriptWarning {
                    kind: "flora_parameter",
                    count: 1,
                    message: format!(
                        "Flora {name} expects a finite nonnegative f32 weight; using 0"
                    ),
                    position,
                });
            return Ok(0.0);
        }
        return Ok(converted);
    }
    if name == "pace" {
        let min = crate::scenario::FLORA_PACE_MIN as FLOAT;
        let max = f32::MAX as FLOAT;
        let clamped = if value.is_nan() {
            min
        } else {
            value.clamp(min, max)
        };
        if value != clamped {
            diagnostics
                .lock()
                .expect("lock script warnings")
                .push(ScriptWarning {
                    kind: "flora_parameter", count: 1, message: format!(
                        "Flora pace {value} clamped to {clamped}; expected a finite f32 value >= {min}"
                    ),
                    position,
                });
        }
        return Ok(clamped as f32);
    }
    let (min, max) = match name {
        "amp" => (0.0, 1.0),
        "fade" => (0.0, 60.0),
        _ => unreachable!("registered Flora parameter"),
    };
    if !value.is_finite() {
        return Err(Box::new(EvalAltResult::ErrorRuntime(
            format!("Flora {name} must be finite before and after f32 conversion").into(),
            position,
        )));
    }
    if !(min..=max).contains(&value) {
        return Err(Box::new(EvalAltResult::ErrorRuntime(
            format!("Flora {name} must be within [{min}, {max}]").into(),
            position,
        )));
    }
    let converted = value as f32;
    if !converted.is_finite() {
        return Err(Box::new(EvalAltResult::ErrorRuntime(
            format!("Flora {name} must be finite before and after f32 conversion").into(),
            position,
        )));
    }
    Ok(converted)
}

impl FloraSpecHandle {
    pub(super) fn with_numeric(
        mut self,
        name: &str,
        value: FLOAT,
        position: Position,
        diagnostics: &ScriptWarnings,
    ) -> Result<Self, Box<EvalAltResult>> {
        let value = validate_flora_numeric(name, value, position, diagnostics)?;
        match name {
            "pace" => self.spec.pace = value,
            "amp" => self.spec.amp = value,
            "fade" => self.spec.fade_sec = value,
            "rest_on_habituation" => self.spec.rest_on_habituation = value,
            "respond_to_onsets" => self.spec.respond_to_onsets = value,
            _ => unreachable!("registered Flora spec parameter"),
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RampCurve {
    Linear,
    Exp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp {
    pub(super) from: f64,
    pub(super) to: f64,
    pub(super) over_sec: f64,
    pub(super) curve: RampCurve,
    pub(super) step_sec: f64,
}

impl Ramp {
    pub(super) fn new(
        from: f64,
        to: f64,
        over_sec: f64,
        position: Position,
    ) -> Result<Self, Box<EvalAltResult>> {
        if ![from, to, over_sec].into_iter().all(f64::is_finite)
            || over_sec <= 0.0
            || !(to - from).is_finite()
        {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "ramp(from, to, over) requires finite endpoints and over > 0".into(),
                position,
            )));
        }
        Ok(Self {
            from,
            to,
            over_sec,
            curve: RampCurve::Linear,
            step_sec: 1.0,
        })
    }

    pub(super) fn linear(mut self) -> Self {
        self.curve = RampCurve::Linear;
        self
    }

    pub(super) fn exp(mut self, position: Position) -> Result<Self, Box<EvalAltResult>> {
        if self.from <= 0.0 || self.to <= 0.0 || !(self.to / self.from).is_finite() {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "ramp().exp() requires positive finite endpoints with a finite ratio".into(),
                position,
            )));
        }
        self.curve = RampCurve::Exp;
        Ok(self)
    }

    pub(super) fn step(
        mut self,
        step_sec: f64,
        position: Position,
    ) -> Result<Self, Box<EvalAltResult>> {
        if !step_sec.is_finite() || step_sec <= 0.0 {
            return Err(Box::new(EvalAltResult::ErrorRuntime(
                "ramp().step(seconds) requires a finite value > 0".into(),
                position,
            )));
        }
        self.step_sec = step_sec;
        Ok(self)
    }
}
