use super::*;

impl Voice {
    /// The representative recipe of I11-1 §4.2, frozen from what this Voice would
    /// emit now. `None` unless a participation clock configures onset comparison.
    pub(crate) fn footprint_recipe(&self, fs: f32) -> Option<crate::life::onset_footprint::Recipe> {
        let (hold_sec, adsr) = self.phonation_engine.footprint_hold()?;
        let phonation_mode = self.phonation_engine.mode;
        // The sway phase advances every hop; left live it changes the identity every hop
        // and every record goes stale. Pin it as `representative_body_recipe` does.
        let mut modulator = self.drone_sway.spec();
        if let RenderModulatorSpec::DroneSway { phase, .. } = &mut modulator {
            *phase = 0.0;
        }
        Some(crate::life::onset_footprint::Recipe {
            renderer_phase3: false,
            body: self.body_snapshot(),
            freq_hz: self.body.base_freq_hz(),
            hold: if matches!(phonation_mode, PhonationMode::Hold) {
                Tick::MAX
            } else {
                (f64::from(hold_sec) * f64::from(fs)).round() as Tick
            },
            adsr,
            modulator,
            smoothing_tau_sec: Self::PHONATION_UPDATE_SMOOTH_TAU_SEC,
            fs,
        })
    }
}
