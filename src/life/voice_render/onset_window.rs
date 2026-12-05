use super::*;

impl Voice {
    pub(crate) fn representative_body_recipe(
        &self,
        fs: f32,
        hold: Tick,
    ) -> crate::life::onset_footprint::Recipe {
        let mut modulator = self.drone_sway.spec();
        if let RenderModulatorSpec::DroneSway { phase, .. } = &mut modulator {
            *phase = 0.0;
        }
        crate::life::onset_footprint::Recipe {
            renderer_phase3: false,
            body: self.body_snapshot(),
            freq_hz: self.body.base_freq_hz(),
            hold,
            adsr: self.voice_adsr,
            modulator,
            smoothing_tau_sec: Self::PHONATION_UPDATE_SMOOTH_TAU_SEC,
            fs,
        }
    }
}
