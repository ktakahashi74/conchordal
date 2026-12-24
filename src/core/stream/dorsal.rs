/// Energy of the low, middle and high range of each chunk (crossovers near 200 and
/// 3000 Hz), for energy forecasts and displays. Attacks come from `AttackListener`.
#[derive(Clone)]
pub struct DorsalStream {
    // IIR Filter States
    lp_low_state: f32, // ~200Hz
    lp_mid_state: f32, // ~3000Hz
    last_metrics: DorsalMetrics,
    fs: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DorsalMetrics {
    pub e_low: f32,
    pub e_mid: f32,
    pub e_high: f32,
}

impl DorsalStream {
    pub fn new(fs: f32) -> Self {
        Self {
            lp_low_state: 0.0,
            lp_mid_state: 0.0,
            last_metrics: DorsalMetrics::default(),
            fs,
        }
    }

    /// Process an audio chunk synchronously.
    pub fn process(&mut self, audio: &[f32]) {
        if audio.is_empty() {
            return;
        }

        // Coefficients for 1-pole filters
        // Low crossover: 200 Hz
        let alpha_low = 1.0 - (-2.0 * std::f32::consts::PI * 200.0 / self.fs).exp();
        // Mid/High crossover: 3000 Hz
        let alpha_mid = 1.0 - (-2.0 * std::f32::consts::PI * 3000.0 / self.fs).exp();

        let mut e_low = 0.0;
        let mut e_mid = 0.0;
        let mut e_high = 0.0;

        for &x in audio {
            // Low Band
            self.lp_low_state += alpha_low * (x - self.lp_low_state);
            let l = self.lp_low_state;

            // Mid Band boundary
            self.lp_mid_state += alpha_mid * (x - self.lp_mid_state);
            let mh_boundary = self.lp_mid_state;

            let band_l = l;
            let band_m = mh_boundary - l;
            let band_h = x - mh_boundary;

            e_low += band_l * band_l;
            e_mid += band_m * band_m;
            e_high += band_h * band_h;
        }

        // Normalize energy by chunk length
        let inv_len = 1.0 / audio.len() as f32;
        let currents = [e_low * inv_len, e_mid * inv_len, e_high * inv_len];

        self.last_metrics = DorsalMetrics {
            e_low: currents[0],
            e_mid: currents[1],
            e_high: currents[2],
        };
    }

    pub fn last_metrics(&self) -> DorsalMetrics {
        self.last_metrics
    }
}
