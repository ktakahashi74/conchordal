//! Shared author-rule onset-response integrator: a heard onset-history rise `rho`
//! credits `weight * tau * rho` extra clock seconds, spent at most `weight * dt`
//! per step. Shared by Voice deliberation (`PitchController`) and Flora (`Respond`).

use crate::core::habituation::HabituationParams;

#[inline]
pub(crate) fn satiation_tau(params: HabituationParams) -> f64 {
    f64::from(params.satiation_sec) / std::f64::consts::LN_10
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct OnsetResponseCore {
    pub(crate) weight: f32,
    /// Cumulative per-observation maximum rise of the listened history.
    pub(crate) rise_sum: f64,
    /// Cumulative extra clock seconds spent.
    pub(crate) extra_sec: f64,
    pub(crate) pending: f64,
    pub(crate) listening_bins: u32,
    #[serde(skip)]
    pub(crate) tau: f64,
    #[serde(skip)]
    pub(crate) prev_scan: Vec<f32>,
    #[serde(skip)]
    pub(crate) prev_end: u64,
    #[serde(skip)]
    pub(crate) primed: bool,
}

impl OnsetResponseCore {
    pub(crate) fn new(weight: f32, bins: usize) -> Self {
        Self {
            weight,
            rise_sum: 0.0,
            extra_sec: 0.0,
            pending: 0.0,
            listening_bins: 0,
            tau: satiation_tau(HabituationParams::default()),
            prev_scan: vec![0.0; bins],
            prev_end: 0,
            primed: false,
        }
    }

    pub(crate) fn configure(&mut self, params: HabituationParams) {
        self.tau = satiation_tau(params);
    }

    /// Discards previous history on grid resize; the next known observation re-primes.
    pub(crate) fn reset_grid(&mut self, bins: usize) {
        self.prev_scan.clear();
        self.prev_scan.resize(bins, 0.0);
        self.primed = false;
    }

    /// Record a freshly observed peak rise across `listening_bins`.
    /// When `credit` is false (e.g., Voice post-move protection), the rise is
    /// still tallied in `rise_sum` without crediting `pending`.
    #[inline]
    pub(crate) fn credit_rise(&mut self, rise: f32, listening_bins: u32, credit: bool) {
        self.listening_bins = listening_bins;
        self.rise_sum += f64::from(rise);
        if credit {
            self.pending += f64::from(self.weight) * self.tau * f64::from(rise);
        }
    }

    /// Spend up to `weight * dt_sec` from pending extra time.
    /// When `blocked` is true, pending extra time is cleared and 0.0 is returned.
    #[inline]
    pub(crate) fn spend(&mut self, dt_sec: f64, blocked: bool) -> f64 {
        let spend = if blocked {
            self.pending = 0.0;
            0.0
        } else {
            let spend = self.pending.min(f64::from(self.weight) * dt_sec);
            self.pending -= spend;
            spend
        };
        self.extra_sec += spend;
        spend
    }
}
