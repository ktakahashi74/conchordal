//! Shared Voice-agnostic phase oscillator entrained to the heard beat, plus
//! the renewal inter-onset interval generator.
//!
//! Used by Voice metric timing, Flora lane opportunities, and shared
//! `HarmonicRhythm` opportunities.

use std::f32::consts::TAU;

use rand::{RngExt, SeedableRng, rngs::SmallRng};

use crate::core::meter::MeterBand;
use crate::core::timebase::Tick;

/// Upper bound on a clock's effective onset rate. Caps candidate density so a
/// pathological base/meter rate cannot collapse the period to ~1 tick and emit
/// a candidate at every sample.
pub(crate) const MAX_ONSET_RATE_HZ: f32 = 200.0;

/// Strength of the phase pull toward the shared meter beat. Kept at 1.0 so the
/// effective-frequency factor `1 + lock * PULL_K * err` stays in `[0.5, 1.5]`
/// (with `lock` in `[0,1]` and `err` in `[-0.5, 0.5]`) and the phase advances
/// monotonically.
pub(crate) const COUPLING_PULL_K: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidatePoint {
    pub tick: Tick,
    pub gate: u64,
}

/// Renewal inter-onset interval used by free-running and flow clocks: a regular
/// period when `depth == 0`, and a clustered, gappy non-metric texture as
/// `depth` rises. The spread is bounded relative to the requested interval; the
/// only absolute bound is the onset-rate cap.
pub(crate) fn flow_next_ioi(
    mean_rate_hz: f32,
    depth: f32,
    cluster_remaining: &mut u8,
    rng: &mut SmallRng,
) -> f32 {
    let mean_rate_hz = if mean_rate_hz.is_finite() {
        mean_rate_hz.clamp(0.01, MAX_ONSET_RATE_HZ)
    } else {
        1.0
    };
    let base_ioi = 1.0 / mean_rate_hz;
    let depth = depth.clamp(0.0, 1.0);

    if depth <= f32::EPSILON {
        *cluster_remaining = 0;
        return base_ioi;
    }

    let mult = if *cluster_remaining > 0 {
        *cluster_remaining = cluster_remaining.saturating_sub(1);
        rng.random_range(0.30..0.62)
    } else {
        let p_cluster = 0.05 + 0.17 * depth;
        let p_gap = 0.04 + 0.10 * depth;
        let draw = rng.random_range(0.0..1.0);
        if draw < p_cluster {
            *cluster_remaining = rng.random_range(1..=2);
            rng.random_range(0.34..0.72)
        } else if draw < p_cluster + p_gap {
            rng.random_range(1.18..1.72)
        } else {
            let local = rng.random_range(-1.0..1.0) + rng.random_range(-1.0..1.0);
            (0.22 * depth * local).exp().clamp(0.58, 1.58)
        }
    };
    (base_ioi * mult).max(1.0 / MAX_ONSET_RATE_HZ)
}

/// Phase oscillator that entrains integer cycle crossings toward a heard
/// `MeterBand` beat with strength `coupling` in `[0, 1]`.
#[derive(Clone, Debug)]
pub(crate) struct BeatClock {
    pub(crate) coupling: f32,
    pub(crate) base_rate_hz: f32,
    pub(crate) flow_depth: f32,
    pub(crate) microtiming: f32,
    /// Monotonic oscillator phase in cycles.
    pub(crate) phase: f64,
    /// Intrinsic onset rate for the current interval, redrawn at each crossing
    /// (constant when `flow_depth == 0`).
    pub(crate) intrinsic_rate_hz: f32,
    /// Last effective rate, used to estimate a nominal period.
    pub(crate) last_f_eff_hz: f32,
    pub(crate) last_phase_dot: Option<f32>,
    pub(crate) rate_bounds: Option<(f32, f32)>,
    pub(crate) last_cross_phase: Option<f64>,
    pub(crate) cluster_remaining: u8,
    pub(crate) rng: SmallRng,
    pub(crate) gate_index: u64,
    pub(crate) has_gate: bool,
}

impl BeatClock {
    pub(crate) fn new(
        coupling: f32,
        base_rate_hz: f32,
        flow_depth: f32,
        microtiming: f32,
        seed: u64,
    ) -> Self {
        let base_rate_hz = if base_rate_hz.is_finite() {
            base_rate_hz.clamp(0.01, MAX_ONSET_RATE_HZ)
        } else {
            1.0
        };
        let flow_depth = flow_depth.clamp(0.0, 1.0);
        let mut rng = SmallRng::seed_from_u64(seed ^ 0xC0D1_4E55_7A1C_0911);
        let mut cluster_remaining = 0u8;
        let first_ioi = flow_next_ioi(base_rate_hz, flow_depth, &mut cluster_remaining, &mut rng);
        // Random initial phase so free-running voices placed together do not all
        // fire on the same tick before the meter entrains them.
        let phase: f64 = rng.random_range(0.0..1.0);
        Self {
            coupling: coupling.clamp(0.0, 1.0),
            base_rate_hz,
            flow_depth,
            microtiming: if microtiming.is_finite() {
                microtiming
            } else {
                0.0
            },
            phase,
            intrinsic_rate_hz: (1.0 / first_ioi).clamp(0.01, MAX_ONSET_RATE_HZ),
            last_f_eff_hz: base_rate_hz,
            last_phase_dot: None,
            rate_bounds: None,
            last_cross_phase: None,
            cluster_remaining,
            rng,
            gate_index: 0,
            has_gate: false,
        }
    }

    pub(crate) fn scene_origin(mut self) -> Self {
        self.phase = 0.0;
        self
    }

    pub(crate) fn phase_cycles(&self) -> f64 {
        self.phase
    }

    pub(crate) fn nominal_period_ticks(&self, fs: f32) -> Option<f64> {
        if fs.is_finite() && fs > 0.0 {
            Some((fs as f64 / self.last_f_eff_hz.max(0.01) as f64).max(1.0))
        } else {
            None
        }
    }

    pub(crate) fn velocity(&self, beat: MeterBand) -> (f32, f32, f32) {
        let conf = beat.confidence.clamp(0.0, 1.0);
        let lock = (self.coupling * conf).clamp(0.0, 1.0);
        let f_band = {
            let f = beat.freq_hz;
            if f.is_finite() && f > 0.0 { f } else { 2.0 }
        };
        // Meter beat phase in cycles, [0,1); microtiming offsets the lock target.
        let target_frac = ((beat.phase / TAU) + self.microtiming).rem_euclid(1.0);

        let f_intrinsic = self.intrinsic_rate_hz.max(0.01);
        let mut f_eff = (1.0 - lock) * f_intrinsic + lock * f_band;
        if !f_eff.is_finite() {
            f_eff = f_intrinsic;
        }
        f_eff = f_eff.clamp(0.01, MAX_ONSET_RATE_HZ);

        let my_frac = self.phase.rem_euclid(1.0) as f32;
        let raw_err = target_frac - my_frac;
        let err = raw_err - raw_err.round(); // signed phase error in [-0.5, 0.5]
        let mut phase_dot = f_eff * (1.0 + lock * COUPLING_PULL_K * err);
        if !phase_dot.is_finite() || phase_dot <= 0.0 {
            phase_dot = f_eff.max(0.01);
        }

        if let Some((lo, hi)) = self.rate_bounds {
            phase_dot = phase_dot.clamp(lo, hi);
        }
        (f_eff, phase_dot, my_frac)
    }

    pub(crate) fn gather(
        &mut self,
        fs: f32,
        interval: std::ops::Range<Tick>,
        beat: MeterBand,
        out: &mut Vec<CandidatePoint>,
    ) {
        self.gather_subdivided(fs, interval, beat, out, None);
    }

    pub(crate) fn gather_subdivided(
        &mut self,
        fs: f32,
        interval: std::ops::Range<Tick>,
        beat: MeterBand,
        out: &mut Vec<CandidatePoint>,
        mut subdivisions: Option<(u8, &mut Vec<CandidatePoint>)>,
    ) {
        let (now_tick, frame_end) = (interval.start, interval.end);
        if !fs.is_finite() || fs <= 0.0 || frame_end <= now_tick {
            return;
        }
        let end_tick = frame_end;
        let frame_end = frame_end as f64;
        let mut cursor = now_tick as f64;
        // Defensive bound on in-hop crossings (degenerate rates only).
        let mut guard = 0u32;
        loop {
            guard += 1;
            if guard > 100_000 {
                break;
            }
            let (f_eff, phase_dot, my_frac) = self.velocity(beat);
            self.last_f_eff_hz = f_eff;
            self.last_phase_dot = Some(phase_dot);

            // Cycles to the next integer crossing (a full cycle when on a beat).
            let frac_to_next = 1.0 - my_frac as f64;
            let dt_cross_sec = frac_to_next / phase_dot as f64;
            let cross_tick = cursor + dt_cross_sec * fs as f64;
            // Observe fractional crossings without changing the beat's phase or renewal RNG.
            if let Some((ratio, points)) = &mut subdivisions {
                let ratio = f64::from(*ratio);
                let half_sample = 0.5 * phase_dot as f64 / fs as f64;
                let mut next = ((self.phase - half_sample) * ratio).ceil();
                while next / ratio < self.phase.floor() + 1.0 {
                    if next.rem_euclid(ratio) != 0.0 {
                        let tick =
                            cursor + (next / ratio - self.phase) / phase_dot as f64 * fs as f64;
                        if tick >= cross_tick || tick.round() >= frame_end {
                            break;
                        }
                        if tick.round() >= now_tick as f64 {
                            points.push(CandidatePoint {
                                tick: tick.round() as Tick,
                                gate: self.gate_index,
                            });
                        }
                    }
                    next += 1.0;
                }
            }
            if !cross_tick.is_finite() || cross_tick >= frame_end {
                let remaining_sec = (frame_end - cursor) / fs as f64;
                if remaining_sec > 0.0 {
                    self.phase += phase_dot as f64 * remaining_sec;
                }
                break;
            }

            let adv_sec = (cross_tick - cursor) / fs as f64;
            self.phase += phase_dot as f64 * adv_sec;
            // Land exactly on the integer to stop floating drift accumulating.
            self.phase = self.phase.round();
            self.last_cross_phase = Some(self.phase);

            let tick = (cross_tick.round() as Tick).clamp(now_tick, end_tick - 1);
            if self.has_gate {
                self.gate_index = self.gate_index.saturating_add(1);
            } else {
                self.has_gate = true;
            }
            out.push(CandidatePoint {
                tick,
                gate: self.gate_index,
            });

            if let Some((_, points)) = &mut subdivisions {
                points.push(CandidatePoint {
                    tick,
                    gate: self.gate_index,
                });
            }

            // Renewal: redraw the intrinsic rate for the next interval.
            let ioi = flow_next_ioi(
                self.base_rate_hz,
                self.flow_depth,
                &mut self.cluster_remaining,
                &mut self.rng,
            );
            self.intrinsic_rate_hz = (1.0 / ioi).clamp(0.01, MAX_ONSET_RATE_HZ);
            cursor = cross_tick;
        }
    }
}
