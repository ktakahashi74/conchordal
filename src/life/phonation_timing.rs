use super::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateBoundary {
    pub gate: u64,
    pub tick: Tick,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ThetaGrid {
    pub boundaries: Vec<GateBoundary>,
}

impl ThetaGrid {
    #[cfg(test)]
    pub fn from_candidates(candidates: &[CandidatePoint]) -> Self {
        let mut grid = Self::default();
        grid.rebuild_from_candidates(candidates);
        grid
    }

    /// Rebuild the grid in place, reusing the boundary buffer. Runs every hop on
    /// the audio thread, so it must not allocate once warm.
    /// Input candidates must be sorted by tick ascending.
    pub fn rebuild_from_candidates(&mut self, candidates: &[CandidatePoint]) {
        debug_assert!(
            candidates.windows(2).all(|p| p[0].tick <= p[1].tick),
            "candidates must be sorted by tick"
        );
        self.boundaries.clear();
        let mut last_gate: Option<u64> = None;
        let mut last_tick = None;
        for candidate in candidates {
            if let Some(prev_gate) = last_gate {
                if candidate.gate < prev_gate {
                    // A clock emitting a decreasing gate is a producer bug. Drop
                    // the candidate instead of aborting the performance; dev
                    // builds trip the assert. A repeated gate is legitimate and
                    // is skipped silently below.
                    debug_assert!(false, "candidate gates must be non-decreasing");
                    continue;
                }
                if candidate.gate == prev_gate || candidate.gate != prev_gate.saturating_add(1) {
                    continue;
                }
                if last_tick.is_some_and(|t| candidate.tick < t) {
                    continue;
                }
            }
            self.boundaries.push(GateBoundary {
                gate: candidate.gate,
                tick: candidate.tick,
            });
            last_gate = Some(candidate.gate);
            last_tick = Some(candidate.tick);
        }
    }

    fn boundaries_for_gate(&self, gate: u64) -> Option<(GateBoundary, GateBoundary)> {
        if self.boundaries.is_empty() {
            return None;
        }
        let start_gate = self.boundaries[0].gate;
        let idx = gate.checked_sub(start_gate)? as usize;
        let next_idx = idx.checked_add(1)?;
        let b0 = *self.boundaries.get(idx)?;
        let b1 = *self.boundaries.get(next_idx)?;
        if b0.gate != gate || b1.gate != gate.saturating_add(1) {
            return None;
        }
        Some((b0, b1))
    }

    /// Returns a tick by rounding the interpolated position, clamping interior phases away from
    /// gate boundary ticks.
    pub fn tick_at(&self, gate: u64, phase_in_gate: f32) -> Option<Tick> {
        let (b0, b1) = self.boundaries_for_gate(gate)?;
        let phase = phase_in_gate.clamp(0.0, 1.0);
        if phase > 0.0 && phase < 1.0 && b1.tick <= b0.tick.saturating_add(1) {
            return None;
        }
        let dt = b1.tick.saturating_sub(b0.tick) as f64;
        let tick_f = b0.tick as f64 + dt * phase as f64;
        let tick = tick_f.round() as Tick;
        if phase > 0.0 && phase < 1.0 {
            let lo = b0.tick.saturating_add(1);
            let hi = b1.tick.saturating_sub(1);
            if lo > hi {
                return None;
            }
            return Some(tick.clamp(lo, hi));
        }
        Some(tick)
    }

    /// Extend the gate grid up to `target_gate_plus_1`. `fixed_period`, when set,
    /// extends at a constant tick spacing (the coupling clock's nominal onset
    /// period) so a note-off lands on the same grid that generated the onset.
    /// When `None`, the grid follows the adaptive theta (a `ThetaGate` clock).
    /// Using theta to extend a coupling-clock voice would make its note length
    /// drift with theta.
    pub fn ensure_boundaries_until(
        &mut self,
        ctx: &CoreTickCtx,
        target_gate_plus_1: u64,
        fixed_period: Option<f64>,
    ) {
        let Some(mut last) = self.boundaries.last().copied() else {
            return;
        };
        if last.gate >= target_gate_plus_1 {
            return;
        }
        let mut cursor_tick = last.tick;
        let mut next_gate = last.gate.saturating_add(1);
        let mut added = 0u64;
        while last.gate < target_gate_plus_1 && added < MAX_EXTRA_GATES {
            let mut next_tick = match fixed_period {
                Some(period) => {
                    let step = (period.round() as Tick).max(1);
                    cursor_tick.saturating_add(step)
                }
                None => {
                    // The cursor is already a gate boundary, so the next gate
                    // is a full theta cycle away, not the frame's phase remainder.
                    let mut theta = ctx.rhythms.subdivision;
                    theta.phase = 0.0;
                    match next_gate_tick(cursor_tick, ctx.fs, &theta, 0.0) {
                        Some(tick) => tick,
                        None => break,
                    }
                }
            };
            // Failsafe: if the clock still returns a non-advancing tick, force monotonic progress.
            if next_tick <= cursor_tick {
                next_tick = cursor_tick.saturating_add(1);
            }
            if next_tick <= cursor_tick {
                break;
            }
            let boundary = GateBoundary {
                gate: next_gate,
                tick: next_tick,
            };
            self.boundaries.push(boundary);
            last = boundary;
            cursor_tick = next_tick;
            next_gate = next_gate.saturating_add(1);
            added += 1;
        }
    }
}
