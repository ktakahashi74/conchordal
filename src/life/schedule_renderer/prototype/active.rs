use super::*;

impl ScheduleRenderer {
    pub(crate) fn phase3_enabled(&self) -> bool {
        self.prototype.enabled()
    }

    #[inline]
    pub(super) fn retire_prototype_sources(&mut self, now: Tick) {
        if self.phase3_enabled() {
            self.retire_closed_sources(now);
        }
    }

    #[inline]
    pub(super) fn enable_prototype_tone(&self, tone: &mut Tone) {
        if self.phase3_enabled() {
            tone.enable_phase3();
        }
    }

    pub(super) fn retire_closed_sources(&mut self, now: Tick) {
        #[cfg(test)]
        if self.sample_major_oracle {
            self.retire_closed_sources_oracle(now);
            return;
        }
        let mut idx = 0;
        while idx < self.tones.active.len() {
            let (key, generation) = {
                let k = self.tones.active[idx].0;
                (k, k.generation)
            };
            let range = self.tones.source_range(key.source_id);
            // Generations may interleave in ToneKey order; evaluate each group once.
            if self.tones.active[range.start..idx]
                .iter()
                .any(|(k, _)| k.generation == generation)
            {
                idx += 1;
                continue;
            }
            let residual = self.tones.active[range.clone()]
                .iter()
                .filter(|(k, _)| k.generation == generation)
                .filter_map(|(_, rt)| rt.tone.residual_bound(now))
                .sum::<f64>();
            if residual <= f64::from(crate::life::voice::Voice::AMP_EPS) {
                for (k, rt) in &mut self.tones.active[range] {
                    if k.generation == generation && rt.tone.residual_bound(now).is_some() {
                        rt.tone.retire_phase3();
                    }
                }
            }
            idx += 1;
        }
    }

    #[cfg(test)]
    fn retire_closed_sources_oracle(&mut self, now: Tick) {
        let mut idx = 0;
        while idx < self.tones.active.len() {
            let (key, generation) = {
                let k = self.tones.active[idx].0;
                (k, k.generation)
            };
            let range = self.tones.source_range(key.source_id);
            let residual = self.tones.active[range.clone()]
                .iter()
                .filter(|(k, _)| k.generation == generation)
                .filter_map(|(_, rt)| rt.tone.residual_bound(now))
                .sum::<f64>();
            if residual <= f64::from(crate::life::voice::Voice::AMP_EPS) {
                for (k, rt) in &mut self.tones.active[range] {
                    if k.generation == generation && rt.tone.residual_bound(now).is_some() {
                        rt.tone.retire_phase3();
                    }
                }
            }
            idx += 1;
        }
    }
}
