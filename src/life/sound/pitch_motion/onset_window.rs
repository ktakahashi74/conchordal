use super::*;

impl MotionClock {
    /// Sample-accurate sum of held fractional offsets over `[birth, end)`, in samples.
    pub(in crate::life::sound) fn integral(self, end: u64, fs: f32, cents_rms: f32) -> f64 {
        if !cents_rms.is_finite() || cents_rms <= 0.0 {
            return 0.0;
        }
        let age = end.saturating_sub(self.birth);
        let n_blocks = age / PERIOD;
        let rem_samples = age % PERIOD;
        let base_blocks = Self::min_blocks(fs);
        let mut total_samples = 0.0;
        for octave in 0..OCTAVES {
            let width = base_blocks << octave;
            let width_f = width as f64;
            let full_segs = n_blocks / width;
            let rem_b = n_blocks % width;

            let full_blocks = if full_segs > 0 {
                let u_m = self.noise_point(octave, full_segs);
                let u_m1 = self.noise_point(octave, full_segs + 1);
                let u_0 = self.noise_point(octave, 0);
                let u_1 = self.noise_point(octave, 1);
                0.5 * (width_f + 1.0) * (u_m - u_0) + 0.5 * (width_f - 1.0) * (u_m1 - u_1)
            } else {
                0.0
            };

            let partial_blocks = if rem_b > 0 {
                let u0 = self.noise_point(octave, full_segs);
                let u1 = self.noise_point(octave, full_segs + 1);
                let u2 = self.noise_point(octave, full_segs + 2);
                let v0 = u1 - u0;
                let v1 = u2 - u1;
                let rem_f = rem_b as f64;
                let tri = rem_f * (rem_f - 1.0) / (2.0 * width_f);
                (rem_f - tri) * v0 + tri * v1
            } else {
                0.0
            };

            let tail = if rem_samples > 0 {
                rem_samples as f64 * self.octave_value(octave, n_blocks, width)
            } else {
                0.0
            };

            total_samples += PERIOD as f64 * (full_blocks + partial_blocks) + tail;
        }
        f64::from(cents_rms) * CENTS_TO_FRAC_UNIT_RMS * total_samples
    }
}
