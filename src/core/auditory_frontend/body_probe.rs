use super::*;

pub(crate) struct SpectralFrameView<'a> {
    pub subjective_intensity: &'a [f32],
}

impl AuditoryFrontEnd {
    // Unselected bodies still advance the filter and hop-statistic history.
    pub(crate) fn skip(&mut self, pcm: &[f32]) {
        self.bank.read_hop(pcm);
        self.missing_samples = self.missing_samples.saturating_sub(pcm.len());
    }
}
