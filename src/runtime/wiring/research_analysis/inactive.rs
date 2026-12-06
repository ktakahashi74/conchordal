use super::{AnalysisStream, Scenario};

pub(super) struct AnalysisSetup;

impl AnalysisSetup {
    #[inline(always)]
    pub(super) fn new(_: &Scenario) -> Self {
        Self
    }

    #[inline(always)]
    pub(super) fn values_support(&self, _: &Scenario) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn retains_support_history(&self) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn initialize_support(&self, _: &mut AnalysisStream) {}

    #[inline(always)]
    pub(super) fn initialize_tonal(&mut self, _: &Scenario, _: f32, _: &mut AnalysisStream) {}

    #[inline(always)]
    pub(super) fn with_listener_tonal(&self, stream: AnalysisStream) -> AnalysisStream {
        stream
    }
}

#[cfg(feature = "native")]
pub(super) fn needs_tonal(_: &Scenario) -> bool {
    false
}
