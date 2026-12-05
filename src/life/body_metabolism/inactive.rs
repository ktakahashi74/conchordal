use crate::config::AppConfig;
use crate::core::landscape::{Landscape, LandscapeParams};
use crate::core::meter::MeterState;
use crate::core::stream::analysis::AnalysisGeometry;
use crate::core::timebase::Tick;
use crate::life::schedule_renderer::{SiteBuses, SourcePcm};
use crate::life::sound::BodyKind;
use crate::life::voice::Voice;

#[derive(Default)]
pub(crate) struct BodyMetabolismPort;

impl BodyMetabolismPort {
    #[inline(always)]
    pub(crate) fn from_config(_: &AppConfig, _: &AnalysisGeometry, _: &LandscapeParams) -> Self {
        Self
    }

    #[inline(always)]
    pub(crate) fn prepare_sites(&mut self, _: Option<&SiteBuses>) {}

    #[inline(always)]
    pub(crate) fn prepare(&mut self, _: &[Voice], _: Tick, _: &LandscapeParams) {}

    #[inline(always)]
    pub(crate) fn source_pcm(&mut self) -> &mut [SourcePcm] {
        &mut []
    }

    #[inline(always)]
    pub(crate) fn observe_at_sites(
        &mut self,
        _: Tick,
        _: &[f32],
        _: Option<&SiteBuses>,
        _: &LandscapeParams,
    ) {
    }

    #[inline(always)]
    pub(crate) fn try_commit(
        &mut self,
        _: &mut Voice,
        _: f32,
        _: &MeterState,
        _: &Landscape,
    ) -> bool {
        false
    }

    #[inline(always)]
    #[expect(
        dead_code,
        reason = "Only the research body model queries factory conformance"
    )]
    pub(crate) fn model_kind(_: BodyKind, _: bool) -> Option<BodyKind> {
        None
    }
}
