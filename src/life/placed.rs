//! The runtime contract shared by placed non-Voice sources (Flora, Rain). Storage stays
//! concrete; only the repeated runtime loops go through this trait, always Flora first.
use super::flora::Flora;
use super::rain::Rain;
use crate::core::landscape::Landscape;
use crate::core::stream::loo::{ObservationRequest, OwnerKey};
use crate::core::timebase::Tick;
use crate::viewdata::HabitatFrame;

pub(crate) trait PlacedSource {
    fn owner(&self) -> OwnerKey;
    fn site_id(&self) -> u32;
    /// What the source's self-excluded observer computes; `None` when it needs none.
    fn observation_request(&self, spatial: bool) -> Option<ObservationRequest>;
    /// The source's own habitat PCM of the last hop, removed from what it observes.
    fn own_habitat_pcm(&self) -> &[f32];
    fn render_add(&mut self, presentation: &mut [f32], habitat: &mut [f32]);
    fn release_at_scenario_end(&mut self);
    fn remaining_tail_ticks(&self) -> Tick;
    fn is_finished(&self) -> bool;
    /// The source's site must keep an onset history.
    fn needs_onset_history(&self) -> bool {
        false
    }
    /// Append the source's display primitives; `landscape` is the source's site.
    fn collect_habitat(&self, landscape: &Landscape, out: &mut HabitatFrame);
}

/// Flora before Rain: the order fixes the f32 habitat sum.
pub(crate) fn chain_mut<'a>(
    flora: &'a mut [Flora],
    rain: &'a mut [Rain],
) -> impl Iterator<Item = &'a mut dyn PlacedSource> {
    flora
        .iter_mut()
        .map(|f| f as &mut dyn PlacedSource)
        .chain(rain.iter_mut().map(|r| r as &mut dyn PlacedSource))
}

impl PlacedSource for Flora {
    fn owner(&self) -> OwnerKey {
        super::owner::flora(self.id)
    }

    fn site_id(&self) -> u32 {
        Flora::site_id(self)
    }

    fn observation_request(&self, spatial: bool) -> Option<ObservationRequest> {
        let hr = self.needs_hr_observer();
        Some(ObservationRequest {
            hr,
            onset_history: spatial && self.needs_external_onsets(),
            resource_power: true,
            level: hr,
            ..Default::default()
        })
    }

    fn own_habitat_pcm(&self) -> &[f32] {
        &self.habitat_pcm
    }

    fn render_add(&mut self, presentation: &mut [f32], habitat: &mut [f32]) {
        Flora::render_add(self, presentation, habitat);
    }

    fn release_at_scenario_end(&mut self) {
        Flora::release_at_scenario_end(self);
    }

    fn remaining_tail_ticks(&self) -> Tick {
        self.remaining_release_ticks()
    }

    fn is_finished(&self) -> bool {
        Flora::is_finished(self)
    }

    fn needs_onset_history(&self) -> bool {
        Flora::needs_onset_history(self)
    }

    fn collect_habitat(&self, landscape: &Landscape, out: &mut HabitatFrame) {
        Flora::collect_habitat(self, landscape, out);
    }
}

impl PlacedSource for Rain {
    fn owner(&self) -> OwnerKey {
        super::owner::rain(self.id())
    }

    fn site_id(&self) -> u32 {
        Rain::site_id(self)
    }

    fn observation_request(&self, _spatial: bool) -> Option<ObservationRequest> {
        self.needs_observer().then(|| ObservationRequest {
            hr: true,
            density_mass: true,
            ..Default::default()
        })
    }

    /// Impacts only: the Rain's resonant objects stay in the field it observes.
    fn own_habitat_pcm(&self) -> &[f32] {
        self.drops_habitat_pcm()
    }

    fn render_add(&mut self, presentation: &mut [f32], habitat: &mut [f32]) {
        Rain::render_add(self, presentation, habitat);
    }

    fn release_at_scenario_end(&mut self) {
        Rain::release_at_scenario_end(self);
    }

    fn remaining_tail_ticks(&self) -> Tick {
        self.remaining_release_ticks()
    }

    fn is_finished(&self) -> bool {
        Rain::is_finished(self)
    }

    fn collect_habitat(&self, landscape: &Landscape, out: &mut HabitatFrame) {
        Rain::collect_habitat(self, landscape, out);
    }
}
