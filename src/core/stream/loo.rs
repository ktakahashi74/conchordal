//! PCM self-removal before the shared nonlinear perception pipeline.
use super::analysis::AnalysisStream;
use crate::core::landscape::LandscapeParams;
#[cfg(feature = "native")]
use crate::handoff::Sender;
use std::sync::Arc;

/// Opaque identity of one observing source. `core` compares it whole and never
/// interprets the namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct OwnerKey {
    pub namespace: u8,
    pub id: u64,
    pub generation: u32,
}

/// What one source's self-excluded observer computes. Everything except the tonal
/// context is read once, when the observer is born.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ObservationRequest {
    /// Self-excluded H/R stream.
    pub hr: bool,
    /// Attack history without own PCM; requires `hr`.
    pub onset_history: bool,
    /// Self-excluded physical power scan for Flora resources.
    pub resource_power: bool,
    /// Publish the consonance density mass; requires `hr`.
    pub density_mass: bool,
    /// Publish a consonance level scan; requires `hr`.
    pub level: bool,
    #[cfg(feature = "research")]
    pub tonal_context: Option<bool>,
    #[cfg(feature = "loo-diagnostic")]
    pub diagnostic: bool,
}

// Keep the common case (same owners in the same order) linear and allocation
// free. Only a change of membership/order needs a search of the unused tail.
pub(crate) fn align_owner<T>(
    slots: &mut Vec<T>,
    at: usize,
    owner: OwnerKey,
    key: impl Fn(&T) -> OwnerKey,
    create: impl FnOnce() -> T,
) -> bool {
    if slots.get(at).is_some_and(|slot| key(slot) == owner) {
        return false;
    }
    if let Some(offset) = slots[at..].iter().position(|slot| key(slot) == owner) {
        slots.swap(at, at + offset);
        false
    } else {
        let last = slots.len();
        slots.push(create());
        slots.swap(at, last);
        true
    }
}

pub(crate) struct SourcePcm {
    pub owner: OwnerKey,
    pub request: ObservationRequest,
    pub site_id: u32,
    pub habitat: Vec<f32>,
}

pub(crate) struct SitePcm {
    pub id: u32,
    /// The site's physical power scan is observed.
    pub resource_power: bool,
    /// The site keeps an energy history and feeds body metabolism.
    pub site_energy_and_metabolism: bool,
    pub onset: bool,
    #[cfg(feature = "research")]
    pub tonal: bool,
    pub samples: Vec<f32>,
}

pub(crate) type CaptureStorage = (Vec<SourcePcm>, Vec<SitePcm>);

pub(crate) struct PcmPacket {
    pub sites: Vec<SitePcm>,
    pub sources: Vec<SourcePcm>,
    #[cfg(feature = "native")]
    pub recycle: Sender<CaptureStorage>,
}

#[cfg(feature = "native")]
impl Drop for PcmPacket {
    fn drop(&mut self) {
        let _ = self.recycle.try_send((
            std::mem::take(&mut self.sources),
            std::mem::take(&mut self.sites),
        ));
    }
}

/// Self-excluded H/R perception of one source.
#[derive(Clone, Debug)]
pub(crate) struct Perception {
    pub(crate) support: Option<Arc<crate::core::harmonic_support::Snapshot>>,
    pub h_scan: Vec<f32>,
    pub r_scan: Vec<f32>,
    pub score_scan: Arc<[f32]>,
    /// Attack history without own PCM; `None` unless the source requested it.
    pub onset_habituation_state_scan: Option<Arc<[f32]>>,
    pub onset_habituation_end: u64,
    pub onset_habituation_known: bool,
}

impl Perception {
    pub(crate) fn revalue(
        &mut self,
        space: &crate::core::log2space::Log2Space,
        params: &LandscapeParams,
    ) {
        space.assert_scan_len_named(&self.h_scan, "loo_h_scan");
        space.assert_scan_len_named(&self.r_scan, "loo_r_scan");
        space.assert_scan_len_named(&self.score_scan, "loo_score_scan");
        let kernel = params.consonance_field_kernel();
        for ((out, &h), &r) in Arc::make_mut(&mut self.score_scan)
            .iter_mut()
            .zip(&self.h_scan)
            .zip(&self.r_scan)
        {
            *out = kernel.score(h, r);
        }
    }
}

/// One source's observation; each part is present only when requested.
#[derive(Clone, Debug)]
pub(crate) struct Observation {
    pub owner: OwnerKey,
    /// `ObservationRequest::hr`.
    pub perception: Option<Perception>,
    /// `ObservationRequest::resource_power`.
    pub power_scan: Option<Vec<f32>>,
    /// `ObservationRequest::density_mass`.
    pub mass_scan: Option<Vec<f32>>,
    /// `ObservationRequest::level`.
    pub level_scan: Option<Vec<f32>>,
}

impl Observation {
    pub(crate) fn revalue(
        &mut self,
        space: &crate::core::log2space::Log2Space,
        params: &LandscapeParams,
    ) {
        let Some(perception) = &mut self.perception else {
            return;
        };
        perception.revalue(space, params);
        if let Some(level_scan) = &mut self.level_scan {
            space.assert_scan_len_named(level_scan, "loo_level_scan");
            for (level, &score) in level_scan.iter_mut().zip(perception.score_scan.iter()) {
                *level = params.consonance_representation.level(score);
            }
        }
        if let Some(mass_scan) = &mut self.mass_scan {
            space.assert_scan_len_named(mass_scan, "loo_mass_scan");
            crate::core::landscape::consonance_density_mass_scan(
                space,
                params.consonance_density_kernel(),
                params.harmonicity_preference,
                &perception.h_scan,
                &perception.r_scan,
                mass_scan,
            );
        }
    }
}

#[cfg(feature = "research")]
#[derive(Clone, Debug)]
pub(crate) struct TonalObservation {
    pub owner: OwnerKey,
    pub shared: bool,
    pub excluded: bool,
    pub snapshot: Option<Arc<crate::core::tonal_context::Snapshot>>,
}

pub(crate) struct Observer {
    pub owner: OwnerKey,
    request: ObservationRequest,
    /// Since birth this observer has heard exactly what the stream it belongs to hears,
    /// so that stream's results are its own and it keeps no analysis; `split` ends this.
    shared: bool,
    stream: Option<AnalysisStream>,
    /// Bank-only power for a source that requests resource power without H/R.
    power: Option<crate::core::auditory_frontend::PowerObserver>,
    pcm: Vec<f32>,
    #[cfg(feature = "research")]
    research: ResearchObserver,
}

#[cfg(feature = "research")]
#[derive(Default)]
struct ResearchObserver {
    tonal: Option<crate::core::tonal_context::Context>,
    tonal_ownership: Option<bool>,
    tonal_shared: bool,
}

impl Observer {
    /// An observer with its own analysis, continuing `before_birth`'s front-end history.
    #[cfg(test)]
    pub(crate) fn new(
        owner: OwnerKey,
        request: ObservationRequest,
        before_birth: &AnalysisStream,
    ) -> Self {
        let mut observer = Self::sharing(owner, request, before_birth.hop_samples());
        observer.split(before_birth);
        observer
    }

    /// An observer that shares its stream's analysis until it hears different PCM;
    /// see `observe` and `snapshot_in`.
    pub(crate) fn sharing(owner: OwnerKey, request: ObservationRequest, hop: usize) -> Self {
        Self {
            owner,
            request,
            shared: true,
            stream: None,
            power: None,
            pcm: vec![0.0; hop],
            #[cfg(feature = "research")]
            research: Default::default(),
        }
    }

    /// Continue with an own analysis from `before`, the shared stream before it processes
    /// anything this observer would not. Both paths continue the front-end history; with
    /// H/R, resource power comes from the observer stream's own bank.
    pub(crate) fn split(&mut self, before: &AnalysisStream) {
        if !self.shared {
            return;
        }
        self.shared = false;
        let request = self.request;
        self.power = (request.resource_power && !request.hr).then(|| before.resource_observer());
        self.stream = request.hr.then(|| {
            before
                .voice_observer(request.onset_history)
                .with_power(request.resource_power)
        });
    }

    #[cfg(test)]
    pub(crate) fn is_shared(&self) -> bool {
        self.shared
    }

    #[cfg(test)]
    pub(crate) fn process(&mut self, mix: &[f32], own: &[f32]) {
        self.remove_own(mix, own);
        self.process_input(mix, own, None);
    }

    /// One hop of `stream`'s `input`, before `stream` processes it. `own` is the source's
    /// own PCM, or with `spatial` what the source hears at its place.
    pub(crate) fn observe(
        &mut self,
        stream: &AnalysisStream,
        input: &[f32],
        own: &[f32],
        spatial: bool,
    ) {
        if spatial {
            self.pcm.copy_from_slice(own);
        } else {
            self.remove_own(input, own);
        }
        self.process_input(input, own, Some(stream));
    }

    fn remove_own(&mut self, mix: &[f32], own: &[f32]) {
        assert_eq!(mix.len(), self.pcm.len(), "LOO complete mix hop");
        assert_eq!(own.len(), self.pcm.len(), "LOO complete own hop");
        for ((out, &mix), &own) in self.pcm.iter_mut().zip(mix).zip(own) {
            *out = mix - own;
        }
    }

    // `_own` reaches only the loo-diagnostic oracle.
    fn process_input(&mut self, mix: &[f32], _own: &[f32], shared_stream: Option<&AnalysisStream>) {
        #[cfg(feature = "research")]
        if let Some(tonal) = &mut self.research.tonal {
            tonal.process(if self.research.tonal_ownership == Some(true) {
                &self.pcm
            } else {
                mix
            });
        }
        if self.shared {
            let stream = shared_stream.expect("a shared observer hears through its stream");
            let same = self
                .pcm
                .iter()
                .zip(mix)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            #[cfg(feature = "loo-diagnostic")]
            let same = same && !self.request.diagnostic;
            if same && stream.serves_observer(&self.request) {
                return;
            }
            self.split(stream);
        }
        if let Some(stream) = &mut self.stream {
            #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
            if self.request.diagnostic
                && crate::runtime::room_performance::oracle::mode() == "power"
            {
                stream.oracle_own(_own, true);
                stream.process(mix);
                return;
            }
            stream.process(&self.pcm);
        }
        if let Some(power) = &mut self.power {
            power.process(&self.pcm);
        }
    }

    #[cfg(test)]
    pub(crate) fn last(&self) -> &crate::core::landscape::Landscape {
        self.stream.as_ref().unwrap().last()
    }

    pub(crate) fn gap_to(&mut self, sample: u64) {
        assert!(
            !self.shared,
            "split a shared observer before its stream gaps"
        );
        #[cfg(feature = "research")]
        if let Some(tonal) = &mut self.research.tonal {
            tonal.invalidate();
        }
        if let Some(power) = &mut self.power {
            power.reset();
        }
        if let Some(stream) = &mut self.stream {
            stream.gap_to(sample);
        }
    }

    pub(crate) fn reset(&mut self) {
        assert!(
            !self.shared,
            "split a shared observer before its stream resets"
        );
        #[cfg(feature = "research")]
        if let Some(tonal) = &mut self.research.tonal {
            tonal.invalidate();
        }
        if let Some(stream) = &mut self.stream {
            stream.reset();
        }
        if let Some(power) = &mut self.power {
            power.reset();
        }
    }
    pub(crate) fn update(&mut self, update: crate::core::landscape::LandscapeUpdate) {
        if let Some(stream) = &mut self.stream {
            stream.apply_update(update);
        }
    }

    pub(crate) fn snapshot(&self) -> Observation {
        assert!(!self.shared, "a shared observer reads its stream");
        let frame = self.stream.as_ref().map(AnalysisStream::last);
        Observation {
            owner: self.owner,
            perception: self.stream.as_ref().map(|_| self.perception()),
            power_scan: match (&self.power, &self.stream) {
                (Some(power), _) => power.power(),
                (None, Some(stream)) => stream.resource_power(),
                (None, None) => None,
            }
            .map(<[f32]>::to_vec),
            mass_scan: frame
                .filter(|_| self.request.density_mass)
                .map(|frame| frame.acoustic.consonance_density_mass.clone()),
            level_scan: frame
                .filter(|_| self.request.level)
                .map(|frame| vec![0.0; frame.acoustic.space.n_bins()]),
        }
    }

    /// `snapshot` for an observer of `stream`, after `stream` processed the hop. A shared
    /// observer reads `stream`'s results with the parts its own analysis would lack.
    pub(crate) fn snapshot_in(&self, stream: &AnalysisStream) -> Observation {
        if !self.shared {
            return self.snapshot();
        }
        let request = self.request;
        let frame = stream.last();
        Observation {
            owner: self.owner,
            perception: request.hr.then(|| {
                perception_of(
                    frame,
                    stream
                        .observer_support_active()
                        .then(|| frame.harmonic.support.clone())
                        .flatten(),
                    request.onset_history && stream.has_onset_history(),
                )
            }),
            power_scan: request
                .resource_power
                .then(|| stream.resource_power())
                .flatten()
                .map(<[f32]>::to_vec),
            mass_scan: (request.hr && request.density_mass)
                .then(|| frame.acoustic.consonance_density_mass.clone()),
            level_scan: (request.hr && request.level)
                .then(|| vec![0.0; frame.acoustic.space.n_bins()]),
        }
    }

    pub(crate) fn perception(&self) -> Perception {
        let frame = self.stream.as_ref().unwrap().last();
        perception_of(frame, frame.harmonic.support.clone(), true)
    }
}

#[cfg(feature = "research")]
impl Observer {
    pub(crate) fn configure_tonal(
        &mut self,
        before: &AnalysisStream,
        ownership: Option<bool>,
        birth: bool,
    ) {
        if ownership == self.research.tonal_ownership {
            return;
        }
        self.research.tonal_ownership = ownership;
        self.research.tonal_shared = birth && ownership == Some(false);
        self.research.tonal = if ownership.is_some() && !self.research.tonal_shared {
            before.new_tonal_observer(birth)
        } else {
            None
        };
    }

    pub(crate) fn tonal_snapshot(&self) -> Option<TonalObservation> {
        self.research
            .tonal_ownership
            .map(|excluded| TonalObservation {
                owner: self.owner,
                shared: self.research.tonal_shared,
                excluded,
                snapshot: self.research.tonal.as_ref().and_then(|s| s.snapshot()),
            })
    }
}

/// The perception published from `frame`; without `onset`, no attack history.
fn perception_of(
    frame: &crate::core::landscape::Landscape,
    support: Option<Arc<crate::core::harmonic_support::Snapshot>>,
    onset: bool,
) -> Perception {
    let acoustic = &frame.acoustic;
    let h_scan: Vec<_> = acoustic
        .harmonicity
        .iter()
        .map(|&x| crate::core::float::sanitize01(x))
        .collect();
    let r_scan = acoustic.roughness01.clone();
    let score_scan = h_scan
        .iter()
        .zip(&r_scan)
        .map(|(&h, &r)| acoustic.consonance_kernel.score(h, r))
        .collect();
    Perception {
        support,
        h_scan,
        r_scan,
        score_scan,
        onset_habituation_state_scan: (onset && !acoustic.onset_habituation_state_scan.is_empty())
            .then(|| acoustic.onset_habituation_state_scan.clone()),
        onset_habituation_end: if onset {
            acoustic.onset_habituation_end
        } else {
            0
        },
        onset_habituation_known: onset && acoustic.onset_habituation_known,
    }
}

/// Test identities with the namespace values the runtime uses for Voice and Flora.
#[cfg(test)]
pub(crate) mod test_support {
    use super::{ObservationRequest, OwnerKey};

    pub(crate) fn voice(id: u64, generation: u32) -> OwnerKey {
        OwnerKey {
            namespace: 0,
            id,
            generation,
        }
    }

    pub(crate) fn voice_request(onset_history: bool) -> ObservationRequest {
        ObservationRequest {
            hr: true,
            onset_history,
            ..Default::default()
        }
    }

    pub(crate) fn flora(id: u64) -> OwnerKey {
        OwnerKey {
            namespace: 1,
            id,
            generation: 0,
        }
    }

    pub(crate) fn flora_request() -> ObservationRequest {
        ObservationRequest {
            hr: true,
            resource_power: true,
            level: true,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{flora, flora_request, voice, voice_request};
    use super::*;

    #[test]
    fn owner_reordering_keeps_history_and_rebirth_starts_fresh() {
        let mut slots = vec![(voice(2, 0), 10), (voice(3, 0), 20), (flora(2), 30)];
        let desired = [flora(2), voice(2, 1), voice(3, 0), voice(2, 0)];
        for (at, owner) in desired.into_iter().enumerate() {
            align_owner(&mut slots, at, owner, |entry| entry.0, || (owner, 0));
        }
        assert_eq!(
            slots,
            [
                (flora(2), 30),
                (voice(2, 1), 0),
                (voice(3, 0), 20),
                (voice(2, 0), 10)
            ]
        );
    }

    #[cfg(feature = "research")]
    #[test]
    fn tonal_birth_live_ownership_and_gap() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mut mixed = AnalysisStream::new(params, geometry).with_power(false);
        mixed.enable_tonal_context(crate::core::tonal_context::Decoder::unqueried_for_test());
        let pcm = vec![0.01; mixed.hop_samples()];
        let own = vec![0.005; mixed.hop_samples()];
        for _ in 0..24 {
            mixed.process(&pcm);
        }
        let before = mixed.tonal_snapshot().unwrap();
        let mut observer = Observer::new(voice(7, 2), voice_request(false), &mixed);
        observer.configure_tonal(&mixed, Some(true), true);
        observer.process(&pcm, &own);
        let born = observer.tonal_snapshot().unwrap();
        assert!(born.excluded && !born.shared);
        assert_eq!(born.snapshot.unwrap().epoch_start, before.epoch_start);
        assert_eq!(mixed.tonal_snapshot().unwrap().end, before.end);
        mixed.process(&pcm);
        let start = mixed.tonal_snapshot().unwrap().end;
        observer.configure_tonal(&mixed, Some(false), false);
        assert!(observer.tonal_snapshot().unwrap().snapshot.is_none());
        for _ in 0..24 {
            observer.process(&pcm, &own);
        }
        let changed = observer.tonal_snapshot().unwrap();
        assert!(!changed.excluded && !changed.shared);
        assert_eq!(changed.snapshot.unwrap().epoch_start, start);
        observer.reset();
        for _ in 0..24 {
            observer.process(&pcm, &own);
        }
        assert!(observer.tonal_snapshot().unwrap().snapshot.is_none());
        observer.configure_tonal(&mixed, None, false);
        assert!(observer.tonal_snapshot().is_none());
    }

    #[test]
    #[ignore = "F-19b cost acquisition requires the machine timing lock"]
    fn flora_voice_observer_cost() {
        use crate::clock::Instant;
        use std::hint::black_box;
        let (params, geometry) = crate::runtime::analysis_runtime_test_core(
            &crate::config::AppConfig::default(),
            48_000,
        );
        let hop = geometry.hop;
        let mut mixed = AnalysisStream::new(params.clone(), geometry);
        let mut mix: Vec<_> = (0..hop)
            .map(|i| 0.1 * (i as f32 * 0.13).sin() + 0.03 * (i as f32 * 0.17).sin())
            .collect();
        let mut own: Vec<_> = mix.iter().map(|x| 0.3 * x).collect();
        for _ in 0..64 {
            mixed.process(&mix);
        }
        let mut voice = Observer::new(voice(1, 0), voice_request(false), &mixed);
        let mut flora = Observer::new(flora(2), flora_request(), &mixed);
        let input = std::env::var("F19B_INPUT").unwrap_or_else(|_| "repeated".into());
        let capture = std::env::var("F19B_PCM")
            .ok()
            .map(|path| std::fs::read(path).unwrap());
        let record_bytes = 4 + hop * 8;
        if let Some(bytes) = &capture {
            assert_eq!(bytes.len() % record_bytes, 0);
            mixed.reset();
        }
        let steps = capture.as_ref().map_or(1088, |b| b.len() / record_bytes);
        let mut active = false;
        let mut measured = 0;
        let mut times = [0.0; 8];
        let mut rows = Vec::new();
        for step in 0..steps {
            if let Some(bytes) = &capture {
                let record = &bytes[step * record_bytes..(step + 1) * record_bytes];
                for (sample, bytes) in mix
                    .iter_mut()
                    .chain(&mut own)
                    .zip(record[4..].as_chunks::<4>().0)
                {
                    *sample = f32::from_le_bytes(*bytes);
                }
                if record[0] == 0 {
                    mixed.process(&mix);
                    active = false;
                    continue;
                }
                if !active {
                    voice = Observer::new(
                        super::test_support::voice(1, 0),
                        voice_request(false),
                        &mixed,
                    );
                    flora = Observer::new(super::test_support::flora(2), flora_request(), &mixed);
                    active = true;
                }
            } else if input != "repeated" {
                for (i, (mix, own)) in mix.iter_mut().zip(&mut own).enumerate() {
                    let t = ((step + 64) * hop + i) as f32 / params.fs;
                    *mix = if input == "tail" && step > 128 {
                        0.0
                    } else {
                        0.1 * (std::f32::consts::TAU * 220.0 * t).sin()
                            + 0.03 * (std::f32::consts::TAU * 330.0 * t).sin()
                    };
                    *own = 0.3 * *mix;
                }
            }
            let mut elapsed = [0.0; 8];
            let start = Instant::now();
            voice.process(&mix, &own);
            elapsed[0] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            for ((out, &mix), &own) in flora.pcm.iter_mut().zip(&mix).zip(&own) {
                *out = mix - own;
            }
            elapsed[1] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            // Flora power is projected from the same bank inside its H/R stream.
            flora.stream.as_mut().unwrap().process(&flora.pcm);
            elapsed[2] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let mut v = voice.snapshot();
            elapsed[3] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let mut f = flora.snapshot();
            elapsed[4] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            v.revalue(&mixed.last().acoustic.space, &params);
            elapsed[5] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            f.revalue(&mixed.last().acoustic.space, &params);
            elapsed[6] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            black_box(mixed.last().clone());
            elapsed[7] = start.elapsed().as_secs_f64();
            assert_eq!(
                voice.last().acoustic.harmonicity,
                flora.last().acoustic.harmonicity
            );
            assert_eq!(
                voice.last().acoustic.roughness01,
                flora.last().acoustic.roughness01
            );
            black_box((v, f));
            rows.push(serde_json::json!({"step":step,"elapsed_us":elapsed.map(|t|t*1e6),
                "density_subnormal":flora.last().acoustic.subjective_intensity.iter().filter(|x|x.is_subnormal()).count(),
                "h_subnormal":flora.last().acoustic.harmonicity.iter().filter(|x|x.is_subnormal()).count(),
                "r_subnormal":flora.last().acoustic.roughness_shape_raw.iter().filter(|x|x.is_subnormal()).count()}));
            if capture.is_some() || step >= 64 {
                measured += 1;
                for (total, elapsed) in times.iter_mut().zip(elapsed) {
                    *total += elapsed;
                }
            }
            if capture.is_some() {
                mixed.process(&mix);
            }
        }
        assert!(measured > 0);
        if let Ok(path) = std::env::var("F19B_ROWS") {
            serde_json::to_writer(std::fs::File::create(path).unwrap(), &rows).unwrap();
        }
        println!(
            "F19B_COST {}",
            serde_json::json!({
                "input": input,
                "mean_us": times.map(|t| t * 1e6 / measured as f64),
                "measured_hops": measured,
                "stages": ["voice_process", "pcm_subtract", "flora_hr_power", "voice_snapshot", "flora_snapshot", "voice_revalue", "flora_revalue", "landscape_clone"],
                "hr_ratio": times[2] / times[0],
                "hop": hop,
            })
        );
    }

    #[test]
    #[cfg(feature = "profile-alloc")]
    fn pcm_loo_steady_state_allocates_nothing() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let template = AnalysisStream::new(params, geometry);
        let mut observer = Observer::new(voice(7, 2), voice_request(false), &template);
        let mix: Vec<_> = (0..template.hop_samples())
            .map(|i| 0.2 * (i as f32 * 0.13).sin())
            .collect();
        let own: Vec<_> = mix.iter().map(|x| x * 0.3).collect();
        for _ in 0..64 {
            observer.process(&mix, &own);
        }
        let start = crate::clock::Instant::now();
        crate::runtime_profile::begin_allocations();
        for _ in 0..1024 {
            observer.process(&mix, &own);
        }
        let counts = crate::runtime_profile::finish_allocations().unwrap();
        assert_eq!((counts.count, counts.bytes), (0, 0));
        assert!(
            observer
                .last()
                .acoustic
                .subjective_intensity
                .iter()
                .any(|x| *x > 0.)
        );
        println!(
            "L1_PCM_ALLOC {counts:?} mean_us={}",
            start.elapsed().as_secs_f64() * 1e6 / 1024.
        );
    }

    #[test]
    #[cfg(feature = "profile-alloc")]
    fn flora_pcm_hr_and_power_steady_state_allocate_nothing() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mixed = AnalysisStream::new(params, geometry);
        let mut observer = Observer::new(flora(7), flora_request(), &mixed);
        let mix: Vec<_> = (0..mixed.hop_samples())
            .map(|i| 0.03 * (i as f32 * 0.17).sin())
            .collect();
        let own: Vec<_> = mix.iter().map(|x| 0.3 * x).collect();
        for _ in 0..64 {
            observer.process(&mix, &own);
        }
        crate::runtime_profile::begin_allocations();
        for _ in 0..128 {
            observer.process(&mix, &own);
        }
        let counts = crate::runtime_profile::finish_allocations().unwrap();
        assert_eq!((counts.count, counts.bytes), (0, 0));
        assert!(
            observer
                .last()
                .acoustic
                .harmonicity
                .iter()
                .any(|&x| x > 0.0)
        );
        assert!(observer.snapshot().power_scan.is_some());
        println!("F19_OBSERVER_ALLOC {counts:?}");
    }

    /// Tone bursts (10 ms attack, 0.25 s hold, 50 ms release) every `period` seconds.
    fn bursts(hz: f64, offset: f64, period: f64, start: u64, out: &mut [f32], fs: f64) {
        for (i, x) in out.iter_mut().enumerate() {
            let t = (start + i as u64) as f64 / fs;
            let u = (t - offset).rem_euclid(period);
            let env = if t < offset {
                0.0
            } else if u < 0.01 {
                u / 0.01
            } else if u < 0.26 {
                1.0
            } else if u < 0.31 {
                (0.31 - u) / 0.05
            } else {
                0.0
            };
            *x += (0.05 * env * (std::f64::consts::TAU * hz * t).sin()) as f32;
        }
    }

    fn onset_mixed() -> AnalysisStream {
        let (geometry, mut params) = crate::runtime::body_metabolism_test_core();
        params.habituation.enabled = true;
        let mut mixed = AnalysisStream::new(params, geometry).with_power(false);
        mixed.enable_onset_habituation(0.5);
        let silence = vec![0.0; mixed.hop_samples()];
        for _ in 0..400 {
            mixed.process(&silence);
        }
        assert!(mixed.last().acoustic.onset_habituation_known);
        mixed
    }

    #[test]
    fn onset_history_observer_hears_everything_except_its_own_pcm() {
        let template = onset_mixed();
        let hop = template.hop_samples();
        let fs = f64::from(template.sample_rate());
        let space = template.last().acoustic.space.clone();
        let near = |hz: f32| {
            let c = space.nearest_index(hz);
            c.saturating_sub(4)..(c + 5).min(space.n_bins())
        };
        for (name, other) in [
            ("own only", None),
            ("other pitch", Some((660.0, 0.5))),
            ("same pitch", Some((440.0, 0.5))),
        ] {
            let mut mixed = template.clone();
            let mut observer = Observer::new(voice(7, 2), voice_request(true), &mixed);
            // The observer starts from the mixed pre-birth history.
            let born = observer.perception();
            assert_eq!(
                born.onset_habituation_state_scan.as_deref(),
                Some(&*mixed.last().acoustic.onset_habituation_state_scan)
            );
            assert!(born.onset_habituation_known);
            let (mut own, mut mix) = (vec![0.0; hop], vec![0.0; hop]);
            let (mut own_max, mut mixed_max) = (0.0_f32, 0.0_f32);
            for frame in 0..600_u64 {
                let start = (400 + frame) * hop as u64;
                own.fill(0.0);
                bursts(440.0, 0.0, 1.0, frame * hop as u64, &mut own, fs);
                mix.copy_from_slice(&own);
                if let Some((hz, offset)) = other {
                    bursts(hz, offset, 1.0, frame * hop as u64, &mut mix, fs);
                }
                observer.process(&mix, &own);
                mixed.process(&mix);
                let heard = observer.perception();
                assert_eq!(heard.onset_habituation_end, start + hop as u64);
                let scan = heard.onset_habituation_state_scan.unwrap();
                let region = if name == "other pitch" {
                    near(660.0)
                } else {
                    near(440.0)
                };
                own_max = own_max.max(scan[region.clone()].iter().copied().fold(0.0, f32::max));
                mixed_max = mixed_max.max(
                    mixed.last().acoustic.onset_habituation_state_scan[region]
                        .iter()
                        .copied()
                        .fold(0.0, f32::max),
                );
            }
            println!("onset observer {name}: observer_max={own_max} mixed_max={mixed_max}");
            assert!(
                mixed_max > 0.1,
                "{name}: the mixed stream hears the attacks"
            );
            if other.is_none() {
                assert_eq!(own_max, 0.0, "{name}: own attacks are subtracted");
            } else {
                assert!(own_max > 0.1, "{name}: external attacks are heard");
            }
        }
    }

    #[test]
    fn onset_history_observer_reset_and_unrequested_observers_keep_their_contracts() {
        let mut template = onset_mixed();
        let hop = template.hop_samples();
        let fs = f64::from(template.sample_rate());
        let mut pcm = vec![0.0; hop];
        for frame in 0..200_u64 {
            pcm.fill(0.0);
            bursts(523.0, 0.0, 1.0, frame * hop as u64, &mut pcm, fs);
            template.process(&pcm);
        }
        assert!(
            template
                .last()
                .acoustic
                .onset_habituation_state_scan
                .iter()
                .any(|&x| x > 0.0)
        );
        let silence = vec![0.0; hop];
        let mut observer = Observer::new(voice(7, 2), voice_request(true), &template);
        observer.process(&silence, &silence);
        observer.reset();
        let reset = observer.perception();
        // Reset follows the mixed detector: unknown, with the history cleared.
        assert!(!reset.onset_habituation_known);
        assert!(
            reset
                .onset_habituation_state_scan
                .is_none_or(|scan| scan.iter().all(|&x| x == 0.0))
        );
        let mut frames = 0;
        while !observer.perception().onset_habituation_known {
            observer.process(&silence, &silence);
            frames += 1;
            assert!(frames < 2000);
        }
        // Observers that did not request the detector are unchanged.
        let mut plain = Observer::new(voice(7, 2), voice_request(false), &template);
        let mut flora = Observer::new(flora(8), flora_request(), &template);
        for observer in [&mut plain, &mut flora] {
            observer.process(&pcm, &silence);
            assert!(
                observer
                    .last()
                    .acoustic
                    .onset_habituation_state_scan
                    .is_empty()
            );
            assert!(!observer.last().acoustic.onset_habituation_known);
            assert!(observer.perception().onset_habituation_state_scan.is_none());
        }
    }

    #[test]
    #[cfg(feature = "profile-alloc")]
    fn onset_history_observer_steady_state_allocates_nothing() {
        let template = onset_mixed();
        let mut observer = Observer::new(voice(7, 2), voice_request(true), &template);
        let mix: Vec<_> = (0..template.hop_samples())
            .map(|i| 0.2 * (i as f32 * 0.13).sin())
            .collect();
        let own: Vec<_> = mix.iter().map(|x| x * 0.3).collect();
        for _ in 0..64 {
            observer.process(&mix, &own);
        }
        crate::runtime_profile::begin_allocations();
        for _ in 0..1024 {
            observer.process(&mix, &own);
        }
        let counts = crate::runtime_profile::finish_allocations().unwrap();
        assert_eq!((counts.count, counts.bytes), (0, 0));
        assert!(observer.last().acoustic.onset_habituation_known);
        println!("RESPOND_OBSERVER_ALLOC {counts:?}");
    }

    #[test]
    #[should_panic(expected = "loo_score_scan")]
    fn score_geometry_boundary_is_checked() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let template = AnalysisStream::new(params.clone(), geometry);
        let mut observation =
            Observer::new(voice(7, 0), voice_request(false), &template).perception();
        observation.score_scan = vec![0.].into();
        observation.revalue(&template.last().acoustic.space, &params);
    }
}
