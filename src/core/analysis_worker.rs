#[cfg(feature = "research")]
#[path = "analysis_worker/temporal/active.rs"]
mod temporal;
#[cfg(not(feature = "research"))]
#[path = "analysis_worker/temporal/inactive.rs"]
mod temporal;

pub(crate) use temporal::AnalysisTemporalInput;

use std::sync::Arc;

#[cfg(feature = "native")]
use crate::handoff::{Receiver, Sender, TrySendError};

use crate::core::landscape::{Landscape, LandscapeUpdate};
use crate::core::stream::analysis::AnalysisStream;

/// One frame ID binds habitat PCM and the owned source PCM captured from that mix.
pub(crate) type AnalysisHop = (u64, Arc<[f32]>, Option<crate::core::stream::loo::PcmPacket>);

/// `(frame_id, landscape_snapshot)`, with `None` invalidating pre-gap observations.
pub type AnalysisResult = (u64, Option<Landscape>);

#[cfg(feature = "native")]
pub(crate) enum AnalysisDelivery {
    Latest(Receiver<AnalysisResult>),
    Ordered,
}

#[cfg(feature = "native")]
fn publish_latest(
    sender: &Sender<AnalysisResult>,
    stale: &Receiver<AnalysisResult>,
    mut result: AnalysisResult,
) {
    loop {
        match sender.try_send(result) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => return,
            Err(TrySendError::Full(value)) => {
                result = value;
                // The consumer may have freed a slot since try_send failed.
                let _ = stale.try_recv();
            }
        }
    }
}

/// Analysis worker: receives complete PCM hops, runs the auditory front end and its bank power,
/// and publishes either current state or every observation for listener memory.
#[cfg(feature = "native")]
pub(crate) fn run(
    stream: AnalysisStream,
    hop_rx: Receiver<AnalysisHop>,
    result_tx: Sender<AnalysisResult>,
    update_rx: Receiver<LandscapeUpdate>,
    delivery: AnalysisDelivery,
    temporal: AnalysisTemporalInput,
) {
    let mut step = make_step(
        stream,
        hop_rx.clone(),
        result_tx,
        update_rx,
        delivery,
        temporal,
    );
    while let Ok(hop) = hop_rx.recv() {
        if !step(hop) {
            break;
        }
    }
}

struct SiteAnalysis {
    id: u32,
    stream: AnalysisStream,
    owners: Vec<crate::core::stream::loo::Observer>,
}

impl SiteAnalysis {
    fn gap_to(&mut self, sample: u64) {
        for owner in &mut self.owners {
            owner.split(&self.stream);
            owner.gap_to(sample);
        }
        self.stream.gap_to(sample);
    }
}

pub(crate) struct AnalysisState {
    stream: AnalysisStream,
    loo_streams: Vec<crate::core::stream::loo::Observer>,
    sites: Vec<SiteAnalysis>,
    next_frame_id: u64,
    warmup_samples: usize,
    hop_samples: usize,
    spectral_history: Option<crate::core::spectral_history::SpectralHistory>,
    temporal: temporal::AnalysisTemporal,
}

impl AnalysisState {
    pub(crate) fn new(stream: AnalysisStream, temporal: AnalysisTemporalInput) -> Self {
        let hop_samples = stream.hop_samples();
        let temporal = temporal.start(&stream);
        let spectral_history = stream.spectral_history_enabled().then(|| {
            crate::core::spectral_history::SpectralHistory::new(
                stream.last().acoustic.space.clone(),
                stream.sample_rate() as f64,
                stream.window_samples(),
            )
        });
        Self {
            stream,
            loo_streams: Vec::new(),
            sites: Vec::new(),
            next_frame_id: 0,
            warmup_samples: 0,
            hop_samples,
            spectral_history,
            temporal,
        }
    }

    pub(crate) fn update(&mut self, update: LandscapeUpdate) {
        for site in &mut self.sites {
            site.stream.apply_update(update);
            for owner in &mut site.owners {
                owner.update(update);
            }
        }
        for observer in &mut self.loo_streams {
            observer.update(update);
        }
        self.stream.apply_update(update);
    }

    pub(crate) fn begin_hop(&mut self, frame_id: u64) -> bool {
        let gap = frame_id != self.next_frame_id;
        if gap {
            // Shared observers split from the stream's history before its gap.
            for observer in &mut self.loo_streams {
                observer.split(&self.stream);
                observer.reset();
            }
            self.stream.gap_to(frame_id * self.hop_samples as u64);
            for site in &mut self.sites {
                site.gap_to(frame_id * self.hop_samples as u64);
            }
            self.warmup_samples = self.stream.window_samples();
        }
        self.next_frame_id = frame_id.wrapping_add(1);
        gap
    }

    pub(crate) fn observe(
        &mut self,
        frame_id: u64,
        hop: &[f32],
        loo_pcm: Option<&crate::core::stream::loo::PcmPacket>,
    ) -> bool {
        self.observe_from(frame_id, hop, loo_pcm, None)
    }

    /// Without a power scan, the front end is the only analysis state a follower skips.
    #[cfg(any(test, not(feature = "native")))]
    pub(crate) fn can_follow(&self) -> bool {
        !self.stream.power_enabled()
    }

    /// Observe a hop bit-identical to the one `mixed` has just observed.
    #[cfg(any(test, not(feature = "native")))]
    pub(crate) fn follow(&mut self, frame_id: u64, hop: &[f32], mixed: &AnalysisState) -> bool {
        self.observe_from(frame_id, hop, None, Some(&mixed.stream))
    }

    /// Called before `mixed` observes the first hop whose PCM differs.
    #[cfg(any(test, not(feature = "native")))]
    pub(crate) fn split_from(&mut self, mixed: &AnalysisState) {
        self.stream.adopt_frontend(&mixed.stream);
    }

    fn observe_from(
        &mut self,
        frame_id: u64,
        hop: &[f32],
        loo_pcm: Option<&crate::core::stream::loo::PcmPacket>,
        source: Option<&AnalysisStream>,
    ) -> bool {
        let Self {
            stream,
            loo_streams,
            sites,
            warmup_samples,
            hop_samples,
            spectral_history,
            temporal,
            ..
        } = self;
        let hop_samples = *hop_samples;
        assert_eq!(
            hop.len(),
            hop_samples,
            "analysis delivery requires complete hops"
        );
        let t2 = temporal.observe_raw(frame_id, hop);
        if let Some(packet) = loo_pcm {
            sites.retain(|s| packet.sites.iter().any(|p| p.id == s.id));
            for full in &packet.sites {
                let idx = sites
                    .iter()
                    .position(|s| s.id == full.id)
                    .unwrap_or_else(|| {
                        let local = stream.site_observer(full);
                        sites.push(SiteAnalysis {
                            id: full.id,
                            stream: local,
                            owners: Vec::new(),
                        });
                        sites.len() - 1
                    });
                let local = &mut sites[idx];
                if local.stream.drops_onset_history(full) {
                    for owner in &mut local.owners {
                        owner.split(&local.stream);
                    }
                }
                local.stream.retain_site_components(full);
                Self::observe_owners(
                    &mut local.stream,
                    &mut local.owners,
                    &full.samples,
                    packet.sources.iter().filter(|s| s.site_id == full.id),
                    true,
                );
                local.stream.process(&full.samples);
            }
            if packet.sites.is_empty() {
                Self::observe_owners(stream, loo_streams, hop, packet.sources.iter(), false);
            } else {
                loo_streams.clear();
            }
        } else {
            loo_streams.clear();
            if !sites.is_empty() {
                let end = (frame_id + 1) * hop_samples as u64;
                for site in sites {
                    site.gap_to(end);
                }
                *warmup_samples = stream.window_samples() + hop_samples;
            }
        }
        let frame = stream.process_from(hop, source);
        temporal.observe_spectrum(frame_id, hop, &frame.acoustic.power_scan, t2);
        if let Some(history) = spectral_history {
            history.observe(
                frame_id * hop_samples as u64,
                (frame_id + 1) * hop_samples as u64,
                &frame.acoustic.power_scan,
            );
        }
        *warmup_samples = warmup_samples.saturating_sub(hop.len());

        *warmup_samples == 0
    }

    fn observe_owners<'a>(
        stream: &mut AnalysisStream,
        loo_streams: &mut Vec<crate::core::stream::loo::Observer>,
        hop: &[f32],
        sources: impl Iterator<Item = &'a crate::core::stream::loo::SourcePcm>,
        spatial: bool,
    ) {
        let mut count = 0;
        for source in sources {
            let birth = crate::core::stream::loo::align_owner(
                loo_streams,
                count,
                source.owner,
                |s| s.owner,
                || {
                    crate::core::stream::loo::Observer::sharing(
                        source.owner,
                        source.request,
                        stream.hop_samples(),
                    )
                },
            );
            let observer = &mut loo_streams[count];
            #[cfg(feature = "research")]
            observer.configure_tonal(stream, source.request.tonal_context, birth);
            #[cfg(not(feature = "research"))]
            let _ = birth;
            observer.observe(stream, hop, &source.habitat, spatial);
            count += 1;
        }
        loo_streams.truncate(count);
    }

    pub(crate) fn snapshot(&self) -> Landscape {
        let mut frame = Self::snapshot_field(&self.stream, &self.loo_streams);
        frame.ecology.spectral_history = self.spectral_history.as_ref().and_then(|h| h.snapshot());
        frame.ecology.sites = self
            .sites
            .iter()
            .map(|local| {
                let mut snapshot = Self::snapshot_field(&local.stream, &local.owners);
                snapshot.ecology.site_resource_power = local.stream.resource_power().map(Arc::from);
                snapshot.ecology.site_end = Some(self.next_frame_id * self.hop_samples as u64);
                (local.id, Arc::new(snapshot))
            })
            .collect();
        frame
    }

    fn snapshot_field(
        stream: &AnalysisStream,
        loo_streams: &[crate::core::stream::loo::Observer],
    ) -> Landscape {
        let mut frame = stream.last().clone();
        #[cfg(feature = "research")]
        {
            frame.ecology.research.tonal_context = stream.tonal_snapshot();
            frame.ecology.research.tonal_observations = loo_streams
                .iter()
                .filter_map(|s| s.tonal_snapshot())
                .collect();
        }
        frame.ecology.observations = loo_streams.iter().map(|s| s.snapshot_in(stream)).collect();
        frame.ecology.observations.sort_unstable_by_key(|s| s.owner);
        frame
    }
}

impl Drop for AnalysisState {
    fn drop(&mut self) {
        self.temporal.finish();
    }
}

#[cfg(feature = "native")]
pub(crate) fn make_step(
    stream: AnalysisStream,
    hop_rx: Receiver<AnalysisHop>,
    result_tx: Sender<AnalysisResult>,
    update_rx: Receiver<LandscapeUpdate>,
    delivery: AnalysisDelivery,
    temporal: AnalysisTemporalInput,
) -> impl FnMut(AnalysisHop) -> bool {
    let mut state = AnalysisState::new(stream, temporal);
    #[cfg(test)]
    let mut l1_probe = crate::runtime::l1_probe::Probe::new("analysis");
    let mut hops = Vec::with_capacity(8);
    move |first_hop: AnalysisHop| {
        #[cfg(test)]
        let l1_begin = l1_probe.as_mut().map(|p| p.before(first_hop.0));
        #[cfg(all(test, feature = "profile-alloc"))]
        let measure = std::env::var_os("L1_ANALYSIS_ALLOC").is_some();
        #[cfg(all(test, feature = "profile-alloc"))]
        if measure {
            crate::runtime_profile::begin_allocations();
        }
        // Preserve frame IDs through backlog draining so gaps cannot splice audio together.
        hops.push(first_hop);
        hops.extend(hop_rx.try_iter().take(hop_rx.len()));

        // Apply parameter updates (landscape params primarily; others are harmless here).
        for upd in update_rx.try_iter() {
            state.update(upd);
        }

        // Process each hop in-order to preserve the per-hop dt used by the normalizers.
        let mut analysis = None;
        for (frame_id, hop, loo_pcm) in hops.drain(..) {
            if state.begin_hop(frame_id) {
                // Invalidation must arrive even when old snapshots fill the result queue.
                match &delivery {
                    AnalysisDelivery::Latest(stale) => {
                        publish_latest(&result_tx, stale, (frame_id, None));
                    }
                    AnalysisDelivery::Ordered => {
                        if result_tx.send((frame_id, None)).is_err() {
                            return false;
                        }
                    }
                }
            }
            analysis = state
                .observe(frame_id, &hop, loo_pcm.as_ref())
                .then_some(frame_id);
            if matches!(&delivery, AnalysisDelivery::Ordered)
                && let Some(id) = analysis.take()
            {
                let frame = state.snapshot();
                if result_tx.send((id, Some(frame))).is_err() {
                    return false;
                }
            }
        }
        // Only the generator's current-state delivery may discard older snapshots.
        if let Some(id) = analysis
            && let AnalysisDelivery::Latest(stale) = &delivery
        {
            let frame = state.snapshot();
            publish_latest(&result_tx, stale, (id, Some(frame)));
        }
        #[cfg(test)]
        if let (Some(p), Some(begin)) = (&mut l1_probe, l1_begin) {
            p.after(
                state.next_frame_id - 1,
                begin,
                state.loo_streams.len(),
                hop_rx.len(),
            );
        }
        #[cfg(all(test, feature = "profile-alloc"))]
        if measure {
            let counts = crate::runtime_profile::finish_allocations().unwrap();
            println!(
                "L1_ANALYSIS_ALLOC loo={} next_frame={} counts={counts:?}",
                !state.loo_streams.is_empty(),
                state.next_frame_id
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::consonance_kernel::{ConsonanceKernel, ConsonanceRepresentationParams};
    use crate::core::harmonicity_kernel::{HarmonicityKernel, HarmonicityParams};
    use crate::core::landscape::LandscapeParams;
    use crate::core::log2space::Log2Space;
    use crate::core::roughness_kernel::{KernelParams, RoughnessKernel};
    use crate::core::stream::analysis::AnalysisGeometry;
    use crate::core::stream::loo::test_support::{flora, voice};
    use std::f32::consts::PI;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn disabling_power_keeps_gap_publication_and_auditory_frames() {
        let space = Log2Space::new(200.0, 4000.0, 12);
        let params = build_params(&space);
        let kernel = AnalysisGeometry {
            space,
            hop: 128,
            window: 512,
        };
        let mut results = Vec::new();
        for enabled in [true, false] {
            let stream = AnalysisStream::new(params.clone(), kernel.clone()).with_power(enabled);
            let (hop_tx, hop_rx) = crate::handoff::unbounded();
            let (tx, rx) = crate::handoff::unbounded();
            let (_update_tx, update_rx) = crate::handoff::unbounded();
            for id in [0, 1, 5, 6, 7, 8] {
                let audio: Arc<[f32]> = (0..128)
                    .map(|n| 0.1 * (2.0 * PI * 440.0 * (id * 128 + n) as f32 / 48000.0).sin())
                    .collect();
                hop_tx.send((id, audio, None)).unwrap();
            }
            drop(hop_tx);
            run(
                stream,
                hop_rx,
                tx,
                update_rx,
                AnalysisDelivery::Ordered,
                Default::default(),
            );
            let frames: Vec<_> = rx.into_iter().collect();
            assert_eq!(
                frames
                    .iter()
                    .map(|(id, f)| (*id, f.is_some()))
                    .collect::<Vec<_>>(),
                [(0, true), (1, true), (5, false), (8, true)]
            );
            assert_eq!(
                frames
                    .last()
                    .unwrap()
                    .1
                    .as_ref()
                    .unwrap()
                    .ecology
                    .spectral_history
                    .is_some(),
                enabled
            );
            results.push(frames);
        }
        for ((_, expected), (_, actual)) in results[0].iter().zip(&results[1]) {
            if let (Some(expected), Some(actual)) = (expected, actual) {
                assert_eq!(
                    actual.acoustic.subjective_intensity,
                    expected.acoustic.subjective_intensity
                );
                assert_eq!(actual.acoustic.harmonicity, expected.acoustic.harmonicity);
                assert_eq!(actual.acoustic.roughness01, expected.acoustic.roughness01);
                assert!(actual.acoustic.power_scan.iter().all(|&p| p == 0.0));
            }
        }
    }

    #[test]
    fn onset_habituation_ordered_and_latest_publish_identical_audio_history() {
        let space = Log2Space::new(200.0, 4000.0, 12);
        let params = build_params(&space);
        let kernel = AnalysisGeometry {
            space,
            hop: 512,
            window: 512,
        };
        let mut last = Vec::new();
        for latest in [false, true] {
            let mut stream = AnalysisStream::new(params.clone(), kernel.clone()).with_power(false);
            stream.enable_onset_habituation(0.5);
            let (hop_tx, hop_rx) = crate::handoff::unbounded();
            let (tx, rx) = crate::handoff::unbounded();
            let (_utx, urx) = crate::handoff::unbounded();
            for id in (0..100).chain(105..300) {
                let audio: Arc<[f32]> = (0..512)
                    .map(|n| {
                        let sample = id * 512 + n;
                        let envelope = if sample % 24000 < 2400 { 0.2 } else { 0.0 };
                        envelope * (2.0 * PI * 440.0 * sample as f32 / 48000.0).sin()
                    })
                    .collect();
                hop_tx.send((id, audio, None)).unwrap();
            }
            drop(hop_tx);
            let delivery = if latest {
                AnalysisDelivery::Latest(rx.clone())
            } else {
                AnalysisDelivery::Ordered
            };
            run(stream, hop_rx, tx, urx, delivery, Default::default());
            let frames: Vec<_> = rx.into_iter().collect();
            assert!(
                frames
                    .iter()
                    .any(|(id, frame)| *id == 105 && frame.is_none())
            );
            if !latest {
                assert!(frames.iter().any(|(id, frame)| {
                    *id == 105
                        && frame
                            .as_ref()
                            .is_some_and(|f| !f.acoustic.onset_habituation_known)
                }));
            }
            let (id, frame) = frames.into_iter().last().unwrap();
            assert_eq!(id, 299);
            let frame = frame.unwrap();
            assert!(frame.acoustic.onset_habituation_known);
            assert_eq!(frame.acoustic.onset_habituation_end, 300 * 512);
            assert!(
                frame
                    .acoustic
                    .onset_habituation_state_scan
                    .iter()
                    .any(|&v| v > 0.0)
            );
            last.push(frame);
        }
        assert_eq!(
            last[0].acoustic.onset_habituation_state_scan,
            last[1].acoustic.onset_habituation_state_scan
        );
        assert_eq!(
            last[0].acoustic.onset_habituation_known,
            last[1].acoustic.onset_habituation_known
        );
    }

    fn build_params(space: &Log2Space) -> LandscapeParams {
        LandscapeParams {
            fs: 48_000.0,
            roughness_kernel: RoughnessKernel::new(KernelParams::default(), 0.005),
            harmonicity_kernel: HarmonicityKernel::new(space, HarmonicityParams::default()),
            consonance_kernel: ConsonanceKernel::default(),
            consonance_representation: ConsonanceRepresentationParams::default(),
            consonance_density_roughness_gain: 1.0,
            roughness_aversion: 1.0,
            harmonicity_preference: 1.0,
            habituation: crate::core::habituation::HabituationParams::default(),
            loudness_exp: 1.0,
            ref_power: 1.0,
            tau_ms: 1.0,
            roughness_k: 1.0,
            roughness_ref_f0_hz: 1000.0,
            roughness_ref_sep_erb: 0.25,
            roughness_ref_mass_split: 0.5,
            roughness_ref_eps: 1e-12,
        }
    }

    #[test]
    fn latest_replaces_oldest_when_production_queue_is_full() {
        let (tx, rx) = crate::handoff::bounded(4);
        for id in 0..4 {
            tx.send((id, Some(Landscape::default()))).unwrap();
        }
        // A gap invalidation also has to pass a full queue without blocking.
        publish_latest(&tx, &rx, (4, None));
        publish_latest(&tx, &rx, (5, Some(Landscape::default())));
        let results: Vec<_> = rx.try_iter().collect();
        assert_eq!(
            results.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            [2, 3, 4, 5]
        );
        assert!(results[2].1.is_none());
        assert!(results[3].1.is_some());
    }

    #[test]
    fn listener_memory_receives_every_analysis_in_a_backlog() {
        let fs = 48_000.0;
        let hop = 128;
        let space = Log2Space::new(200.0, 4_000.0, 12);
        let params = build_params(&space);
        let geometry = AnalysisGeometry {
            space,
            hop: 128,
            window: 512,
        };
        let mut reference = AnalysisStream::new(params.clone(), geometry.clone());
        let mut expected = Vec::new();
        let mut hops = Vec::new();
        for frame_id in 0..24 {
            let audio: Arc<[f32]> = (0..hop)
                .map(|i| {
                    let time = (frame_id as usize * hop + i) as f32 / fs;
                    let frequency = if frame_id < 12 { 440.0 } else { 660.0 };
                    0.1 * (2.0 * PI * frequency * time).sin()
                })
                .collect();
            expected.push(reference.process(&audio).clone());
            hops.push((frame_id, audio, None));
        }
        let mut final_history = None;
        for capacity in [1, 4, 24] {
            let stream = AnalysisStream::new(params.clone(), geometry.clone());
            let (hop_tx, hop_rx) = crate::handoff::unbounded();
            let (result_tx, result_rx) = crate::handoff::bounded(capacity);
            let (_update_tx, update_rx) = crate::handoff::unbounded();
            for row in &hops {
                hop_tx.send((row.0, Arc::clone(&row.1), None)).unwrap();
            }
            drop(hop_tx);
            let handle = thread::spawn(move || {
                run(
                    stream,
                    hop_rx,
                    result_tx,
                    update_rx,
                    AnalysisDelivery::Ordered,
                    Default::default(),
                );
            });
            for (index, reference) in expected.iter().enumerate() {
                let (frame_id, frame) = result_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                assert_eq!(frame_id, index as u64);
                let frame = frame.expect("contiguous evidence");
                assert_eq!(frame.acoustic.power_scan, reference.acoustic.power_scan);
                assert_eq!(
                    frame.acoustic.subjective_intensity,
                    reference.acoustic.subjective_intensity
                );
                assert_eq!(frame.ecology.spectral_history.is_some(), index >= 3);
                if let Some(history) = frame.ecology.spectral_history {
                    assert_eq!(
                        history.observed_through_sample,
                        (index as u64 + 1) * hop as u64
                    );
                    if index == expected.len() - 1 {
                        if let Some(previous) = &final_history {
                            let previous: &Arc<
                                crate::core::spectral_history::SpectralHistorySnapshot,
                            > = previous;
                            assert_eq!(
                                history.known_rms_by_age_scan,
                                previous.known_rms_by_age_scan
                            );
                            assert_eq!(
                                history.known_coverage_by_age,
                                previous.known_coverage_by_age
                            );
                        }
                        final_history = Some(history);
                    }
                }
            }
            handle.join().unwrap();
            assert!(result_rx.try_recv().is_err());
        }

        assert!(final_history.is_some());

        #[cfg(feature = "research")]
        {
            // Coalescing may discard deliveries, but not the observations in their history.
            let (hop_tx, hop_rx) = crate::handoff::unbounded();
            let (result_tx, result_rx) = crate::handoff::unbounded();
            let (_update_tx, update_rx) = crate::handoff::unbounded();
            for row in &hops {
                hop_tx.send((row.0, Arc::clone(&row.1), None)).unwrap();
            }
            drop(hop_tx);
            let tap = crate::temporal_cognition::observation::Tap::spawn(
                0,
                fs as u32,
                hop,
                512,
                reference.last().acoustic.space.clone(),
                crate::temporal_cognition::observation::Options {
                    deterministic: true,
                    ..Default::default()
                },
            );
            let observed = Arc::clone(&tap.snapshot);
            run(
                AnalysisStream::new(params.clone(), geometry.clone()),
                hop_rx,
                result_tx,
                update_rx,
                AnalysisDelivery::Latest(result_rx.clone()),
                AnalysisTemporalInput::new(Some(tap), None),
            );
            let observation = *observed.lock().unwrap();
            assert_eq!(
                observation.state,
                crate::temporal_cognition::observation::ObservationState::Finished
            );
            assert_eq!(observation.received_frames, 24);
            assert_eq!(observation.fully_supported_frames, 21);
            assert_eq!(observation.frame_id, Some(23));
            assert_eq!(observation.support_start_sample, 24 * 128 - 512);
            assert_eq!(observation.support_end_sample, 24 * 128);
            assert!(observation.spectral_power_sum.unwrap() > 0.0);
            assert_eq!(observation.hop_start_sample, 23 * 128);
            let expected_energy: f64 = hops[23]
                .1
                .iter()
                .map(|&value| f64::from(value) * f64::from(value) / 128.0)
                .sum();
            assert!((observation.mono_mean_square.unwrap() - expected_energy).abs() < 1e-15);
            let trajectories = observation.trajectories.unwrap();
            assert!(trajectories.peak_bins.iter().any(Option::is_some));
            assert!((trajectories.energy.iter().sum::<f64>() - expected_energy).abs() < 1e-15);
            let (id, frame) = result_rx.recv().unwrap();
            assert_eq!(id, 23);
            assert!(result_rx.try_recv().is_err());
            let history = frame.unwrap().ecology.spectral_history.unwrap();
            let expected_history = final_history.unwrap();
            assert_eq!(
                history.known_rms_by_age_scan,
                expected_history.known_rms_by_age_scan
            );
            assert_eq!(
                history.known_coverage_by_age,
                expected_history.known_coverage_by_age
            );
        }
        // A blocked ordered publisher must stop when its consumer goes away.
        let stream = AnalysisStream::new(params, geometry);
        let (hop_tx, hop_rx) = crate::handoff::unbounded();
        let (result_tx, result_rx) = crate::handoff::bounded(1);
        let (_update_tx, update_rx) = crate::handoff::unbounded();
        for row in hops {
            hop_tx.send(row).unwrap();
        }
        let (done_tx, done_rx) = crate::handoff::bounded(1);
        let handle = thread::spawn(move || {
            run(
                stream,
                hop_rx,
                result_tx,
                update_rx,
                AnalysisDelivery::Ordered,
                Default::default(),
            );
            done_tx.send(()).unwrap();
        });
        result_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(result_rx);
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        drop(hop_tx);
    }

    #[test]
    fn analysis_gap_invalidates_results_until_a_full_window_is_refilled() {
        let fs = 48_000.0;
        let hop = 128;
        for (recovery_hops, ordered) in [1, 3, 4]
            .into_iter()
            .flat_map(|hops| [false, true].map(|ordered| (hops, ordered)))
        {
            let space = Log2Space::new(200.0, 4_000.0, 12);
            let params = build_params(&space);
            let geometry = AnalysisGeometry {
                space,
                hop: 128,
                window: 512,
            };
            let mut stream = AnalysisStream::new(params, geometry);
            let tone: Arc<[f32]> = (0..hop)
                .map(|i| (2.0 * PI * 440.0 * i as f32 / fs).sin() * 0.1)
                .collect();
            for _ in 0..4 {
                stream.process(&tone);
            }
            assert!(
                stream
                    .last()
                    .acoustic
                    .power_scan
                    .iter()
                    .any(|power| *power > 0.0)
            );

            let (hop_tx, hop_rx) = crate::handoff::unbounded();
            let (result_tx, result_rx) = crate::handoff::unbounded();
            let (_update_tx, update_rx) = crate::handoff::unbounded();
            hop_tx
                .send((0, tone.clone(), Some(packet(7, 0, &tone))))
                .unwrap();
            // A gap inside the already-queued backlog must reset the complete history.
            let silence: Arc<[f32]> = vec![0.0; hop].into();
            for frame_id in 2..2 + recovery_hops {
                hop_tx
                    .send((frame_id, Arc::clone(&silence), Some(packet(7, 0, &silence))))
                    .unwrap();
            }
            drop(hop_tx);
            let delivery = if ordered {
                AnalysisDelivery::Ordered
            } else {
                AnalysisDelivery::Latest(result_rx.clone())
            };
            run(
                stream,
                hop_rx,
                result_tx,
                update_rx,
                delivery,
                Default::default(),
            );

            if ordered {
                let (frame_id, frame) = result_rx.recv().unwrap();
                assert_eq!(frame_id, 0);
                assert!(
                    frame
                        .unwrap()
                        .acoustic
                        .power_scan
                        .iter()
                        .any(|&power| power > 0.0)
                );
            }
            let (gap_id, invalidated) = result_rx.recv().unwrap();
            assert_eq!(gap_id, 2);
            assert!(invalidated.is_none());
            if recovery_hops == 4 {
                let (frame_id, frame) = result_rx.recv().unwrap();
                assert_eq!(frame_id, 5);
                let frame = frame.unwrap();
                assert!(frame.acoustic.power_scan.iter().all(|power| *power == 0.0));
                assert!(
                    frame.ecology.observations[0]
                        .perception
                        .as_ref()
                        .unwrap()
                        .h_scan
                        .iter()
                        .all(|power| *power == 0.0)
                );
            }
            assert!(
                result_rx.try_recv().is_err(),
                "warmup must not publish a partial window"
            );
        }
    }

    #[test]
    fn analysis_landscape_age_at_most_one_after_warmup() {
        let fs = 48_000.0;
        let hop = 128usize;
        let space = Log2Space::new(200.0, 4000.0, 12);
        let params = build_params(&space);
        let geometry = AnalysisGeometry {
            space,
            hop: 128,
            window: 256,
        };
        let stream = AnalysisStream::new(params, geometry);

        // Use unbounded channels so try_send never drops in tests.
        let (hop_tx, hop_rx) = crate::handoff::unbounded::<AnalysisHop>();
        let (result_tx, result_rx) = crate::handoff::unbounded::<AnalysisResult>();
        let (_update_tx, update_rx) = crate::handoff::unbounded::<LandscapeUpdate>();

        let delivery = AnalysisDelivery::Latest(result_rx.clone());
        let handle = thread::spawn(move || {
            run(
                stream,
                hop_rx,
                result_tx,
                update_rx,
                delivery,
                Default::default(),
            )
        });

        let warmup = 2u64;
        let steps = 8u64;
        let freq_hz = 440.0f32;
        let audio: Arc<[f32]> = Arc::from(
            (0..hop)
                .map(|i| {
                    let t = i as f32 / fs;
                    (2.0 * PI * freq_hz * t).sin() * 0.1
                })
                .collect::<Vec<f32>>(),
        );
        let mut last_analysis: Option<u64> = None;

        for frame_idx in 0..steps {
            if frame_idx >= warmup
                && let Some(analysis_id) = last_analysis
            {
                let age = frame_idx.saturating_sub(analysis_id);
                assert!(
                    age <= 1,
                    "expected landscape_age<=1 after warmup (frame={frame_idx}, id={analysis_id}, age={age})"
                );
            }

            hop_tx
                .send((frame_idx, Arc::clone(&audio), None))
                .expect("hop send failed");

            // Wait for the analysis result for this frame.
            let (analysis_id, _) = result_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("analysis result timeout");
            assert_eq!(analysis_id, frame_idx);
            last_analysis = Some(analysis_id);
        }

        drop(hop_tx);
        let _ = handle.join();
    }
    fn packet(id: u64, generation: u32, own: &[f32]) -> crate::core::stream::loo::PcmPacket {
        let (recycle, _) = crate::handoff::unbounded();
        crate::core::stream::loo::PcmPacket {
            sites: Vec::new(),
            sources: vec![crate::core::stream::loo::SourcePcm {
                owner: voice(id, generation),
                request: crate::core::stream::loo::ObservationRequest {
                    hr: true,
                    ..Default::default()
                },
                site_id: 0,
                habitat: own.to_vec(),
            }],
            recycle,
        }
    }

    #[test]
    fn site_observations_recover_together_after_missing_pcm_and_clock_jumps() {
        use crate::core::stream::loo::SitePcm;
        let (kernel, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, kernel);
        stream.enable_onset_habituation(0.5);
        let mut analysis = AnalysisState::new(stream, Default::default());
        let mut packet = packet(7, 0, &[0.; 512]);
        packet.sources[0].request.onset_history = true;
        packet.sources[0].site_id = 1;
        packet.sites.push(SitePcm {
            id: 1,
            site_energy_and_metabolism: true,
            resource_power: false,
            onset: true,
            #[cfg(feature = "research")]
            tonal: false,
            samples: vec![0.; 512],
        });
        let mut restored = false;
        for id in (0..94).filter(|n| *n != 45) {
            assert_eq!(analysis.begin_hop(id), id == 46);
            let input = (id != 5).then_some(&packet);
            let ready = analysis.observe(id, &[0.; 512], input);
            if id == 5 || id == 46 {
                assert!(!ready);
            }
            if ready {
                let snapshot = analysis.snapshot();
                let f = snapshot.at_site(1);
                assert_eq!(f.ecology.site_end, Some((id + 1) * 512));
                assert_eq!(f.ecology.observations.len(), 1);
                assert_eq!(
                    f.ecology.observations[0]
                        .perception
                        .as_ref()
                        .unwrap()
                        .onset_habituation_end,
                    f.acoustic.onset_habituation_end
                );
                restored |= id > 46;
            }
        }
        assert!(restored);
        packet.sites.clear();
        packet.sources.clear();
        analysis.begin_hop(94);
        analysis.observe(94, &[0.; 512], Some(&packet));
        assert!(analysis.sites.is_empty() && analysis.snapshot().ecology.sites.is_empty());
    }

    fn same_observation(
        actual: &crate::core::stream::loo::Observation,
        expected: &crate::core::stream::loo::Observation,
    ) {
        fn bits(scan: &[f32]) -> Vec<u32> {
            scan.iter().map(|x| x.to_bits()).collect()
        }
        fn bits64(scan: &[f64]) -> Vec<u64> {
            scan.iter().map(|x| x.to_bits()).collect()
        }
        let owner = actual.owner;
        assert_eq!(owner, expected.owner);
        for (a, e) in [
            (&actual.power_scan, &expected.power_scan),
            (&actual.mass_scan, &expected.mass_scan),
            (&actual.level_scan, &expected.level_scan),
        ] {
            assert_eq!(a.as_deref().map(bits), e.as_deref().map(bits), "{owner:?}");
        }
        assert_eq!(actual.perception.is_some(), expected.perception.is_some());
        let (Some(a), Some(e)) = (&actual.perception, &expected.perception) else {
            return;
        };
        assert_eq!(bits(&a.h_scan), bits(&e.h_scan), "{owner:?}");
        assert_eq!(bits(&a.r_scan), bits(&e.r_scan), "{owner:?}");
        assert_eq!(bits(&a.score_scan), bits(&e.score_scan), "{owner:?}");
        assert_eq!(
            a.onset_habituation_state_scan.as_deref().map(bits),
            e.onset_habituation_state_scan.as_deref().map(bits),
            "{owner:?}"
        );
        assert_eq!(
            (a.onset_habituation_end, a.onset_habituation_known),
            (e.onset_habituation_end, e.onset_habituation_known),
            "{owner:?}"
        );
        assert_eq!(a.support.is_some(), e.support.is_some(), "{owner:?}");
        if let (Some(a), Some(e)) = (&a.support, &e.support) {
            assert_eq!(a.end_sample, e.end_sample);
            for (x, y) in [
                (&a.p, &e.p),
                (&a.g_c, &e.g_c),
                (&a.g_d, &e.g_d),
                (&a.k, &e.k),
            ] {
                assert_eq!(bits64(x), bits64(y), "{owner:?}");
            }
            assert_eq!(
                [a.mass, a.focus, a.conflict].map(f64::to_bits),
                [e.mass, e.focus, e.conflict].map(f64::to_bits)
            );
        }
    }

    /// A source whose own PCM has been silent since birth shares the stream's analysis
    /// until it sounds. Every field of every observation equals that of an observer
    /// analyzing for itself from birth, before and after the split, across an update
    /// and a gap.
    #[test]
    fn silent_observers_share_the_stream_bit_for_bit() {
        use crate::core::stream::loo::{ObservationRequest, Observer, PcmPacket, SourcePcm};
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let fs = params.fs;
        let mut stream = AnalysisStream::new(params.clone(), geometry.clone());
        stream.enable_onset_habituation(0.5);
        stream.enable_support(
            crate::core::harmonic_support::Geometry::new(
                &geometry.space,
                &params.harmonicity_kernel,
            ),
            true,
        );
        let hop = stream.hop_samples();
        let mut reference = stream.clone();
        let mut state = AnalysisState::new(stream, Default::default());
        let tone = |hz: f32, frame: u64| -> Vec<f32> {
            (0..hop)
                .map(|i| 0.02 * (2.0 * PI * hz * (frame as usize * hop + i) as f32 / fs).sin())
                .collect()
        };
        let hr = ObservationRequest {
            hr: true,
            ..Default::default()
        };
        // Owner, request, birth frame, first sounding frame, own frequency.
        let sources = [
            (
                voice(1, 0),
                ObservationRequest {
                    onset_history: true,
                    ..hr
                },
                0,
                30,
                330.0,
            ),
            (voice(2, 0), hr, 5, u64::MAX, 0.0),
            (
                flora(3),
                ObservationRequest {
                    resource_power: true,
                    level: true,
                    density_mass: true,
                    ..hr
                },
                8,
                50,
                523.0,
            ),
            (
                flora(4),
                ObservationRequest {
                    resource_power: true,
                    ..Default::default()
                },
                10,
                40,
                660.0,
            ),
            (voice(5, 0), hr, 20, 20, 247.0),
        ];
        let gap = 62;
        let mut observers = Vec::new();
        let mut seen = [0; 3];
        for frame in (0..90_u64).filter(|&f| f != gap - 1) {
            #[cfg(feature = "research")]
            if frame == 25 {
                let update = LandscapeUpdate {
                    research: crate::core::landscape::ResearchLandscapeUpdate {
                        support_preference: [Some(0.5), None, None],
                        ..Default::default()
                    },

                    ..Default::default()
                };
                state.update(update);
                observers
                    .iter_mut()
                    .for_each(|o: &mut Observer| o.update(update));
                reference.apply_update(update);
            }
            assert_eq!(state.begin_hop(frame), frame == gap);
            if frame == gap {
                observers.iter_mut().for_each(Observer::reset);
                reference.gap_to(frame * hop as u64);
            }
            let present: Vec<_> = sources.iter().filter(|s| frame >= s.2).collect();
            let owns: Vec<_> = present
                .iter()
                .map(|s| {
                    if frame >= s.3 {
                        tone(s.4, frame)
                    } else {
                        vec![0.0; hop]
                    }
                })
                .collect();
            let mut mix = tone(220.0, frame);
            for own in &owns {
                mix.iter_mut().zip(own).for_each(|(m, o)| *m += o);
            }
            if let Some(born) = present.iter().find(|s| s.2 == frame) {
                observers.push(Observer::new(born.0, born.1, &reference));
            }
            for (observer, own) in observers.iter_mut().zip(&owns) {
                observer.process(&mix, own);
            }
            reference.process(&mix);
            let (recycle, _) = crate::handoff::unbounded();
            let packet = PcmPacket {
                sites: Vec::new(),
                sources: present
                    .iter()
                    .zip(&owns)
                    .map(|(s, own)| SourcePcm {
                        owner: s.0,
                        request: s.1,
                        site_id: 0,
                        habitat: own.clone(),
                    })
                    .collect(),
                recycle,
            };
            state.observe(frame, &mix, Some(&packet));
            let snapshot = state.snapshot();
            for ((s, expected), actual) in present.iter().zip(&observers).zip(&state.loo_streams) {
                assert_eq!(
                    actual.is_shared(),
                    frame < s.3 && frame < gap,
                    "{frame} {:?}",
                    s.0
                );
                let observation = snapshot.ecology.observation(s.0).unwrap();
                same_observation(observation, &expected.snapshot());
                if let Some(perception) = &observation.perception {
                    seen[0] += usize::from(perception.support.is_some());
                    seen[1] += usize::from(perception.onset_habituation_known);
                }
                seen[2] += usize::from(observation.power_scan.is_some());
            }
        }
        assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
    }

    #[test]
    fn flora_and_voice_share_numeric_id_without_sharing_history() {
        use crate::core::stream::loo::{PcmPacket, SourcePcm};
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let fs = params.fs;
        let stream = AnalysisStream::new(params, geometry);
        let hop = stream.hop_samples();
        let (tx, rx) = crate::handoff::unbounded();
        let (result_tx, result_rx) = crate::handoff::unbounded();
        let (_, updates) = crate::handoff::unbounded();
        let (recycle, _) = crate::handoff::unbounded();
        for frame in 0..40 {
            let mix: Arc<[f32]> = (0..hop)
                .map(|i| {
                    0.03 * (std::f32::consts::TAU * 440.0 * (frame as usize * hop + i) as f32 / fs)
                        .sin()
                })
                .collect();
            let sources = vec![
                SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: 0,
                        id: 7,
                        generation: 0,
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: mix.to_vec(),
                },
                SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: 1,
                        id: 7,
                        generation: u32::from(frame >= 36),
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        resource_power: true,
                        level: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.0; hop],
                },
            ];
            tx.send((
                frame,
                mix,
                Some(PcmPacket {
                    sites: Vec::new(),
                    sources,
                    recycle: recycle.clone(),
                }),
            ))
            .unwrap();
        }
        drop(tx);
        run(
            stream,
            rx,
            result_tx,
            updates,
            AnalysisDelivery::Ordered,
            Default::default(),
        );
        for (id, frame) in result_rx.try_iter() {
            let frame = frame.unwrap();
            assert_eq!(frame.ecology.observations.len(), 2);
            let voice = frame.ecology.observation(voice(7, 0)).unwrap();
            let voice = voice.perception.as_ref().unwrap();
            assert!(voice.h_scan.iter().all(|&x| x == 0.0));
            let flora_owner = crate::core::stream::loo::OwnerKey {
                generation: u32::from(id >= 36),
                ..flora(7)
            };
            let observation = frame.ecology.observation(flora_owner).unwrap();
            if id >= 32 {
                assert!(
                    observation
                        .power_scan
                        .as_ref()
                        .unwrap()
                        .iter()
                        .any(|&p| p > 0.0)
                );
            }
        }
    }

    #[test]
    fn loo_birth_history_and_generation_share_publication_frame() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let template = AnalysisStream::new(params.clone(), geometry);
        let hop = template.hop_samples();
        for ordered in [false, true] {
            let mut reference = template.clone();
            let (tx, rx) = crate::handoff::unbounded();
            let (result_tx, result_rx) = crate::handoff::unbounded();
            let (_, updates) = crate::handoff::unbounded();
            let mut expected = Vec::new();
            for id in 0..40 {
                let mix: Arc<[f32]> = (0..hop)
                    .map(|i| ((id * hop + i) as f32 * 0.11).sin() * 0.2)
                    .collect();
                let own: Vec<_> = mix.iter().map(|x| x * 0.5).collect();
                let active = (2..38).contains(&id);
                // Before birth the Voice contributes no PCM; copy the complete mixed history.
                let removed: Vec<_> = mix
                    .iter()
                    .zip(&own)
                    .map(|(a, b)| if active { a - b } else { *a })
                    .collect();
                let mut frame = reference.process(&removed).clone();
                frame.recompute_consonance(&params);
                expected.push(active.then_some(frame.acoustic.consonance_field_score));
                tx.send((id as u64, mix, active.then(|| packet(7, 2, &own))))
                    .unwrap();
            }
            drop(tx);
            let delivery = if ordered {
                AnalysisDelivery::Ordered
            } else {
                AnalysisDelivery::Latest(result_rx.clone())
            };
            run(
                template.clone(),
                rx,
                result_tx,
                updates,
                delivery,
                Default::default(),
            );
            let frames: Vec<_> = result_rx.try_iter().collect();
            assert_eq!(frames.len(), if ordered { 40 } else { 1 });
            for (id, frame) in frames {
                let frame = frame.unwrap();
                if let Some(expected) = &expected[id as usize] {
                    assert_eq!(frame.ecology.observations.len(), 1);
                    let observation = frame.ecology.observation(voice(7, 2)).unwrap();
                    assert_eq!(
                        &*observation.perception.as_ref().unwrap().score_scan,
                        expected
                    );
                } else {
                    assert!(frame.ecology.observations.is_empty());
                }
            }
        }
    }

    #[test]
    fn pcm_loo_latest_publishes_active_final_hop() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let template = AnalysisStream::new(params.clone(), geometry);
        let mut reference = template.clone();
        let hop = template.hop_samples();
        let (tx, rx) = crate::handoff::unbounded();
        let (result_tx, result_rx) = crate::handoff::unbounded();
        let (_, updates) = crate::handoff::unbounded();
        for id in 0..40 {
            let mix: Arc<[f32]> = (0..hop)
                .map(|i| ((id * hop + i) as f32 * 0.11).sin() * 0.2)
                .collect();
            let own: Vec<_> = mix.iter().map(|x| x * 0.5).collect();
            let active = id >= 2;
            let removed: Vec<_> = mix
                .iter()
                .zip(&own)
                .map(|(mix, own)| if active { mix - own } else { *mix })
                .collect();
            reference.process(&removed);
            tx.send((id as u64, mix, active.then(|| packet(7, 2, &own))))
                .unwrap();
        }
        drop(tx);
        run(
            template,
            rx,
            result_tx,
            updates,
            AnalysisDelivery::Latest(result_rx.clone()),
            Default::default(),
        );
        let frames: Vec<_> = result_rx.try_iter().collect();
        assert_eq!(frames.len(), 1);
        let (id, frame) = &frames[0];
        assert_eq!(*id, 39);
        let frame = frame.as_ref().unwrap();
        assert_eq!(
            frame.ecology.observations.len(),
            1,
            "Latest must publish the final active observer"
        );
        let observation = frame
            .ecology
            .observation(voice(7, 2))
            .and_then(|o| o.perception.as_ref())
            .unwrap();
        let mut expected = reference.last().clone();
        expected.recompute_consonance(&params);
        assert!(expected.acoustic.harmonicity01.iter().any(|h| *h > 0.));
        assert_eq!(observation.h_scan, expected.acoustic.harmonicity01);
        assert_eq!(observation.r_scan, expected.acoustic.roughness01);
        assert_eq!(
            &*observation.score_scan,
            &expected.acoustic.consonance_field_score
        );
    }

    #[test]
    fn pcm_loo_generation_starts_from_mixed_not_old_exclusion_history() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let template = AnalysisStream::new(params.clone(), geometry);
        let hop = template.hop_samples();
        let mut mixed = template.clone();
        let mut old_reference = template.clone();
        let mut new_reference = None;
        let mut fresh_reference = template.clone();
        let (tx, rx) = crate::handoff::unbounded();
        let (result_tx, result_rx) = crate::handoff::unbounded();
        let (_, updates) = crate::handoff::unbounded();
        let mut expected = Vec::new();
        for id in 0..24 {
            let old: Vec<_> = (0..hop)
                .map(|i| {
                    let t = (id * hop + i) as f32;
                    if id < 2 { 0. } else { (t * 0.07).sin() * 0.2 }
                })
                .collect();
            let own: Vec<_> = (0..hop)
                .map(|i| {
                    if id < 12 {
                        old[i]
                    } else {
                        ((id * hop + i) as f32 * 0.11).sin() * 0.15
                    }
                })
                .collect();
            let mix: Arc<[f32]> = (0..hop)
                .map(|i| {
                    let other = ((id * hop + i) as f32 * 0.031).sin() * 0.07;
                    old[i] + other + if id >= 12 { own[i] } else { 0. }
                })
                .collect();
            if id == 12 {
                // The old Voice stays in the mixed history and is now another source.
                new_reference = Some(mixed.clone());
            }
            let removed: Vec<_> = mix
                .iter()
                .zip(&own)
                .map(|(mix, own)| if id >= 2 { mix - own } else { *mix })
                .collect();
            old_reference.process(&removed);
            let mut frame = if let Some(reference) = &mut new_reference {
                reference.process(&removed).clone()
            } else {
                old_reference.last().clone()
            };
            frame.recompute_consonance(&params);
            if id >= 12 {
                let mut stale = old_reference.last().clone();
                stale.recompute_consonance(&params);
                let mut fresh = fresh_reference.process(&removed).clone();
                fresh.recompute_consonance(&params);
                if id == 12 {
                    assert_ne!(
                        frame.acoustic.consonance_field_score,
                        stale.acoustic.consonance_field_score,
                        "fixture must distinguish the old exclusion history"
                    );
                    assert_ne!(
                        frame.acoustic.consonance_field_score,
                        fresh.acoustic.consonance_field_score,
                        "fixture must distinguish a zero-history birth"
                    );
                }
            }
            expected.push((id >= 2).then_some((
                if id < 12 { 2 } else { 3 },
                frame.acoustic.consonance_field_score,
            )));
            mixed.process(&mix);
            tx.send((
                id as u64,
                mix,
                (id >= 2).then(|| packet(7, if id < 12 { 2 } else { 3 }, &own)),
            ))
            .unwrap();
        }
        drop(tx);
        run(
            template,
            rx,
            result_tx,
            updates,
            AnalysisDelivery::Ordered,
            Default::default(),
        );
        let frames: Vec<_> = result_rx.try_iter().collect();
        assert_eq!(frames.len(), 24);
        for (id, frame) in frames {
            let frame = frame.unwrap();
            if let Some((generation, score)) = &expected[id as usize] {
                assert_eq!(frame.ecology.observations.len(), 1);
                let observation = frame.ecology.observation(voice(7, *generation)).unwrap();
                assert_eq!(
                    &*observation.perception.as_ref().unwrap().score_scan,
                    score,
                    "frame {id}"
                );
            } else {
                assert!(frame.ecology.observations.is_empty());
            }
        }
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn loo_analysis_steady_state_allocation_census() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let template = AnalysisStream::new(params, geometry);
        let hop = template.hop_samples();
        for active in [false, true] {
            let (tx, rx) = crate::handoff::bounded(1);
            let (result_tx, result_rx) = crate::handoff::bounded::<AnalysisResult>(1);
            let (_, updates) = crate::handoff::unbounded();
            let producer = thread::spawn(move || {
                let audio: Arc<[f32]> = (0..hop).map(|i| (i as f32 * 0.13).sin() * 0.2).collect();
                for id in 0..12 {
                    tx.send((id, audio.clone(), active.then(|| packet(7, 0, &audio))))
                        .unwrap();
                    let (actual_id, frame) = result_rx.recv().unwrap();
                    assert_eq!(actual_id, id);
                    assert_eq!(!frame.unwrap().ecology.observations.is_empty(), active);
                }
            });
            run(
                template.clone(),
                rx,
                result_tx,
                updates,
                AnalysisDelivery::Ordered,
                Default::default(),
            );
            producer.join().unwrap();
        }
    }

    #[test]
    fn listener_following_the_field_matches_independent_listener_analysis() {
        // Flora-like wiring: the field has a power scan and display support; the listener
        // has neither power nor history, but keeps its own TC state.
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let support = crate::core::harmonic_support::Geometry::new(
            &geometry.space,
            &params.harmonicity_kernel,
        );
        let mut field_stream = AnalysisStream::new(params.clone(), geometry.clone());
        field_stream.enable_support(support, false);
        field_stream.publish_support_for_display(true);
        #[cfg(feature = "research")]
        let listener_stream = {
            let mut stream = AnalysisStream::new(params.clone(), geometry).with_power(false);
            stream.enable_tonal_context(crate::core::tonal_context::Decoder::unqueried_for_test());
            stream
        };
        #[cfg(not(feature = "research"))]
        let listener_stream = AnalysisStream::new(params.clone(), geometry).with_power(false);
        let mut field = AnalysisState::new(field_stream, Default::default());
        let mut follower = AnalysisState::new(listener_stream.clone(), Default::default());
        let mut reference = AnalysisState::new(listener_stream, Default::default());
        assert!(follower.can_follow() && !field.can_follow());
        let hop = reference.hop_samples;
        let tone = |hz: f32, frame: u64, amp: f32| -> Vec<f32> {
            (0..hop)
                .map(|n| {
                    let t = (frame as usize * hop + n) as f32 / params.fs;
                    amp * (2. * PI * hz * t).sin()
                })
                .collect()
        };
        let mut follows = true;
        let mut published = [0, 0];
        // Frames 21..=23 are a gap on both buses; habitat alone carries a tone from 90 to 99.
        for frame in (0..21).chain(24..120) {
            let presentation: Arc<[f32]> = tone(220., frame, 0.05 + 0.001 * frame as f32)
                .iter()
                .zip(tone(330., frame, if frame < 12 { 0. } else { 0.03 }))
                .map(|(a, b)| a + b)
                .collect();
            let habitat: Arc<[f32]> = if (90..100).contains(&frame) {
                presentation
                    .iter()
                    .zip(tone(300., frame, 0.04))
                    .map(|(a, b)| a + b)
                    .collect()
            } else {
                presentation.clone()
            };
            if frame == 10 {
                // An update that reaches only the listener bus.
                let update = LandscapeUpdate {
                    roughness_aversion: Some(0.3),
                    harmonicity_preference: Some(0.5),
                    ..Default::default()
                };
                follower.update(update);
                reference.update(update);
            }
            let gap = field.begin_hop(frame);
            assert_eq!(follower.begin_hop(frame), gap);
            assert_eq!(reference.begin_hop(frame), gap);
            assert_eq!(gap, frame == 24);
            if follows && presentation[..] != habitat[..] {
                follower.split_from(&field);
                follows = false;
            }
            assert_eq!(follows, frame < 90);
            field.observe(frame, &habitat, None);
            let expected = reference.observe(frame, &presentation, None);
            let actual = if follows {
                follower.follow(frame, &presentation, &field)
            } else {
                follower.observe(frame, &presentation, None)
            };
            assert_eq!(actual, expected, "publication at frame {frame}");
            assert_eq!(
                format!("{:?}", follower.stream.last()),
                format!("{:?}", reference.stream.last()),
                "listener analysis {frame}"
            );
            if expected {
                assert_eq!(
                    format!("{:?}", follower.snapshot()),
                    format!("{:?}", reference.snapshot()),
                    "listener frame {frame}"
                );
                published[usize::from(!follows)] += 1;
            }
        }
        assert!(published[0] > 0 && published[1] > 0, "{published:?}");
    }
}
