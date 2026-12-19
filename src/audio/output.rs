use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use crate::audio::limiter::{Limiter, LimiterMeter, LimiterMode};

use anyhow::{Context, ensure};
use ringbuf::traits::*;
use ringbuf::{HeapCons, HeapProd, HeapRb};
use tracing::{debug, info};

#[path = "recovery.rs"]
mod recovery;
use crate::clock::Instant;
use crate::handoff::{Receiver, Sender, bounded};
pub(crate) use recovery::StreamState;
use recovery::{Recovery, stream_lost};
use std::time::Duration;

const PREFERRED_OUTPUT_SAMPLE_RATE: u32 = 48_000;

fn buffer_capacity_frames(
    sample_rate: u32,
    latency_ms: f32,
    hop_size: usize,
    min_frames: usize,
) -> anyhow::Result<usize> {
    ensure!(sample_rate > 0, "audio sample rate must be positive");
    ensure!(
        latency_ms.is_finite() && latency_ms > 0.0,
        "audio.latency_ms must be finite and positive"
    );
    ensure!(hop_size > 0, "analysis.hop_size must be positive");
    let target_frames = (sample_rate as f64 * latency_ms as f64 / 1000.0)
        .round()
        .max(1.0);
    let max_frames = isize::MAX as usize / std::mem::size_of::<f32>();
    ensure!(
        target_frames < (max_frames / 2) as f64,
        "audio.latency_ms exceeds the addressable audio buffer size"
    );
    let capacity = (target_frames as usize)
        .checked_mul(2)
        .context("audio buffer capacity overflow")?
        .max(min_frames)
        .max(hop_size);
    ensure!(capacity <= max_frames, "audio buffer capacity is too large");
    Ok(capacity)
}

fn fill_output(
    cons: &mut HeapCons<f32>,
    data: &mut [f32],
    channels: usize,
    underrun_frames: &AtomicU64,
) {
    let mut missing = 0u64;
    for frame in data.chunks_exact_mut(channels) {
        let sample = cons.try_pop().unwrap_or_else(|| {
            missing += 1;
            0.0
        });
        frame.fill(sample);
    }
    if missing > 0 {
        underrun_frames.fetch_add(missing, Ordering::Relaxed);
    }
}

fn fill_stereo(state: &mut CallbackState, data: &mut [f32], channels: usize, missing: &AtomicU64) {
    let mut scratch = [0.; 512];
    for block in data.chunks_mut(channels * 256) {
        let pcm = &mut scratch[..2 * (block.len() / channels)];
        let read = state.consumer.pop_slice(pcm);
        debug_assert_eq!(read % 2, 0);
        pcm[read..].fill(0.);
        if read < pcm.len() {
            missing.fetch_add(((pcm.len() - read) / 2) as u64, Ordering::Relaxed);
        }
        state.guard.process_interleaved(pcm, 2);
        for (frame, pair) in block.chunks_exact_mut(channels).zip(pcm.as_chunks::<2>().0) {
            let count = channels.min(2);
            frame[..count].copy_from_slice(&pair[..count]);
            frame[count..].fill(0.);
        }
    }
}

fn choose_f32_config(
    default: &cpal::SupportedStreamConfig,
    ranges: impl Iterator<Item = cpal::SupportedStreamConfigRange>,
) -> Option<cpal::SupportedStreamConfig> {
    let candidate = ranges
        .filter(|range| range.sample_format() == cpal::SampleFormat::F32)
        .max_by_key(|range| {
            (
                range.min_sample_rate() <= PREFERRED_OUTPUT_SAMPLE_RATE
                    && PREFERRED_OUTPUT_SAMPLE_RATE <= range.max_sample_rate(),
                range.channels() == default.channels(),
                range.channels(),
            )
        });
    if let Some(range) = candidate {
        if range.min_sample_rate() <= PREFERRED_OUTPUT_SAMPLE_RATE
            && PREFERRED_OUTPUT_SAMPLE_RATE <= range.max_sample_rate()
        {
            return Some(range.with_sample_rate(PREFERRED_OUTPUT_SAMPLE_RATE));
        }
        if default.sample_format() != cpal::SampleFormat::F32 {
            let rate = default
                .sample_rate()
                .clamp(range.min_sample_rate(), range.max_sample_rate());
            return Some(range.with_sample_rate(rate));
        }
    }
    (default.sample_format() == cpal::SampleFormat::F32).then_some(*default)
}

fn select_output_config(device: &cpal::Device) -> anyhow::Result<cpal::SupportedStreamConfig> {
    let default = device
        .default_output_config()
        .context("No default config")?;
    if default.sample_rate() == PREFERRED_OUTPUT_SAMPLE_RATE
        && default.sample_format() == cpal::SampleFormat::F32
    {
        return Ok(default);
    }
    let selected = match device.supported_output_configs() {
        Ok(configs) => choose_f32_config(&default, configs),
        Err(err) => {
            debug!("Could not enumerate supported output configs: {err}");
            (default.sample_format() == cpal::SampleFormat::F32).then_some(default)
        }
    }
    .context("Audio output device has no supported f32 configuration")?;
    info!(
        "Audio output config: {} Hz ch={} fmt={:?} (default {} Hz fmt={:?})",
        selected.sample_rate(),
        selected.channels(),
        selected.sample_format(),
        default.sample_rate(),
        default.sample_format()
    );
    Ok(selected)
}

pub(crate) struct OutputDevice {
    device: cpal::Device,
    backend: String,
    pub(crate) supported: cpal::SupportedStreamConfig,
}

pub(crate) fn default_output_device() -> anyhow::Result<OutputDevice> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .context("No default output device")?;
    Ok(OutputDevice {
        supported: select_output_config(&device)?,
        device,
        backend: format!("{:?}", host.id()),
    })
}

/// Module for connecting to the output device.
pub struct AudioOutput {
    stream: Option<cpal::Stream>,
    pub config: cpal::StreamConfig,
    device_info: AudioDeviceInfo,
    counters: Arc<AudioCallbackCounters>,
    recycle_tx: Sender<CallbackState>,
    recycle_rx: Receiver<CallbackState>,
    recovery: Recovery,
}

pub(crate) use super::telemetry::{AudioCallbackCounters, AudioDeviceInfo};

struct CallbackState {
    stereo: bool,
    consumer: HeapCons<f32>,
    guard: Limiter,
}

struct CallbackLease {
    state: Option<CallbackState>,
    recycle: Sender<CallbackState>,
}

impl Drop for CallbackLease {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            let _ = self.recycle.try_send(state);
        }
    }
}

fn build_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut lease: CallbackLease,
    counters: &Arc<AudioCallbackCounters>,
) -> Result<cpal::Stream, cpal::Error> {
    let callback_counters = Arc::clone(counters);
    let error_counters = Arc::clone(counters);
    let channels = config.channels as usize;
    device.build_output_stream(
        config,
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            callback_counters
                .callback_count
                .fetch_add(1, Ordering::Relaxed);
            callback_counters
                .callback_frames_total
                .fetch_add((data.len() / channels) as u64, Ordering::Relaxed);
            let state = lease.state.as_mut().expect("callback state lease");
            if state.stereo {
                fill_stereo(state, data, channels, &callback_counters.underrun_frames);
                return;
            }
            fill_output(
                &mut state.consumer,
                data,
                channels,
                &callback_counters.underrun_frames,
            );
            state.guard.process_interleaved(data, channels);
        },
        move |err| {
            error_counters.record_error(err.kind());
        },
        None,
    )
}

impl AudioCallbackCounters {
    fn record_error(&self, kind: cpal::ErrorKind) {
        self.callback_errors_total.fetch_add(1, Ordering::Relaxed);
        if kind == cpal::ErrorKind::Xrun {
            self.xruns_total.fetch_add(1, Ordering::Relaxed);
        }
        if stream_lost(kind) {
            self.stream_lost.store(true, Ordering::Release);
        }
    }
}

impl AudioOutput {
    pub(crate) fn start_prepared(&self) -> anyhow::Result<()> {
        self.stream
            .as_ref()
            .expect("prepared output stream")
            .play()
            .context("Failed to start output stream")
    }

    /// Start AudioOutput and return a Producer for the worker loop.
    pub(crate) fn new(
        selection: OutputDevice,
        settings: &crate::config::AppConfig,
        guard_mode: LimiterMode,
        guard_meter: Option<Arc<LimiterMeter>>,
        output_gain: f32,
        defer_start: bool,
    ) -> anyhow::Result<(Self, HeapProd<f32>)> {
        let OutputDevice {
            device,
            backend,
            supported: supported_config,
        } = selection;
        let latency_ms = settings.audio.latency_ms;
        let hop_size = settings.analysis.hop_size;
        let output_channels = settings.output_channels();
        let device_name = device
            .description()
            .context("No audio device description")?
            .name()
            .to_string();

        let sample_rate = supported_config.sample_rate();
        let channels = supported_config.channels();
        ensure!(channels > 0, "audio output device has no channels");

        let config = cpal::StreamConfig {
            channels,
            sample_rate,
            buffer_size: cpal::BufferSize::Default,
        };

        let min_frames = match supported_config.buffer_size() {
            cpal::SupportedBufferSize::Range { min, .. } => (*min as usize)
                .checked_mul(2)
                .context("audio device buffer size overflow")?,
            cpal::SupportedBufferSize::Unknown => 512,
        };
        let capacity_frames =
            buffer_capacity_frames(sample_rate, latency_ms, hop_size, min_frames)?;
        info!(
            "Audio buffer config: sr={} ch={} latency_ms={} hop_size={} capacity_frames={}",
            sample_rate, channels, latency_ms, hop_size, capacity_frames
        );
        let rb = HeapRb::<f32>::try_new(
            capacity_frames
                .checked_mul(output_channels)
                .context("audio ring size overflow")?,
        )
        .context("Failed to allocate audio buffer")?;
        let (prod, cons): (HeapProd<f32>, HeapCons<f32>) = rb.split();
        let counters = Arc::new(AudioCallbackCounters::default());

        let mut guard = Limiter::new(
            guard_mode,
            sample_rate,
            if output_channels == 2 {
                2
            } else {
                channels as usize
            },
        )
        .with_input_gain(output_gain);
        if let Some(meter) = guard_meter {
            guard = guard.with_meter(meter);
        }

        let (recycle_tx, recycle_rx) = bounded(1);
        let lease = CallbackLease {
            state: Some(CallbackState {
                stereo: output_channels == 2,
                consumer: cons,
                guard,
            }),
            recycle: recycle_tx.clone(),
        };
        let stream = build_stream(&device, config, lease, &counters)
            .context("Failed to build output stream")?;
        if !defer_start {
            stream.play().context("Failed to start output stream")?;
        }

        Ok((
            Self {
                stream: Some(stream),
                config,
                device_info: AudioDeviceInfo {
                    backend,
                    device_name,
                    sample_rate,
                    channels,
                    ring_capacity_frames: capacity_frames,
                },
                counters,
                recycle_tx,
                recycle_rx,
                recovery: Recovery::new(Instant::now()),
            },
            prod,
        ))
    }

    pub(crate) fn stream_state(&self) -> StreamState {
        self.recovery.state
    }

    /// Called by the GUI or headless owner; never opens devices on the worker.
    pub(crate) fn supervise(&mut self, cadence: Duration) -> Result<(), String> {
        let now = Instant::now();
        let frames = self.counters.callback_frames_total.load(Ordering::Relaxed);
        let lost = self.counters.stream_lost.swap(false, Ordering::AcqRel);
        let ring_duration = Duration::from_secs_f64(
            self.device_info.ring_capacity_frames as f64 / self.config.sample_rate as f64,
        );
        if self
            .recovery
            .observe(now, frames, lost, ring_duration, cadence)
        {
            self.counters.recovering.store(true, Ordering::Release);
            self.stream.take();
        }
        if self.recovery.retry_due(now)
            && let Ok(state) = self.recycle_rx.try_recv()
        {
            // Own the lease before any fallible device operation.
            let lease = CallbackLease {
                state: Some(state),
                recycle: self.recycle_tx.clone(),
            };
            let result = (|| {
                let host = cpal::default_host();
                let device = host
                    .default_output_device()
                    .ok_or_else(|| cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable))?;
                let stream = build_stream(&device, self.config, lease, &self.counters)?;
                stream.play()?;
                Ok::<_, cpal::Error>(stream)
            })();
            let completed = Instant::now();
            self.recovery.attempted(
                completed,
                result.as_ref().map(|_| ()).map_err(|err| err.kind()),
                cadence,
                self.counters.callback_frames_total.load(Ordering::Relaxed),
            );
            match result {
                Ok(stream) => {
                    self.stream = Some(stream);
                    self.counters.rebuilds_total.fetch_add(1, Ordering::Relaxed);
                    self.counters.recovering.store(false, Ordering::Release);
                }
                Err(err) if self.recovery.state == StreamState::Failed => {
                    self.counters.failed.store(true, Ordering::Release);
                    self.counters.recovering.store(false, Ordering::Release);
                    return Err(format!("Audio recovery failed: {err}"));
                }
                Err(err) => debug!("Audio recovery pending: {err}"),
            }
        }
        Ok(())
    }

    pub(crate) fn underrun_frames(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.counters.underrun_frames)
    }

    pub(crate) fn device_info(&self) -> AudioDeviceInfo {
        self.device_info.clone()
    }

    pub(crate) fn counters(&self) -> Arc<AudioCallbackCounters> {
        Arc::clone(&self.counters)
    }

    /// The first published chunk starts underrun accounting, excluding setup callbacks.
    pub fn push_samples(
        prod: &mut HeapProd<f32>,
        samples: &[f32],
        reset_underrun_frames: Option<&AtomicU64>,
    ) {
        let mut offset = 0;
        while offset < samples.len() {
            let written = prod.push_slice(&samples[offset..]);
            offset += written;

            if offset < samples.len() {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        if let Some(count) = reset_underrun_frames {
            count.store(0, Ordering::Relaxed);
        }
    }
}

impl Drop for AudioOutput {
    fn drop(&mut self) {
        if self.stream.is_some() {
            debug!("AudioOutput drop: stopping CPAL stream.");
        }
        self.stream.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_build_closure_returns_consumer_and_limiter_for_the_same_producer() {
        let (mut producer, consumer) = HeapRb::<f32>::new(4).split();
        producer.push_slice(&[0.25, -0.5]);
        let (tx, rx) = bounded(1);
        let mut lease = CallbackLease {
            state: Some(CallbackState {
                stereo: false,
                consumer,
                guard: Limiter::new(LimiterMode::None, 48_000, 1).with_input_gain(2.0),
            }),
            recycle: tx.clone(),
        };
        let callback = move |data: &mut [f32]| {
            let state = lease.state.as_mut().unwrap();
            fill_output(&mut state.consumer, data, 1, &AtomicU64::new(0));
            state.guard.process_interleaved(data, 1);
        };
        // A failed CPAL build drops its data callback without ever invoking it.
        drop(Box::new(callback));
        let mut state = rx.try_recv().expect("state recycled after failed build");
        let mut data = [0.0; 2];
        fill_output(&mut state.consumer, &mut data, 1, &AtomicU64::new(0));
        state.guard.process_interleaved(&mut data, 1);
        assert_eq!(data, [0.5, -1.0]);
        assert_eq!(producer.push_slice(&[0.75; 4]), 4);
        drop(CallbackLease {
            state: Some(state),
            recycle: tx,
        });
        assert_eq!(rx.try_recv().unwrap().consumer.occupied_len(), 4);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn error_callback_counts_xruns_without_losing_a_live_stream() {
        let counters = AudioCallbackCounters::default();
        for kind in [
            cpal::ErrorKind::Xrun,
            cpal::ErrorKind::DeviceChanged,
            cpal::ErrorKind::RealtimeDenied,
            cpal::ErrorKind::Other,
        ] {
            counters.record_error(kind);
        }
        assert_eq!(counters.callback_errors_total.load(Ordering::Relaxed), 4);
        assert_eq!(counters.xruns_total.load(Ordering::Relaxed), 1);
        assert!(!counters.stream_lost.load(Ordering::Relaxed));
        counters.record_error(cpal::ErrorKind::StreamInvalidated);
        assert!(counters.stream_lost.load(Ordering::Relaxed));
        assert!(!counters.failed.load(Ordering::Relaxed));
    }

    #[test]
    fn output_selection_requires_f32_even_at_the_default_rate() {
        let range = |format, min, max| {
            cpal::SupportedStreamConfigRange::new(
                2,
                min,
                max,
                cpal::SupportedBufferSize::Unknown,
                format,
            )
        };
        let default = range(cpal::SampleFormat::I16, 48_000, 48_000).with_sample_rate(48_000);
        let selected = choose_f32_config(
            &default,
            [
                range(cpal::SampleFormat::I16, 48_000, 96_000),
                range(cpal::SampleFormat::F32, 44_100, 48_000),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(selected.sample_format(), cpal::SampleFormat::F32);
        assert_eq!(selected.sample_rate(), 48_000);
        let fallback = choose_f32_config(
            &default,
            [range(cpal::SampleFormat::F32, 44_100, 44_100)].into_iter(),
        )
        .unwrap();
        assert_eq!(fallback.sample_format(), cpal::SampleFormat::F32);
        assert_eq!(fallback.sample_rate(), 44_100);
        assert!(
            choose_f32_config(
                &default,
                [range(cpal::SampleFormat::I16, 44_100, 48_000)].into_iter()
            )
            .is_none()
        );
        assert_eq!(
            choose_f32_config(&fallback, std::iter::empty())
                .unwrap()
                .sample_rate(),
            44_100
        );
    }

    #[test]
    fn low_latency_buffer_accepts_a_complete_worker_hop() {
        let capacity = buffer_capacity_frames(48_000, 0.1, 4096, 512).unwrap();
        assert_eq!(capacity, 4096);
        let (mut prod, _cons) = HeapRb::<f32>::new(capacity).split();
        assert_eq!(prod.push_slice(&[0.25; 4096]), 4096);
    }

    #[test]
    fn buffer_capacity_respects_latency_and_device_minimum() {
        assert_eq!(
            buffer_capacity_frames(48_000, 50.0, 512, 256).unwrap(),
            4800
        );
        assert_eq!(
            buffer_capacity_frames(48_000, 0.1, 256, 1024).unwrap(),
            1024
        );
    }

    #[test]
    fn invalid_buffer_dimensions_return_errors() {
        for latency in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(buffer_capacity_frames(48_000, latency, 512, 512).is_err());
        }
        assert!(buffer_capacity_frames(0, 50.0, 512, 512).is_err());
        assert!(buffer_capacity_frames(48_000, 50.0, 0, 512).is_err());
        assert!(buffer_capacity_frames(48_000, 50.0, usize::MAX, 512).is_err());
        assert!(buffer_capacity_frames(48_000, 50.0, 512, usize::MAX).is_err());
    }

    #[test]
    fn callback_counts_missing_frames_and_duplicates_channels() {
        let (mut prod, mut cons) = HeapRb::<f32>::new(4).split();
        assert_eq!(prod.push_slice(&[0.25, -0.5]), 2);
        let missing = AtomicU64::new(0);
        let mut data = [9.0; 8];
        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(data, [0.25, 0.25, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(missing.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn stereo_devices_get_conditioned_frames_and_count_missing_frames() {
        for width in [1, 2, 4] {
            let (mut prod, consumer) = HeapRb::<f32>::new(4).split();
            prod.push_slice(&[0.1, -0.2, 0.3, -0.4]);
            let mut state = CallbackState {
                consumer,
                stereo: true,
                guard: Limiter::new(LimiterMode::None, 48000, 2).with_input_gain(2.),
            };
            let missing = AtomicU64::new(0);
            let mut data = vec![9.; width * 3];
            fill_stereo(&mut state, &mut data, width, &missing);
            for (frame, pair) in data
                .chunks_exact(width)
                .zip([[0.2, -0.4], [0.6, -0.8], [0., 0.]])
            {
                assert_eq!(&frame[..width.min(2)], &pair[..width.min(2)]);
                assert!(frame.iter().skip(2).all(|&x| x == 0.));
            }
            assert_eq!(missing.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn callback_output_gain_only_scales_the_device_copy() {
        let presentation: Arc<[f32]> = Arc::from([0.1, -0.2]);
        let listener = Arc::clone(&presentation);
        let (mut prod, mut cons) = HeapRb::<f32>::new(4).split();
        assert_eq!(prod.push_slice(&presentation), 2);
        let mut data = [0.0; 4];
        fill_output(&mut cons, &mut data, 2, &AtomicU64::new(0));
        let mut guard = Limiter::new(LimiterMode::default(), 48_000, 2).with_input_gain(2.0);
        guard.process_interleaved(&mut data, 2);
        assert_eq!(data, [0.2, 0.2, -0.4, -0.4]);
        assert_eq!(&*listener, &[0.1, -0.2]);
    }

    #[test]
    fn callback_does_not_count_queued_silence_as_underrun() {
        let (mut prod, mut cons) = HeapRb::<f32>::new(4).split();
        assert_eq!(prod.push_slice(&[0.0; 4]), 4);
        let missing = AtomicU64::new(0);
        let mut data = [9.0; 4];
        fill_output(&mut cons, &mut data, 1, &missing);
        assert_eq!(data, [0.0; 4]);
        assert_eq!(missing.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn first_chunk_excludes_startup_callbacks_but_later_underruns_count() {
        let (mut prod, mut cons) = HeapRb::<f32>::new(4).split();
        let missing = AtomicU64::new(0);
        let mut data = [9.0; 8];

        // Callbacks during user wait and first-hop computation see an empty ring.
        fill_output(&mut cons, &mut data, 2, &missing);
        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(missing.load(Ordering::Relaxed), 8);

        AudioOutput::push_samples(&mut prod, &[0.25, -0.5, 0.0, 0.75], Some(&missing));
        assert_eq!(missing.load(Ordering::Relaxed), 0);
        assert_eq!(cons.occupied_len(), 4);
        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(data, [0.25, 0.25, -0.5, -0.5, 0.0, 0.0, 0.75, 0.75]);
        assert_eq!(missing.load(Ordering::Relaxed), 0);

        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(missing.load(Ordering::Relaxed), 4);
        AudioOutput::push_samples(&mut prod, &[0.5; 4], None);
        fill_output(&mut cons, &mut data, 2, &missing);
        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(missing.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn callback_counter_can_be_drained_between_callbacks() {
        let (_prod, mut cons) = HeapRb::<f32>::new(4).split();
        let missing = AtomicU64::new(0);
        let mut data = [9.0; 6];
        fill_output(&mut cons, &mut data, 2, &missing);
        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(missing.swap(0, Ordering::Relaxed), 6);
        fill_output(&mut cons, &mut data, 2, &missing);
        assert_eq!(missing.swap(0, Ordering::Relaxed), 3);
    }
}
