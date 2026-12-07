use super::*;

const HOP_EMA_ALPHA: f32 = 0.2;

fn hops_per_second(hop_duration: Duration) -> u32 {
    let sec = hop_duration.as_secs_f64();
    if sec.is_finite() && sec > 0.0 {
        (1.0 / sec).round().clamp(1.0, 10_000.0) as u32
    } else {
        1
    }
}

pub(super) struct AudioMonitor {
    pub(super) min_occupancy: Option<usize>,
    pub(super) max_peak: f32,
    pub(super) slow_chunks: u32,
    pub(super) slow_hops_total: u64,
    pub(super) max_analysis_wait: Duration,
    pub(super) max_listener_wait: Duration,
    pub(super) last_underrun_frames: u64,
    pub(super) last_stats_log: Instant,
    pub(super) last_clip_log: Instant,
    hop_count: u64,
    hop_total: Duration,
    hop_max: Duration,
    hop_ema_ms: f32,
    hop_ema_seeded: bool,
    hop_window_max_ms: f32,
    hop_prev_window_max_ms: f32,
    hop_window_count: u32,
    last_hop_elapsed: Duration,
    last_hop_slow: bool,
    last_hop_prev_ema_ms: f32,
    last_hop_prev_seeded: bool,
    last_hop_prev_window_max_ms: f32,
    last_hop_stats_reset: bool,
    min_watermark_margin_sec: Option<f64>,
    last_rebuilds: u64,
    /// Lifecycle totals at the last telemetry line; lines report the interval difference.
    last_lifecycle: (u64, u64),
    #[cfg(target_os = "linux")]
    page_size: Option<u64>,
}

impl AudioMonitor {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        Self {
            min_occupancy: None,
            max_peak: 0.0,
            slow_chunks: 0,
            slow_hops_total: 0,
            max_analysis_wait: Duration::ZERO,
            max_listener_wait: Duration::ZERO,
            last_underrun_frames: 0,
            last_stats_log: now,
            last_clip_log: now,
            hop_count: 0,
            hop_total: Duration::ZERO,
            hop_max: Duration::ZERO,
            hop_ema_ms: 0.0,
            hop_ema_seeded: false,
            hop_window_max_ms: 0.0,
            hop_prev_window_max_ms: 0.0,
            hop_window_count: 0,
            last_hop_elapsed: Duration::ZERO,
            last_hop_slow: false,
            last_hop_prev_ema_ms: 0.0,
            last_hop_prev_seeded: false,
            last_hop_prev_window_max_ms: 0.0,
            last_hop_stats_reset: false,
            min_watermark_margin_sec: None,
            last_rebuilds: 0,
            last_lifecycle: (0, 0),
            #[cfg(target_os = "linux")]
            page_size: std::fs::read("/proc/self/auxv").ok().and_then(|bytes| {
                let word = std::mem::size_of::<usize>();
                bytes.chunks_exact(2 * word).find_map(|entry| {
                    let key = usize::from_ne_bytes(entry[..word].try_into().ok()?);
                    let value = usize::from_ne_bytes(entry[word..].try_into().ok()?);
                    (key == 6).then_some(value as u64) // AT_PAGESZ
                })
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        current_time: f64,
        frame_idx: u64,
        hop: usize,
        hop_duration: Duration,
        buffer_capacity: usize,
        buffer_occupancy: usize,
        chunk_peak: f32,
        chunk_elapsed: Duration,
        analysis_wait: Duration,
        listener_wait: Duration,
        underrun_frames: Option<&AtomicU64>,
        warn_if_audio_active: bool,
        telemetry: bool,
        #[cfg(feature = "native")] score: Option<&crate::scripting::score::ScoreStream>,
        pop: &Community,
        audio_counters: Option<&crate::audio::telemetry::AudioCallbackCounters>,
    ) {
        self.min_occupancy = Some(
            self.min_occupancy
                .map_or(buffer_occupancy, |m| m.min(buffer_occupancy)),
        );
        self.max_peak = self.max_peak.max(chunk_peak);
        self.max_analysis_wait = self.max_analysis_wait.max(analysis_wait);
        self.max_listener_wait = self.max_listener_wait.max(listener_wait);
        self.hop_count += 1;
        self.hop_total += chunk_elapsed;
        self.hop_max = self.hop_max.max(chunk_elapsed);
        let elapsed_ms = (chunk_elapsed.as_secs_f64() * 1000.0) as f32;
        if self.hop_window_count >= hops_per_second(hop_duration) {
            self.hop_prev_window_max_ms = self.hop_window_max_ms;
            self.hop_window_max_ms = 0.0;
            self.hop_window_count = 0;
        }
        self.last_hop_elapsed = chunk_elapsed;
        self.last_hop_slow = chunk_elapsed > hop_duration;
        self.last_hop_prev_ema_ms = self.hop_ema_ms;
        self.last_hop_prev_seeded = self.hop_ema_seeded;
        self.last_hop_prev_window_max_ms = self.hop_window_max_ms;
        self.hop_ema_ms = if self.hop_ema_seeded {
            self.hop_ema_ms + HOP_EMA_ALPHA * (elapsed_ms - self.hop_ema_ms)
        } else {
            self.hop_ema_seeded = true;
            elapsed_ms
        };
        self.hop_window_max_ms = self.hop_window_max_ms.max(elapsed_ms);
        self.hop_window_count = self.hop_window_count.saturating_add(1);
        #[cfg(feature = "native")]
        let watermark_margin = if telemetry {
            score.and_then(|stream| {
                let score = stream.state.lock().unwrap();
                score
                    .terminal
                    .is_none()
                    .then_some(score.watermark_sec - current_time)
            })
        } else {
            None
        };
        #[cfg(not(feature = "native"))]
        let watermark_margin: Option<f64> = None;
        self.min_watermark_margin_sec = watermark_margin.map(|margin| {
            self.min_watermark_margin_sec
                .map_or(margin, |minimum| minimum.min(margin))
        });

        if self.last_clip_log.elapsed() > Duration::from_millis(200) {
            if chunk_peak > 0.98 {
                warn!(
                    "[t={:.6}] Audio peak high: {:.3} at frame_idx={}. Consider more headroom.",
                    current_time, chunk_peak, frame_idx
                );
                self.last_clip_log = Instant::now();
            } else if chunk_peak > 0.9 {
                warn!(
                    "[t={:.6}] Audio peak nearing clip: {:.3} at frame_idx={}",
                    current_time, chunk_peak, frame_idx
                );
                self.last_clip_log = Instant::now();
            } else if warn_if_audio_active && chunk_peak > 1e-4 {
                warn!(
                    "[t={:.6}] Scenario done but audio active: peak={:.4}",
                    current_time, chunk_peak
                );
                self.last_clip_log = Instant::now();
            }
        }

        if chunk_elapsed > hop_duration {
            self.slow_chunks += 1;
            self.slow_hops_total += 1;
        }

        let stats_reset = self.last_stats_log.elapsed() >= crate::audio::telemetry::STATS_INTERVAL;
        self.last_hop_stats_reset = stats_reset;
        if stats_reset {
            if underrun_frames.is_some() && self.slow_chunks > 0 {
                warn!(
                    "[t={:.6}] Audio hop slow: {} hops over budget {:?} in stats interval",
                    current_time, self.slow_chunks, hop_duration
                );
            }
            let underrun_total = underrun_frames.map_or(0, |count| count.load(Ordering::Relaxed));
            let underrun_frames = underrun_total.saturating_sub(self.last_underrun_frames);
            self.last_underrun_frames = underrun_total;
            if telemetry {
                #[cfg(target_os = "linux")]
                let rss_bytes = self.page_size.and_then(|page_size| {
                    std::fs::read_to_string("/proc/self/statm")
                        .ok()?
                        .split_whitespace()
                        .nth(1)?
                        .parse::<u64>()
                        .ok()?
                        .checked_mul(page_size)
                });
                #[cfg(not(target_os = "linux"))]
                let rss_bytes = None;
                let rebuilds_total =
                    audio_counters.map_or(0, |c| c.rebuilds_total.load(Ordering::Relaxed));
                let rebuilds = rebuilds_total.saturating_sub(self.last_rebuilds);
                self.last_rebuilds = rebuilds_total;
                let lifecycle = pop.lifecycle_totals();
                let births = lifecycle.0.saturating_sub(self.last_lifecycle.0);
                let deaths = lifecycle.1.saturating_sub(self.last_lifecycle.1);
                self.last_lifecycle = lifecycle;
                println!(
                    "{}",
                    Telemetry {
                        rss_bytes,
                        #[cfg(feature = "profile-alloc")]
                        heap_live_bytes: crate::runtime_profile::heap_live_bytes(),
                        hop_mean_us: self.hop_total.as_secs_f64() * 1e6 / self.hop_count as f64,
                        hop_max_us: self.hop_max.as_secs_f64() * 1e6,
                        slow_hops: self.slow_chunks,
                        underrun_frames,
                        rebuilds,
                        voices: pop.voices.iter().filter(|v| v.is_alive()).count(),
                        populations: pop.population_count(),
                        flora: pop.flora.iter().filter(|f| !f.is_finished()).count(),
                        rain: pop.rain.iter().filter(|r| !r.is_finished()).count(),
                        births,
                        deaths,
                        min_watermark_margin_sec: self.min_watermark_margin_sec,
                    }
                );
            }
            if underrun_frames > 0 {
                warn!(
                    "Audio output underrun: {underrun_frames} missing mono frames in stats interval"
                );
            }
            if let Some(min_occ) = self.min_occupancy.take() {
                debug!(
                    "[t={:.6}] Audio stats: min_occ={}, cap={}, hop={}, max_peak={:.3}, slow_chunks={}, max_analysis_wait={:?}, max_listener_wait={:?}, underrun_frames={}",
                    current_time,
                    min_occ,
                    buffer_capacity,
                    hop,
                    self.max_peak,
                    self.slow_chunks,
                    self.max_analysis_wait,
                    self.max_listener_wait,
                    underrun_frames
                );
            }
            self.max_peak = 0.0;
            self.slow_chunks = 0;
            self.max_analysis_wait = Duration::ZERO;
            self.max_listener_wait = Duration::ZERO;
            self.hop_count = 0;
            self.hop_total = Duration::ZERO;
            self.hop_max = Duration::ZERO;
            self.min_watermark_margin_sec = None;
            self.last_stats_log = Instant::now();
        }
    }

    /// Upgrade the most recent hop sample when inline analysis runs after `process_hop`.
    pub(super) fn extend_last_hop(&mut self, hop_duration: Duration, total_elapsed: Duration) {
        if !self.hop_ema_seeded || total_elapsed <= self.last_hop_elapsed {
            return;
        }
        let total_ms = (total_elapsed.as_secs_f64() * 1000.0) as f32;
        self.hop_ema_ms = if self.last_hop_prev_seeded {
            self.last_hop_prev_ema_ms + HOP_EMA_ALPHA * (total_ms - self.last_hop_prev_ema_ms)
        } else {
            total_ms
        };
        self.hop_window_max_ms = self.last_hop_prev_window_max_ms.max(total_ms);
        if !self.last_hop_slow && total_elapsed > hop_duration {
            self.slow_hops_total += 1;
            if !self.last_hop_stats_reset {
                self.slow_chunks += 1;
            }
            self.last_hop_slow = true;
        }
        if !self.last_hop_stats_reset {
            self.hop_total = self
                .hop_total
                .saturating_sub(self.last_hop_elapsed)
                .saturating_add(total_elapsed);
            self.hop_max = self.hop_max.max(total_elapsed);
        }
        self.last_hop_elapsed = total_elapsed;
    }

    pub(super) fn hop_ema_ms(&self) -> f32 {
        self.hop_ema_ms
    }

    pub(super) fn hop_peak_ms(&self) -> f32 {
        self.hop_window_max_ms.max(self.hop_prev_window_max_ms)
    }
}

struct Telemetry {
    rss_bytes: Option<u64>,
    #[cfg(feature = "profile-alloc")]
    heap_live_bytes: usize,
    hop_mean_us: f64,
    hop_max_us: f64,
    slow_hops: u32,
    underrun_frames: u64,
    rebuilds: u64,
    voices: usize,
    populations: usize,
    flora: usize,
    rain: usize,
    births: u64,
    deaths: u64,
    min_watermark_margin_sec: Option<f64>,
}

impl std::fmt::Display for Telemetry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "telemetry")?;
        if let Some(rss) = self.rss_bytes {
            write!(f, " rss_bytes={rss}")?;
        }
        #[cfg(feature = "profile-alloc")]
        write!(f, " heap_live_bytes={}", self.heap_live_bytes)?;
        write!(
            f,
            " hop_mean_us={:.3} hop_max_us={:.3} slow_hops={} underrun_frames={} rebuilds={} voices={} populations={} flora={} rain={} births={} deaths={}",
            self.hop_mean_us,
            self.hop_max_us,
            self.slow_hops,
            self.underrun_frames,
            self.rebuilds,
            self.voices,
            self.populations,
            self.flora,
            self.rain,
            self.births,
            self.deaths,
        )?;
        if let Some(margin) = self.min_watermark_margin_sec {
            write!(f, " watermark_margin_min_sec={margin:.6}")?;
        }
        Ok(())
    }
}

pub(super) fn log_guard_meter(
    cfg: &WorkerConfig,
    last_guard_log: &mut Option<Instant>,
    current_time: f64,
) {
    if let Some(meter) = cfg.guard_meter.as_ref()
        && last_guard_log.is_none_or(|last| last.elapsed() >= Duration::from_millis(200))
        && let Some(stats) = meter.take_snapshot()
    {
        warn!(
            "[t={:.6}] Limiter: over={} max_red_db={:.2} in={:.3} out={:.3}",
            current_time,
            stats.num_over,
            stats.max_reduction_db,
            stats.max_abs_in,
            stats.max_abs_out
        );
        *last_guard_log = Some(Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_is_one_line_with_optional_rss_and_interval_counts() {
        let mut summary = Telemetry {
            rss_bytes: Some(4096),
            #[cfg(feature = "profile-alloc")]
            heap_live_bytes: 2048,
            hop_mean_us: 12.5,
            hop_max_us: 25.0,
            slow_hops: 2,
            underrun_frames: 128,
            rebuilds: 1,
            voices: 8,
            populations: 2,
            flora: 3,
            rain: 1,
            births: 4,
            deaths: 5,
            min_watermark_margin_sec: None,
        };
        let expected = concat!(
            " hop_mean_us=12.500 hop_max_us=25.000 slow_hops=2 underrun_frames=128",
            " rebuilds=1 voices=8 populations=2 flora=3 rain=1 births=4 deaths=5"
        );
        #[cfg(feature = "profile-alloc")]
        assert_eq!(
            summary.to_string(),
            format!("telemetry rss_bytes=4096 heap_live_bytes=2048{expected}")
        );
        #[cfg(not(feature = "profile-alloc"))]
        {
            assert_eq!(
                summary.to_string(),
                format!("telemetry rss_bytes=4096{expected}")
            );
            assert!(!summary.to_string().contains("heap_live_bytes"));
        }
        summary.rss_bytes = None;
        assert!(!summary.to_string().contains("rss"));
        assert_eq!(summary.to_string().lines().count(), 1);
        summary.min_watermark_margin_sec = Some(0.125);
        assert!(
            summary
                .to_string()
                .ends_with(" watermark_margin_min_sec=0.125000")
        );
        summary.min_watermark_margin_sec = Some(-0.25);
        assert!(
            summary
                .to_string()
                .ends_with(" watermark_margin_min_sec=-0.250000")
        );
        summary.min_watermark_margin_sec = None;
        assert!(!summary.to_string().contains("watermark"));
    }

    #[test]
    fn stats_interval_resets_hop_and_lifecycle_accumulators() {
        let mut monitor = AudioMonitor::new();
        let pop = Community::new(crate::core::timebase::Timebase {
            fs: 48_000.0,
            hop: 512,
        });
        let counters = crate::audio::telemetry::AudioCallbackCounters::default();
        counters.rebuilds_total.store(2, Ordering::Relaxed);
        let update = |monitor: &mut AudioMonitor,
                      time,
                      score: Option<&crate::scripting::score::ScoreStream>| {
            monitor.update(
                time,
                0,
                512,
                Duration::from_millis(10),
                512,
                0,
                0.0,
                Duration::from_millis(20),
                Duration::ZERO,
                Duration::ZERO,
                None,
                false,
                true,
                score,
                &pop,
                Some(&counters),
            )
        };
        let stream = crate::scripting::score::ScoreStream::new(None, 1);
        stream.advance(4.0, false);
        update(&mut monitor, 1.0, Some(&stream));
        assert_eq!(monitor.min_watermark_margin_sec, Some(3.0));
        update(&mut monitor, 5.0, Some(&stream));
        update(&mut monitor, 2.0, Some(&stream));
        assert_eq!(monitor.min_watermark_margin_sec, Some(-1.0));
        monitor.last_stats_log = Instant::now() - crate::audio::telemetry::STATS_INTERVAL;
        update(&mut monitor, 2.0, Some(&stream));
        assert_eq!(monitor.min_watermark_margin_sec, None);
        assert_eq!(monitor.hop_count, 0);
        assert_eq!(monitor.hop_total, Duration::ZERO);
        assert_eq!(monitor.hop_max, Duration::ZERO);
        assert_eq!(monitor.last_rebuilds, 2);
        update(&mut monitor, 1.0, Some(&stream));
        assert_eq!(monitor.min_watermark_margin_sec, Some(3.0));
        update(&mut monitor, 1.0, None);
        assert_eq!(monitor.min_watermark_margin_sec, None);
        for terminal in [
            crate::scripting::score::Terminal::Finished,
            crate::scripting::score::Terminal::Failed(crate::scripting::ScriptError::new(
                "fixture", None,
            )),
            crate::scripting::score::Terminal::Closed("stopped".into()),
        ] {
            stream.state.lock().unwrap().terminal = None;
            update(&mut monitor, 1.0, Some(&stream));
            assert_eq!(monitor.min_watermark_margin_sec, Some(3.0));
            stream.state.lock().unwrap().terminal = Some(terminal);
            update(&mut monitor, 1.0, Some(&stream));
            assert_eq!(monitor.min_watermark_margin_sec, None);
        }
        assert_eq!(monitor.last_lifecycle, pop.lifecycle_totals());
    }

    #[test]
    fn hop_gauge_tracks_ema_rolling_peak_and_inline_extension() {
        let mut monitor = AudioMonitor::new();
        let pop = Community::new(crate::core::timebase::Timebase {
            fs: 48_000.0,
            hop: 512,
        });
        let budget = Duration::from_millis(10);
        let feed = |monitor: &mut AudioMonitor, elapsed: Duration| {
            monitor.update(
                0.0,
                0,
                512,
                budget,
                512,
                0,
                0.0,
                elapsed,
                Duration::ZERO,
                Duration::ZERO,
                None,
                false,
                false,
                None,
                &pop,
                None,
            );
        };

        // First hop seeds EMA directly; inline extension replaces it and flags slow hops.
        feed(&mut monitor, Duration::from_millis(4));
        assert!((monitor.hop_ema_ms() - 4.0).abs() < 1e-4);
        assert_eq!(monitor.slow_hops_total, 0);
        monitor.extend_last_hop(budget, Duration::from_millis(12));
        assert!((monitor.hop_ema_ms() - 12.0).abs() < 1e-4);
        assert!((monitor.hop_peak_ms() - 12.0).abs() < 1e-4);
        assert_eq!(monitor.slow_hops_total, 1);

        // Subsequent hop updates EMA from the extended value (12.0 -> 12 + 0.2*(2 - 12) = 10.0).
        feed(&mut monitor, Duration::from_millis(2));
        assert!((monitor.hop_ema_ms() - 10.0).abs() < 1e-4);
        assert!((monitor.hop_peak_ms() - 12.0).abs() < 1e-4);

        // After two full 1-second buckets (200 hops at 10 ms), the old 12 ms peak ages out.
        for _ in 0..200 {
            feed(&mut monitor, Duration::from_millis(2));
        }
        assert!((monitor.hop_peak_ms() - 2.0).abs() < 1e-4);
    }
}
