#[cfg(feature = "research")]
#[path = "runtime_profile/temporal/active.rs"]
mod temporal;
#[cfg(not(feature = "research"))]
#[path = "runtime_profile/temporal/inactive.rs"]
mod temporal;

pub(crate) use temporal::{BackgroundTemporalProfile, TemporalMeterProfile};
#[cfg(feature = "research")]
pub(crate) use temporal::{BodyWorkerProfile, SharedWorkerProfile};

#[cfg(feature = "native")]
use std::{
    fs::File,
    io::{BufWriter, Write},
    sync::{Arc, atomic::Ordering},
};

use serde::Serialize;

#[cfg(feature = "native")]
use crate::audio::telemetry::AudioCallbackCounters;
use crate::audio::telemetry::AudioDeviceInfo;

#[cfg(feature = "native")]
pub(crate) const PROFILE_HOP_CAPACITY: usize = 100_000;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct AllocationCounts {
    pub(crate) count: u64,
    pub(crate) bytes: u64,
}

#[derive(Debug, Serialize)]
pub(crate) struct HopProfile {
    pub(crate) frame_idx: u64,
    pub(crate) time_sec: f64,
    pub(crate) alive_voice_count: usize,
    pub(crate) elapsed_us: f64,
    pub(crate) analysis_wait_us: f64,
    pub(crate) listener_wait_us: f64,
    pub(crate) landscape_update_us: f64,
    pub(crate) population_us: f64,
    pub(crate) reports_us: f64,
    pub(crate) render_route_us: f64,
    pub(crate) synthesis_us: f64,
    pub(crate) rendering: Option<crate::life::schedule_renderer::RenderProfile>,
    pub(crate) rendered_tone_count: usize,
    pub(crate) post_render_us: f64,
    pub(crate) worker_allocations: Option<AllocationCounts>,
    #[serde(flatten)]
    pub(crate) temporal_meter: TemporalMeterProfile,
    pub(crate) underrun_frames_total: Option<u64>,
}

#[derive(Default, Serialize)]
struct ProfileSummary {
    hop_count: usize,
    elapsed_p99_us: Option<f64>,
    elapsed_max_us: Option<f64>,
    over_budget_hops: usize,
}

#[derive(Serialize)]
struct AudioProfile {
    #[serde(flatten)]
    device: AudioDeviceInfo,
    callback_count: u64,
    callback_frames_total: u64,
    underrun_frames_total: u64,
    callback_errors_total: u64,
}

#[derive(Serialize)]
pub(crate) struct BackgroundProfile {
    pub scope: &'static str,
    #[serde(flatten)]
    pub(crate) observation: BackgroundTemporalProfile,
}

#[derive(Serialize)]
pub(crate) struct RunProfile {
    #[serde(skip)]
    #[cfg(feature = "native")]
    file: File,
    #[cfg(feature = "native")]
    #[serde(skip)]
    audio_counters: Option<Arc<AudioCallbackCounters>>,
    schema_version: u32,
    scope: &'static str,
    rendering_scope: &'static str,
    allocation_scope: &'static str,
    seed: u64,
    report_enabled: bool,
    dcc_coupling_strength: f32,
    pub(crate) listener_enabled: bool,
    sample_rate: u32,
    hop_size: usize,
    hop_budget_us: f64,
    allocation_instrumented: bool,
    truncated: bool,
    dropped_hops: u64,
    hop_capacity: usize,
    audio_output: &'static str,
    audio: Option<AudioProfile>,
    pub(crate) background: Option<BackgroundProfile>,
    summary: ProfileSummary,
    hops: Vec<HopProfile>,
}

impl RunProfile {
    #[allow(clippy::too_many_arguments)]
    #[cfg(all(feature = "native", test))]
    pub(crate) fn create(
        path: &str,
        seed: u64,
        report_enabled: bool,
        dcc_coupling_strength: f32,
        listener_enabled: bool,
        sample_rate: u32,
        hop_size: usize,
        audio: Option<(AudioDeviceInfo, Arc<AudioCallbackCounters>)>,
    ) -> Result<Self, String> {
        let file = File::create(path).map_err(|err| format!("create profile {path}: {err}"))?;
        Self::from_file(
            file,
            seed,
            report_enabled,
            dcc_coupling_strength,
            listener_enabled,
            sample_rate,
            hop_size,
            audio,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "native")]
    pub(crate) fn from_file(
        file: File,
        seed: u64,
        report_enabled: bool,
        dcc_coupling_strength: f32,
        listener_enabled: bool,
        sample_rate: u32,
        hop_size: usize,
        audio: Option<(AudioDeviceInfo, Arc<AudioCallbackCounters>)>,
    ) -> Result<Self, String> {
        let mut hops = Vec::new();
        hops.try_reserve_exact(PROFILE_HOP_CAPACITY)
            .map_err(|err| format!("reserve profile hops: {err}"))?;
        let (audio, audio_counters) = match audio {
            Some((device, counters)) => (
                Some(AudioProfile {
                    device,
                    callback_count: 0,
                    callback_frames_total: 0,
                    underrun_frames_total: 0,
                    callback_errors_total: 0,
                }),
                Some(counters),
            ),
            None => (None, None),
        };
        Ok(Self {
            file,
            audio_counters,
            schema_version: 5,
            scope: "worker process_hop entry through return; includes report serialization/write; excludes profile row storage, final profile write, worker pacing sleep, and final report summaries",
            rendering_scope: "sequential wall intervals nested inside synthesis_us: setup includes capture acquisition and retired-tone cleanup; commands includes ordered phonation, source/body generation, tone creation and release; samples includes tone rendering and per-sample private capture; history includes own-sound matching and its report writes; capture_delivery publishes the private PCM frame; not separate CPU times or the combined decision budget",
            allocation_scope: "worker thread Rust alloc/alloc_zeroed/realloc successful calls and requested bytes during each hop; excludes profile storage, analysis/callback threads, native malloc, and final summaries",
            seed,
            report_enabled,
            dcc_coupling_strength,
            listener_enabled,
            sample_rate,
            hop_size,
            hop_budget_us: hop_size as f64 / sample_rate as f64 * 1_000_000.0,
            allocation_instrumented: cfg!(feature = "profile-alloc"),
            truncated: false,
            dropped_hops: 0,
            hop_capacity: PROFILE_HOP_CAPACITY,
            audio_output: if audio.is_some() {
                "device"
            } else {
                "no_device"
            },
            audio,
            background: None,
            summary: ProfileSummary::default(),
            hops,
        })
    }

    pub(crate) fn record(&mut self, hop: HopProfile) {
        if self.hops.len() < self.hop_capacity {
            self.hops.push(hop);
        } else {
            self.truncated = true;
            self.dropped_hops = self.dropped_hops.saturating_add(1);
        }
    }

    #[cfg(feature = "native")]
    pub(crate) fn write(mut self) -> Result<(), String> {
        if let (Some(audio), Some(counters)) = (&mut self.audio, &self.audio_counters) {
            audio.callback_count = counters.callback_count.load(Ordering::Relaxed);
            audio.callback_frames_total = counters.callback_frames_total.load(Ordering::Relaxed);
            audio.underrun_frames_total = counters.underrun_frames.load(Ordering::Relaxed);
            audio.callback_errors_total = counters.callback_errors_total.load(Ordering::Relaxed);
        }
        let mut elapsed: Vec<f64> = self.hops.iter().map(|hop| hop.elapsed_us).collect();
        elapsed.sort_unstable_by(f64::total_cmp);
        self.summary = ProfileSummary {
            hop_count: self.hops.len(),
            elapsed_p99_us: if elapsed.is_empty() {
                None
            } else {
                let position = (elapsed.len() - 1) as f64 * 0.99;
                let lower = position.floor() as usize;
                let upper = position.ceil() as usize;
                Some(elapsed[lower] + (elapsed[upper] - elapsed[lower]) * position.fract())
            },
            elapsed_max_us: elapsed.last().copied(),
            over_budget_hops: self
                .hops
                .iter()
                .filter(|hop| hop.elapsed_us > self.hop_budget_us)
                .count(),
        };
        let mut writer = BufWriter::new(&self.file);
        serde_json::to_writer(&mut writer, &self).map_err(|err| format!("write profile: {err}"))?;
        writer
            .write_all(b"\n")
            .map_err(|err| format!("write profile: {err}"))?;
        writer
            .flush()
            .map_err(|err| format!("flush profile: {err}"))?;
        if self.truncated {
            return Err(format!(
                "profile truncated: {} hops exceeded capacity {}",
                self.dropped_hops, self.hop_capacity
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "profile-alloc")]
mod allocations {
    use super::AllocationCounts;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    thread_local! {
        static COUNTS: Cell<Option<AllocationCounts>> = const { Cell::new(None) };
    }

    struct ProfileAllocator {
        live_bytes: AtomicUsize,
    }

    #[global_allocator]
    static ALLOCATOR: ProfileAllocator = ProfileAllocator {
        live_bytes: AtomicUsize::new(0),
    };

    impl ProfileAllocator {
        fn record(&self, ptr: *mut u8, bytes: usize, previous_bytes: usize) {
            if ptr.is_null() {
                return;
            }
            if bytes >= previous_bytes {
                self.live_bytes
                    .fetch_add(bytes - previous_bytes, Ordering::Relaxed);
            } else {
                self.live_bytes
                    .fetch_sub(previous_bytes - bytes, Ordering::Relaxed);
            }
            let _ = COUNTS.try_with(|cell| {
                if let Some(mut counts) = cell.get() {
                    counts.count = counts.count.saturating_add(1);
                    counts.bytes = counts.bytes.saturating_add(bytes as u64);
                    cell.set(Some(counts));
                }
            });
        }
    }

    // Accounting uses only an atomic and const-initialized TLS; it must never allocate.
    unsafe impl GlobalAlloc for ProfileAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            self.record(ptr, layout.size(), 0);
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc_zeroed(layout) };
            self.record(ptr, layout.size(), 0);
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            self.live_bytes.fetch_sub(layout.size(), Ordering::Relaxed);
            unsafe { System.dealloc(ptr, layout) };
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let next = unsafe { System.realloc(ptr, layout, size) };
            self.record(next, size, layout.size());
            next
        }
    }

    pub(super) fn begin() {
        COUNTS.with(|cell| cell.set(Some(AllocationCounts::default())));
    }

    pub(super) fn finish() -> Option<AllocationCounts> {
        COUNTS.with(Cell::take)
    }

    pub(super) fn live_bytes() -> usize {
        ALLOCATOR.live_bytes.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        // A separate instance exercises the global allocator's implementation while
        // other test threads continue allocating through the process-wide instance.
        #[test]
        fn live_heap_returns_to_baseline_after_alloc_and_zeroed_alloc() {
            let allocator = ProfileAllocator {
                live_bytes: AtomicUsize::new(0),
            };
            let layout = Layout::from_size_align(16, 8).unwrap();
            unsafe {
                let ptr = allocator.alloc(layout);
                assert!(!ptr.is_null());
                assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 16);
                let zeroed = allocator.alloc_zeroed(layout);
                assert!(!zeroed.is_null());
                assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 32);
                allocator.dealloc(ptr, layout);
                allocator.dealloc(zeroed, layout);
            }
            assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 0);
        }

        #[test]
        fn live_heap_tracks_realloc_growth_and_shrink_and_ignores_failure() {
            let allocator = ProfileAllocator {
                live_bytes: AtomicUsize::new(0),
            };
            let layout = Layout::from_size_align(16, 8).unwrap();
            unsafe {
                let ptr = allocator.alloc(layout);
                assert!(!ptr.is_null());
                let ptr = allocator.realloc(ptr, layout, 64);
                assert!(!ptr.is_null());
                assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 64);
                allocator.record(std::ptr::null_mut(), 128, 64);
                assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 64);
                let ptr = allocator.realloc(ptr, Layout::from_size_align(64, 8).unwrap(), 8);
                assert!(!ptr.is_null());
                assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 8);
                allocator.dealloc(ptr, Layout::from_size_align(8, 8).unwrap());
            }
            assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 0);
        }

        #[test]
        fn live_heap_includes_unprofiled_threads_and_cross_thread_deallocation() {
            let allocator = ProfileAllocator {
                live_bytes: AtomicUsize::new(0),
            };
            let layout = Layout::from_size_align(32, 8).unwrap();
            let address = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        assert!(finish().is_none());
                        let ptr = unsafe { allocator.alloc(layout) };
                        assert!(!ptr.is_null());
                        ptr as usize
                    })
                    .join()
                    .unwrap()
            });
            assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 32);
            unsafe { allocator.dealloc(address as *mut u8, layout) };
            assert_eq!(allocator.live_bytes.load(Ordering::Relaxed), 0);
        }
    }
}

#[cfg(feature = "profile-alloc")]
pub(crate) fn heap_live_bytes() -> usize {
    allocations::live_bytes()
}

pub(crate) fn begin_allocations() {
    #[cfg(feature = "profile-alloc")]
    allocations::begin();
}

pub(crate) fn finish_allocations() -> Option<AllocationCounts> {
    #[cfg(feature = "profile-alloc")]
    {
        allocations::finish()
    }
    #[cfg(not(feature = "profile-alloc"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_limit_drops_rows_without_growing_storage_and_marks_failure() {
        let path = std::env::temp_dir().join(format!(
            "conchordal-profile-capacity-{}.json",
            std::process::id()
        ));
        let mut profile = RunProfile::create(
            path.to_str().unwrap(),
            1,
            false,
            0.0,
            false,
            48_000,
            512,
            None,
        )
        .unwrap();
        profile.hop_capacity = 1;
        let capacity = profile.hops.capacity();
        for frame_idx in 0..2 {
            profile.record(HopProfile {
                frame_idx,
                time_sec: 0.0,
                alive_voice_count: 1,
                elapsed_us: 100.0,
                analysis_wait_us: 0.0,
                listener_wait_us: 0.0,
                landscape_update_us: 0.0,
                population_us: 0.0,
                reports_us: 0.0,
                render_route_us: 0.0,
                synthesis_us: 0.0,
                rendering: None,
                rendered_tone_count: 0,
                post_render_us: 0.0,
                worker_allocations: None,
                temporal_meter: Default::default(),
                underrun_frames_total: None,
            });
        }
        assert_eq!(profile.hops.capacity(), capacity);
        assert_eq!(profile.hops.len(), 1);
        assert!(profile.write().unwrap_err().contains("profile truncated"));
        let result: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(result["truncated"], true);
        assert_eq!(result["dropped_hops"], 1);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn final_summary_interpolates_percentile_and_preserves_device_counters() {
        let path = std::env::temp_dir().join(format!(
            "conchordal-profile-summary-{}.json",
            std::process::id()
        ));
        let counters = Arc::new(AudioCallbackCounters::default());
        counters.callback_count.store(3, Ordering::Relaxed);
        counters
            .callback_frames_total
            .store(1024, Ordering::Relaxed);
        counters.underrun_frames.store(16, Ordering::Relaxed);
        counters.callback_errors_total.store(2, Ordering::Relaxed);
        let info = AudioDeviceInfo {
            backend: "test".into(),
            device_name: "unit-test fixture".into(),
            sample_rate: 48_000,
            channels: 2,
            ring_capacity_frames: 4800,
        };
        let mut profile = RunProfile::create(
            path.to_str().unwrap(),
            1,
            false,
            0.0,
            false,
            48_000,
            512,
            Some((info, counters)),
        )
        .unwrap();
        for frame_idx in 0..4 {
            profile.record(HopProfile {
                frame_idx,
                time_sec: 0.0,
                alive_voice_count: 1,
                elapsed_us: frame_idx as f64 + 1.0,
                analysis_wait_us: 0.0,
                listener_wait_us: 0.0,
                landscape_update_us: 0.0,
                population_us: 0.0,
                reports_us: 0.0,
                render_route_us: 0.0,
                synthesis_us: 0.0,
                rendering: None,
                rendered_tone_count: 0,
                post_render_us: 0.0,
                worker_allocations: None,
                temporal_meter: Default::default(),
                underrun_frames_total: Some(16),
            });
        }
        profile.write().unwrap();
        let result: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!((result["summary"]["elapsed_p99_us"].as_f64().unwrap() - 3.97).abs() < 1e-10);
        assert_eq!(result["audio"]["device_name"], "unit-test fixture");
        assert_eq!(result["audio"]["callback_count"], 3);
        assert_eq!(result["audio"]["callback_frames_total"], 1024);
        assert_eq!(result["audio"]["underrun_frames_total"], 16);
        assert_eq!(result["audio"]["callback_errors_total"], 2);
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn allocator_counts_requested_bytes_only_on_the_measured_thread() {
        use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, realloc};
        let child = std::thread::spawn(|| {
            begin_allocations();
            let layout = Layout::from_size_align(16, 8).unwrap();
            unsafe {
                let ptr = alloc(layout);
                assert!(!ptr.is_null());
                std::hint::black_box(ptr);
                let ptr = realloc(ptr, layout, 32);
                assert!(!ptr.is_null());
                std::hint::black_box(ptr);
                dealloc(ptr, Layout::from_size_align(32, 8).unwrap());
                let ptr = alloc_zeroed(layout);
                assert!(!ptr.is_null());
                std::hint::black_box(ptr);
                dealloc(ptr, layout);
            }
            finish_allocations().unwrap()
        });
        let counts = child.join().unwrap();
        assert_eq!(counts.count, 3);
        assert_eq!(counts.bytes, 64);
        assert!(finish_allocations().is_none());
    }
}
