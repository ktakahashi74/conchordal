use std::collections::VecDeque;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use crate::handoff::Receiver;
use tracing::debug;

use crate::audio::output::AudioOutput;
use crate::config::AppConfig;
use crate::viewdata::{DorsalFrame, ListenerRhythmHop, PlaybackState, RHYTHM_HISTORY_SEC, UiFrame};

pub use crate::runtime::{
    compile_scenario_from_script, run_compile_only, run_headless, run_render,
};

pub struct App {
    ui_frame_rx: Receiver<UiFrame>,
    last_frame: UiFrame,
    _audio: Option<AudioOutput>,
    runtime_error: Option<String>,
    shutdown_handle: Option<std::thread::JoinHandle<()>>,
    runtime_result_rx: Receiver<Result<(), String>>,
    exiting: Arc<AtomicBool>,
    end_request: Arc<AtomicBool>,
    drop_started: Arc<AtomicBool>,
    runtime_failed: Arc<AtomicBool>,
    listener_rhythm_history: VecDeque<ListenerRhythmHop>,
    listener_attention_history: VecDeque<(f64, DorsalFrame)>,
    harmony_history: VecDeque<(f64, Option<egui::Vec2>)>,
    display_clock: DisplayClock,
    start_flag: Arc<AtomicBool>,
    level_history: VecDeque<(crate::clock::Instant, [f32; 2])>,
}

/// Stream time shown by the scrolling plots. UiFrames arrive in irregular
/// 33-43 ms steps; interpolating with wall time lets the plots advance on every
/// repaint instead of jumping when a frame arrives.
#[derive(Default)]
struct DisplayClock {
    /// (stream time, wall seconds since `epoch`) of recent frames.
    arrivals: VecDeque<(f64, f64)>,
    epoch: Option<crate::clock::Instant>,
    shown: f64,
}

impl DisplayClock {
    fn wall(&mut self) -> f64 {
        let now = crate::clock::Instant::now();
        now.duration_since(*self.epoch.get_or_insert(now))
            .as_secs_f64()
    }

    fn observe(&mut self, stream_time: f64, wall: f64) {
        self.arrivals.push_back((stream_time, wall));
    }

    /// Latest stream time whose data has certainly arrived if the next frame
    /// keeps within the recent arrival pattern: the latest observed arrival
    /// delay and the longest observed gap both come from the retained frames.
    fn time(&mut self, wall: f64, running: bool) -> f64 {
        let Some(&(latest, _)) = self.arrivals.back() else {
            return 0.0;
        };
        if !running {
            self.shown = latest;
            return latest;
        }
        let mut offset = f64::INFINITY;
        let mut gap = 0.0f64;
        let mut prev_wall = None;
        for &(t, w) in &self.arrivals {
            offset = offset.min(t - w);
            if let Some(p) = prev_wall {
                gap = gap.max(w - p);
            }
            prev_wall = Some(w);
        }
        let estimate =
            (wall + offset - gap).clamp(latest - crate::ui::windows::TIME_WINDOW_SEC, latest);
        // Never step backward while running, except after a stream restart.
        self.shown = if self.shown > latest {
            estimate
        } else {
            estimate.max(self.shown)
        };
        self.shown
    }
}

/// Drop entries before `start`, keeping the last one at or before it so a plot's
/// left edge stays filled while the window slides.
fn prune_before<T>(history: &mut VecDeque<(f64, T)>, start: f64) {
    while history.len() >= 2 && history[1].0 <= start {
        history.pop_front();
    }
}

impl App {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        args: crate::cli::Args,
        config: AppConfig,
        stop_flag: Arc<AtomicBool>,
        runtime_failed: Arc<AtomicBool>,
    ) -> Self {
        let end_request = args.end_request.clone();
        let drop_started = Arc::new(AtomicBool::new(false));
        let rt =
            crate::runtime::init_runtime(args, config, stop_flag.clone()).unwrap_or_else(|err| {
                eprintln!("{err}");
                std::process::exit(1);
            });
        let (runtime_result_tx, runtime_result_rx) = crate::handoff::bounded(1);
        let drop_watch = Arc::clone(&drop_started);
        let failed_watch = Arc::clone(&runtime_failed);
        let audio_init_error = rt.audio_init_error.clone();
        let repaint_ctx = cc.egui_ctx.clone();
        let stop_flag_watch = stop_flag.clone();
        let shutdown_handle = std::thread::spawn(move || {
            watch_for_close(
                &stop_flag_watch,
                &drop_watch,
                rt.worker_handle.expect("GUI worker handle"),
                |worker| {
                    let result = crate::runtime::join_runtime(
                        Some(worker),
                        [
                            ("analysis", rt.analysis_handle),
                            ("listener-analysis", rt.listener_analysis_handle),
                        ],
                    );
                    let result = rt.outputs.finish(result.and_then(|()| {
                        if let Some(error) = audio_init_error {
                            Err(error)
                        } else if failed_watch.load(Ordering::SeqCst) {
                            Err("audio output failed".into())
                        } else {
                            Ok(())
                        }
                    }));
                    if let Err(err) = &result {
                        tracing::error!("{err}");
                        failed_watch.store(true, Ordering::SeqCst);
                    }
                    let _ = runtime_result_tx.try_send(result);
                },
                || {
                    repaint_ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    repaint_ctx.request_repaint();
                },
                || std::process::exit(1),
            );
        });

        cc.egui_ctx
            .send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::Vec2 {
                x: 1200.0,
                y: 900.0,
            }));
        cc.egui_ctx
            .send_viewport_cmd(egui::ViewportCommand::MinInnerSize(egui::Vec2 {
                x: 1200.0,
                y: 900.0,
            }));

        Self {
            ui_frame_rx: rt.ui_frame_rx.expect("GUI frame receiver"),
            last_frame: UiFrame::default(),
            _audio: rt.audio_out,
            runtime_error: rt.audio_init_error,
            shutdown_handle: Some(shutdown_handle),
            runtime_result_rx,
            exiting: stop_flag,
            end_request,
            drop_started,
            runtime_failed,
            listener_rhythm_history: VecDeque::with_capacity(4096),
            listener_attention_history: VecDeque::with_capacity(4096),
            harmony_history: VecDeque::new(),
            display_clock: DisplayClock::default(),
            start_flag: rt.start_flag,
            level_history: VecDeque::with_capacity(256),
        }
    }

    fn apply_ui_frame(&mut self, frame: UiFrame) {
        crate::ui::plots::observe_harmony(&mut self.harmony_history, &frame);
        self.last_frame = frame;

        let t = self.last_frame.meta.time_sec;
        for hop in &self.last_frame.listener_rhythm {
            self.listener_rhythm_history.push_back(*hop);
            self.listener_attention_history
                .push_back((hop.time_sec, hop.attention));
        }
        while self
            .listener_rhythm_history
            .front()
            .is_some_and(|hop| hop.time_sec < t - RHYTHM_HISTORY_SEC)
        {
            self.listener_rhythm_history.pop_front();
        }
        if let Some(latest) = self.last_frame.listener_rhythm.last() {
            let wall = self.display_clock.wall();
            self.display_clock.observe(latest.time_sec, wall);
        }

        // Track 1-second peak history for level meter.
        let now = crate::clock::Instant::now();
        self.level_history
            .push_back((now, self.last_frame.meta.channel_peak));
        while let Some((t, _)) = self.level_history.front() {
            if now.duration_since(*t).as_secs_f32() > 1.0 {
                self.level_history.pop_front();
            } else {
                break;
            }
        }
        let mut window_peak = [0.0f32; 2];
        for (_, peaks) in &self.level_history {
            window_peak[0] = window_peak[0].max(peaks[0]);
            window_peak[1] = window_peak[1].max(peaks[1]);
        }
        self.last_frame.meta.window_peak = window_peak;
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if ctx.input(|i| i.viewport().close_requested()) {
            self.exiting.store(true, Ordering::SeqCst);
        }

        if let Ok(Err(err)) = self.runtime_result_rx.try_recv() {
            self.runtime_error = Some(err);
        }

        if self.exiting.load(Ordering::SeqCst) {
            debug!("SIGINT received: closing window.");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        while let Ok(frame) = self.ui_frame_rx.try_recv() {
            self.apply_ui_frame(frame);
        }

        if let Some(audio) = self._audio.as_mut() {
            if let Err(err) = audio.supervise(Duration::from_millis(16)) {
                self.runtime_error = Some(err);
                self.runtime_failed.store(true, Ordering::SeqCst);
                self.exiting.store(true, Ordering::SeqCst);
            }
            let counters = audio.counters();
            self.last_frame.meta.audio_xruns = counters.xruns_total.load(Ordering::Relaxed);
            self.last_frame.meta.audio_rebuilds = counters.rebuilds_total.load(Ordering::Relaxed);
            self.last_frame.meta.audio_recovering = matches!(
                audio.stream_state(),
                crate::audio::output::StreamState::Recovering { .. }
            );
        }
        ctx.request_repaint_after(Duration::from_millis(16));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let running = matches!(
            self.last_frame.meta.playback_state,
            PlaybackState::Playing | PlaybackState::Ending
        );
        let wall = self.display_clock.wall();
        let display_time = self.display_clock.time(wall, running);
        let start = display_time - crate::ui::windows::TIME_WINDOW_SEC;
        prune_before(&mut self.listener_attention_history, start);
        prune_before(&mut self.display_clock.arrivals, start);
        crate::ui::windows::main_window(
            ui,
            &self.last_frame,
            &self.listener_rhythm_history,
            &self.listener_attention_history,
            &self.harmony_history,
            display_time,
            self.runtime_error.as_deref(),
            &self.exiting,
            &self.start_flag,
            Some(&self.end_request),
        );
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.drop_started.store(true, Ordering::SeqCst);
        debug!("App drop. Finalizing..");
        self.exiting.store(true, Ordering::SeqCst);

        if let Some(handle) = self.shutdown_handle.take()
            && let Err(err) = crate::runtime::join_thread("shutdown", handle)
        {
            tracing::error!("{err}");
            self.runtime_failed.store(true, Ordering::SeqCst);
        }
    }
}

fn watch_for_close(
    stop_flag: &AtomicBool,
    drop_started: &AtomicBool,
    worker: std::thread::JoinHandle<Result<(), String>>,
    cleanup: impl FnOnce(std::thread::JoinHandle<Result<(), String>>),
    close: impl FnOnce(),
    force_exit: impl FnOnce(),
) {
    while !stop_flag.load(Ordering::SeqCst) && !worker.is_finished() {
        std::thread::sleep(Duration::from_millis(50));
    }
    stop_flag.store(true, Ordering::SeqCst);
    close();
    // Cleanup must progress even when the GUI event loop never reaches Drop.
    cleanup(worker);
    std::thread::sleep(Duration::from_millis(200));
    if !drop_started.load(Ordering::SeqCst) {
        force_exit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_clock_advances_with_wall_time_without_passing_arrived_data() {
        let mut clock = DisplayClock::default();
        let mut shown = f64::NEG_INFINITY;
        // 40 ms frames whose delivery jitters by up to 12 ms, as with hop-quantized UiFrames.
        for k in 0..200 {
            let t = 0.04 * k as f64;
            let wall = t + 0.003 * (k % 5) as f64;
            clock.observe(t, wall);
            let next_wall = 0.04 * (k + 1) as f64;
            let mut prev: Option<(f64, f64)> = None;
            for step in 0..8 {
                let w = wall + (next_wall - wall) * step as f64 / 8.0;
                let now = clock.time(w, true);
                assert!(now <= t, "display {now} passed arrived data {t}");
                assert!(now >= shown, "display stepped back: {shown} -> {now}");
                if k > 10
                    && let Some((pw, pt)) = prev
                {
                    assert!(
                        (now - pt - (w - pw)).abs() < 1e-9,
                        "display must advance with wall time between frames"
                    );
                }
                prev = Some((w, now));
                shown = now;
            }
        }
    }

    #[test]
    fn display_clock_shows_latest_frame_when_not_running() {
        let mut clock = DisplayClock::default();
        clock.observe(1.0, 0.0);
        clock.observe(1.04, 0.05);
        assert_eq!(clock.time(10.0, false), 1.04);
    }

    #[test]
    fn prune_before_keeps_the_sample_at_the_left_edge() {
        let mut history: VecDeque<(f64, ())> = (0..10).map(|k| (k as f64, ())).collect();
        prune_before(&mut history, 4.5);
        assert_eq!(history.front().map(|(t, _)| *t), Some(4.0));
        prune_before(&mut history, 9.0);
        assert_eq!(history.len(), 1);
    }

    #[test]
    fn close_watchdog_waits_for_finalization_and_observer_join_before_forcing_exit() {
        for dropping in [false, true] {
            let stop = Arc::new(AtomicBool::new(true));
            let drop_started = Arc::new(AtomicBool::new(false));
            let forced = Arc::new(AtomicBool::new(false));
            let (finish_tx, finish_rx) = crate::handoff::bounded(0);
            let (observer_tx, observer_rx) = crate::handoff::bounded(0);
            let (close_tx, close_rx) = crate::handoff::bounded(0);
            let (joined_tx, joined_rx) = crate::handoff::bounded(0);
            let worker = std::thread::spawn(move || {
                finish_rx.recv().unwrap();
                Ok(())
            });
            let observer = std::thread::spawn(move || observer_rx.recv().unwrap());
            let forced_watch = Arc::clone(&forced);
            let dropped_watch = Arc::clone(&drop_started);
            let watchdog = std::thread::spawn(move || {
                watch_for_close(
                    &stop,
                    &dropped_watch,
                    worker,
                    |worker| {
                        crate::runtime::join_thread("worker", worker)
                            .unwrap()
                            .unwrap();
                        joined_tx.send(()).unwrap();
                        crate::runtime::join_thread("analysis", observer).unwrap();
                    },
                    || close_tx.send(()).unwrap(),
                    || forced_watch.store(true, Ordering::SeqCst),
                );
            });
            close_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // The GUI still has not entered Drop after the old 200ms deadline.
            std::thread::sleep(Duration::from_millis(250));
            assert!(!forced.load(Ordering::SeqCst));
            finish_tx.send(()).unwrap();
            joined_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            std::thread::sleep(Duration::from_millis(250));
            assert!(!forced.load(Ordering::SeqCst));
            drop_started.store(dropping, Ordering::SeqCst);
            observer_tx.send(()).unwrap();
            watchdog.join().unwrap();
            assert_eq!(forced.load(Ordering::SeqCst), !dropping);
        }
    }

    #[test]
    fn app_drop_waits_for_shutdown_and_records_panics() {
        let failed = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);
        let dropping = Arc::new(AtomicBool::new(false));
        let dropped = Arc::clone(&dropping);
        let shutdown = std::thread::spawn(move || {
            while !stop_worker.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            assert!(dropped.load(Ordering::SeqCst));
            panic!("shutdown panic fixture");
        });
        let (_, ui_frame_rx) = crate::handoff::bounded(1);
        let (_, runtime_result_rx) = crate::handoff::bounded(1);
        drop(App {
            ui_frame_rx,
            last_frame: UiFrame::default(),
            _audio: None,
            runtime_error: None,
            shutdown_handle: Some(shutdown),
            runtime_result_rx,
            exiting: stop,
            end_request: Arc::new(AtomicBool::new(false)),
            drop_started: dropping,
            runtime_failed: Arc::clone(&failed),
            listener_rhythm_history: VecDeque::new(),
            listener_attention_history: VecDeque::new(),
            harmony_history: VecDeque::new(),
            display_clock: DisplayClock::default(),
            start_flag: Arc::new(AtomicBool::new(false)),
            level_history: VecDeque::new(),
        });
        assert!(failed.load(Ordering::SeqCst));
    }
}
