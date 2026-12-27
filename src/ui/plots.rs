use crate::viewdata::{FieldAnchor, HabitatFrame};
use egui::{Color32, Id, Stroke, Vec2, Vec2b};
use egui_plot::{
    FilledArea, HoverPosition, Line, LineStyle, Plot, PlotPoints, Points, Polygon, log_grid_spacer,
};
use std::collections::VecDeque;

const LOG2_HZ_MIN: f64 = 20.0;
const LOG2_HZ_MAX: f64 = 20_000.0;

#[inline]
fn log2_plot_x_bounds() -> (f64, f64) {
    (LOG2_HZ_MIN.log2(), LOG2_HZ_MAX.log2())
}

/// Generic log2-frequency plot.
#[allow(clippy::too_many_arguments)]
pub fn log2_plot_hz(
    ui: &mut egui::Ui,
    title: &str,
    xs_hz: &[f32],
    ys: &[f32],
    y_label: &str,
    y_min: f64,
    y_max: f64,
    height: f32,
    link_population: Option<&str>,
    line_color: Option<Color32>,
    overlay: Option<(&[f32], &str, Color32)>,
) {
    debug_assert!(
        xs_hz
            .windows(2)
            .all(|w| w[0].is_finite() && w[1].is_finite() && w[1] > w[0]),
        "log2_plot_hz expects strictly increasing finite x values"
    );

    // === Convert X axis to log2(Hz) ===
    // zip truncates to the shorter slice, so a length mismatch degrades the
    // drawing instead of panicking.
    let points: PlotPoints = xs_hz
        .iter()
        .zip(ys.iter())
        .map(|(&xx, &yy)| [xx.log2() as f64, yy as f64])
        .collect();

    // === Line object for egui_plot ===
    let mut line = Line::new(y_label, points);
    if let Some(color) = line_color {
        line = line.color(color);
    }
    let overlay_line = overlay.map(|(ys2, label, color)| {
        let points: PlotPoints = xs_hz
            .iter()
            .zip(ys2.iter())
            .map(|(&xx, &yy)| [xx.log2() as f64, yy as f64])
            .collect();
        Line::new(label, points).color(color)
    });

    // === Convert X range (20-20 kHz) to log2 ===
    let (x_min, x_max) = log2_plot_x_bounds();

    // === Render ===
    let y_max_fixed = if y_max <= y_min { y_min + 1.0 } else { y_max };

    let mut plot = Plot::new(title)
        .height(height)
        .allow_scroll(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_double_click_reset(false)
        .include_x(x_min)
        .include_x(x_max)
        .include_y(y_min)
        .include_y(y_max_fixed)
        .default_x_bounds(x_min, x_max)
        .default_y_bounds(y_min, y_max_fixed)
        .x_grid_spacer(log_grid_spacer(10))
        .x_axis_formatter(|mark, _range| {
            let hz = 2f64.powf(mark.value);
            format!("{:.0}", hz)
        })
        .y_axis_formatter(|mark, _range| format!("{:.2}", mark.value));
    if let Some(link) = link_population {
        plot = plot.link_axis(Id::unique(link), Vec2b::new(true, false));
    }

    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds_x(x_min..=x_max);
        plot_ui.line(line);
        if let Some(line) = overlay_line {
            plot_ui.line(line);
        }
    });
}

/// Draw harmonicity above zero and roughness below zero on a log2 axis.
pub fn draw_roughness_harmonicity(
    ui: &mut egui::Ui,
    title: &str,
    xs_hz: &[f32],
    harmonicity: &[f32],
    roughness: &[f32],
    height: f32,
    link_population: Option<&str>,
) {
    if xs_hz.is_empty() {
        return;
    }

    // zip truncates to the shorter slice, so a length mismatch degrades the
    // drawing instead of panicking.
    let points_h: PlotPoints = xs_hz
        .iter()
        .zip(harmonicity.iter())
        .map(|(&xx, &yy)| {
            let v = if yy.is_finite() { yy } else { 0.0 };
            [xx.log2() as f64, v.clamp(0.0, 1.0) as f64]
        })
        .collect();
    let points_r: PlotPoints = xs_hz
        .iter()
        .zip(roughness.iter())
        .map(|(&xx, &yy)| {
            let v = if yy.is_finite() { yy } else { 0.0 };
            [xx.log2() as f64, -(v.clamp(0.0, 1.0) as f64)]
        })
        .collect();

    let (x_min, x_max) = log2_plot_x_bounds();
    let mut plot = Plot::new(title)
        .height(height)
        .allow_scroll(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_double_click_reset(false)
        .include_x(x_min)
        .include_x(x_max)
        .include_y(-1.0)
        .include_y(1.0)
        .default_x_bounds(x_min, x_max)
        .default_y_bounds(-1.0, 1.0)
        .x_grid_spacer(log_grid_spacer(10))
        .x_axis_formatter(|mark, _range| {
            let hz = 2f64.powf(mark.value);
            format!("{:.0}", hz)
        })
        .y_axis_formatter(|mark, _range| format!("{:.2}", mark.value));
    if let Some(link) = link_population {
        plot = plot.link_axis(Id::unique(link), Vec2b::new(true, false));
    }

    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds_x(x_min..=x_max);
        plot_ui.line(Line::new("H", points_h));
        plot_ui.line(Line::new("R", points_r));
    });
}

pub fn time_plot(
    ui: &mut egui::Ui,
    title: &str,
    fs: f64,
    samples: &[f32],
    gain: f32,
    height: f32,
    show_y_axis: bool,
) {
    let points: PlotPoints = samples
        .iter()
        .enumerate()
        .map(|(i, s)| [i as f64 / fs, (*s * gain) as f64])
        .collect();
    let line = Line::new("wave", points);

    ui.vertical(|ui| {
        let mut plot = Plot::new(title)
            .height(height)
            .allow_scroll(false)
            .allow_drag(false)
            .include_y(-1.1)
            .include_y(1.1)
            .default_y_bounds(-1.1, 1.1)
            .x_axis_formatter(|mark, _| format!("{:.3} s", mark.value));
        if show_y_axis {
            plot = plot.y_axis_formatter(|mark, _| format!("{:.2}", mark.value));
        } else {
            plot = plot.y_axis_formatter(|_, _| String::new());
        }
        plot.show(ui, |plot_ui| {
            plot_ui.line(line);
        });
    });
}

// Divisible by 2, 3 and 4; at the dashboard width each bin remains visible.
const STROBE_BINS: usize = 96;
const STROBE_ROW_HEIGHT: f32 = 6.0;
const STROBE_AXIS_HEIGHT: f32 = 14.0;
// Confidence from which the readout and the plots show a level of the meter.
pub(super) const METER_DISPLAY_CONFIDENCE_MIN: f32 = 0.08;
// Attacks at random times, one or two a second, reach a beat confidence of 0.2 to 0.3
// at the median. A beat is shown from here on.
pub(super) const BEAT_DISPLAY_CONFIDENCE_MIN: f32 = 0.3;

// Opacity of the marks of a held beat, relative to a supported one. Drawing only.
const HELD_BEAT_OPACITY: f32 = 0.5;

pub(super) fn supported_beat(beat: super::model::MeterBand) -> bool {
    beat.confidence >= BEAT_DISPLAY_CONFIDENCE_MIN && supported_band(beat)
}

/// How the displays treat the heard beat at one hop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BeatDisplay {
    /// Not shown.
    None,
    /// Shown weak: the beat was shown, its confidence has fallen below
    /// `BEAT_DISPLAY_CONFIDENCE_MIN`, and the listener still holds it.
    Held,
    /// Shown.
    Supported,
}

impl BeatDisplay {
    fn shown(self) -> bool {
        self != Self::None
    }

    fn held(self) -> bool {
        self == Self::Held
    }

    /// State at the hop after `self`. Two thresholds: a beat appears from
    /// `BEAT_DISPLAY_CONFIDENCE_MIN` and, once shown, stays while its band keeps
    /// `METER_DISPLAY_CONFIDENCE_MIN`. An unusable band shows nothing.
    fn next(self, beat: super::model::MeterBand) -> Self {
        if supported_beat(beat) {
            Self::Supported
        } else if self.shown() && supported_band(beat) {
            Self::Held
        } else {
            Self::None
        }
    }
}

/// Every retained hop with the display state of its beat, in time order. Nothing is
/// known before the oldest hop, so the fold starts with no beat shown.
fn beat_display_hops(
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
) -> impl Iterator<Item = (&crate::viewdata::ListenerRhythmHop, BeatDisplay)> {
    history.iter().scan(BeatDisplay::None, |state, hop| {
        *state = state.next(hop.meter.beat);
        Some((hop, *state))
    })
}

/// Display state of `beat`, the listener's current beat, after the retained history.
pub(super) fn current_beat_display(
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    beat: super::model::MeterBand,
) -> BeatDisplay {
    beat_display_hops(history)
        .last()
        .map_or(BeatDisplay::None, |(_, state)| state)
        .next(beat)
}

/// A mark of a held beat keeps its color at reduced opacity.
fn beat_mark_color(color: Color32, held: bool) -> Color32 {
    if held {
        color.gamma_multiply(HELD_BEAT_OPACITY)
    } else {
        color
    }
}

struct StrobeRow {
    start_sec: f64,
    unknown: bool,
    /// The beat was held, not supported, at some hop of this row.
    held: bool,
    salience: [Option<f32>; STROBE_BINS],
    subdivision_ratio: Option<u8>,
}

fn supported_subdivision(meter: &super::model::MeterState, beat: BeatDisplay) -> Option<u8> {
    (beat.shown()
        && meter.subdivision.confidence >= METER_DISPLAY_CONFIDENCE_MIN
        && matches!(meter.subdivision_ratio, 2..=4))
    .then_some(meter.subdivision_ratio)
}

/// Fold observed phases only. Spans with no beat shown occupy one unknown row without
/// inventing beat boundaries; reacquisition starts a new, possibly partial beat.
fn strobe_rows(
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    window_end: f64,
    max_rows: usize,
) -> VecDeque<StrobeRow> {
    let mut rows: VecDeque<StrobeRow> = VecDeque::new();
    let mut previous_phase = None;
    for (hop, state) in beat_display_hops(history).filter(|(hop, _)| {
        hop.time_sec >= window_end - crate::viewdata::RHYTHM_HISTORY_SEC
            && hop.time_sec <= window_end
    }) {
        let shown = state.shown();
        let phase = hop.meter.beat.phase.rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
        let wrap = previous_phase.is_some_and(|prev| phase - prev < -0.5);
        let new_row = rows.back().is_none_or(|row| row.unknown == shown) || (shown && wrap);
        if new_row {
            rows.push_back(StrobeRow {
                start_sec: hop.time_sec,
                unknown: !shown,
                held: false,
                salience: [None; STROBE_BINS],
                subdivision_ratio: None,
            });
            if rows.len() > max_rows {
                rows.pop_front();
            }
        }
        if shown && let Some(row) = rows.back_mut() {
            row.held |= state.held();
            let bin = ((phase * STROBE_BINS as f32) as usize).min(STROBE_BINS - 1);
            if hop.attention.salience.is_finite() {
                let salience = hop.attention.salience.max(0.0);
                row.salience[bin] =
                    Some(row.salience[bin].map_or(salience, |prev| prev.max(salience)));
            }
            row.subdivision_ratio = supported_subdivision(&hop.meter, state);
        }
        previous_phase = shown.then_some(phase);
    }
    rows
}

/// Display-only extrapolation of the latest shown beat phase to the display
/// time, so the newest row shows where "now" falls inside the current beat. The
/// listener itself is not advanced; this only spans the gap to the last hop.
fn strobe_playhead(
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    window_end: f64,
) -> Option<f32> {
    let (hop, state) = beat_display_hops(history)
        .filter(|(hop, _)| hop.time_sec <= window_end)
        .last()?;
    let beat = hop.meter.beat;
    state.shown().then(|| {
        let observed = beat.phase.rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
        (observed + beat.freq_hz * (window_end - hop.time_sec) as f32).rem_euclid(1.0)
    })
}

/// One-line key for the strobe: what a row is and the three patterns to look for.
pub(crate) fn beat_strobe_legend(ui: &mut egui::Ui) {
    let small = |text: &str| egui::RichText::new(text).size(10.0).color(Color32::GRAY);
    let explanation = "1 row = 1 beat, newest below";
    let row = ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        // The whole row is 356 points wide; a wider row than its column would
        // stretch the page. The hover text keeps the sentence in a small window.
        if ui.available_width() >= 356.0 {
            ui.label(small(explanation));
        }
        // Cell columns per icon row: aligned, drifting, scattered.
        for (name, cells) in [
            ("in time", [0, 0, 0]),
            ("drifting", [0, 2, 4]),
            ("no pulse", [4, 0, 3]),
        ] {
            let (icon, _) = ui.allocate_exact_size(Vec2::new(14.0, 10.0), egui::Sense::hover());
            let painter = ui.painter_at(icon);
            painter.rect_filled(icon, 0.0, Color32::from_gray(38));
            for (row, column) in cells.into_iter().enumerate() {
                painter.rect_filled(
                    egui::Rect::from_min_size(
                        egui::pos2(
                            icon.left() + column as f32 * 2.5,
                            icon.top() + row as f32 * 3.4,
                        ),
                        Vec2::new(2.5, 3.0),
                    ),
                    0.0,
                    Color32::from_rgb(80, 180, 255),
                );
            }
            ui.label(small(name));
        }
        let (swatch, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), egui::Sense::hover());
        ui.painter()
            .rect_filled(swatch, 0.0, Color32::from_gray(70));
        ui.label(small("beat lost"));
    });
    row.response.on_hover_text(explanation);
}

pub(crate) fn beat_strobe_plot(
    ui: &mut egui::Ui,
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    height: f32,
    window_end: f64,
) {
    let max_rows = ((height - STROBE_AXIS_HEIGHT) / STROBE_ROW_HEIGHT)
        .floor()
        .max(1.0) as usize;
    let rows = strobe_rows(history, window_end, max_rows);
    let (rect, response) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), height),
        egui::Sense::hover(),
    );
    response.on_hover_text("Each row is one observed beat; newest below. Blue: share of the loudness that is new. Dim row: a shown beat the listener still holds on weak support. Gray: unknown phase or unobserved bin. Spans with no beat are not divided into guessed beats.");
    let painter = ui.painter_at(rect);
    let left = rect.left() + 36.0;
    let width = (rect.right() - left - 8.0).max(1.0);
    let x = |phase: f32| left + width * phase;
    let font = egui::FontId::monospace(10.0);
    let newest_held = rows.back().is_some_and(|row| row.held);
    let counts: &[&str] = match rows.back().and_then(|row| row.subdivision_ratio) {
        Some(2) => &["0", "½"],
        Some(3) => &["0", "⅓", "⅔"],
        Some(4) => &["0", "¼", "½", "¾"],
        _ => &["0"],
    };
    for (tick, count) in counts.iter().enumerate() {
        painter.text(
            egui::pos2(x(tick as f32 / counts.len() as f32), rect.top() + 2.0),
            if tick == 0 {
                egui::Align2::LEFT_TOP
            } else {
                egui::Align2::CENTER_TOP
            },
            *count,
            font.clone(),
            // The origin label is always there; the fractions belong to the beat.
            beat_mark_color(Color32::LIGHT_GRAY, tick > 0 && newest_held),
        );
    }
    for (index, row) in rows.iter().enumerate() {
        // Stack from just under the phase labels; a full strobe ends at the
        // bottom, and a young one leaves no gap under the labels.
        let y = rect.top() + STROBE_AXIS_HEIGHT + index as f32 * STROBE_ROW_HEIGHT;
        let row_rect = egui::Rect::from_min_size(
            egui::pos2(left, y),
            Vec2::new(width, STROBE_ROW_HEIGHT - 1.0),
        );
        painter.rect_filled(
            row_rect,
            0.0,
            Color32::from_gray(if row.unknown { 70 } else { 38 }),
        );
        for (bin, salience) in row.salience.iter().enumerate() {
            if let Some(salience) = salience {
                let intensity = salience.min(1.0);
                let cell = egui::Rect::from_min_max(
                    egui::pos2(x(bin as f32 / STROBE_BINS as f32), y),
                    egui::pos2(x((bin + 1) as f32 / STROBE_BINS as f32), row_rect.bottom()),
                );
                painter.rect_filled(
                    cell,
                    0.0,
                    beat_mark_color(
                        Color32::from_rgb(80, 180, 255).gamma_multiply(0.12 + 0.88 * intensity),
                        row.held,
                    ),
                );
            }
        }
        if let Some(ratio) = row.subdivision_ratio {
            for tick in 1..ratio {
                let x = x(tick as f32 / ratio as f32);
                painter.line_segment(
                    [egui::pos2(x, y), egui::pos2(x, row_rect.bottom())],
                    Stroke::new(
                        0.6,
                        beat_mark_color(Color32::from_rgb(70, 225, 135), row.held),
                    ),
                );
            }
        }
    }
    if let (Some(newest), Some(phase)) = (rows.back(), strobe_playhead(history, window_end))
        && !newest.unknown
    {
        let y = rect.top() + STROBE_AXIS_HEIGHT + (rows.len() - 1) as f32 * STROBE_ROW_HEIGHT;
        painter.line_segment(
            [
                egui::pos2(x(phase), y - 2.0),
                egui::pos2(x(phase), y + STROBE_ROW_HEIGHT + 1.0),
            ],
            Stroke::new(1.5, beat_mark_color(Color32::WHITE, newest.held)),
        );
    }
    if let Some(row) = rows.front() {
        painter.text(
            egui::pos2(rect.left(), rect.top() + STROBE_AXIS_HEIGHT),
            egui::Align2::LEFT_TOP,
            format!("{:.0}s", row.start_sec - window_end),
            font,
            Color32::GRAY,
        );
    } else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No meter observations",
            font,
            Color32::GRAY,
        );
    }
}

/// Slow meter quantities keep independent physical units on a fixed 30 s axis.
pub(crate) fn rhythm_slow_plots(
    ui: &mut egui::Ui,
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    window_end: f64,
) {
    let blue = Color32::from_rgb(80, 180, 255);
    let green = Color32::from_rgb(70, 225, 135);
    let yellow = Color32::from_rgb(255, 215, 60);
    let red = Color32::from_rgb(255, 110, 90);
    let weak = ui.visuals().weak_text_color();
    for (panel, (id, axis, height, upper)) in [
        ("rhythm_tempo", "Tempo", 38.0, 240.0),
        ("rhythm_ratio", "Subdivision", 32.0, 4.0),
        ("rhythm_confidence", "Confidence", 52.0, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        Plot::new(id)
            .height(height)
            .allow_drag(false)
            .allow_scroll(false)
            .allow_zoom(false)
            .allow_double_click_reset(false)
            .y_axis_min_width(36.0)
            .show_axes([panel == 2, true])
            .x_axis_formatter(|mark, _| format!("{:.0} s", mark.value))
            .show(ui, |plot_ui| {
                plot_ui.set_plot_bounds_x(-crate::viewdata::RHYTHM_HISTORY_SEC..=0.0);
                plot_ui.set_plot_bounds_y(0.0..=upper);
                // A rotated axis title is taller than these short plots and overlaps
                // its neighbors, so the quantity is named inside the plot instead.
                plot_ui.text(
                    egui_plot::Text::new(
                        "",
                        egui_plot::PlotPoint::new(-crate::viewdata::RHYTHM_HISTORY_SEC, upper),
                        axis,
                    )
                    .anchor(egui::Align2::LEFT_TOP)
                    .color(Color32::GRAY),
                );
                let traces: &[(Color32, &str)] = match panel {
                    0 => &[(blue, "Beat tempo (BPM)")],
                    1 => &[(yellow, "Subdivision ratio")],
                    _ => &[
                        (blue, "Beat confidence"),
                        (green, "Subdivision confidence"),
                        (red, "Measure confidence"),
                    ],
                };
                // The current value of each trace, shown at the right ("now") edge.
                let mut current = egui::text::LayoutJob::default();
                for (trace, &(color, name)) in traces.iter().enumerate() {
                    let mut points = Vec::new();
                    // Whether the open run of points belongs to a held beat.
                    let mut run_held = false;
                    let mut now = None;
                    let mut draw_run = |points: &mut Vec<[f64; 2]>, held| {
                        plot_ui.line(
                            Line::new(name, std::mem::take(points))
                                .color(beat_mark_color(color, held)),
                        );
                    };
                    for (hop, state) in
                        beat_display_hops(history).filter(|(hop, _)| hop.time_sec <= window_end)
                    {
                        let meter = hop.meter;
                        let value = match panel {
                            0 => state.shown().then_some(meter.beat.freq_hz as f64 * 60.0),
                            1 => supported_subdivision(&meter, state).map(f64::from),
                            _ => Some(match trace {
                                0 => meter.beat.confidence,
                                1 => meter.subdivision.confidence,
                                _ => meter.measure.confidence,
                            } as f64),
                        };
                        // The traces that need a shown beat are weak while it is held.
                        now = value
                            .filter(|value| value.is_finite())
                            .map(|value| (value, panel < 2 && state.held()));
                        if let Some((value, held)) = now {
                            let point = [hop.time_sec - window_end, value];
                            if held != run_held && !points.is_empty() {
                                // The run ends on this point, so the two styles meet.
                                points.push(point);
                                draw_run(&mut points, run_held);
                            }
                            run_held = held;
                            points.push(point);
                        } else if !points.is_empty() {
                            draw_run(&mut points, run_held);
                        }
                    }
                    if !points.is_empty() {
                        draw_run(&mut points, run_held);
                    }
                    let text = match (panel, now) {
                        (_, None) => "–".to_owned(),
                        (0, Some((bpm, _))) => format!("{bpm:.0} BPM"),
                        (1, Some((ratio, _))) => format!("x{ratio:.0}"),
                        (_, Some((confidence, _))) => format!("{confidence:.2}"),
                    };
                    current.append(
                        &text,
                        if trace == 0 { 0.0 } else { 6.0 },
                        egui::TextFormat::simple(
                            egui::FontId::proportional(11.0),
                            if now.is_some_and(|(_, held)| held) {
                                weak
                            } else {
                                color
                            },
                        ),
                    );
                }
                plot_ui.text(
                    egui_plot::Text::new("", egui_plot::PlotPoint::new(0.0, upper), current)
                        .anchor(egui::Align2::RIGHT_TOP),
                );
            });
    }
}

/// Show current vs target frequency for each voice with target arrows.
/// Group colors for the Habitat panel, indexed by the stable placement site.
pub fn habitat_color(group: usize) -> Color32 {
    const PALETTE: [Color32; 8] = [
        Color32::from_rgb(90, 160, 255),
        Color32::from_rgb(120, 200, 110),
        Color32::from_rgb(170, 140, 230),
        Color32::from_rgb(240, 170, 80),
        Color32::from_rgb(90, 205, 205),
        Color32::from_rgb(235, 110, 150),
        Color32::from_rgb(200, 200, 110),
        Color32::from_rgb(180, 180, 180),
    ];
    PALETTE[group % PALETTE.len()]
}

/// Bands use these fractions of the unit y range.
const CANOPY_DEPTH: f64 = 0.18;
const GROUND_HEIGHT: f64 = 0.25;
/// Point radius by weight. One plot item per group, step and fill keeps items bounded.
const HABITAT_RADII: [f32; 4] = [2.5, 4.0, 5.5, 7.0];

/// The habitat now: bands hanging from the canopy and rising from the ground, the
/// consonance level before and after habituation, and every inhabitant point at the
/// level where it stands.
pub fn plot_habitat(
    ui: &mut egui::Ui,
    habitat: &HabitatFrame,
    centers_hz: &[f32],
    consonance_field_level: &[f32],
    height: f32,
) {
    let steps = HABITAT_RADII.len();
    let mut buckets = vec![Vec::new(); habitat.groups.len() * steps * 2];
    for (index, point) in habitat.points.iter().enumerate() {
        let group = point.group as usize;
        if group < habitat.groups.len() {
            let step = (point.weight.clamp(0.0, 1.0) * (steps - 1) as f32).round() as usize;
            buckets[(group * steps + step) * 2 + usize::from(point.sounding)].push(index);
        }
    }
    let names: Vec<_> = (0..buckets.len())
        .map(|slot| {
            let group = &habitat.groups[slot / 2 / steps];
            format!(
                "{} · {}:{}:{slot}",
                habitat.entry_text(slot / 2 / steps),
                group.namespace,
                group.color
            )
        })
        .collect();
    let (x_min, x_max) = log2_plot_x_bounds();
    let x_of = |hz: f32| f64::from(hz.max(1.0).log2());
    let plot = Plot::new("habitat")
        .height(height)
        .allow_scroll(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_double_click_reset(false)
        .include_y(0.0)
        .include_y(1.0)
        .include_x(x_min)
        .include_x(x_max)
        .default_x_bounds(x_min, x_max)
        .x_axis_formatter(|mark, _| format!("{:.0} Hz", 2f64.powf(mark.value)))
        .y_axis_formatter(|mark, _| format!("{:.2}", mark.value))
        .label_formatter(|hover| {
            if let HoverPosition::NearDataPoint {
                plot_name, index, ..
            } = hover
                && let Some(slot) = names.iter().position(|name| name == plot_name)
                && let Some(&point_index) = buckets[slot].get(*index)
            {
                let point = &habitat.points[point_index];
                let group = &habitat.groups[point.group as usize];
                return Some(format!(
                    "{}\n{} {} · {:.1} Hz · level {:.2}",
                    habitat.entry_text(point.group as usize),
                    group.kind,
                    point.inhabitant_id,
                    point.freq_hz,
                    point.level
                ));
            }
            let (name, position) = match hover {
                HoverPosition::NearDataPoint {
                    plot_name,
                    position,
                    ..
                } => (*plot_name, position),
                HoverPosition::Elsewhere { position } => ("", position),
            };
            let at = format!("{:.1} Hz · {:.2}", position.x.exp2(), position.y);
            Some(if name.is_empty() {
                at
            } else {
                format!("{name}\n{at}")
            })
        })
        .link_axis(Id::unique("landscape_population"), Vec2b::new(true, false));

    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds_x(x_min..=x_max);
        plot_ui.set_plot_bounds_y(0.0..=1.0);
        for anchor in [FieldAnchor::Canopy, FieldAnchor::Ground] {
            for field in habitat.fields.iter().filter(|f| f.anchor == anchor) {
                let start = field.first_bin as usize;
                let Some(hz) = centers_hz.get(start..start + field.values.len()) else {
                    continue;
                };
                let xs: Vec<f64> = hz.iter().map(|&f| x_of(f)).collect();
                let v = field.values.iter().map(|&v| f64::from(v.clamp(0.0, 1.0)));
                let Some(group) = habitat.groups.get(field.group as usize) else {
                    continue;
                };
                let color = habitat_color(group.color as usize);
                let (lo, hi): (Vec<f64>, Vec<f64>) = match anchor {
                    FieldAnchor::Canopy => v.map(|v| (1.0 - CANOPY_DEPTH * v, 1.0)).unzip(),
                    FieldAnchor::Ground => v.map(|v| (0.0, GROUND_HEIGHT * v)).unzip(),
                };
                let area = FilledArea::new("", &xs, &lo, &hi).fill_color(color.gamma_multiply(0.2));
                plot_ui.add(match anchor {
                    FieldAnchor::Canopy => area,
                    FieldAnchor::Ground => area.stroke(Stroke::new(1.0, color.gamma_multiply(0.7))),
                });
            }
        }

        let n = centers_hz.len();
        let eff = &habitat.consonance_field_level_eff;
        if n > 0 && consonance_field_level.len() == n {
            let xs: Vec<f64> = centers_hz.iter().map(|&f| x_of(f)).collect();
            let unit = |y: &f32| f64::from(y.clamp(0.0, 1.0));
            let raw: Vec<f64> = consonance_field_level.iter().map(unit).collect();
            let eroded: Option<Vec<f64>> = (eff.len() == n).then(|| eff.iter().map(unit).collect());
            if let Some(eroded) = &eroded {
                let (lo, hi): (Vec<f64>, Vec<f64>) = raw
                    .iter()
                    .zip(eroded)
                    .map(|(&a, &b)| (a.min(b), a.max(b)))
                    .unzip();
                plot_ui.add(
                    FilledArea::new("habituation", &xs, &lo, &hi)
                        .fill_color(Color32::from_gray(170).gamma_multiply(0.22)),
                );
            }
            let curve = |ys: &[f64]| -> PlotPoints<'static> {
                xs.iter().zip(ys).map(|(&x, &y)| [x, y]).collect()
            };
            plot_ui.line(
                Line::new("level before habituation", curve(&raw))
                    .color(Color32::from_gray(140))
                    .width(1.0)
                    .style(LineStyle::Dashed { length: 4.0 }),
            );
            if let Some(eroded) = &eroded {
                plot_ui.line(
                    Line::new("level", curve(eroded))
                        .color(Color32::from_gray(225))
                        .width(1.5),
                );
            }
        }

        for point in &habitat.points {
            let (x, xt) = (x_of(point.freq_hz), x_of(point.target_freq_hz));
            if (x - xt).abs() > 1e-6 {
                let y = f64::from(point.level);
                plot_ui.line(
                    Line::new("", vec![[x, y], [xt, y]])
                        .color(
                            habitat_color(habitat.groups[point.group as usize].color as usize)
                                .gamma_multiply(0.7),
                        )
                        .style(LineStyle::Dashed { length: 4.0 }),
                );
            }
        }

        for (slot, points) in buckets.iter().enumerate() {
            if points.is_empty() {
                continue;
            }
            let (group, sounding) = (slot / 2 / steps, slot % 2 == 1);
            let color = habitat_color(habitat.groups[group].color as usize);
            let points: PlotPoints<'_> = points
                .iter()
                .map(|&i| {
                    let point = &habitat.points[i];
                    [x_of(point.freq_hz), f64::from(point.level)]
                })
                .collect();
            plot_ui.points(
                Points::new(names[slot].as_str(), points)
                    .radius(HABITAT_RADII[slot / 2 % steps])
                    .filled(sounding)
                    .color(if sounding {
                        color
                    } else {
                        color.gamma_multiply(0.6)
                    }),
            );
        }
    });
}

pub fn spectrum_time_freq_axes(
    ui: &mut egui::Ui,
    history: &VecDeque<(f64, crate::viewdata::DorsalFrame)>,
    height: f32,
    window_start: f64,
    window_end: f64,
    link_population: Option<&str>,
) {
    let fallback_history;
    let history = if history.len() < 2 {
        if let Some((t, dorsal)) = history.back() {
            fallback_history = VecDeque::from([
                ((*t - 0.1).max(window_start), *dorsal),
                ((*t).min(window_end), *dorsal),
            ]);
            &fallback_history
        } else {
            // Keep the plot's height so the panels below do not move once data arrives.
            let (rect, _) = ui.allocate_exact_size(
                Vec2::new(ui.available_width(), height),
                egui::Sense::hover(),
            );
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "No salience data",
                egui::TextStyle::Body.resolve(ui.style()),
                ui.visuals().weak_text_color(),
            );
            return;
        }
    } else {
        history
    };

    // Relative seconds keep the time grid stationary.
    let span = window_start - window_end;
    let mut plot = Plot::new("time_freq_spectrum")
        .height(height)
        .allow_drag(false)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_double_click_reset(false)
        .include_x(span)
        .include_x(0.0)
        .include_y(0.0)
        .include_y(3.0)
        .default_x_bounds(span, 0.0)
        .default_y_bounds(0.0, 3.0)
        .x_axis_formatter(|mark, _| format!("{:.1} s", mark.value))
        .y_axis_formatter(|_, _| String::new());
    if let Some(link) = link_population {
        plot = plot.link_axis(Id::unique(link), Vec2b::new(true, false));
    }

    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds_x(span..=0.0);
        plot_ui.set_plot_bounds_y(0.0..=3.0);
        // The caller keeps one sample before the window; keep one after its end
        // so both edge segments reach the plot border.
        let samples: Vec<(f64, crate::viewdata::DorsalFrame)> = history
            .iter()
            .scan(f64::NEG_INFINITY, |prev, &(t, d)| {
                let keep = *prev <= window_end;
                *prev = t;
                keep.then_some((t - window_end, d))
            })
            .collect();
        if samples.len() < 2 {
            return;
        }

        let mut max_energy = 0.0f32;
        for (_, d) in &samples {
            max_energy = max_energy.max(d.e_low).max(d.e_mid).max(d.e_high);
        }
        let energy_scale = if max_energy > 0.0 {
            1.0 / max_energy
        } else {
            0.0
        };

        let band_specs = [
            (2.0f64, Color32::from_rgb(220, 60, 60), "high"),
            (1.0f64, Color32::from_rgb(220, 180, 60), "mid"),
            (0.0f64, Color32::from_rgb(60, 180, 80), "low"),
        ];

        for i in 0..(samples.len() - 1) {
            let (t0, d0) = samples[i];
            let (t1, _) = samples[i + 1];
            let x0 = t0;
            let x1 = t1.max(t0 + 0.0001);

            let vals = [d0.e_high, d0.e_mid, d0.e_low];
            for (band_idx, (y_base, base_color, _name)) in band_specs.iter().enumerate() {
                let intensity = (vals[band_idx] * energy_scale).clamp(0.0, 1.0);
                let alpha = (30.0 + 225.0 * intensity) as u8;
                let color = Color32::from_rgba_unmultiplied(
                    base_color.r(),
                    base_color.g(),
                    base_color.b(),
                    alpha,
                );
                let y0 = *y_base;
                let y1 = y0 + 1.0;
                let poly = vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
                plot_ui.polygon(
                    Polygon::new("", poly)
                        .fill_color(color)
                        .stroke(Stroke::NONE),
                );
            }
        }

        let salience_points: PlotPoints = samples
            .iter()
            .map(|(t, d)| [*t, f64::from(3.0 * d.salience.min(1.0))])
            .collect();
        plot_ui.line(
            Line::new("salience", salience_points)
                .color(Color32::from_rgb(140, 140, 140))
                .width(1.5_f32),
        );
    });
}

// Display tessellation only; this is not a pitch-class or musical grid.
const OCTAVE_BINS: usize = 96;

fn circle_direction(phase: f32) -> Vec2 {
    let angle = phase * std::f32::consts::TAU;
    egui::vec2(angle.sin(), -angle.cos())
}

fn supported_band(band: super::model::MeterBand) -> bool {
    band.confidence >= METER_DISPLAY_CONFIDENCE_MIN
        && band.phase.is_finite()
        && band.freq_hz.is_finite()
        && band.freq_hz > 0.0
}

/// The listener's measure as a discrete position, shown around the beat clock.
/// The measure ratio can waver (for example 3 and 4 over a 2-against-3 texture),
/// so it never drives the hand.
struct MeasureMarks {
    beats: u8,
    current: u8,
    confidence: f32,
}

struct MeterCircle {
    /// The beat is held, not supported, at the latest hop.
    held: bool,
    /// Current beat phase in [0, 1); one turn of the hand is one beat.
    phase: f32,
    subdivision: Option<u8>,
    measure: Option<MeasureMarks>,
    current: [f32; STROBE_BINS],
    earlier: [f32; STROBE_BINS],
}

fn meter_circle(
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    window_end: f64,
) -> Option<MeterCircle> {
    let (latest, latest_state) = beat_display_hops(history)
        .filter(|(hop, _)| hop.time_sec <= window_end)
        .last()?;
    if latest.time_sec < window_end - crate::viewdata::RHYTHM_HISTORY_SEC || !latest_state.shown() {
        return None;
    }
    // Display-only extrapolation from the latest observation to the display time.
    let advance = |band: super::model::MeterBand| {
        band.phase / std::f32::consts::TAU + band.freq_hz * (window_end - latest.time_sec) as f32
    };
    let beat_now = advance(latest.meter.beat);
    let measure = (matches!(latest.meter.measure_ratio, 2..=4)
        && supported_band(latest.meter.measure))
    .then(|| {
        let beats = latest.meter.measure_ratio;
        MeasureMarks {
            beats,
            current: ((advance(latest.meter.measure).rem_euclid(1.0) * beats as f32) as u8)
                .min(beats - 1),
            confidence: latest.meter.measure.confidence.clamp(0.0, 1.0),
        }
    });
    let mut circle = MeterCircle {
        held: latest_state.held(),
        phase: beat_now.rem_euclid(1.0),
        subdivision: supported_subdivision(&latest.meter, latest_state),
        measure,
        current: [0.0; STROBE_BINS],
        earlier: [0.0; STROBE_BINS],
    };
    let mut previous = None;
    for (hop, state) in beat_display_hops(history).filter(|(hop, _)| {
        hop.time_sec >= window_end - crate::viewdata::RHYTHM_HISTORY_SEC
            && hop.time_sec <= window_end
    }) {
        if !state.shown() {
            // A lost beat cannot locate earlier salience in the current beat.
            circle.current.fill(0.0);
            circle.earlier.fill(0.0);
            previous = None;
            continue;
        }
        let phase = (hop.meter.beat.phase / std::f32::consts::TAU).rem_euclid(1.0);
        if previous.is_some_and(|prev| phase - prev < -0.5) {
            for (old, recent) in circle.earlier.iter_mut().zip(&mut circle.current) {
                *old = old.max(*recent);
                *recent = 0.0;
            }
        }
        let bin = ((phase * STROBE_BINS as f32) as usize).min(STROBE_BINS - 1);
        if hop.attention.salience.is_finite() {
            circle.current[bin] = circle.current[bin].max(hop.attention.salience.max(0.0));
        }
        previous = Some(phase);
    }
    // Extrapolation may already have crossed into an as-yet unobserved beat.
    if (latest.meter.beat.phase / std::f32::consts::TAU).rem_euclid(1.0)
        + latest.meter.beat.freq_hz * (window_end - latest.time_sec) as f32
        >= 1.0
    {
        for (old, recent) in circle.earlier.iter_mut().zip(&mut circle.current) {
            *old = old.max(*recent);
            *recent = 0.0;
        }
    }
    Some(circle)
}

pub(crate) fn draw_meter_circle(
    ui: &mut egui::Ui,
    history: &VecDeque<crate::viewdata::ListenerRhythmHop>,
    window_end: f64,
    side: f32,
) {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), egui::Sense::hover());
    response.on_hover_text("Presentation meter. One turn of the hand is one beat. Inner marks: subdivision. Bright blue: share of the loudness that is new in the current beat; dim blue: earlier beats in the retained 30 s. Outer segments: the beats of the listener's measure, the current one lit, opacity from measure confidence; gray when no measure is supported. A changing segment count shows the listener wavering between measure lengths. The whole clock dims while the listener holds a shown beat on weak support.");
    let painter = ui.painter_at(rect);
    // The title sits in the square's corner, outside the ring, to save a row.
    painter.text(
        rect.left_top(),
        egui::Align2::LEFT_TOP,
        "Meter",
        egui::FontId::proportional(10.0),
        ui.visuals().text_color(),
    );
    let center = rect.center();
    let radius = side * 0.36;
    let ring_inner = side * 0.40;
    let ring_outer = side * 0.47;
    let gray = ui.visuals().weak_text_color();
    let blue = Color32::from_rgb(90, 180, 230);
    let red = Color32::from_rgb(255, 110, 90);
    painter.circle_stroke(center, radius, Stroke::new(1.0, gray));
    let circle = meter_circle(history, window_end);
    let held = circle.as_ref().is_some_and(|c| c.held);
    if let Some(circle) = &circle {
        let subdivisions = circle.subdivision.unwrap_or(1) as usize;
        for i in 0..subdivisions {
            let direction = circle_direction(i as f32 / subdivisions as f32);
            painter.line_segment(
                [
                    center + direction * radius,
                    center + direction * (radius - if i == 0 { 7.0 } else { 4.0 }),
                ],
                Stroke::new(if i == 0 { 3.0 } else { 1.0 }, beat_mark_color(gray, held)),
            );
        }
        for (values, color, width) in [
            (&circle.earlier, blue.gamma_multiply(0.3), 1.0),
            (&circle.current, blue, 2.0),
        ] {
            let color = beat_mark_color(color, held);
            for (i, salience) in values
                .iter()
                .enumerate()
                .filter(|(_, salience)| **salience > 0.0)
            {
                let direction = circle_direction(i as f32 / STROBE_BINS as f32);
                painter.line_segment(
                    [
                        center + direction * radius,
                        center + direction * (radius - radius * 0.35 * salience.min(1.0)),
                    ],
                    Stroke::new(width, color),
                );
            }
        }
    }
    // Measure segments around the beat clock.
    let measure = circle.as_ref().and_then(|c| c.measure.as_ref());
    let segments = measure.map_or(1, |m| m.beats as usize);
    for segment in 0..segments {
        let (color, width) = match measure {
            // Same confidence-to-opacity mapping as the meter's other displays.
            Some(m) => (
                red.gamma_multiply(
                    (0.3 + 0.7 * m.confidence)
                        * if segment == m.current as usize {
                            1.0
                        } else {
                            0.25
                        },
                ),
                if segment == m.current as usize {
                    4.0
                } else {
                    2.0
                },
            ),
            None => (gray.gamma_multiply(0.5), 2.0),
        };
        let color = beat_mark_color(color, held);
        let gap = if segments > 1 { 0.03 } else { 0.0 };
        let steps = 24;
        let points: Vec<egui::Pos2> = (0..=steps)
            .map(|k| {
                let t = (segment as f32 + gap + (1.0 - 2.0 * gap) * k as f32 / steps as f32)
                    / segments as f32;
                center + circle_direction(t) * (ring_inner + ring_outer) * 0.5
            })
            .collect();
        painter.add(egui::Shape::line(points, Stroke::new(width, color)));
    }
    painter.arrow(
        center,
        circle_direction(circle.as_ref().map_or(0.0, |c| c.phase)) * radius * 0.86,
        Stroke::new(
            1.5,
            if circle.is_some() {
                beat_mark_color(Color32::WHITE, held)
            } else {
                gray
            },
        ),
    );
    painter.text(
        center + egui::vec2(0.0, radius * 0.45),
        egui::Align2::CENTER_CENTER,
        match (&circle, measure) {
            (None, _) => "beat lost",
            (Some(_), _) if held => "beat held",
            (Some(_), None) => "measure ?",
            (Some(_), Some(_)) => "1 turn = 1 beat",
        },
        egui::FontId::proportional(9.0),
        gray,
    );
}

fn octave_bin(log2: f64) -> usize {
    (log2.rem_euclid(1.0) * OCTAVE_BINS as f64).round() as usize % OCTAVE_BINS
}

fn fold_octaves(samples: impl Iterator<Item = (f64, f64)>) -> [f64; OCTAVE_BINS] {
    let mut folded = [0.0; OCTAVE_BINS];
    for (log2, weight) in samples {
        if log2.is_finite() && weight.is_finite() && weight > 0.0 {
            let bin = octave_bin(log2);
            folded[bin] += weight;
        }
    }
    folded
}

fn circular_mean(folded: &[f64; OCTAVE_BINS]) -> Option<Vec2> {
    let mass: f64 = folded.iter().sum();
    if mass <= 0.0 {
        return None;
    }
    let mut mean = [0.0; 2];
    for (i, weight) in folded.iter().enumerate() {
        let angle = i as f64 * std::f64::consts::TAU / OCTAVE_BINS as f64;
        mean[0] += angle.sin() * weight / mass;
        mean[1] -= angle.cos() * weight / mass;
    }
    let mean = egui::vec2(mean[0] as f32, mean[1] as f32);
    Some(mean / mean.length().max(1.0))
}

fn folded_support(support: &super::model::Snapshot) -> [f64; OCTAVE_BINS] {
    let start = f64::from(support.geometry.root_start_log2);
    let step = f64::from(support.geometry.space.step());
    fold_octaves(
        support
            .p
            .iter()
            .enumerate()
            .map(|(i, &p)| (start + i as f64 * step, p)),
    )
}

fn harmonic_marks(root: f32) -> [f32; 4] {
    [1.0_f32, 3.0, 5.0, 7.0].map(|harmonic| (root + harmonic.log2()).rem_euclid(1.0))
}

pub(crate) fn observe_harmony(
    history: &mut VecDeque<(f64, Option<Vec2>)>,
    frame: &crate::viewdata::UiFrame,
) {
    let time = frame.meta.time_sec;
    if history.back().is_some_and(|&(last, _)| time < last) {
        history.clear();
    }
    if history.back().is_some_and(|&(last, _)| time == last) {
        history.pop_back();
    }
    let mean = frame
        .landscape
        .harmonic
        .support
        .as_deref()
        .and_then(|s| circular_mean(&folded_support(s)));
    history.push_back((time, mean));
    while history
        .front()
        .is_some_and(|&(t, _)| t < time - super::windows::TIME_WINDOW_SEC)
    {
        history.pop_front();
    }
}

pub(crate) fn draw_harmony_circle(
    ui: &mut egui::Ui,
    landscape: &super::model::Landscape,
    history: &VecDeque<(f64, Option<Vec2>)>,
    side: f32,
) {
    let radius = side * 0.35;
    // The square's lower margin under the "½" label would only leave a gap below the
    // circle; stop the rect one label half-height under it.
    let height = (side * 0.5 + radius * 1.25 + 7.0).min(side);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(side, height), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.text(
        rect.left_top(),
        egui::Align2::LEFT_TOP,
        "Harmony · habitat",
        egui::FontId::proportional(10.0),
        ui.visuals().text_color(),
    );
    let center = rect.left_top() + Vec2::splat(side * 0.5);
    let gray = ui.visuals().weak_text_color();
    let blue = Color32::from_rgb(90, 180, 230);
    let gold = Color32::from_rgb(235, 200, 75);
    painter.circle_stroke(center, radius, Stroke::new(1.0, gray));
    for (phase, label) in [(0.0, "0"), (0.25, "¼"), (0.5, "½"), (0.75, "¾")] {
        painter.text(
            center + circle_direction(phase) * radius * 1.25,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(10.0),
            gray,
        );
    }
    let heard = fold_octaves(
        landscape
            .acoustic
            .space
            .centers_log2
            .iter()
            .zip(&landscape.acoustic.subjective_intensity)
            .map(|(&f, &v)| (f64::from(f), f64::from(v))),
    );
    let maximum = heard.iter().copied().fold(0.0_f64, f64::max);
    if maximum > 0.0 {
        for (i, strength) in heard.iter().enumerate().filter(|(_, v)| **v > 0.0) {
            let direction = circle_direction(i as f32 / OCTAVE_BINS as f32);
            painter.line_segment(
                [
                    center + direction * radius * 0.86,
                    center + direction * radius * (0.86 + 0.14 * (strength / maximum) as f32),
                ],
                Stroke::new(2.0, blue),
            );
        }
    }
    let support = landscape.harmonic.support.as_deref();
    if let Some(support) = support {
        let folded = folded_support(support);
        let maximum = folded.iter().copied().fold(0.0_f64, f64::max);
        if maximum > 0.0 {
            for (i, strength) in folded.iter().enumerate().filter(|(_, v)| **v > 0.0) {
                let direction = circle_direction(i as f32 / OCTAVE_BINS as f32);
                painter.line_segment(
                    [
                        center + direction * radius * 0.15,
                        center + direction * radius * (0.15 + 0.58 * (strength / maximum) as f32),
                    ],
                    Stroke::new(2.0, gold.gamma_multiply(0.65)),
                );
            }
            let strongest = folded
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            for phase in harmonic_marks(strongest as f32 / OCTAVE_BINS as f32) {
                painter.circle_filled(center + circle_direction(phase) * radius * 1.06, 1.8, gold);
            }
        }
        let mut previous = None;
        for &(time, mean) in history {
            if let Some(mean) = mean {
                let tip = center + mean * radius * 0.73;
                if let Some(prev) = previous {
                    let age = history.back().map_or(0.0, |&(now, _)| now - time);
                    painter.line_segment(
                        [prev, tip],
                        Stroke::new(
                            1.0,
                            gold.gamma_multiply(
                                (1.0 - age / super::windows::TIME_WINDOW_SEC).max(0.0) as f32 * 0.6,
                            ),
                        ),
                    );
                }
                previous = Some(tip);
            } else {
                previous = None;
            }
        }
        if let Some(mean) = circular_mean(&folded) {
            painter.arrow(
                center,
                mean * radius * 0.73,
                Stroke::new(1.5, Color32::WHITE),
            );
        }
    } else {
        painter.text(
            center,
            egui::Align2::CENTER_CENTER,
            "no support data",
            egui::FontId::proportional(9.0),
            gray,
        );
    }
    response.on_hover_ui(|ui| {
        ui.label("habitat · clockwise frac(log2 Hz); top = 2ⁿ Hz. Outer blue: heard density. Inner gold: support p. Each is scaled to its own maximum.");
        if let Some(pointer) = ui.ctx().pointer_hover_pos() {
            let offset = pointer - center;
            let fraction = offset.x.atan2(-offset.y).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
            let bin = (fraction * OCTAVE_BINS as f32).round() as usize % OCTAVE_BINS;
            let strongest = landscape.acoustic.space.centers_log2.iter().zip(&landscape.acoustic.subjective_intensity)
                .enumerate().filter(|(_, (log2, v))| {
                    v.is_finite() && **v > 0.0 && (octave_bin(f64::from(**log2)) == bin)
                }).max_by(|a, b| (a.1).1.total_cmp((b.1).1));
            ui.label(format!("Angle: {fraction:.3} octave"));
            if let Some((i, _)) = strongest {
                ui.label(format!("Strongest heard component here: {:.1} Hz", landscape.acoustic.space.centers_hz[i]));
            } else {
                ui.label("No heard component here");
            }
        }
        if let Some(support) = support {
            let length = circular_mean(&folded_support(support)).map_or(0.0, |m| m.length());
            ui.label(format!("C = {:.3} · D = {:.3} · M = {:.3} · resultant = {length:.3}", support.focus, support.conflict, support.mass));
        } else {
            ui.label("no support data");
        }
        ui.label("Arrow: circular mean of folded p; length = resultant (0–1), not C. Trail: last 5 s of received frames.");
        ui.label("Harmonic marks: positions of the harmonic series used by the H model (harmonics 1–8, octave duplicates merged). Inharmonic timbre partials can fall outside these marks even for a single sound source.");
    });
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod rhythm_tests {
    use super::*;
    use crate::viewdata::ListenerRhythmHop;

    fn hop(time_sec: f64, phase: f32, salience: f32, confidence: f32) -> ListenerRhythmHop {
        let mut sample = ListenerRhythmHop::default();
        sample.time_sec = time_sec;
        sample.meter.beat.phase = phase * std::f32::consts::TAU;
        sample.meter.beat.confidence = confidence;
        sample.meter.beat.freq_hz = 3.7;
        sample.attention.salience = salience;
        sample
    }

    #[test]
    fn meter_circle_turns_with_the_beat_and_shows_the_measure_as_marks() {
        let measure_hop = |time, beat_phase, measure_phase: f32, ratio| {
            let mut sample = hop(time, beat_phase, 0.8, 1.0);
            sample.meter.measure_ratio = ratio;
            sample.meter.measure.confidence = 1.0;
            sample.meter.measure.freq_hz = 0.5;
            sample.meter.measure.phase = measure_phase * std::f32::consts::TAU;
            sample
        };
        let mut history = VecDeque::from([
            measure_hop(0.0, 0.875, 0.1, 3),
            measure_hop(0.1, 0.0, 0.2, 4),
            measure_hop(0.2, 0.25, 0.6, 4),
        ]);
        let circle = meter_circle(&history, 0.2).unwrap();
        assert!((circle.phase - 0.25).abs() < 1e-5);
        // The measure ratio flips 3 -> 4, yet the beat-folded salience and hand persist.
        assert_eq!(circle.earlier[84], 0.8);
        assert_eq!(circle.current[0], 0.8);
        assert_eq!(circle.current[24], 0.8);
        let marks = circle.measure.as_ref().unwrap();
        assert_eq!((marks.beats, marks.current), (4, 2));
        // The hand advances from the latest hop at the beat rate (hop() uses 3.7 Hz).
        let ahead = meter_circle(&history, 0.25).unwrap();
        assert!((ahead.phase - 0.435).abs() < 1e-4, "{}", ahead.phase);
        // An unsupported measure keeps the beat clock and drops only the marks.
        history.back_mut().unwrap().meter.measure.confidence = 0.079;
        let unmeasured = meter_circle(&history, 0.2).unwrap();
        assert!(unmeasured.measure.is_none());
        assert_eq!(unmeasured.current[24], 0.8);
        history.back_mut().unwrap().meter.measure.confidence = 1.0;
        history.back_mut().unwrap().meter.measure_ratio = 0;
        assert!(meter_circle(&history, 0.2).unwrap().measure.is_none());
        // A beat held after it was shown keeps the clock, marked as held.
        assert!(!meter_circle(&history, 0.2).unwrap().held);
        history.back_mut().unwrap().meter.beat.confidence = 0.29;
        let held = meter_circle(&history, 0.2).unwrap();
        assert!(held.held);
        assert_eq!(held.current[24], 0.8);
        // A lost beat draws no clock.
        history.back_mut().unwrap().meter.beat.confidence = 0.079;
        assert!(meter_circle(&history, 0.2).is_none());
        // Hops outside the retained window are ignored, also for a shown beat.
        history.back_mut().unwrap().meter.beat.confidence = 0.29;
        assert!(meter_circle(&history, -32.0).is_none());
        assert!(meter_circle(&history, 31.0).is_none());
    }

    #[test]
    fn meter_reacquisition_and_extrapolated_wrap_do_not_reuse_current_salience() {
        let mut history = VecDeque::from([
            hop(0.0, 0.5, 1.0, 1.0),
            hop(0.1, 0.75, 1.0, 0.0),
            hop(0.2, 0.875, 0.5, 1.0),
        ]);
        let reacquired = meter_circle(&history, 0.2).unwrap();
        assert_eq!(reacquired.current[48], 0.0);
        assert_eq!(reacquired.current[84], 0.5);
        let wrapped = meter_circle(&history, 0.3).unwrap();
        assert!(wrapped.current.iter().all(|&v| v == 0.0));
        assert_eq!(wrapped.earlier[84], 0.5);
        history.back_mut().unwrap().meter.beat.phase = f32::NAN;
        assert!(meter_circle(&history, 0.2).is_none());
    }

    #[test]
    fn support_octaves_use_the_root_grid_origin_and_resultant_is_bounded() {
        let space = crate::core::log2space::Log2Space::new(55.0, 1760.0, 24);
        let kernel =
            crate::core::harmonicity_kernel::HarmonicityKernel::new(&space, Default::default());
        let geometry = crate::core::harmonic_support::Geometry::new(&space, &kernel);
        let mut support = crate::core::harmonic_support::Snapshot::new(geometry);
        support.p[0] = 2.0;
        support.p[24] = 3.0;
        let folded = folded_support(&support);
        let bin = (f64::from(support.geometry.root_start_log2).rem_euclid(1.0) * OCTAVE_BINS as f64)
            .round() as usize
            % OCTAVE_BINS;
        assert_eq!(folded[bin], 5.0);
        assert_eq!(folded.iter().filter(|&&p| p > 0.0).count(), 1);
        let mean = circular_mean(&folded).unwrap();
        assert!((mean.length() - 1.0).abs() < 1e-6);
        assert!((mean - circle_direction(bin as f32 / OCTAVE_BINS as f32)).length() < 1e-6);
        assert!(circular_mean(&[1.0; OCTAVE_BINS]).unwrap().length() < 1e-6);
        assert!(circular_mean(&[0.0; OCTAVE_BINS]).is_none());
        let folded = fold_octaves([(8.25, 1.0), (9.25, 2.0), (-0.75, 3.0)].into_iter());
        assert_eq!(folded[24], 6.0);
    }

    #[test]
    fn harmonic_marks_are_the_unique_octave_folds_of_harmonics_one_through_eight() {
        let root = 0.83;
        let marks = harmonic_marks(root);
        for harmonic in 1..=8 {
            let phase = (root + (harmonic as f32).log2()).rem_euclid(1.0);
            assert!(marks.iter().any(|&m| (m - phase).abs() < 1e-6));
        }
        assert!((marks[0] - root).abs() < 1e-6);
        assert!((harmonic_marks(0.0)[1] - 3.0_f32.log2().fract()).abs() < 1e-6);
        assert_eq!(circle_direction(0.0), egui::vec2(0.0, -1.0));
        assert!((circle_direction(0.25) - egui::vec2(1.0, 0.0)).length() < 1e-6);
    }

    #[test]
    fn harmony_trail_is_frame_driven_bounded_and_keeps_missing_support_gaps() {
        let mut frame = crate::viewdata::UiFrame::default();
        let space = crate::core::log2space::Log2Space::new(55.0, 1760.0, 24);
        let kernel =
            crate::core::harmonicity_kernel::HarmonicityKernel::new(&space, Default::default());
        let mut support = crate::core::harmonic_support::Snapshot::new(
            crate::core::harmonic_support::Geometry::new(&space, &kernel),
        );
        support.p[0] = 1.0;
        frame.landscape.harmonic.support = Some(std::sync::Arc::new(support));
        let mut history = VecDeque::new();
        observe_harmony(&mut history, &frame);
        frame.meta.time_sec = 1.0;
        observe_harmony(&mut history, &frame);
        frame.landscape.harmonic.support = None;
        frame.meta.time_sec = 2.0;
        observe_harmony(&mut history, &frame);
        assert!(history[0].1.is_some());
        assert_eq!(history[2].1, None);
        observe_harmony(&mut history, &frame);
        assert_eq!(history.len(), 3);
        frame.meta.time_sec = 6.0;
        observe_harmony(&mut history, &frame);
        assert_eq!(history.front().unwrap().0, 1.0);
        frame.meta.time_sec = 0.0;
        observe_harmony(&mut history, &frame);
        assert_eq!(history.len(), 1);
    }

    #[test]
    fn unsupported_circles_show_explicit_missing_labels() {
        let frame = crate::viewdata::UiFrame::default();
        let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
            draw_meter_circle(ui, &VecDeque::new(), 0.0, 108.0);
            draw_harmony_circle(ui, &frame.landscape, &VecDeque::new(), 108.0);
        });
        output.textures_delta.clear();
        for label in ["beat lost", "no support data"] {
            assert!(output.shapes.iter().any(|shape| matches!(&shape.shape,
                egui::epaint::Shape::Text(text) if text.galley.text() == label)));
        }
    }

    #[test]
    fn playhead_advances_from_the_latest_hop_and_wraps_into_the_beat() {
        // hop() uses a 3.7 Hz beat; 0.1 s later the phase has moved by 0.37 beats.
        let history = VecDeque::from([hop(1.0, 0.75, 0.0, 1.0), hop(2.0, 0.5, 0.0, 1.0)]);
        let ahead = strobe_playhead(&history, 2.1).unwrap();
        assert!((ahead - 0.87).abs() < 1e-4, "{ahead}");
        let wrapped = strobe_playhead(&history, 2.2).unwrap();
        assert!((wrapped - 0.24).abs() < 1e-4, "{wrapped}");
        // Only hops at or before the display time are used.
        let earlier = strobe_playhead(&history, 1.1).unwrap();
        assert!((earlier - 0.12).abs() < 1e-4, "{earlier}");
        assert_eq!(strobe_playhead(&history, 0.5), None);
        let lost = VecDeque::from([hop(2.0, 0.5, 0.0, 0.0)]);
        assert_eq!(strobe_playhead(&lost, 2.1), None);
    }

    #[test]
    fn observed_phase_folds_at_wrap_and_exact_beat_boundary() {
        let history = VecDeque::from([
            hop(0.0, -0.125, 0.2, 1.0),
            hop(0.1, 0.0, 0.9, 1.0),
            hop(0.2, 0.25, 0.5, 1.0),
            hop(0.3, 0.875, 0.7, 1.0),
            hop(0.4, 0.0, 0.8, 1.0),
        ]);
        let rows = strobe_rows(&history, 0.4, 10);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].salience[84], Some(0.2));
        assert_eq!(rows[1].salience[0], Some(0.9));
        assert_eq!(rows[1].salience[24], Some(0.5));
        assert_eq!(rows[1].salience[84], Some(0.7));
        assert_eq!(rows[2].salience[0], Some(0.8));
        // Frequency is deliberately inconsistent with the observed phases.
        assert_eq!(rows[2].start_sec, 0.4);
    }

    #[test]
    fn unsupported_span_never_invents_beats_or_phase_bins() {
        let mut history = VecDeque::from([
            hop(0.0, 0.75, 0.4, 1.0),
            hop(0.1, 0.0, 1.0, 0.0),
            hop(2.0, 0.9, 1.0, 0.0),
            hop(4.0, 0.0, 1.0, 0.0),
            hop(4.1, 0.25, 0.8, 1.0),
        ]);
        history[1].meter.subdivision_ratio = 3;
        history[1].meter.subdivision.confidence = 1.0;
        let rows = strobe_rows(&history, 4.1, 10);
        assert_eq!(rows.len(), 3);
        assert!(rows[1].unknown);
        assert!(rows[1].salience.iter().all(Option::is_none));
        assert_eq!(rows[1].subdivision_ratio, None);
        assert_eq!(rows[2].salience[24], Some(0.8));
        assert_eq!(rows[2].salience[0], None);
        history[4].meter.beat.phase = f32::NAN;
        assert!(strobe_rows(&history, 4.1, 10).back().unwrap().unknown);
    }

    #[test]
    fn strobe_retains_visible_rows_within_thirty_seconds_and_hides_future() {
        let history = VecDeque::from([
            hop(0.0, 0.75, 1.0, 1.0),
            hop(1.0, 0.0, 0.5, 1.0),
            hop(30.0, 0.75, 0.4, 1.0),
            hop(30.1, 0.0, 0.7, 1.0),
            hop(30.2, 0.0, 0.8, 1.0),
            hop(30.3, 0.75, 0.9, 1.0),
            hop(30.4, 0.0, 1.0, 1.0),
        ]);
        let rows = strobe_rows(&history, 30.2, 10);
        assert_eq!(rows.front().unwrap().start_sec, 1.0);
        assert_eq!(rows.back().unwrap().salience[0], Some(0.8));
        assert_eq!(rows.back().unwrap().salience[72], None);
        assert_eq!(strobe_rows(&history, 30.4, 2).len(), 2);
    }

    #[test]
    fn subdivision_marks_require_supported_beat_and_ratio() {
        // The beat of a single hop: nothing was shown before it.
        let subdivision = |sample: &ListenerRhythmHop| {
            supported_subdivision(&sample.meter, BeatDisplay::None.next(sample.meter.beat))
        };
        let mut sample = hop(0.0, 0.0, 0.5, 1.0);
        sample.meter.subdivision_ratio = 3;
        assert_eq!(subdivision(&sample), None);
        sample.meter.subdivision.confidence = 0.079;
        assert_eq!(subdivision(&sample), None);
        sample.meter.subdivision.confidence = 0.4;
        assert_eq!(subdivision(&sample), Some(3));
        sample.meter.beat.confidence = 0.0;
        assert_eq!(subdivision(&sample), None);
        // Below the display floor the marks need a beat that was already shown.
        sample.meter.beat.confidence = 0.2;
        assert_eq!(subdivision(&sample), None);
        assert_eq!(
            supported_subdivision(&sample.meter, BeatDisplay::Held),
            Some(3)
        );
        sample.meter.beat.confidence = 1.0;
        sample.meter.subdivision_ratio = 0;
        assert_eq!(subdivision(&sample), None);
    }

    fn display_states(confidences: &[f32]) -> Vec<BeatDisplay> {
        let history: VecDeque<_> = confidences
            .iter()
            .enumerate()
            .map(|(i, &confidence)| hop(i as f64 * 0.1, 0.0, 0.5, confidence))
            .collect();
        beat_display_hops(&history)
            .map(|(_, state)| state)
            .collect()
    }

    #[test]
    fn a_shown_beat_is_held_between_the_two_display_floors() {
        use BeatDisplay::{Held, Supported};
        let none = BeatDisplay::None;
        // Never held without having been supported first.
        assert_eq!(display_states(&[0.29, 0.2, 0.08]), [none; 3]);
        // Shown from the upper floor, held down to the lower one, then lost; a
        // lost beat needs the upper floor again.
        assert_eq!(
            display_states(&[
                0.29,
                BEAT_DISPLAY_CONFIDENCE_MIN,
                0.29,
                METER_DISPLAY_CONFIDENCE_MIN,
                0.079,
                0.29,
                0.3,
                0.2,
                0.9,
            ]),
            [
                none, Supported, Held, Held, none, none, Supported, Held, Supported
            ]
        );
    }

    #[test]
    fn an_unknown_hop_ends_the_hold() {
        use BeatDisplay::{Held, Supported};
        let none = BeatDisplay::None;
        let states = |history: &VecDeque<ListenerRhythmHop>| -> Vec<BeatDisplay> {
            beat_display_hops(history).map(|(_, state)| state).collect()
        };
        let mut history = VecDeque::from([
            hop(0.0, 0.0, 0.5, 1.0),
            hop(0.1, 0.25, 0.5, 0.2),
            hop(0.2, 0.5, 0.5, 0.2),
            hop(0.3, 0.75, 0.5, 0.2),
        ]);
        assert_eq!(states(&history), [Supported, Held, Held, Held]);
        // A hop whose beat band cannot be read, whatever confidence it reports.
        for unknown in [
            |sample: &mut ListenerRhythmHop| sample.meter.beat.phase = f32::NAN,
            |sample: &mut ListenerRhythmHop| sample.meter.beat.freq_hz = f32::NAN,
            |sample: &mut ListenerRhythmHop| sample.meter.beat.freq_hz = 0.0,
            |sample: &mut ListenerRhythmHop| sample.meter.beat.confidence = f32::NAN,
        ] {
            let mut broken = history.clone();
            unknown(&mut broken[2]);
            assert_eq!(states(&broken), [Supported, Held, none, none]);
            broken[2].meter.beat.confidence = 1.0;
            unknown(&mut broken[2]);
            assert_eq!(states(&broken), [Supported, Held, none, none]);
        }
        // The hops before the retained history are unknown as well.
        history.pop_front();
        assert_eq!(states(&history), [none; 3]);
    }

    #[test]
    fn the_readout_state_follows_the_history_and_the_current_beat() {
        let band = |confidence| hop(0.0, 0.0, 0.0, confidence).meter.beat;
        let shown = VecDeque::from([hop(0.0, 0.0, 0.5, 1.0), hop(0.1, 0.25, 0.5, 0.2)]);
        assert_eq!(current_beat_display(&shown, band(0.2)), BeatDisplay::Held);
        assert_eq!(
            current_beat_display(&shown, band(0.3)),
            BeatDisplay::Supported
        );
        assert_eq!(current_beat_display(&shown, band(0.079)), BeatDisplay::None);
        // Without a shown beat in the history only the upper floor shows one.
        let unshown = VecDeque::from([hop(0.0, 0.0, 0.5, 0.2)]);
        assert_eq!(current_beat_display(&unshown, band(0.2)), BeatDisplay::None);
        assert_eq!(
            current_beat_display(&VecDeque::new(), band(0.2)),
            BeatDisplay::None
        );
        assert_eq!(
            current_beat_display(&VecDeque::new(), band(0.3)),
            BeatDisplay::Supported
        );
    }

    #[test]
    fn a_held_beat_keeps_its_strobe_rows_and_playhead_and_marks_them_held() {
        let mut history = VecDeque::from([
            hop(0.0, 0.5, 0.4, 1.0),
            hop(0.1, 0.75, 0.6, 0.2),
            hop(0.2, 0.0, 0.7, 0.2),
            hop(0.3, 0.75, 0.8, 1.0),
            hop(0.4, 0.0, 0.9, 1.0),
            hop(0.5, 0.25, 1.0, 0.079),
            hop(0.6, 0.5, 1.0, 0.2),
        ]);
        for sample in &mut history {
            sample.meter.subdivision_ratio = 2;
            sample.meter.subdivision.confidence = 1.0;
        }
        let rows = strobe_rows(&history, 0.6, 10);
        // One row per observed beat; the hold neither splits nor hides a row.
        assert_eq!(rows.len(), 4);
        assert!(rows.iter().take(3).all(|row| !row.unknown));
        assert_eq!(
            rows.iter().map(|row| row.held).collect::<Vec<_>>(),
            [true, true, false, false]
        );
        assert_eq!(rows[0].salience[72], Some(0.6));
        assert_eq!(rows[1].salience[0], Some(0.7));
        assert_eq!(rows[1].subdivision_ratio, Some(2));
        // The lost span stays unknown: 0.2 after a lost beat is not held.
        assert!(rows[3].unknown);
        assert!(rows[3].salience.iter().all(Option::is_none));
        assert_eq!(strobe_playhead(&history, 0.6), None);
        // The playhead runs on through the hold (hop() uses a 3.7 Hz beat).
        let ahead = strobe_playhead(&history, 0.25).unwrap();
        assert!((ahead - 0.185).abs() < 1e-4, "{ahead}");
    }

    #[test]
    fn a_beat_no_surer_than_chance_makes_unknown_rows() {
        let history = VecDeque::from([
            hop(0.0, 0.5, 1.0, 0.29),
            hop(0.1, 0.75, 1.0, BEAT_DISPLAY_CONFIDENCE_MIN),
        ]);
        let rows = strobe_rows(&history, 0.1, 10);
        assert_eq!(rows.len(), 2);
        assert!(rows[0].unknown);
        assert!(rows[0].salience.iter().all(Option::is_none));
        assert!(!rows[1].unknown);
    }

    #[test]
    fn a_held_beat_is_drawn_dim_and_named_on_the_clock() {
        let history = VecDeque::from([hop(0.0, 0.25, 1.0, 1.0), hop(0.1, 0.5, 1.0, 0.2)]);
        let draw = |window_end: f64| {
            let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
                draw_meter_circle(ui, &history, window_end, 108.0);
                beat_strobe_plot(ui, &history, 128.0, window_end);
                rhythm_slow_plots(ui, &history, window_end);
            });
            output.textures_delta.clear();
            output.shapes
        };
        let has_text = |shapes: &[egui::epaint::ClippedShape], label: &str| {
            shapes.iter().any(|shape| {
                matches!(&shape.shape,
                egui::epaint::Shape::Text(text) if text.galley.text() == label)
            })
        };
        let has_fill = |shapes: &[egui::epaint::ClippedShape], color: Color32| {
            shapes.iter().any(|shape| {
                matches!(&shape.shape,
                egui::epaint::Shape::Rect(rect) if rect.fill == color)
            })
        };
        // The strobe cell of a full salience, as the strobe computes it.
        let cell = Color32::from_rgb(80, 180, 255).gamma_multiply(0.12 + 0.88 * 1.0_f32);
        let supported = draw(0.0);
        assert!(!has_text(&supported, "beat held"));
        assert!(has_fill(&supported, cell));
        assert!(!has_fill(
            &supported,
            cell.gamma_multiply(HELD_BEAT_OPACITY)
        ));
        let held = draw(0.1);
        assert!(has_text(&held, "beat held"));
        assert!(has_fill(&held, cell.gamma_multiply(HELD_BEAT_OPACITY)));
        assert!(!has_fill(&held, cell));
    }

    #[test]
    fn strobe_labels_use_ratios_without_musical_counts() {
        let mut sample = hop(0.0, 0.5, 1.0, 1.0);
        sample.meter.subdivision_ratio = 3;
        sample.meter.subdivision.confidence = 1.0;
        let history = VecDeque::from([sample]);
        let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
            beat_strobe_plot(ui, &history, 128.0, 0.0);
        });
        output.textures_delta.clear();
        for label in ["0", "⅓", "⅔"] {
            assert!(output.shapes.iter().any(|shape| matches!(&shape.shape,
                egui::epaint::Shape::Text(text) if text.galley.text() == label)));
        }
    }

    #[test]
    fn unsupported_strobe_row_is_painted_gray() {
        let history = VecDeque::from([hop(0.0, 0.5, 1.0, 1.0), hop(0.1, 0.0, 1.0, 0.0)]);
        let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
            beat_strobe_plot(ui, &history, 128.0, 0.1);
            rhythm_slow_plots(ui, &history, 0.1);
        });
        output.textures_delta.clear();
        assert!(output.shapes.iter().any(|shape| matches!(
            &shape.shape,
            egui::epaint::Shape::Rect(rect) if rect.fill == Color32::from_gray(70)
        )));
    }
}
