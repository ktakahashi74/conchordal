use std::cmp::Ordering;
use std::collections::VecDeque;

use tracing::info;

#[cfg(test)]
use super::community::Community;
#[cfg(test)]
use crate::core::landscape::Landscape;
use crate::core::timebase::{Tick, Timebase};
use crate::scenario::{Action, Scenario, SceneMarker, TimedEvent};

#[derive(Debug, Clone)]
pub struct QueuedEvent {
    pub time: f64,
    tick: Tick,
    pub order: u64,
    pub actions: Vec<Action>,
}

#[derive(Debug)]
pub struct Conductor {
    #[cfg(feature = "research")]
    pub(crate) expression: Option<crate::scenario::expression::Expression>,
    #[cfg(feature = "native")]
    pub(crate) score: Option<crate::scripting::score::ScriptSession>,
    #[cfg(feature = "native")]
    pub(crate) current_scene: Option<String>,
    event_queue: VecDeque<QueuedEvent>,
    end: Option<f64>,
    #[cfg(feature = "native")]
    pub(crate) score_end_tick: Option<Tick>,
    scenes: Vec<SceneMarker>,
    timebase: Timebase,
    #[cfg(feature = "native")]
    next_marker: usize,
    dispatched_through: Option<Tick>,
}

impl Conductor {
    pub fn from_scenario(s: Scenario, timebase: Timebase) -> Self {
        let mut scenes = s.scene_markers;
        scenes.sort_by(|a, b| cmp_time_order(a.time, a.order, b.time, b.order));

        let mut events: Vec<QueuedEvent> = s
            .events
            .into_iter()
            .map(
                |TimedEvent {
                     time,
                     order,
                     actions,
                 }| QueuedEvent {
                    time,
                    tick: timebase.sec_to_tick(time),
                    order,
                    actions,
                },
            )
            .collect();

        events.sort_by(|a, b| cmp_time_order(a.time, a.order, b.time, b.order));

        let end = s.end.duration_sec();
        Self {
            #[cfg(feature = "research")]
            expression: s.research.expression,
            #[cfg(feature = "native")]
            score: None,
            #[cfg(feature = "native")]
            current_scene: None,
            event_queue: events.into(),
            end,
            #[cfg(feature = "native")]
            score_end_tick: s.score_end_sec.map(|sec| {
                let hop = timebase.hop as Tick;
                timebase.sec_to_tick(sec).div_ceil(hop).saturating_mul(hop)
            }),
            scenes,
            timebase,
            #[cfg(feature = "native")]
            next_marker: 0,
            dispatched_through: None,
        }
    }

    /// Apply any events scheduled up to and including current time.
    ///
    /// Note: spawn placement rules (e.g. minimum ERB distance between fundamentals) are enforced
    /// inside `Community` when handling spawn actions.
    #[cfg(test)]
    pub fn dispatch_until(
        &mut self,
        tick: Tick,
        landscape: &Landscape,
        community: &mut Community,
    ) -> bool {
        self.dispatch_actions(tick, |action| community.apply_action(action, landscape))
    }

    pub(crate) fn dispatch_actions(&mut self, tick: Tick, mut apply: impl FnMut(Action)) -> bool {
        let mut finish = false;
        // Audio thread: pop-then-restore avoids an `expect`, and logging one line per
        // action avoids joining descriptions into a temporary `String`.
        while let Some(ev) = self.event_queue.pop_front() {
            if ev.tick > tick {
                self.event_queue.push_front(ev);
                break;
            }

            let time = ev.time;
            for action in ev.actions {
                info!("[t={time:.3}] Event: {action}");
                if matches!(action, Action::Finish) {
                    finish = true;
                } else {
                    apply(action);
                }
            }
        }
        self.dispatched_through = Some(tick);
        finish
    }

    pub fn discard_pending(&mut self) {
        #[cfg(feature = "native")]
        if let Some(session) = &self.score {
            session.stream.close("stopped");
        }
        self.event_queue.clear();
        self.scenes.retain(|scene| {
            self.dispatched_through
                .is_some_and(|tick| self.timebase.sec_to_tick(scene.time) <= tick)
        });
    }

    pub fn end(&self) -> Option<f64> {
        self.end
    }

    pub fn pending_events(&self) -> usize {
        #[cfg(feature = "native")]
        if let Some(session) = &self.score {
            return session.stream.state.lock().unwrap().ring.len();
        }
        self.event_queue.len()
    }

    #[cfg(feature = "native")]
    pub(crate) fn take_dispatched_markers(&mut self) -> &[SceneMarker] {
        let start = self.next_marker;
        if let Some(tick) = self.dispatched_through {
            while self
                .scenes
                .get(self.next_marker)
                .is_some_and(|s| self.timebase.sec_to_tick(s.time) <= tick)
            {
                self.next_marker += 1;
            }
        }
        &self.scenes[start..self.next_marker]
    }

    pub fn current_scene_name(&self, tick: Tick) -> Option<String> {
        #[cfg(feature = "native")]
        if self.score.is_some() {
            return self.current_scene.clone();
        }
        let end = self
            .scenes
            .partition_point(|s| self.timebase.sec_to_tick(s.time) <= tick);
        self.scenes[..end].last().map(|s| s.name.clone())
    }
}

#[inline]
fn cmp_time_order(a_time: f64, a_order: u64, b_time: f64, b_order: u64) -> Ordering {
    a_time
        .partial_cmp(&b_time)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a_order.cmp(&b_order))
}
