//! Display projection shared by native acquisition and the GUI-free Web Worker.
use super::{UiFrame, VoiceStateInfo};
use conchordal_web_ui::frame as wire;

pub(crate) fn diagnostics(frame: &UiFrame) -> Vec<wire::Diagnostic> {
    frame.observation.diagnostics()
}

pub(crate) fn support_scans(voice: &VoiceStateInfo, bins: usize) -> Option<[Vec<f64>; 3]> {
    let reference = voice.support.as_ref()?;
    let mut scans = std::array::from_fn(|_| vec![0.; bins]);
    if let Some(template) = &voice.support_template {
        for i in 0..bins {
            for (scan, value) in scans
                .iter_mut()
                .zip(reference.template_features(i, template))
            {
                scan[i] = value;
            }
        }
    } else {
        reference.single_partial_scan(voice.support_single_density, &mut scans);
    }
    Some(scans)
}

impl crate::viewdata::UiFrame {
    pub fn web_snapshot(&self) -> wire::UiFrame {
        let space = |s: &crate::core::log2space::Log2Space| wire::Space {
            centers_hz: s.centers_hz.clone(),
            centers_log2: s.centers_log2.clone(),
            step_log2: s.step(),
        };
        let l = &self.landscape;
        let a = &l.acoustic;
        let k = a.consonance_kernel;
        wire::UiFrame {
            wave: self.wave.clone(),
            listener: self.listener,
            listener_rhythm: self.listener_rhythm.clone(),
            prediction: self.prediction.clone(),
            diagnostics: diagnostics(self),
            landscape: wire::Landscape {
                harmonic: wire::HarmonicExtensions {
                    support: l.harmonic.support.as_ref().map(|s| {
                        std::sync::Arc::new(wire::Snapshot {
                            geometry: wire::Geometry {
                                root_start_log2: s.geometry.root_start_log2,
                                space: space(&s.geometry.space),
                            },
                            p: s.p.clone(),
                            mass: s.mass,
                            focus: s.focus,
                            conflict: s.conflict,
                            end_sample: s.end_sample,
                        })
                    }),
                },
                acoustic: wire::AcousticField {
                    space: space(&a.space),
                    subjective_intensity: a.subjective_intensity.clone(),
                    consonance_field_score: a.consonance_field_score.clone(),
                    consonance_field_level: a.consonance_field_level.clone(),
                    harmonicity01: a.harmonicity01.clone(),
                    roughness01: a.roughness01.clone(),
                    consonance_kernel: wire::ConsonanceKernel {
                        a: k.a,
                        b: k.b,
                        c: k.c,
                        d: k.d,
                    },
                },
            },
            voices: self
                .voices
                .iter()
                .map(|v| wire::VoiceStateInfo {
                    id: v.id,
                    freq_hz: v.freq_hz,
                    target_freq: v.target_freq,
                    integration_window: v.integration_window,
                    consonance: v.consonance,
                    support_template: v.support_template.clone(),
                    support_scans: support_scans(v, a.space.n_bins()),
                })
                .collect(),
            habitat: self.habitat.clone(),
            meta: wire::SimulationMeta {
                script: self.meta.script.as_ref().map(|s| wire::ScriptStatus {
                    evaluated_through: s.evaluated_through,
                    done: s.done,
                    stopped: s.stopped,
                    error: s.error.clone(),
                    error_position: wire::PositionLabel(format!("{:?}", s.error_position)),
                    warnings: s
                        .warnings
                        .iter()
                        .map(|w| wire::ScriptWarning {
                            position: wire::PositionLabel(format!("{:?}", w.position)),
                            message: w.message.clone(),
                            count: w.count,
                        })
                        .collect(),
                }),
                time_sec: self.meta.time_sec,
                end: self.meta.end,
                population_count: self.meta.population_count,
                slow_hops: self.meta.slow_hops,
                hop_budget_ms: self.meta.hop_budget_ms,
                hop_ms: self.meta.hop_ms,
                hop_peak_ms: self.meta.hop_peak_ms,
                voice_count: self.meta.voice_count,
                event_queue_len: self.meta.event_queue_len,
                estimator_freezes: self.meta.estimator_freezes,
                estimator_last_frozen_issue: self.meta.estimator_last_frozen_issue,
                audio_xruns: self.meta.audio_xruns,
                audio_rebuilds: self.meta.audio_rebuilds,
                audio_recovering: self.meta.audio_recovering,
                peak_level: self.meta.peak_level,
                scenario_name: self.meta.scenario_name.clone(),
                scene_name: self.meta.scene_name.clone(),
                playback_state: self.meta.playback_state,
                channel_peak: self.meta.channel_peak,
                window_peak: self.meta.window_peak,
                kuramoto_order_r: self.meta.kuramoto_order_r,
                kuramoto_active_count: self.meta.kuramoto_active_count,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wire_snapshot_preserves_identity_unknowns_scans_and_hop_batch() {
        let mut source = crate::viewdata::UiFrame::default();
        source.listener.generated_frame_id = (1_u64 << 53) + 19;
        source.prediction.pred_tau_tick = Some(u64::MAX - 3);
        source.meta.scene_name = Some("雨 / canopy".into());
        source.meta.hop_budget_ms = 10.666_667;
        source.meta.hop_ms = 4.25;
        source.meta.hop_peak_ms = 6.5;
        source.listener_rhythm.push(wire::ListenerRhythmHop {
            time_sec: 1.25,
            ..Default::default()
        });
        source.habitat = crate::viewdata::HabitatFrame {
            consonance_field_level_eff: vec![0.25; source.landscape.acoustic.space.n_bins()],
            groups: vec![crate::viewdata::HabitatGroup {
                namespace: 1,
                id: 3,
                color: 7,
                source_line: Some(18),
                kind: "Population".into(),
                label: "group".into(),
            }],
            points: vec![crate::viewdata::HabitatPoint {
                group: 0,
                id: 3,
                inhabitant_id: 9,
                generation: 2,
                freq_hz: 440.0,
                target_freq_hz: 445.0,
                level: 0.5,
                weight: 0.75,
                sounding: true,
            }],
            fields: vec![crate::viewdata::HabitatField {
                group: 0,
                anchor: crate::viewdata::FieldAnchor::Canopy,
                first_bin: 4,
                values: vec![0.0, 0.5, 1.0],
            }],
            births_total: 9,
            deaths_total: 7,
        };
        let mut decoder = wire::Decoder::default();
        let mut encoder = wire::Encoder::default();
        let first = encoder.encode(source.web_snapshot()).unwrap();
        let header_len = u32::from_le_bytes(first[..4].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&first[4..4 + header_len]).unwrap();
        assert_eq!(header["version"], 5);
        let landscape = header["frame"]["landscape"].as_object().unwrap();
        let keys = [
            "space",
            "support",
            "subjective_intensity",
            "consonance_field_score",
            "consonance_field_level",
            "harmonicity01",
            "roughness01",
            "consonance_kernel",
        ];
        assert_eq!(landscape.len(), keys.len());
        assert!(keys.iter().all(|&key| landscape.contains_key(key)));
        decoder.decode(&first).unwrap();
        source.landscape.acoustic.roughness01[0] = 0.125;
        // The second packet omits the frequency axes; the decoder restores them.
        let decoded = decoder
            .decode(&encoder.encode(source.web_snapshot()).unwrap())
            .unwrap();
        assert_eq!(
            decoded.landscape.acoustic.space.centers_hz,
            source.landscape.acoustic.space.centers_hz
        );
        assert_eq!(
            decoded.listener.generated_frame_id,
            source.listener.generated_frame_id
        );
        assert_eq!(
            decoded.prediction.pred_tau_tick,
            source.prediction.pred_tau_tick
        );
        assert_eq!(decoded.meta.scene_name, source.meta.scene_name);
        assert_eq!(decoded.meta.hop_budget_ms, source.meta.hop_budget_ms);
        assert_eq!(decoded.meta.hop_ms, source.meta.hop_ms);
        assert_eq!(decoded.meta.hop_peak_ms, source.meta.hop_peak_ms);
        assert_eq!(decoded.listener.prediction.forecast, None);
        assert_eq!(decoded.listener_rhythm.len(), 1);
        assert_eq!(decoded.listener_rhythm[0].time_sec, 1.25);
        assert_eq!(
            decoded.landscape.acoustic.roughness01,
            source.landscape.acoustic.roughness01
        );
        // Habitat bands and the effective level travel in the binary part.
        let (h, d) = (&source.habitat, &decoded.habitat);
        assert_eq!(d.consonance_field_level_eff, h.consonance_field_level_eff);
        assert_eq!(d.fields[0].values, h.fields[0].values);
        assert_eq!(
            (d.fields[0].anchor, d.fields[0].first_bin),
            (h.fields[0].anchor, h.fields[0].first_bin)
        );
        assert_eq!(d.groups[0].label, h.groups[0].label);
        assert_eq!(d.groups[0].color, 7);
        assert_eq!(d.groups[0].source_line, Some(18));
        assert_eq!(d.groups[0].kind, "Population");
        assert_eq!(d.points[0].inhabitant_id, 9);
        assert_eq!(
            (
                d.points[0].generation,
                d.points[0].weight,
                d.points[0].sounding
            ),
            (2, 0.75, true)
        );
        assert_eq!((d.births_total, d.deaths_total), (9, 7));
    }
}
