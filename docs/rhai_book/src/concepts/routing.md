# Routing and the Listener Twin

## Two buses

Every Voice, Flora, and Rain contributes to two independent mono buses:

- **presentation bus** (`presentation_bus`) → audio output, offline WAV render,
  and UI metering (what the audience hears).
- **habitat bus** (`habitat_bus`) → auditory analysis → Landscape and shared
  meter (what the ecology responds to).

By default every inhabitant feeds both buses. Use `send()` to route to only one
bus, or combine both explicitly with `|`:

```rhai
// Reference anchor: sensed by the ecology, absent from the presented sound.
let anchor = harmonic().send(habitat_bus);

// Presented decor that does not influence the ecology.
let decor = sine().send(presentation_bus);

// Explicitly both (the default).
let normal = harmonic().send(habitat_bus | presentation_bus);

place(anchor, at(110.0));
place(decor, at(880.0));
place(normal, consonance(110.0).peak().count(3));
wait(4.0);
```

Feeding both buses is the default because it implements **Direct Cognitive
Coupling**: what the listener hears and what the ecology perceives are the same
physical event. Splitting the buses is a deliberate compositional gesture —
`send(habitat_bus)` casts unseen terrain, while `send(presentation_bus)` adds
audible material outside the habitat.

At placement, `spacing` checks the pitches already reserved in the same batch
and the base pitches of existing Voices routed to `habitat_bus`.
The optional spacing rules `avoid_neighbors` and `respawn_spacing` read the
base pitches of living Voices routed to `habitat_bus`, even during silence.
They exclude presentation-only Voices. The listener can still hear the
presentation bus and can influence exploration if DCC feedback is enabled.

## The Listener Twin

Conchordal maintains a **ListenerTwin**: a listener-side model that observes
only the *presented* sound. It never reads `habitat_bus`, so hidden terrain
anchors cannot manufacture artificial listener tension. Its `listener_state`
report records four perceptual levels:

- `stability_level` — how consonant and settled the presented sound is now.
- `nearby_improvement_level` — how much more stable a nearby reachable state
  would be.
- `static_pull_level` — `(1 - stability_level) * nearby_improvement_level`:
  unstable now, with a more stable state within reach.
- `attention_level` — onset and spectral-flux salience of the presented audio.

It also reports the listener-side meter estimate (`beat_hz`, `beat_phase`,
`beat_confidence`, `subdivision_ratio`, `subdivision_confidence`,
`measure_hz`, `measure_ratio`, `measure_confidence`) together with explicit
analysis-lag frame counters.

There is no Rhai verb for the ListenerTwin — it is observed in the GUI and in
JSONL reports rather than scripted directly.

## DCC: coupling the twin back

Optional weak feedback from the ListenerTwin back into generation (**DCC**) is
configured in `config.toml` (or via `--config`), not in Rhai:

```toml
[dcc]
# Listener pressure is report/UI-only by default.
# coupling_strength = 0.0
# max_temperature_bonus = 0.10
```

- `coupling_strength` (`0.0`–`1.0`, default `0.0`): at `0.0`, the twin is
  strictly observational. Above `0.0`, it applies
  `tension_pressure = static_pull_level * coupling_strength` as a transient
  pitch-exploration temperature bonus only — never prescribing target pitches
  or altering rhythm timing.
- `max_temperature_bonus` (default `0.10`): ceiling on that transient bonus.

Raise `coupling_strength` gradually only after checking that the reported
`listener_state` matches what you hear; `dcc_pressure` report records show both
the pressure and the applied bonus.
