# Timeline and Structure

A scenario does not schedule individual audio samples. It moves a script
cursor, places inhabitants at that cursor, and states when they are updated or
released.

## `place`, `wait`, and `flush`

`place()` creates a `Population`, `Flora`, or `Rain` immediately at the current
cursor and returns its live handle. `wait(seconds)` emits pending live updates
and advances the cursor. `flush()` emits pending live updates without advancing
time. A valuation change such as `set_harmonicity_preference(0)` affects a
placement that follows it, even at the same cursor time. A placement earlier
in the script at that time uses the previous valuation.

```rhai
let spec = harmonic()
    .amp(0.04)
    .brightness(0.35)
    .sustain();

let population = place(spec, consonance(220.0).count(3));
population.amp(0.025); // Live update at the current script time.
flush();               // Emit it without moving time.
wait(2.0);             // Advance two seconds.
release(population);
```

## `release`, `section`, and `play`

`release(handle)` closes a `Population`, `Flora`, or `Rain` and starts its
release envelope or fade; passing an array — `release([a, b])` — closes every
handle in order.

`section(name, callback)` and `play(callback, ...)` open scopes that
automatically emit pending updates and release every inhabitant placed inside
them when the callback returns. Use `section()` for named form (emitted as
`scene_marker` in reports) and `play()` for reusable parameterized gestures.

```rhai
let gesture = |root_hz, duration_sec| {
    place(
        harmonic().amp(0.035).sustain(),
        consonance(root_hz).peak().count(3)
    );
    wait(duration_sec);
};

section("two gestures", || {
    play(gesture, 110.0, 2.0);
    play(gesture, 165.0, 2.0);
});
```

## Stepped parameter ramps

`ramp(from, to, over)` creates a stepped curve from `from` to `to` over `over`
seconds (linear and `1.0`-second steps by default; chain `.exp()`, `.linear()`,
or `.step(seconds)`). Pass it to a live numeric method on a placed
`Population`, `Flora`, or `Rain`. A Population's `glide()` time and counts such
as `unison()` take plain numbers only:

```rhai
let field = place(
    flora().amp(0.03).fade(4.0),
    random(110.0, 880.0)
);
let shower = place(
    rain().amp(0.015).rate(0.5).fade(2.0),
    consonance(150.0, 2000.0)
);
shower.rate(ramp(0.5, 4.0, 8.0).exp());
field.amp(ramp(0.03, 0.05, 8.0).step(2.0));
wait(8.0);
release([field, shower]);
wait(2.0);
```

Steps materialize as `wait()` advances in both finite and `endless()` scores. A
later numeric update on the same parameter, `release()`, or scope exit cancels
remaining steps. Even inside `parallel()`, a later update preserves all
earlier steps of an outer ramp. The last interval shortens as needed to
reach the endpoint at exactly `over` seconds. A 0.25-second ramp with the
default step reaches the target in one update at 0.25 seconds.

## Parallel timelines

`parallel([callbacks])` forks independent cursors from the current time and
advances the main cursor to the end of the longest branch. Each branch is also
a scope that releases its own placements when it finishes.
For a handle shared by branches, edits take effect in time order. A release
at 0.30 s leaves an update at 0.10 s intact in either branch order. Edits
after the first release are discarded.

```rhai
section("overlap", || {
    parallel([
        || {
            place(sine().amp(0.05).sustain(), at(220.0));
            wait(3.0);
        },
        || {
            wait(1.0);
            place(harmonic().amp(0.03).sustain(), at(330.0));
            wait(1.0);
        }
    ]);
});
```

## Scene settings vs timed changes

Global functions follow a simple naming split:

`listener_profile()`, `remember_pitch_set()`, the three support preferences, and the harmonic-relation controls and observation declarations require a `--features research` build.

- **Scene-wide initial settings** (bare names): `seed()`, `output_gain()`,
  `room()`, `meter_stability()`, `temporal_basin()`, `harmonic_rhythm()`,
  `listener_profile()`, `remember_pitch_set()`, `control_update_mode()`,
  `temporal_mode()`, and `scaffold_*()`. In finite scripts, the last
  declaration wins for the whole piece; in `endless()` scripts, declare them
  before the first advancing `wait()`.
- **Timed cursor events** (`set_*` and `follow_harmonic_*`):
  `set_roughness_aversion()`, `set_harmonicity_preference()`,
  `set_pitch_objective()`, `set_global_coupling()`,
  `set_support_focus_preference()`, `set_support_conflict_preference()`,
  `set_related_novelty_preference()`, `follow_harmonic_relations()`, and
  `follow_harmonic_continuation()`. These take effect at the current script
  cursor.

## Choosing a room and spatial sites

`room(mode)` or `room(mode, kind)` chooses the room acoustics for the whole
piece:

- `"off"` — dry mono.
- `"presentation"` (default at 48 kHz) — stereo room reflections for the
  audience while the habitat hears dry sound.
- `"both"` (finite 48 kHz pieces) — reflections are included in the habitat as
  well, so the ecology responds inside the reverberant space.

Available measured room models (`kind`): `"maes_howe"` (stone chamber, T30 ~0.5
s), `"st_andrews_lyddington"` (village church, ~1.3 s), `"r1_reactor_hall"`
(concrete hall, ~5 s), and `"york_minster"` (cathedral, ~7 s, default).

### Spatial coordinates (`site`)

In finite offline renders (`conchordal-render`), attach `.site(x, y)` (in
metres) to placements. The audience and shared habitat observer sit at `(0, 0)`
and unspecified placements default to `(0, 12)`. Direct sound attenuates as
`1 / distance` (1 m minimum), so moving sources changes both the direct-to-reverb
ratio in `"both"` mode and which inhabitants hear each other most strongly:

```rhai
room("both");
let moss = place(flora().respond_to_onsets(2), random(200, 1000).site(12, 0));
let line = place(sine().sustain(), at(500).site(-12, 0));
wait(4);
```

## Scene playback level

`output_gain(db)` applies a single scene-wide playback gain in dB (default `0`,
added to `[audio].output_gain_db`) immediately before the output limiter. It
affects speaker and WAV playback only — auditory analysis, the ecology, the
ListenerTwin, and reports always read pre-gain audio. Use each inhabitant's
`amp()` to change its ecological weight.

```rhai
output_gain(3.0);
play(|| {
    place(sine().amp(0.04).sustain(), at(220.0));
    wait(2.0);
});
```

## Open-ended performances (`endless`)

Call `endless()` once at top level before any placement or `wait()` to run an
open-ended performance. Even after the script returns, the Community keeps
sounding until you click **End** in the GUI, press Ctrl-C once (graceful
release), or hit `--duration <sec>` (required for `conchordal-render`,
`--compile-only`, `--report`, and `--profile`).

```rhai
endless();
loop {
    section("breath", || {
        let p = place(sine().sustain(), at(220));
        wait(4);
    });
    wait(2);
}
```

A script without `endless()` is read to its end before it sounds. A loop that
never ends there is reported as an error with its position; with `--duration`,
the part before that time plays and the loop is reported as a warning.

Four rules apply to `endless()` scripts:

1. Declare scene headers (`seed`, `output_gain`, `room`, `meter_stability`,
   `temporal_basin`, `harmonic_rhythm`, `listener_profile`, etc.) before the
   first advancing `wait()`.
2. Unbounded loops must advance score time with `wait()`, and repeated
   placements should be released explicitly or wrapped in `section()` /
   `play()`. A Population whose Voices have all died is kept until it is
   released.
3. `parallel()` is unavailable in `endless()` mode; `leave_self_out(true)` must
   be declared on a `PopulationSpec` before placement if that Population will
   use it.
4. Reserve optional long-horizon observers before the first `wait()` if later
   placements will use them: `observe_tonal_context()`,
   `observe_harmonic_relations(max_sources)`, or `observe_felt_beat()`
   (research).

An error in the script after the performance has started is printed as
`path:line:column: message` and shown in the GUI. The instrument plays on
without the script and exits with an error status when you end it.
`conchordal-render` stops at that point and fails, so an existing WAV stays as
it was. Ctrl-C during a render ends the piece early with its release fades; a
second Ctrl-C aborts the render and also keeps the existing WAV.

## Determinism and sandboxing

All scenarios run without filesystem imports, `eval`, `sleep`, or wall-clock
timestamps so every performance is determined purely by the script, config, and
seed. Standard Rhai `print` and `debug` remain available for script diagnostics.

Samples for this chapter: `samples/10_autumn_cycle.rhai` (`play()`) and
`samples/11_emergence_and_resolution.rhai` (one section shaped by live
updates). The pieces in `samples/demo/` use `room()` and `ramp()`.
