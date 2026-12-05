# Rain — Impacts and What They Strike

**Rain** is the event-rate and distribution inhabitant of Conchordal's shared
**Habitat** (see [Habitat and Inhabitants](inhabitants.md)). `rain()` builds a
`RainSpec` that generates short modal impacts as a Poisson stream across an
occupied frequency extent, paired with a small bank of resonant objects that
ring whenever an impact lands on them. Because separate inhabitants couple only
through radiated sound, same-sample impact strikes cannot pass between them;
struck objects therefore live inside `Rain` (set `objects(0)` when you want
drops alone). Rain is currently in the **Experimental** API tier and is an
authored texture rule rather than a model of auditory cognition.

```rhai
let field = place(
    harmonic().send(habitat_bus).amp(0.05).sustain().anchor(),
    at(146.83)
);

let shower = rain()
    .amp(0.03)
    .rate(45.0)
    .sway(1.0)
    .hit(0.08)
    .objects(4)
    .ring(1.5)
    .fade(2.0);

let r = place(shower, gap(150.0, 4000.0));
wait(8.0);
r.rate(ramp(45.0, 15.0, 4.0));
wait(4.0);
release([r, field]);
wait(2.0);
```

## Placement and impact stream

Place a `RainSpec` over a frequency extent with `random(lo, hi)` (log-uniform
impacts) or with `consonance()`, `dissonance()`, `edge()`, or `gap()` (impacts
drawn from the live field distribution rebuilt each hop; zero mass falls back
to log-uniform).

- `rate(impacts_per_second)` (`0..=2000`, default `40`) sets the mean Poisson
  impact rate; `0` pauses new impacts.
- `sway(octaves)` (`0..=4`, default `0`) modulates the rate with a unit-variance
  1/f drift across roughly 2.5 s to 100 s periods (`rate * 2^(depth * g)`).
- `impact_modes(pattern)` (default `modal_table("wine_glass")`) sets the impact
  material; `width(octaves)` (`0..=5`, default `0.05`) sets per-impact mode
  scatter.

## Field and meter coupling

- `ring(octaves)` (`0..=4`, default `0`) lengthens the decay of impacts landing
  on more consonant places within the extent by up to `2^octaves`.
- `follow_meter(focus)` (nonnegative, default `0`) reads the same shared
  habitat meter used by Voices and Flora and concentrates impact timing around
  its expected beat, subdivision, and measure phases without adding extra
  impacts.
- `leave_drops_out(true)` (initial-only, default `false`) subtracts the Rain's
  own impact PCM from the habitat field it reads while leaving its resonant
  objects in the field (`gap` still reads mixed occupancy).

## Resonant objects

- `objects(count)` (`0..=16`, default `3`), `hit(probability)` (`0..=1`,
  default `0.06`), `object_modes(pattern)` (default
  `modal_table("vibraphone_1")`), and `object_decay(seconds)` (`0.01..=30`,
  default `2.0`).
- Objects start on consonance peaks at least 1 ERB apart and drift up to one
  semitone toward higher consonance each time they are struck — unless held
  fixed with `anchor()`.
- `objects_follow_drops(true)` (initial-only, default `false`) lets an object
  that has rung completely silent retune to the centre of the next impact that
  strikes it (respecting the 1 ERB spacing between objects).

## Controls at a glance

| Method | Accepted values | Default | Live update |
|---|---|---|---|
| `amp` | `0.0..=1.0` output scale | `0.02` | Yes (accepts `Ramp`) |
| `rate` | `0..=2000` impacts/s | `40` | Yes (accepts `Ramp`) |
| `sway` | `0..=4` octaves | `0` | Yes (accepts `Ramp`) |
| `hit` | `0..=1` probability | `0.06` | Yes (accepts `Ramp`) |
| `width` | `0..=5` octaves | `0.05` | Yes (accepts `Ramp`) |
| `ring` | `0..=4` octaves | `0` | Yes (accepts `Ramp`) |
| `follow_meter` | nonnegative focus | `0` | Yes (accepts `Ramp`) |
| `fade` | `0..=60` seconds | `2.0` | Initial only |
| `objects` | `0..=16` count | `3` | Initial only |
| `object_modes` | `ModePattern` | `modal_table("vibraphone_1")` | Initial only |
| `impact_modes` | `ModePattern` | `modal_table("wine_glass")` | Initial only |
| `object_decay` | `0.01..=30` seconds | `2.0` | Initial only |
| `anchor` | hold object pitches | off | Initial only |
| `leave_drops_out` | `true` / `false` | `false` | Initial only |
| `objects_follow_drops` | `true` / `false` | `false` | Initial only |
| `send` | `Bus` or `BusSet` | Both buses | Initial only |

See `samples/18_rain_on_glass.rhai` and `samples/demo/` for full scenes
featuring Rain. Next: [Voice and Landscape — Sound–Environment Feedback](ecological_loop.md).
