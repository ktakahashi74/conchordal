# Flora and Rain

Alongside Populations of individual Voices, Conchordal provides two
non-Voice inhabitants that live inside the same acoustic habitat and couple
with Voices purely through sound: **Flora** (spectral growth across a frequency
band) and **Rain** (stochastic impact textures with resonant objects). Both are
currently in the **Experimental** API tier and are authored compositional rules
rather than models of auditory cognition.

## Flora — Spectral growth

`flora()` builds a `FloraSpec` that grows continuous spectral biomass across a
placed frequency extent. Biomass grows where heard habitat harmonicity is high
and band resources are fresh, depletes its local band resource while sounding,
and retires when support fades. Silence is a natural state when nothing
supports growth.

```rhai
temporal_basin(2.0, 4.0);

let sun = place(harmonic().sustain().anchor().amp(0.04), at(110.0));
let moss = flora()
    .amp(0.03)
    .fade(1.5)
    .tone("sine")
    .residual(false)
    .pace(1.0);

let growth = place(moss, consonance(110.0, 1760.0));
wait(8.0);
growth.amp(0.015);
growth.pace(2.0);
wait(4.0);
release([growth, sun]);
wait(2.0);
```

### Placement and self-exclusion

Place a `FloraSpec` over a range with `consonance(lo, hi)` (or
`consonance(root).range(a, b)`) to seed from the base consonance density, or
with `random(lo, hi)` to seed uniformly.

By default `flora().leave_self_out(true)` is enabled — unlike Voices, whose
default is `false`. Because a single Flora radiates many partials across its
extent, leaving itself in allows its own harmonic lattice to sustain growth
even without an external drone. Set `.leave_self_out(false)` when you want a
Flora to self-sustain.

### Meter, pace, and pitch motion

Every Flora reads the same shared acoustic-flux meter as `metric()` Voices,
paced through a private beat clock (coupling `0.95`) seeded at the scene's
`temporal_basin()` center (`2` Hz by default):

- While the meter confirms a beat from habitat sound, new tonal lanes and
  replacements open on beat crossings (and confirmed subdivisions when `pace()`
  exceeds `20`). When no beat is confirmed, allocation runs continuously at the
  basin pace.
- `pace(k)` (minimum `1/64`, default `1`, live-patchable) scales ecological
  growth, consumption, resource recovery, and retirement tails relative to the
  beat clock, saturating at one full resource renewal per opportunity.
- `tone("sine" | "resonant")` chooses the lane synthesis atom; `residual(true)`
  renders diffuse unallocated biomass as band-limited noise.
- `glide()` (default) lets sounding lanes track moving tonal peaks; `reattack()`
  holds each lane at its birth pitch and replaces it when the peak moves more
  than 50 cents away. Both can be switched live on a placed `Flora`.

### Spans, rests, and onset response

- `rest_on_habituation(w)` (initial-only, default `0`) alternates sounding
  spans and silent gaps in response to habitat attack habituation across the
  Flora's sounding lanes. Biomass and resources keep evolving during gaps;
  births resume on a beat crossing after all release tails finish and private
  recovery completes.
- `respond_to_onsets(w)` (initial-only, default `0`) accelerates the Flora's
  ecological clock up to `1 + w` times whenever unhabituated external onsets
  occur inside its extent (skipping bins within 1.5 ERB of its own lanes).

| Method | Accepted values | Default | Live update |
|---|---|---|---|
| `amp` | `0.0..=1.0` nominal ceiling | `0.03` | Yes (accepts `Ramp`) |
| `pace` | `>= 1/64` multiplier | `1.0` | Yes (accepts `Ramp`) |
| `fade` | `0..=60` seconds | `2.0` | Initial only |
| `tone` | `"sine"`, `"resonant"` | `"sine"` | Initial only |
| `residual` | `true` / `false` | `false` | Initial only |
| `leave_self_out` | `true` / `false` | `true` | Initial only |
| `glide` / `reattack` | pitch-tracking policy | `glide()` | Yes |
| `rest_on_habituation` | nonnegative weight | `0` | Initial only |
| `respond_to_onsets` | nonnegative weight | `0` | Initial only |
| `send` | `Bus` or `BusSet` | Both buses | Initial only |

## Rain — Impact textures and resonant objects

`rain()` builds a `RainSpec` that generates short modal impacts as a Poisson
stream across a frequency extent, paired with a small bank of resonant objects
that ring whenever an impact lands on them.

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

### Placement and behavior

Place a `RainSpec` over a frequency extent with `random(lo, hi)` (log-uniform
impacts) or with `consonance()`, `dissonance()`, `edge()`, or `gap()` (impacts
drawn from the live field distribution rebuilt each hop):

- **Impact stream**: `rate(impacts_per_sec)` (`0..=2000`, default `40`),
  `sway(octaves)` (1/f rate drift in `[0, 4]` octaves, default `0`),
  `impact_modes(pattern)` (default `modal_table("wine_glass")`), and
  `width(octaves)` (per-impact mode scatter, default `0.05` octaves).
- **Field and meter coupling**:
  - `ring(octaves)` (`[0, 4]`, default `0`) lengthens the decay of impacts that
    land on more consonant regions by up to `2^octaves`.
  - `follow_meter(focus)` (nonnegative, default `0`) concentrates impact timing
    around the shared habitat meter's beat, subdivision, and measure phases
    without adding extra impacts.
  - `leave_drops_out(true)` excludes the Rain's own impacts from the habitat
    field it reads while leaving its resonant objects in the field.
- **Resonant objects**: `objects(count)` (`0..=16`, default `3`),
  `hit(probability)` (`[0, 1]`, default `0.06`), `object_modes(pattern)`
  (default `modal_table("vibraphone_1")`), and `object_decay(seconds)`
  (`0.01..=30`, default `2.0`). Objects start on consonance peaks at least 1
  ERB apart and drift up to one semitone toward higher consonance each time
  they are struck — unless locked with `anchor()`. Add `objects_follow_drops()`
  so an object that has rung completely silent retunes to the next impact that
  strikes it.

See `samples/17_flora.rhai`, `samples/18_rain_on_glass.rhai`, and
`samples/demo/` for full scenes combining Voices, Flora, and Rain.
