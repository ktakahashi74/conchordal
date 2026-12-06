# Flora — Growth over a Band

**Flora** is a band-density inhabitant of Conchordal's shared **Habitat** (see
[Habitat and Inhabitants](inhabitants.md)). Rather than discrete Voices with
individual identity, `flora()` builds a `FloraSpec` that grows continuous
spectral biomass across an occupied frequency extent. Biomass grows where heard
habitat harmonicity is high and auditory-band resources are fresh, depletes its
local band resource while sounding, and retires when support fades. Silence is
a natural state when nothing supports growth. Flora is currently in the
**Experimental** API tier and is an authored ecological rule rather than a
model of auditory cognition.

```rhai
temporal_basin(2.0, 4.0);

let sun = place(harmonic().sustain().anchor().amp(0.04), at(110.0));
let moss = flora()
    .amp(0.03)
    .fade(1.5)
    .sine()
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

## Placement and self-exclusion

Place a `FloraSpec` over a frequency extent with `consonance(lo, hi)` (or
`consonance(root).range(a, b)`) to occupy that band and seed from base
consonance density, or with `random(lo, hi)` to seed uniformly across the band.

By default `flora().leave_self_out(true)` is enabled — unlike Voices, whose
default is `false`. Because a single Flora radiates many partials across its
extent, leaving itself in allows its own harmonic lattice to sustain growth
even without an external source. Set `.leave_self_out(false)` when you want a
Flora to self-sustain.

## Meter, pace, and pitch motion

Every Flora reads the same shared acoustic-flux meter as `metric()` Voices and
`follow_meter()` Rain, paced through a private beat clock (coupling `0.95`)
seeded at the scene's `temporal_basin()` center (`2` Hz by default):

- While the meter confirms a beat from habitat sound, new tonal lanes and
  replacements open on beat crossings (and confirmed subdivisions when `pace()`
  exceeds `20`). When no beat is confirmed, allocation runs continuously at the
  basin pace.
- `pace(k)` (minimum `1/64`, default `1`, live-patchable) scales ecological
  growth, consumption, resource recovery, and retirement tails relative to the
  beat clock, saturating at one full resource renewal per opportunity.
- `sine()` (default) renders tonal lanes with pure sine oscillators;
  `resonant()` renders them with ERB-bandwidth noise-excited resonators (both
  are initial-only and mutually exclusive). `residual(true)` renders diffuse
  unallocated biomass as band-limited noise.
- `glide()` (default) lets sounding lanes track moving tonal peaks; `reattack()`
  holds each lane at its birth pitch and replaces it when the peak moves more
  than 50 cents away. Both can be switched live on a placed `Flora`.

## Spans, rests, and onset response

- `rest_on_habituation(w)` (initial-only, default `0`) alternates sounding
  spans and silent gaps in response to habitat attack habituation across the
  Flora's sounding lanes. Biomass and resources keep evolving during gaps;
  births resume on a beat crossing after all release tails finish and private
  recovery completes.
- `respond_to_onsets(w)` (initial-only, default `0`) accelerates the Flora's
  ecological clock up to `1 + w` times whenever unhabituated external onsets
  occur inside its extent (skipping bins within 1.5 ERB of its own lanes).

## Controls at a glance

| Method | Accepted values | Default | Live update |
|---|---|---|---|
| `amp` | `0.0..=1.0` nominal ceiling | `0.03` | Yes (accepts `Ramp`) |
| `pace` | `>= 1/64` multiplier | `1.0` | Yes (accepts `Ramp`) |
| `fade` | `0..=60` seconds | `2.0` | Initial only |
| `sine()` / `resonant()` | tonal lane synthesis atom | `sine()` | Initial only |
| `residual` | `true` / `false` | `false` | Initial only |
| `leave_self_out` | `true` / `false` | `true` | Initial only |
| `glide()` / `reattack()` | pitch-tracking policy | `glide()` | Yes |
| `rest_on_habituation` | nonnegative weight | `0` | Initial only |
| `respond_to_onsets` | nonnegative weight | `0` | Initial only |
| `send` | `Bus` or `BusSet` | Both buses | Initial only |

See `samples/17_flora.rhai` and `samples/demo/` for full scenes featuring
Flora. Next: [Rain — Impacts and What They Strike](rain.md).
