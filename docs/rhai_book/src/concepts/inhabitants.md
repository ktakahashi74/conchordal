# Habitat and Inhabitants — Sound-Coupled Ecology

An **inhabitant** is anything that radiates sound into the shared acoustic
**Habitat** and whose behavior is determined solely by what it hears from the
Habitat (the **Landscape** and shared meter). A **room** (`room()`) is not an
inhabitant because it creates no sound of its own — it is a passive medium that
transforms radiated sound. By contrast, **Rain** reads the Landscape and shared
meter to govern its impacts and resonant objects, so it is an inhabitant.

```text
spec + placement --place()--> inhabitant in Community
                                  |
                                  v
                  habitat_bus & presentation_bus
                                  |
                                  v
            Landscape (R / H / C) & shared meter
                ^                           |
                `----- radiated sound ------'
```

Every placed inhabitant becomes part of the runtime **Community**, and the
GUI's **Habitat** panel draws all active inhabitants on one shared frequency
axis above the Landscape.

## What persists with identity

The engine's psychoacoustic boundary does not enumerate inhabitant kinds or
close at three (while Rhai scripts do not define new inhabitant kinds today,
the engine boundary is open to additional ones). The current release provides
three inhabitants, distinguished by **what persists with identity** inside
their state:

- **[Population — Voices with Identity](voice_life.md)**: discrete
  individuals. Each **Voice** carries an ID, pitch, envelope, energy, and
  generation.
- **[Flora — Growth over a Band](flora.md)**: a density over a frequency
  extent. Tonal lanes are born and retire as biomass shifts, without carrying
  individual identity.
- **[Rain — Impacts and What They Strike](rain.md)**: an event rate and field
  distribution. Drops do not persist; struck resonant objects persist, but
  never initiate sound on their own.

Because Flora's tonal lanes and Rain's resonant objects appear as discrete
sounding points in the Habitat alongside continuous density, these three are
not a rigid point-versus-surface partition — they are three concrete ways of
combining discrete points and continuous distributions.

Their **Habitat contract** (`place()`, `send()`, live `Ramp` updates,
`release()`, and listening through the habitat bus) is identical, while their **API and
evidence standing** differs: **Population (Voices)** is the instrument's Core
foundation (and the primary focus of the later ecology, rhythm, and memory
chapters), whereas **Flora** and **Rain** are Experimental authored rules. That
distinction concerns API maturity and evidentiary tier, not musical weight —
Flora and Rain are not merely background accompaniment.

## Shared lifecycle and placement readings

Regardless of which inhabitant you place, the scenario contract is uniform:

1. **Build a specification before placement.** Initial-only properties (`send()`,
   `fade()`, synthesis body, self-exclusion flags) are set on `PopulationSpec`,
   `FloraSpec`, or `RainSpec` before calling `place()`.
2. **Enter through `place(spec, placement)`.** Field placements such as
   `consonance(lo, hi)` and `random(lo, hi)` read according to the inhabitant's
   state: for a **Population**, they choose founder Voice pitch positions
   inside the range; for **Flora** or **Rain**, they set the frequency extent
   the inhabitant occupies.
3. **Guide continuously without recreating.** Live numeric methods on any
   handle (`Population`, `Flora`, or `Rain`) accept both scalars and `Ramp`
   curves (`ramp(from, to, sec)`), except a Population's `glide()` time and
   counts such as `unison()`. Updates flush at `wait()`, `flush()`, or
   scope exit; releasing a handle cancels its remaining ramps.
4. **Feed both buses by default.** Every inhabitant radiates into both
   `habitat_bus` (sensed by the ecology) and `presentation_bus` (heard by the
   audience and ListenerTwin) unless redirected with `send()`.
5. **Leave cleanly via `release()` or scope exit.** `release(handle)` — or
   `release([a, b, c])` with any mix of handles — starts their release fades.
   Exiting a `section()` or `play()` block automatically releases every
   inhabitant placed inside it.

## Coexisting through sound

Voices, Flora, and Rain hear each other through the habitat bus. Two optional
author rules also use the base pitches of living habitat Voices directly. In
*Entrances*, `avoid_neighbors` lowers the score for pitches near other Voices. In *Colony*,
`respawn_spacing` uses that information when a replacement Voice chooses its
starting pitch. Both rules are off by default.

In the following score the three inhabitants respond to the sound in the habitat.

```rhai
temporal_basin(1.8, 2.6);

let line = harmonic()
    .amp(0.035)
    .metric()
    .cycles(2)
    .seek_consonance()
    .leave_self_out();

let moss = flora()
    .amp(0.03)
    .fade(4.0)
    .reattack()
    .respond_to_onsets(4.0);

let shower = rain()
    .amp(0.015)
    .rate(8.0)
    .sway(1.5)
    .objects(3)
    .ring(1.5)
    .follow_meter(1.5)
    .fade(3.0);

section("shared habitat", || {
    let voices = place(line, consonance(147.0, 587.0).count(2));
    let growth = place(moss, consonance(110.0, 1760.0));
    let drops = place(shower, consonance(220.0, 3520.0));
    wait(6.0);
    drops.rate(ramp(8.0, 2.0, 4.0));
    growth.amp(0.04);
    wait(4.0);
    release([voices, growth, drops]);
    wait(2.0);
});
```

Here `voices`, `growth`, and `drops` never reference one another's variables:
each radiates into `habitat_bus`, reshapes the Consonance Field and shared
meter, and responds to the acoustic scene the others create.

## Quick comparison

| Inhabitant | What persists with identity | Specification builder | Reads from the Habitat | Default self-exclusion | Live updates | API tier / Evidence |
|---|---|---|---|---|---|---|
| **Population** | Individual **Voices** (ID, pitch, energy, generation) | `sine()`, `harmonic()`, `modal()`, `saw()`, `square()`, `noise()` | Consonance Field, shared meter, optional onset & memory context | `leave_self_out(false)` for pitch; environment-relative viability by default | `amp`, `temperature`, `avoid_neighbors`, `reattack_above`, and more (`Ramp`); `glide` | Core API (Author rule & Principle) |
| **Flora** | Continuous density over a band (lanes carry no identity) | `flora()` | Habitat harmonicity, auditory-band resource power, shared meter, external onsets | `leave_self_out(true)` | `amp`, `pace` (`Ramp`), `glide()` / `reattack()` | Experimental / Author rule |
| **Rain** | Event rate & distribution (plus silent-unless-struck objects) | `rain()` | Field density (`consonance`, `dissonance`, `edge`, `gap`), consonance for `ring` & object drift, shared meter | `leave_drops_out(false)` (objects stay in field when enabled) | `amp`, `rate`, `sway`, `hit`, `width`, `ring`, `follow_meter` (`Ramp`) | Experimental / Author rule |
