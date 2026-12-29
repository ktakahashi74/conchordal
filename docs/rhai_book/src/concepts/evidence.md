# Mechanism Evidence and Choices

The optional listener profile and the candidate controls it combines require a `--features research` build. The default build uses the same neutral sensory settings.

Every function in the [API Reference](../reference/api.md) and editor hover
carries one or more **evidence labels**. Labels tell you what kind of grounding
each part of a mechanism has — whether it comes from an auditory principle, a
published cognitive model, or an authored compositional rule. Labels are
informational: they are separate from the **Core / Experimental / Tuning /
Research** disclosure tiers.

## Reading the labels

| Label | Meaning |
|---|---|
| **Principle** | An adopted sensory or physical mechanism with primary evidence and a published model used as specified. |
| **Candidate (source)** | A published formal model of a cognitive hypothesis (with source citation). Any adaptation or coupling added around it carries a separate Author rule label. |
| **Candidate (source match pending)** | A published formal model has been identified, while full source-level agreement checking is still pending. |
| **Author rule** | A compositional or engineering rule without a published cognitive model — including action policies, thresholds, and ecological dynamics. Reading sensory input does not turn an action rule into a principle. |
| **Not a mechanism** | Placement, initial body, macro form, routing, profile selection, or operational control. |

A single verb often combines parts with different labels. For example,
`metric()` combines beat perception (Principle input), a neural-resonance
oscillator form (Candidate, source match pending), and coupling/participation
rules (Author rule). Likewise, `follow_own_sequence()` combines the PPM-Decay
model (Candidate: Harrison et al. 2020) with authored interval encoding and
candidate scoring (Author rule).

## Defaults, presets, and individual controls

Conchordal separates defaults from opt-in choices:

1. **Defaults**: sensory principles and the instrument's authored ecological
   base (movement cost, tessitura gravity, consonance valuation, habituation,
   metabolism, and lifecycle) operate out of the box.
2. **Optional axes start neutral (`0`)**: cognitive and stylistic extensions —
   such as `follow_own_sequence()`, `melodic_continuity()`,
   `phrase_boundary()`, `follow_tonal_context()`, `dwell()`,
   `rest_on_habituation()`, `respond_to_onsets()`, `remember_pitch_set()`, and
   `harmonic_rhythm()`, `listen_first()`, `follow_rhythm()`, `move_along()`, `gather_moves()`, and
   `move_on()` — have zero effect until you ask for them.
   For example, `listen_first(1)` is a Candidate for entry. A metric clock
   waits for a heard attack and an entrained Voice with a moving body waits
   for its part's first arrival. See [Rhythm](rhythm.md).
3. **Profiles**: `listener_profile("tonal")` enables a ready-made audition
   bundle (`follow_own_sequence(0.05)`, `melodic_continuity(0.00076066292)`,
   `phrase_boundary(1.0)`, and final-section `1.0 / 1.0` arch and ritard where
   supported), while `listener_profile("sensory")` (the default) keeps all of
   them off. Explicit per-Population or `expressive_section()` weights —
   including `0` — always take precedence.

| Mechanism in `"tonal"` profile | Weight | Grounding |
|---|---:|---|
| `follow_own_sequence()` | `0.05` | Candidate (Harrison et al. 2020, PPM-Decay) + Author rule coupling |
| `melodic_continuity()` | `0.00076066292` | Candidate (von Hippel 2000, AR(1)) + Author rule estimation/coupling |
| `phrase_boundary()` | `1.0` | Candidate (Cambouropoulos 2001, LBDM) + Author rule online response |
| Final-section arch / ritard | `1.0` / `1.0` | Candidates (Todd 1992; Friberg & Sundberg 1999) + Author rule mapping |

`follow_tonal_context()` is intentionally excluded from `"tonal"` because its
shared lookup table takes roughly 1 GB and ~80 seconds to construct at startup.

## What the composer controls

The scripting surface lets the composer set three things:

- **Listener valuation and priors**: consonance/roughness weights, tempo basin,
  meter stability, and which optional cognitive hypotheses are active.
- **Initial ecological conditions**: founder bodies, placements, lifecycle, and
  respawn rules.
- **Macro form**: sections, parallel timelines, rooms, spatial sites, and
  releases.

Composer controls never alter the low-level auditory front end (roughness and
harmonicity sensation) or expose internal learning dynamics for manual
tweaking.
