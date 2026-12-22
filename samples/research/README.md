# Research assays

Comparison fixtures for studying the instrument, not for playing it. Every
script pins a `seed()` so a comparison can be repeated; the numbered samples in
the parent directory do not. The assay scripts intentionally duplicate their
baseline setup so each file can run alone and the test suite can compile-check
every comparison point.

## Assays in this directory

- `hereditary_adaptation_*.rhai` — heredity and selection ablations, compressed
  from experiment E6 of the paper (arXiv:2603.25637). The variants, their
  comparisons and their shared conditions are listed
  [below](#hereditary-adaptation).
- `flora_*.rhai` — Flora closed-loop, mixing, succession and
  producer-compatibility assays; see the Flora section below and
  `docs/design-notes/flora.md`. `tests/flora_assays.rs` reads all of them; its
  mixing and succession renders are ignored tests.
- `habituation_field_assay.rhai`, `habituation_recovery_probe.rhai` — erosion,
  departure, recovery and return of the habituated field at fixed coordinates
  (`tests/habituation_field_assay.rs`).
- `lifecycle_time_domain_assay.rhai` — the endurance contract in seconds
  (`tests/lifecycle_time_domain_assay.rs`,
  `docs/design-notes/lifecycle-time-domain.md`).
- `dcc_closed_loop_probe.rhai` — one moving Voice changes the sound the
  listener observes. Its September 2026 campaign is recorded in
  `docs/roadmap/stage2-evidence-2026-09-05.md`; the campaign script
  `scripts/evaluate_stage2.py` was removed on 2026-12-22 and remains in Git history.

Headless report runs are recorded in
`docs/roadmap/v0.4.0-rhythm-report-runs.md`.

## Hereditary adaptation

Six variants separate three factors: where a replacement Voice takes its pitch,
whether consonance decides who survives, and which sound that decision hears.

| File suffix | Respawn | Selection | Sound heard by selection |
|---|---|---|---|
| `random_only` | `respawn_random()` | none | — |
| `heredity_only` | `respawn_consonance()` | none | — |
| `random_selection` | `respawn_random()` | consonance | `viability_scope("total")` |
| `heredity_selection` | `respawn_consonance()` | consonance | `viability_scope("total")` |
| `random_selection_approx_loo` | `respawn_random()` | consonance | `viability_scope("environment")` |
| `heredity_selection_approx_loo` | `respawn_consonance()` | consonance | `viability_scope("environment")` |

- **Selection** is `recovery(…)`, `consonance_viability(0.30, 0.80)` and
  `dissonance_penalty(1.0)`. The `*_only` variants leave these out and replace
  Voices at a fixed rate with `respawn_background_death_rate(0.03)`.
- **Scope** decides whether a Voice's own sound counts towards its recovery.
  `"total"` includes it, as in the paper's control condition. `"environment"`
  scores the sound of the others, the paper's approximate leave-one-out.

Compare `heredity_*` with the `random_*` file of the same suffix for the effect of
heredity, `*_only` with `*_selection` for the effect of selection, and
`*_selection` with `*_selection_approx_loo` for the effect of the scope.

All six share `seed(20260330)`, sixteen founders at `random(55.0, 880.0)`,
`respawn_capacity(16)`, an endurance of about 0.83 s and no attack cost. A 220 Hz
harmonic drone on `habitat_bus` supplies the reference: the Voices respond to it,
but it is not presented to the listener. The population runs for 128 s (E6b's
12,000 steps of 512/48000 s) between an intro and an outro of 0.5 s.

The paper's result to listen for: without selection the pitches keep scattering.
With selection, the heredity variants gather in consonant regions more readily
than the random ones, and the environment scope sharpens that difference.

The code is in `src/life/community/respawn.rs` and `src/life/pitch_core.rs`.

## Flora assays

The succession, mixing, lone, low-register, overlap, routing and ownership assays
retain their placement, bus, muting and resource contrasts. They now exercise the
same default beat feedback; their old waveform and succession measurements are
not numerical baselines for the new version. `flora_succession_rate8` retains its
historical filename but compares whole ecological pace, not growth alone or a
fixed realized rate. Former rate 4/s assays use a 1 Hz prior and former rate 8/s
assays a 2 Hz prior. Recovery, consumption, diffusion and seed rain share that pace.
Producer-compatibility assays still exercise the two bodies and residual choices.
Archived reduced-model experiments remain historical analyses, not executable
specifications of the current instrument.
