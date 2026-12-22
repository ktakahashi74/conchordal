# Research assays

Comparison fixtures for studying the instrument, not for playing it. Every
script pins a `seed()` so a comparison can be repeated; the numbered samples in
the parent directory do not. The assay scripts intentionally duplicate their
baseline setup so each file can run alone and the test suite can compile-check
every comparison point.

## Assays in this directory

- `hereditary_adaptation_*.rhai` (6) — heredity and selection ablations (E6,
  the paper's Hereditary Adaptation experiment; see
  `docs/hereditary_adaptation_samples.md`), including the approximate
  leave-one-out variants. The axis is tabulated below.
- `flora_*.rhai` (16) — Flora closed-loop, mixing, succession and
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

## Hereditary adaptation axis

| File suffix | Spawn rule | Selection | Selection score |
|---|---|---|---|
| `random_only` | random respawn | off | none |
| `heredity_only` | consonance respawn | off | none |
| `random_selection` | random respawn | on | total |
| `heredity_selection` | consonance respawn | on | total |
| `random_selection_approx_loo` | random respawn | on | approximate leave-one-out |
| `heredity_selection_approx_loo` | consonance respawn | on | approximate leave-one-out |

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
