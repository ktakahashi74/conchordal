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
- `flora_*.rhai` (18) — Flora closed-loop, mixing, succession, tempo-prior and
  producer-compatibility assays; see the Flora sections below and
  `docs/design-notes/flora.md`. `tests/flora_assays.rs` runs five of them.
- `temporal_scaffolding_*.rhai` (3) — the same `metric()` scene under
  `scaffold_off()`, `scaffold_shared(2.0)` and `scaffold_scrambled(2.0, 17)`;
  see the scaffold section below.
- `habituation_field_assay.rhai`, `habituation_recovery_probe.rhai` — erosion,
  departure, recovery and return of the habituated field at fixed coordinates
  (`tests/habituation_field_assay.rs`).
- `lifecycle_time_domain_assay.rhai` — the endurance contract in seconds
  (`tests/lifecycle_time_domain_assay.rs`,
  `docs/design-notes/lifecycle-time-domain.md`).
- `dcc_closed_loop_probe.rhai` — one moving Voice changes the sound the
  listener observes (`scripts/evaluate_stage2.py`).
- `consonance_field_control.rhai` — field-state navigation mechanism study.
- `hillclimb_stable_convergence.rhai` — movement-mechanism convergence study.
- `authored_event.rhai` — short authored markers inside a living texture.
- `drift_flow.rhai` — early drift/flow sketch, kept as a compact historical
  fixture.

Headless report runs are recorded in
`docs/roadmap/v0.4.0-rhythm-report-runs.md`.

## Comparison points behind the demo pieces

Two directories keep the pinned comparison points that were rendered while the
pieces in `../demo/` were developed. Each file's header states what it changes,
its control, and the origin of its values. The headers cite the numbered
samples by the numbers of their time: "sample 18" there is *Rain on Glass*, now
sample 4.

- `demo_line/` (55) — a moving line with Flora (*Line*). `demo_p1_s*` is the
  control; `demo_p1r_w{1,2,4,8,16}_s*` adds `respond_to_onsets(w)` to the
  Flora; `demo_p1rl_w8_v{1,2,4,8,16}_s*` adds `respond_to_onsets(v)` to the
  line as well. Each configuration has five seeds, 20261109–20261113.
- `demo_rain/` (10) — one Rain alone (*Rain*): `ring()` and its control, the
  field read without the Rain's own impacts (`leave_drops_out()`), objects
  that follow the drops, the landscape-blind controls, `width(0.0052)`, and
  harmonic impact and object modes.

## Hereditary adaptation axis

| File suffix | Spawn rule | Selection | Selection score |
|---|---|---|---|
| `random_only` | random respawn | off | none |
| `heredity_only` | consonance respawn | off | none |
| `random_selection` | random respawn | on | total |
| `heredity_selection` | consonance respawn | on | total |
| `random_selection_approx_loo` | random respawn | on | approximate leave-one-out |
| `heredity_selection_approx_loo` | consonance respawn | on | approximate leave-one-out |

## Temporal scaffold axis

| File suffix | Scaffold declared |
|---|---|
| `off` | `scaffold_off()` |
| `shared` | `scaffold_shared(2.0)` |
| `scrambled` | `scaffold_scrambled(2.0, 17)` |

Each onset in the report carries its `scaffold_mode`. In the current engine the
`shared` and `scrambled` scripts render identical audio; only `off` differs.
The three files therefore no longer separate a shared phase from a scrambled
one in sound.

## Flora tempo priors

`flora_basin_slow.rhai` and `flora_basin_fast.rhai` retain the former T1 scenes:
90 seconds of sustained sound with seed 21, differing only in the tempo basin,
1–2 versus 2–4 Hz. Every Flora now uses the heard beat with confidence-weighted
coupling and returns to the basin center when evidence is unknown, stale or
unconfirmed. The prior does not prescribe a fixed realized tempo. The fast basin
is one octave above the slow basin, a compositional contrast, not a fitted optimum.

The T0 pair that cut beat feedback has been removed; the T1 pair no longer calls
`metric()` and uses the shorter filenames above. The last commit containing both
T0 and T1 controls is `16ccf89682deaeb89cc8e5af5b108bef43ba878d`.
Historical T0 acquisitions include the 2026-10-23 pace/retirement comparison
recorded in the Flora design note's Implementation Findings. Their saved input,
source and binary hashes identify the old implementation. Those recordings remain
historical evidence; running the current pair cannot reproduce a T0/T1 causal
ablation. It compares priors with beat feedback enabled in both scenes.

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
