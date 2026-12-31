# Repository Guidelines

Conchordal is a shared native and browser instrument. Start with the user's task
and the relevant source. Use [the architecture](docs/architecture-current.md)
for system boundaries and [the current plan](docs/roadmap/plan-current.md)
for project scope. Older briefs and archived decisions describe their own revisions.
Paper figures and manuscript work live outside this repository.

## Working decisions

- Carry reversible work through implementation and verification within the
  approved scope. A diagnosis or review ends with findings. Reuse decisions,
  evidence and isolated builds when their inputs still match.
- Investigate technical obstacles independently. Change the hypothesis, method
  or scale when an attempt fails. Report a concrete blocker if no useful route
  remains. Continue independent work while waiting for an author choice.
- Ask only for decisions that affect scope, musical intent, adoption, publication
  or irreversible actions. Give the recommendation, reason and consequence.
  For a costly acquisition or a proposed numerical contract, also explain the
  source of the conditions, the work each option creates and the cost of reversal.
  Keep provisional numbers out of adoption requests.
- A change can span `src/`, hosts, `web/` and docs when the same behavior requires
  it. Keep unrelated work separate. During alpha, prefer a clean interface.
  Preserve older behavior or waveform identity only under an explicit contract.

## Progress and Validation Scope

- **Exploration.** Use bounded probes, plots and prototypes to discover mechanisms
  and counterexamples. Label tentative results. No formal registration is needed
  for a local probe within the approved scope.
- **Implementation.** Identify the behavior to verify, exercise it directly and
  run the relevant final checks below. Add reviews or new gates only for an
  explicit plan, an uncovered requirement or a concrete unresolved problem.
- **Formal evaluation.** Before new scientific acquisition, expensive evaluation
  or an author listening request, identify the decision it changes, why the
  principle, consumer sensitivity and saved evidence cannot settle it, and
  how the alternatives can be distinguished.
  Preserve registered controls, precision, provenance and resource limits.
- **Adoption.** Report implementation, scientific acceptance and author listening
  separately. An author decision on a preset or work does not block unrelated
  repairs. Count progress by behavior delivered and criteria met.

## Instrument boundaries

- Preserve the air gap in every build. `conchordal` never writes audio to disk.
  Offline WAV output belongs to `conchordal-render`. Browser hosts never store
  or send audio or audio-derived values. Keep the counter allowlists and consent
  controls in [the host contract](docs/operations/engineering-reference.md#architecture-notes-for-agents).
- Derive ecological perception from radiated sound. Body self-reports must
  conform to the render. Keep body-kind branches out of new ecology code.
  Keep `runtime/` independent of `ui/` through `src/viewdata.rs`.
- Preserve the distinction between Principle, Candidate and Author rule.
  Keep existing base defaults and author-approved controls. New candidate and
  author-rule axes start neutral. Require author adoption for default changes.
  Disclose authored harmony. Never introduce fixed harmonic profiles.
- Keep steady-state DSP allocation-free where required. Respect Log2Space scan
  boundaries, native SIMD parity, subnormal hygiene and zero-weight invariants.
  Use concise English comments and Rust naming conventions. Extract functions
  for clarity or correctness as well as reuse.

## Scenario Script Authoring

- The composer controls layer-3 valuation and priors, initial conditions and
  macro form. Preserve sensation, in-performance learning and evolved traits.
  Reserve beat scaffolds for explicit synchronization demonstrations or assays.
- Keep top-level and demo samples unseeded and research assays seeded. Regenerate
  Rhai definitions and both API references with `just gen_rhai_defs`. Never edit
  those outputs by hand. Keep both guides and the implemented technote in sync.

## Checks and Git

- Use a worktree branch for reversible commits. Keep the shared checkout's
  index and other sessions' changes intact. Commit only your own changes
  without a separate request. Enable the tracked hook with
  `git config core.hooksPath .githooks`. It checks formatting for Rust changes
  without modifying the index.
- For Rust source, manifests, lockfiles or toolchain changes, run
  `cargo clippy -- -D warnings` for the affected crate before commit. Include
  applicable targets and features. Reuse a passing check on identical inputs.
  Use focused checks for docs, scripts, sites and standalone prototypes.
- After `src/` changes, run `just test` once on the final revision. It records
  both output streams, backtraces and the exit status even on test failure.
  Check affected research, web, allocation or example paths separately when
  the default build misses them. Avoid redundant builds and checks.
- Push only on the author's go-ahead for that work. Integrate the intended
  remote branch first with `git pull --rebase --autostash origin <branch>`.
  Keep independent record appends upstream first. Resolve semantic conflicts
  by intent and ask when unclear. A push to main can deploy the site.

## Task references

- [Engineering reference](docs/operations/engineering-reference.md) for module
  contracts, DSP, numerical acceptance, testing, releasing, Rhai and documentation.
- [Mechanisms and composer controls](docs/operations/engineering-reference.md#mechanism-evidence-and-composer-controls)
  for evidence, acceptance, listener profiles and the governing ledger.
- [Operations](docs/operations/orchestration.md) for multi-session work, timing,
  long jobs and resource limits on blanche. Check the timing lock before
  running Cargo, tests or renders with `scripts/timing_lock.sh check`.
  Respect another owner's exclusive window.
- [Resuming a task](docs/roadmap/next-session.md) for active work and records.
