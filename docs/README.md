# Documentation

Start with the guide that matches your task. The documents under
[Live documents](#live-documents) describe the instrument and the work as they are
now and are corrected together with the code. The records below them keep the
dates, names and results of their own revisions.

## Live documents

- **Write scenarios:** the [English Rhai book](rhai_book/src/SUMMARY.md) and
  [Japanese Rhai book](rhai_book_ja/src/SUMMARY.md) cover the language and API.
- **Understand the implementation:** the
  [current architecture](architecture-current.md) (Japanese) gives the signal
  flow, the modules and what each build enables. The
  [engineering reference](operations/engineering-reference.md) holds the module
  contracts, numerical acceptance and testing rules. The public technote explains
  the instrument in [English](../web/content/technote.md) and
  [Japanese](../web/content/technote.ja.md), and [room responses](room-generation.md)
  covers the measured rooms.
- **Resume work:** the [current plan](roadmap/plan-current.md) defines the active
  scope; [next-session](roadmap/next-session.md) gives the next steps.
- **Evaluate a build:** [beta evaluation](roadmap/beta-evaluation.md) and
  [runtime load evaluation](roadmap/runtime-load-evaluation.md) describe the
  scripts listed in [scripts](../scripts/README.md).
- **Operate a host:** [orchestration](operations/orchestration.md) covers
  multi-session work, timing and resource limits, and
  [OOM prevention](operations/oom-prevention.md) covers memory limits for long jobs.

## Records

- **Design decisions:** the technote design ledger has a section index in
  [English](design-notes/technote-ledger.md) and
  [Japanese](design-notes/technote-ledger.ja.md). The
  [design-note index](design-notes/README.md) introduces the core notes and the
  body-fitness registrations and results.
- **Earlier stages:** dated files in [roadmap](roadmap/) and
  [superpowers](superpowers/) keep earlier plans, evaluations and specifications.
- **Evidence:** [evidence locations](operations/evidence-locations.md) explains
  where acquisitions named by the records were kept.
