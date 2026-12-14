# Orchestration and host operations

These rules apply to the author's multi-session workflow and owned computation jobs.
General repository contribution rules remain in [AGENTS.md](../../AGENTS.md).

## Multi-agent Orchestration

- Use this workflow for coordinated units. One session owns the integrated
  result. Follow the current request and the [active plan](../roadmap/plan-current.md).
  Read the relevant unit's brief and latest report. An old worker assignment
  or an archived status is historical context.
- Where delegation is authorized, assign independent work to separate worktrees
  and build directories. Use the author's session settings for model and effort.
  `scripts/worker-shell.el` starts KEIO worker buffers with agent-shell defaults.
  For a noninteractive CLI with the prompt in an argument, close stdin with
  `< /dev/null`. Keep the same scope and author decisions across sessions.
- State the unit, inputs, checkout, deliverable and actual acceptance criteria.
  Record a status line in `.orchestration/status.md` and save cross-session briefs,
  reports and evidence in `.orchestration/units/<unit>/` at the shared checkout.
  Keep durable specs in `docs/design-notes/`. Never rely on a tool session or
  `target/` as the only copy. See [evidence locations](evidence-locations.md).
- Run independent units concurrently within resource and usage limits.
  Limit simultaneous Cargo workers to two. Serialize conflicting edits,
  dependencies, integration and pass/fail timing. Design work can continue
  during timing windows. Use a separate build directory per worktree.
- If progress stalls, summarize what the evidence ruled out and change
  approach. A missing algorithm calls for design work. Stop a line of inquiry
  when the evidence settles it, resources run out or a genuine author choice
  blocks it. There is no fixed attempt count. Estimate remaining time only
  from completed comparable units. Separate design uncertainty and author waits.

## Acquisitions and long validation runs

- For a changed pipeline, first exercise the affected path on a bounded sample
  of the current producer's actual output. Reuse that case if it remains valid.
  Preserve the original controls, check order and complete witness occurrences.
  Reuse deterministic work over immutable data. Keep large witnesses on disk.
- Keep previous test records and acquired artifacts. Reuse inactive isolated
  worktrees and caches with matching inputs. A standalone probe has no claim
  to scientific acceptance. Formal runs follow the registered protocol.
- For ordinary work, run focused checks on the changed surface. For heavy
  builds, tests, renders and acquisitions on blanche, use the
  [guarded job instructions](oom-prevention.md). Preserve the safety limits
  of existing registrations. Never apply job limits to the editor or terminal.

## Timing lock

- Timing measurements used for pass/fail run in an exclusive window:
  `scripts/timing_lock.sh acquire <owner> <minutes>` before, `release <owner>` after. While
  another owner holds the lock, run no cargo, tests or renders, even in another worktree. A
  lock past its expected end is reported to the user, not removed.

## Host Memory Safety (blanche)

- The 2026-10-01 global Ptyxis memory policy and `run-guarded` deployment were withdrawn
  after systemd-oomd killed two terminal scopes. Do not reinstall those templates.
- Constrain explicitly owned computation jobs, not shared terminals or editor processes.
  Existing scientific registrations retain their own limits and entry gates; do not
  restart or move a live acquisition to change its operational limits.
- Check systemd-oomd logs and monitored memory pressure as well as kernel OOM counters.
  `OOMPolicy=continue` does not protect a cgroup from systemd-oomd killing it.
- Save PID, command, cwd, actual limits, true exit, memory peak and the source of any kill.
  Do not retry a scientific acquisition automatically. See [OOM prevention](oom-prevention.md).
