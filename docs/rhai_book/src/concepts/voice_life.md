# Population — Voices with Identity

The shortest mental model of Conchordal is not one note following another. It
is a reusable specification becoming a persistent population of living voices:

```text
PopulationSpec + Placement --place()--> Population --> Voice(s)
                                                |
                                                `-- later generations

Community = every Population, Flora, and Rain sharing the runtime terrain
```

A body constructor such as `harmonic()`, `sine()`, or `modal()` creates a
**PopulationSpec** of Voices with that body, together with population-level
policy such as lifecycle, viability, and respawn. A **Placement** chooses where
and how many founder Voices enter. `place()` combines them and returns a
**Population**: one stable handle for the placed group, not one handle per
Voice. The runtime **Community** is the set of all Populations, Flora, and Rain
sharing the Landscape.

```rhai
let population_spec = harmonic()
    .amp(0.035)
    .sustain();

let population = place(
    population_spec,
    consonance(90.0, 900.0).count(6)
);
wait(3.0);
release(population);
```

Here `population` addresses six founder Voices together. Reports distinguish
their shared `population_id` from each individual `voice_id`. When a Voice dies
and is replaced, its `voice_id` and `generation` advance while the Population
and its `population_id` remain intact.

## The placement boundary

`place()` is the sole boundary between specification and running performance.
Configure initial-only traits on the `PopulationSpec` before placing it. Once
placed, the returned `Population` exposes only live updates and `release()`;
its founder specification cannot be rewritten retroactively.

```rhai
let spec = harmonic()
    .brightness(0.4)
    .endurance(8.0);

let population = place(spec, consonance(220.0).count(3));
population.amp(0.03); // Live update at the current script time.
flush();              // Emit pending live updates without advancing time.
wait(2.0);
release(population);
```

`wait(seconds)` also flushes pending updates before advancing the script
cursor. `place()` schedules the founder Voices immediately — neither `wait()`
nor `flush()` delays creation.

## Four independent questions

A `PopulationSpec` separates four orthogonal musical axes. Setting options on
different axes composes cleanly in **any builder order**; setting two mutually
exclusive choices on the same axis (for example `.metric().flow()` or
`.gate_snap().glide()`) is reported as a clear error at `place()`.

| Question | Main controls | Meaning |
|---|---|---|
| What sounds? | `sine()`, `harmonic()`, `modal()`, `brightness()`, `modes()`, `adsr()`, `attack_noise()`, `motion()`, `unison()`, `spread()` | The founder Voice body, spectrum, and envelope. |
| When and how long does it sound? | `sustain()`, `metric()`, `entrained()`, `flow()`, `cycles()`, `rest()`, `tie()`, `tie_repeats()`, `listen_first()`, `follow_rhythm()`, `move_along()`, `gather_moves()` | Entry on a heard beat or a body turn, onset opportunities, held vs finite duration, and rests. |
| Where does pitch go? | Placement, `anchor()`, `seek_consonance()`, `glide()`, `reattack_above()`, `gate_snap()`, `temperature()`, `move_on()` | Entry position, field movement, and how pitch changes land. |
| How does the population persist? | `endurance()`, `recovery()`, `consonance_viability()`, `attack_cost_fraction()`, `respawn_*()` | Energy economy, mortality, and turnover across generations. |

Every Voice is persistent by default until `release()` or scope exit. Adding
lifecycle parameters such as `endurance()` and `consonance_viability()` makes a
Population mortal and responsive to field fit, without needing a separate
mode switch:

```rhai
let colony = harmonic()
    .entrained()
    .cycles(2)
    .seek_consonance()
    .endurance(8.0)
    .recovery(4.0)
    .consonance_viability(0.30, 0.80);

place(colony, consonance(90.0, 900.0).count(5));
wait(8.0);
```

### Shaping the body

- `sine()`, `harmonic()`, and `modal()` choose the synthesis family; `saw()`,
  `square()`, and `noise()` are brightness/motion presets built on `harmonic()`.
- `adsr(attack, decay, sustain, release)` sets the amplitude envelope in
  seconds and sustain level `[0, 1]`. Setting an envelope shapes sound only; it
  does not introduce mortality.
- `attack_noise(db)` adds a short band-limited noise burst on each harmonic
  strike (for example `-18` dB relative to the note amplitude, decaying with a
  15 ms time constant).
- `unison(count)` and `spread(amount)` layer detuned copies (up to ±24 cents)
  while preserving mean power.

## Phonation and duration at a glance

Timing and duration compose cleanly without depending on call order:

- `sustain()` alone holds one continuous Tone until release.
- `metric()`, `entrained()`, or `flow()` with `cycles(n)` plays finite notes on
  rhythmic opportunities.
- `sustain()` combined with `metric()`, `entrained()`, or `flow()` (in either
  order) keeps a Tone sounding across opportunities, replacing or extending it
  according to pitch changes and `tie()`.
- Adding `cycles(n)` and `rest(periods)` gives sustained voices bounded spans
  separated by pauses measured after the release tail finishes.

See [Rhythm — Opportunities, Actions, and Rest](rhythm.md) for the full timing
and articulation guide.

## Release is not death

`release(population)` is a terminal compositional decision: later updates to
that handle are ignored, living Voices enter their release envelopes, and the
Population closes. Ecological death is a runtime outcome: an individual Voice
depletes its energy and fades out, after which the Population's respawn policy
may replace it. Leaving a `section()` or `play()` scope automatically releases
every inhabitant placed inside that scope.

Next: [Flora — Growth over a Band](flora.md) (see [Habitat and Inhabitants](inhabitants.md) for how Population, Flora, and Rain differ in what persists with identity).
