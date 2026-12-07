// Sample 10 — Autumn Cycle
// A directed harmony; the season turns and comes home.

output_gain(-2.0);

let bass = sine().amp(0.1).sustain().adsr(0.005, 1.0, 0.0, 0.05);
let pad = harmonic()
    .amp(0.05)
    .sustain()
    .adsr(0.03, 1.0, 0.0, 0.1)
    .brightness(0.7)
    .anchor();

let step = |root, dur| {
    let settle = 0.20;
    let low = place(bass, at(root).count(1));
    wait(settle);
    let strat = consonance(root).peak().range(2.0, 5.0).spacing(1.0);
    let upper = place(pad, strat.count(3));
    wait(dur - settle);
    release(upper);
    release(low);
    flush();
};

// The roots are written; the field places the three upper Voices of each step.
section("Autumn Cycle", || {
    play(step, 110.0, 1.6);
    play(step, 146.83, 1.6);
    play(step, 196.0, 1.6);
    play(step, 130.81, 1.6);
    play(step, 174.61, 1.6);
    play(step, 246.94, 1.6);
    play(step, 164.81, 1.6);
    play(step, 110.0, 1.8);
});
