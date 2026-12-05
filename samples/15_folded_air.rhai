// Sample 15 — Folded Air
// A long thread stays; its companion breathes, joins, and breaks away.

output_gain(10.5);

let strand = harmonic()
    .sustain()
    .seek_consonance()
    .amp(0.045)
    .brightness(0.35)
    .temperature(0.12)
    .proposal_interval(2.0)
    .reattack_above(0)
    .leave_self_out(true)
    .adsr(0.015, 0.08, 0.4, 0.12);
let breath = harmonic()
    .sustain()
    .entrained()
    .entrainment(0.05)
    .cycles(1)
    .rest(0.5)
    .seek_consonance()
    .amp(0.045)
    .brightness(0.35)
    .temperature(0.12)
    .proposal_interval(0.5)
    .reattack_above(75)
    .articulation_persistence(0.75)
    .glide(0.03)
    .leave_self_out(true)
    .adsr(0.015, 0.08, 0.4, 0.12);

section("folded air", || {
    let long = place(strand, at(220.0));
    wait(8.0);
    let companion = place(breath, at(330.0));
    wait(16.0);
    companion.glide();
    wait(16.0);
    companion.gate_snap();
    wait(16.0);
    companion.reattack_above(150.0);
    wait(8.0);
    release(companion);
    wait(8.0);
    release(long);
    wait(2.0);
});
