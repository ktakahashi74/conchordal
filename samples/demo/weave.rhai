// Weave

room("presentation", "st_andrews_lyddington");
output_gain(2.0);
temporal_basin(1.6, 2.2);
meter_stability(0.55);
set_roughness_aversion(6.0);

let voice = harmonic()
    .modes(harmonic_modes().count(6)).brightness(0.25).amp(0.05)
    .sustain().metric().cycles(3).seek_consonance().reattack_above(0)
    .temperature(0.0).move_cost(0.15).avoid_neighbors(0.55)
    .leave_self_out()
    .adsr(0.04, 0.5, 0.7, 0.8);

let a = place(voice, random(130.0, 587.0).count(2));
wait(1.5);
let b = place(voice.cycles(4), random(130.0, 587.0).count(2));
section("opening", || {
    wait(32.0);
});

section("motion", || {
    a.temperature(0.35);
    b.temperature(0.35);
    wait(36.0);
});

section("settling", || {
    a.temperature(0.0);
    b.temperature(0.0);
    wait(44.5);
});

release([a, b]);
wait(6.0);
