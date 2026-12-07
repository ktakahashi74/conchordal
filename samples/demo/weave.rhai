// Weave

room("presentation", "st_andrews_lyddington");
output_gain(2.0);
temporal_basin(1.6, 2.2);
meter_stability(0.55);
set_roughness_aversion(6.5);

let voice = harmonic()
    .modes(harmonic_modes().count(6)).brightness(0.28).amp(0.046).motion(0.5)
    .sustain().flow().intrinsic_rate(0.48).tie(1.0).seek_consonance().reattack_above(0)
    .temperature(0.0).move_cost(0.18).proposal_interval(1.4).avoid_neighbors(1.2, 65.0)
    .leave_self_out()
    .adsr(0.08, 10.0, 0.25, 1.0);

let voices = place(voice, consonance(330.0, 622.0).count(5));
section("opening", || {
    wait(24.0);
});

section("motion", || {
    voices.temperature(0.25);
    wait(28.0);
});

section("settling", || {
    voices.temperature(0.0);
    wait(32.0);
});

release(voices);
wait(6.0);
