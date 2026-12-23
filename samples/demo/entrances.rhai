// Entrances

room("presentation", "st_andrews_lyddington");
output_gain(-1.0);
temporal_basin(1.6, 2.2);
meter_stability(0.55);
set_roughness_aversion(6.5);

// Slow bodies lie low and quick ones high. Every Voice moves its attacks toward
// moments that fit what all of them have played. No beat or note sequence is written.
// A settled voice moves on to another pitch that fits. A held pitch is not struck
// again, and a small move glides.
let voice = harmonic()
    .modes(harmonic_modes().count(6)).brightness(0.28).amp(0.046).motion(0.5)
    .sustain().entrained().reattack_above(50).glide(0.03).tie_repeats(1.0)
    .seek_consonance().leave_self_out()
    .temperature(0.05).move_on(1.3).move_cost(0.05).avoid_neighbors(1.2, 65.0)
    .follow_rhythm(1.0)
    .adsr(0.08, 10.0, 0.25, 1.0);
let enter = |rate, where| place(voice.intrinsic_rate(rate).proposal_interval(0.12), where);

// The moss moves faster while it hears attacks. The rain leans toward the beat it
// hears in the Voices and the moss, and only the audience hears the rain, so its
// drops do not pull the Voices off their shared time.
let moss = flora().amp(0.03).fade(6.0).respond_to_onsets(16);
let lichen = flora().resonant().amp(0.04).fade(8.0)
    .reattack().rest_on_habituation(0.25);
let drops = rain().send(presentation_bus).amp(0.036).sway(1).objects(4).fade(4)
    .objects_follow_drops().ring(2)
    .width(0.0052).impact_modes(harmonic_modes()).object_modes(harmonic_modes())
    .follow_meter(2.0);

// Alone, the first voice has nothing to tune to, so it holds its pitch until
// the second enters.
let inner = enter.call(1.05, consonance(294.0, 587.0));
inner.temperature(0.0);
inner.amp(0.038);
wait(0.9);
let run = enter.call(1.6, consonance(370.0, 740.0).peak());
inner.temperature(0.05);
let field = place(moss, random(98.0, 1568.0));
section("two", || { wait(7.1); });

let walk = enter.call(0.7, consonance(220.0, 440.0).peak());
inner.amp(ramp(0.038, 0.046, 6.0));
section("three", || { wait(8.0); });

let ground = enter.call(0.45, consonance(98.0, 196.0).peak());
section("moss", || { field.amp(ramp(0.03, 0.05, 10.0)); wait(16.0); });

let spark = enter.call(2.4, consonance(587.0, 1175.0).peak());
let crust = place(lichen, consonance(392.0, 3136.0));
let shower = place(drops.rate(0.5), consonance(587.0, 3520.0));
section("rain", || {
    for v in [inner, run, walk, ground, spark] { v.amp(ramp(0.046, 0.05, 12.0)); }
    field.amp(ramp(0.05, 0.08, 12.0));
    shower.rate(ramp(0.5, 5.0, 12.0).exp());
    wait(22.0);
});

release([inner, run, spark]);
// The quick Voices leave. Two slow ones stay with the moss.
section("what stays", || {
    for v in [walk, ground] { v.amp(ramp(0.05, 0.034, 3.0)); }
    field.amp(ramp(0.08, 0.02, 6.0));
    shower.rate(ramp(5.0, 0.5, 5.0).exp());
    wait(11.0);
});

let high = enter.call(1.2, consonance(587.0, 1175.0).peak());
wait(3.0);
let answer = enter.call(0.8, consonance(294.0, 587.0).peak());
for v in [walk, ground] { v.amp(ramp(0.034, 0.046, 4.0)); }
section("return", || { field.amp(ramp(0.02, 0.035, 5.0)); wait(8.0); });

release([field, crust, shower, high, walk]);
section("two left", || { wait(8.0); });

release([ground, answer]);
wait(6.0);
