// Rain

room("presentation");
output_gain(6.0);
temporal_basin(1.6, 2.4);
meter_stability(0.55);

let moss = flora().amp(0.035).fade(6.0)
    .reattack().rest_on_habituation(0.25).respond_to_onsets(8);
let lichen = flora().resonant().amp(0.025).fade(8.0)
    .reattack().rest_on_habituation(0.25);
let rainfall = rain().amp(0.012).sway(2).objects(4).fade(4)
    .leave_drops_out().objects_follow_drops().ring(2)
    .width(0.0052).impact_modes(harmonic_modes()).object_modes(harmonic_modes())
    .follow_meter(2.0);

let field = place(moss, random(98.0, 1568.0));
wait(1.5);
let shower = place(rainfall.rate(0.5), consonance(150.0, 3520.0));
section("germination", || {
    shower.rate(ramp(0.5, 6.0, 33.0).exp());
    wait(34.0);
});

let crust = place(lichen, consonance(392.0, 3136.0));
section("canopy", || { field.amp(0.05); wait(30.0); });

section("thinning", || { field.amp(0.04); wait(12.5); });

release([crust, shower]);
wait(6.0);
release(field);
wait(3.0);
