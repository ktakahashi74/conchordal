// Line

room("both", "r1_reactor_hall");
output_gain(2.0);
temporal_basin(1.6, 2.4);
meter_stability(0.55);

let line = harmonic().seek_consonance()
    .modes(harmonic_modes().count(8)).amp(0.046).brightness(0.0).attack_noise(-12.0)
    .unison(3).spread(0.3333333)
    .temperature(0.0).move_cost(0.11).proposal_interval(1.6)
    .reattack_above(0).leave_self_out().adsr(0.02, 12.0, 0.55, 2.2);
let moss = flora().amp(0.035).fade(6.0)
    .reattack().rest_on_habituation(0.25).respond_to_onsets(16);
let lichen = flora().resonant().amp(0.025).fade(8.0)
    .reattack().rest_on_habituation(0.25);

let field = place(moss, random(98.0, 1568.0));
wait(2.0);
let first = place(line, consonance(147.0, 587.0).peak());
section("germination", || { wait(16.0); });

release(first);
section("absence", || { wait(12.0); });
let second = place(line, consonance(147.0, 587.0).peak());
section("second light", || { field.amp(0.04); wait(15.0); });

let crust = place(lichen, consonance(392.0, 3136.0));
section("canopy", || { field.amp(0.05); wait(16.0); });

release(second);
section("absence", || { wait(12.0); });
let third = place(line, consonance(147.0, 587.0).peak());
release(crust);
section("after", || { field.amp(0.04); wait(11.0); });

release([field, third]);
wait(3.0);
