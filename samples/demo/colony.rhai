// Colony

output_gain(-2.5);
temporal_basin(2.0, 3.0);
harmonic_rhythm(1);
set_roughness_aversion(8.0);

let voice = harmonic()
    .modes(harmonic_modes().count(6)).brightness(0.2).amp(0.035).sustain_drive(10.0)
    .adsr(0.12, 12.0, 0.30, 0.85)
    .endurance(1.0).recovery(0.6).consonance_viability(-0.05, 0.45).viability_scope("total")
    .respawn_background_death_rate(0.03)
    .respawn_consonance().respawn_spacing(210.0)
    .respawn_settle(consonance(98.0, 824.0));

let colony = [];
for i in 0..8 {
    colony.push(place(voice, at(237.0)));
    wait(0.4);
}
wait(82.8);
release(colony);
wait(4.0);
