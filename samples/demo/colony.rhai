// Colony

output_gain(-3.0);
temporal_basin(2.0, 3.0);
harmonic_rhythm(1);
set_roughness_aversion(8.0);

let voice = harmonic().brain("drone")
    .modes(harmonic_modes().count(6)).brightness(0.2).amp(0.035).sustain_drive(10.0)
    .adsr(0.08, 0.45, 0.5, 0.45)
    .endurance(1.0).recovery(0.6).consonance_viability(-0.05, 0.45)
    .respawn_background_death_rate(0.03)
    .respawn_consonance().respawn_spacing(10.0)
    .respawn_settle(consonance(68.0, 824.0));

let colony = [];
for i in 0..16 {
    colony.push(place(voice, at(237.0)));
    wait(0.4);
}
wait(109.6);
for member in colony {
    release(member);
}
wait(4.0);
