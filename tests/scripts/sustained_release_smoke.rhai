// A sustained chord takes a live patch and is released before the score ends.
section("chord", || {
    let chord = place(harmonic().amp(0.2).brightness(0.9), at(220.0).count(3));
    wait(0.5);
    chord.amp(0.1);
    chord.freq(330.0);
    wait(0.5);
    release(chord);
    wait(0.2);
});
