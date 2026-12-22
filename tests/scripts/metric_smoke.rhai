// Short metric Tones repeat until the scope releases them.
section("pulse", || {
    place(sine().amp(0.3).metric().adsr(0.01, 0.1, 0.0, 0.2), at(440.0).count(3));
    wait(2.0);
});
