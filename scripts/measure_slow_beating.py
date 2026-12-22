#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy==2.5.5",
#   "scipy==1.18.1",
#   "sottek-hearing-model @ https://github.com/mlotinga/sottek-hearing-model/archive/fe8378dd03bb138c150f3dfc01bad72b0a75cf15.zip",
# ]
# ///
"""Measure fluctuation strength and roughness in level-matched, offline renders.

Codex specified the reference signals and fixed test tones. Only Colony uses
its ecology to choose pitches. Controls and current use conchordal-render.
Archive reads the saved base_<seed> and new_<seed> WAV/JSONL pairs.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
from scipy.signal import hilbert
from sottek_hearing_model import shm_fluctuation_ecma, shm_roughness_ecma

RATE = 48_000
RMS_PA = 20e-6 * 10 ** (60 / 20)
PAIR_HZ = 237.0
FIELDS = [
    "case", "seed", "start_s", "end_s", "channels", "input_sha256",
    "raw_rms", "pa_per_input_unit", "f90_vacil_hms", "r90_asper_hms",
    "habitat_r50", "habitat_r90", "habitat_known_hops", "habitat_unknown_hops",
    "habitat_rows_sha256", "envelope_peak_hz",
]


def wav_window(path, start, end):
    with wave.open(str(path)) as wav:
        if wav.getsampwidth() != 2 or wav.getframerate() != RATE:
            raise ValueError(f"Expected 16-bit {RATE} Hz PCM in {path}")
        channels = wav.getnchannels()
        wav.setpos(start * RATE)
        raw = wav.readframes((end - start) * RATE)
    if len(raw) != (end - start) * RATE * channels * 2:
        raise ValueError(f"Incomplete {start}–{end}s window in {path}")
    pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(float) / 32768
    return pcm.squeeze(axis=1) if channels == 1 else pcm, hashlib.sha256(raw).hexdigest()


def habitat_window(path, start, end, seed):
    values = []
    unknown = 0
    digest = hashlib.sha256()
    with path.open("rb") as records:
        first = json.loads(next(records))
        if first.get("type") != "meta" or first.get("seed") != seed:
            raise ValueError(f"Expected seed {seed} in {path}")
        for line in records:
            if b'"habitat_sensation"' not in line:
                continue
            row = json.loads(line)
            if row.get("type") != "habitat_sensation":
                continue
            if row["time_sec"] >= end:
                break
            if row["time_sec"] >= start:
                digest.update(line)
                if row["roughness01"] is None:
                    unknown += 1
                else:
                    values.append(row["roughness01"])
    if not values:
        raise ValueError(f"No measured habitat hops in {path}, {start}–{end}s")
    median, upper = np.percentile(values, [50, 90])
    return {"habitat_r50": median, "habitat_r90": upper, "habitat_known_hops": len(values),
            "habitat_unknown_hops": unknown, "habitat_rows_sha256": digest.hexdigest()}


def measure(label, seed, start, end, pcm, digest):
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    if channels not in (1, 2):
        raise ValueError("The model supports mono and stereo inputs")
    rms = np.sqrt(np.mean(pcm ** 2))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("A finite, nonzero RMS is required for a level-matched stimulus")
    gain = RMS_PA / rms
    pascals = pcm * gain
    kwargs = dict(samp_rate_in=RATE, parallel_cores=1, wait_bar=False, out_plot=False,
                  soundfield="free_frontal", binaural=(channels == 2))
    suffix = "_bin" if channels == 2 else ""
    fluctuation = shm_fluctuation_ecma(pascals, **kwargs)["fluctuation90pc" + suffix].item()
    roughness = shm_roughness_ecma(pascals, **kwargs)["roughness90pc" + suffix].item()
    if not np.all(np.isfinite([fluctuation, roughness])):
        raise ValueError(f"Nonfinite model output: {label}")
    return {"case": label, "seed": seed, "start_s": start, "end_s": end,
            "channels": channels, "input_sha256": digest, "raw_rms": rms,
            "pa_per_input_unit": gain, "f90_vacil_hms": fluctuation, "r90_asper_hms": roughness}


def renderer_outputs(exe, scene, config, work, seed):
    wav, report = work / "out.wav", work / "out.jsonl"
    env = os.environ.copy()
    env.pop("CONCHORDAL_LIMITER", None)
    env["RUST_LOG"] = "warn"
    subprocess.run([exe, scene, "--config", config, "--seed", str(seed),
                    "-o", wav, "--report", report], cwd=work, env=env, check=True,
                   stdout=subprocess.DEVNULL)
    return wav, report


def dry_tone(exe, work, tag, delta, amplitude):
    config, scene = work / "control.toml", work / "control.rhai"
    config.write_text("[audio]\nsample_rate = 48000\nlimiter = 'none'\noutput_gain_db = 0\n")
    score = ['room("off");',
             f"let tone = sine().anchor().sustain().amp({amplitude}).adsr(0.01, 0.0, 1.0, 0.05);",
             f"place(tone, at({PAIR_HZ}));"]
    if delta:
        score.append(f"place(tone, at({PAIR_HZ + delta:.12f}));")
    score.append("wait(12.0);")
    scene.write_text("\n".join(score) + "\n")
    wav, report = renderer_outputs(exe, scene, config, work, 1)
    pcm, digest = wav_window(wav, 2, 10)
    row = measure("pair-" + tag, 1, 2, 10, pcm, digest)
    row.update(habitat_window(report, 2, 10, 1))
    if delta:
        envelope = np.abs(hilbert(pcm))
        spectrum = abs(np.fft.rfft((envelope - envelope.mean()) * np.hanning(len(envelope))))
        rates = np.fft.rfftfreq(len(envelope), 1 / RATE)
        band = (rates >= 0.5) & (rates <= 90)
        row["envelope_peak_hz"] = rates[band][np.argmax(spectrum[band])]
    return row


def controls(exe, work):
    time = np.arange(8 * RATE) / RATE
    for tag, hz in [("steady", 0), ("am4", 4), ("am70", 70)]:
        carrier = np.sin(2 * np.pi * 1000 * time)
        pcm = carrier * (1 + np.sin(2 * np.pi * hz * time))
        yield measure("reference-" + tag, "", 0, 8, pcm,
                      hashlib.sha256(pcm.astype("<f8").tobytes()).hexdigest())

    levels = {}
    amplitude = 0.06
    for tag, delta in [("single", 0), ("10c", PAIR_HZ * (2 ** (10 / 1200) - 1)),
                       ("4hz", 4), ("70hz", 70)]:
        row = dry_tone(exe, work, tag, delta, amplitude)
        levels[tag] = row["raw_rms"]
        yield row
    yield dry_tone(exe, work, "single-matched", 0, amplitude * levels["10c"] / levels["single"])


def colonies(args, work):
    start, end = 30, 60
    for seed in args.seeds:
        if args.group == "archive":
            cases = [(tag, args.archive / f"{tag}_{seed}.wav", args.archive / f"{tag}_{seed}.jsonl")
                     for tag in ("base", "new")]
        else:
            config = work / "colony.toml"
            config.write_text("[audio]\nsample_rate = 48000\n")
            wav, report = renderer_outputs(args.renderer, args.score, config, work, seed)
            cases = [("current", wav, report)]
        for tag, wav, report in cases:
            pcm, digest = wav_window(wav, start, end)
            row = measure("colony-" + tag, seed, start, end, pcm, digest)
            row.update(habitat_window(report, start, end, seed))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["controls", "archive", "current"])
    parser.add_argument("--renderer", type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.group != "archive":
        if args.renderer is None:
            parser.error("--renderer is required for native renders")
        args.renderer = args.renderer.resolve(strict=True)
    if args.group == "current":
        if args.score is None:
            parser.error("--score is required for the current piece")
        args.score = args.score.resolve(strict=True)
    if args.group == "archive" and args.archive is None:
        parser.error("--archive must name the saved seeds directory")
    with tempfile.TemporaryDirectory(prefix="slow-beat-render-") as folder, args.output.open("x", newline="") as out:
        work = Path(folder)
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        rows = controls(args.renderer, work) if args.group == "controls" else colonies(args, work)
        for row in rows:
            writer.writerow(row)
            out.flush()
            print(row["case"], row["seed"], row["f90_vacil_hms"], row["r90_asper_hms"],
                  row.get("habitat_r50"), flush=True)


if __name__ == "__main__":
    main()

