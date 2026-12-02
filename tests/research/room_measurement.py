"""Recompute the scalars the room generator takes from one published impulse response.

Without arguments it checks the York Minster W channel. For another room pass the
recording (path or --url), its SHA-256 and the response length in seconds.
"""
import argparse
import hashlib
import io
import struct
import urllib.request
import wave

import numpy as np

YORK_URL = "https://www.space-net.hosted.york.ac.uk/files/Minster1_000_WX_48k.wav"
YORK_SHA256 = "8c5640d240692d6c0673fe5e9a6cb6d8d7162ab2b172bf98dbeb2700a6b1570d"
YORK_LENGTH = 351360 / 48000


def read(data, channel):
    # The wave module reads only integer PCM; 32-bit float files are parsed directly.
    fmt = data.index(b"fmt ")
    tag, channels, rate = struct.unpack_from("<HHI", data, fmt + 8)
    bits = struct.unpack_from("<H", data, fmt + 22)[0]
    if tag == 0xFFFE:
        tag = struct.unpack_from("<H", data, fmt + 32)[0]
    if tag == 3:
        start = data.index(b"data") + 8
        size = struct.unpack_from("<I", data, start - 4)[0]
        samples = np.frombuffer(data[start:start + size], f"<f{bits // 8}")
        return samples.reshape(-1, channels)[:, channel].astype("f8"), rate
    with wave.open(io.BytesIO(data)) as wav:
        rate, width, channels = wav.getframerate(), wav.getsampwidth(), wav.getnchannels()
        raw = np.frombuffer(wav.readframes(wav.getnframes()), "u1")
    frames = raw.reshape(-1, channels, width)[:, channel].astype("i8")
    # Little-endian signed PCM of any width; 8-bit WAV is unsigned.
    value = sum(frames[:, k] << (8 * k) for k in range(width))
    if width == 1:
        return (value - 128).astype("f8"), rate
    sign = 1 << (8 * width - 1)
    return ((value ^ sign) - sign).astype("f8"), rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="?", type=argparse.FileType("rb"))
    parser.add_argument("--url", default=YORK_URL)
    parser.add_argument("--sha256", default=YORK_SHA256)
    parser.add_argument("--channel", type=int, default=0, help="0 is W in B-format files")
    parser.add_argument("--length", type=float, default=YORK_LENGTH, help="response seconds")
    parser.add_argument("--bands", action="store_true", help="fit late octave decays")
    args = parser.parse_args()
    with args.wav or urllib.request.urlopen(args.url, timeout=60) as source:
        data = source.read()
    if hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError("Unexpected recording SHA-256")
    x, rate = read(data, args.channel)
    # Windows in seconds, as used for York at 48 kHz: 120/121 samples, 80 ms.
    half = round(120 * rate / 48000)
    split = round(0.08 * rate)
    end = round(args.length * rate)
    p = np.argmax(abs(x))
    direct = sum(x[p - half:p + half + 1] ** 2)
    early = sum(x[p + half + 1:p + split] ** 2)
    late = sum(x[p + split:p + end] ** 2)
    # First reflected arrival above -20 dB relative to the direct peak.
    onset = half + 1 + np.flatnonzero(abs(x[p + half + 1:p + split]) >= 0.1 * abs(x[p]))[0]
    print(f"rate={rate} p={p} delay={onset / rate * 48000:.1f} samples at 48 kHz "
          f"({onset / rate * 1000:.3f} ms)")
    print(f"D_E={10 * np.log10(direct / (early + late)):.6f} dB")
    print(f"C80={10 * np.log10((direct + early) / late):.6f} dB")

    if args.bands:
        print("late fit (Hz, RT60 from T30 in s, R squared)")
        late = x[p + split:p + end]
        n = 1 << (2 * len(late) - 1).bit_length()
        fft = np.fft.rfft(late, n)
        f = np.fft.rfftfreq(n, 1 / rate)
        centers = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
        edges = np.r_[centers[0] / np.sqrt(2), np.sqrt(centers[:-1] * centers[1:]),
                      centers[-1] * np.sqrt(2)]
        for hz, lo, hi in zip(centers, edges[:-1], edges[1:]):
            if hi > rate / 2:
                print(f"{hz:g} above Nyquist")
                continue
            y = np.fft.irfft(fft * ((lo <= f) & (f < hi)), n)[:len(late)]
            edc = np.cumsum(y[::-1] ** 2)[::-1]
            db = 10 * np.log10(edc / edc[0])
            indices = np.flatnonzero((-35 <= db) & (db <= -5))
            t = indices / rate
            slope, intercept = np.polyfit(t, db[indices], 1)
            residual = db[indices] - (slope * t + intercept)
            r2 = 1 - np.var(residual) / np.var(db[indices])
            print(f"{hz:g} {-60 / slope:.4f} {r2:.6f}")


if __name__ == "__main__":
    main()
