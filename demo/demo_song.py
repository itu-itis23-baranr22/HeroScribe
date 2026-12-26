"""A short original rock song, synthesized in code, so the page can be tried without a file of your own."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 44100
BPM = 128
BEAT = 60 / BPM
A1 = 55.0

INTRO = [0, 0, 3, 5]
VERSE = [0, 0, 5, 3]
CHORUS = [8, 3, 10, 0]  # F C G A, in semitones above A
FORM = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8)]
RIFF = [(0, 0), (0.5, 0), (1, 12), (1.5, 0), (2, 10), (2.5, 0), (3, 7), (3.5, 5)]


def _lowpass(x: np.ndarray, cut: float) -> np.ndarray:
    spectrum = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    return np.fft.irfft(spectrum / np.sqrt(1 + (f / cut) ** 6), len(x))


def _string(freq: float, seconds: float, decay: float, partials: int = 14) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    tone = sum(np.sin(2 * np.pi * freq * h * t + h) * np.exp(-t * decay * (1 + 0.25 * h)) / h
               for h in range(1, partials + 1))
    edge = np.minimum(1, np.minimum(t / 0.002, (seconds - t) / 0.012))
    return tone * np.clip(edge, 0, 1)


def _kick() -> np.ndarray:
    t = np.arange(int(0.28 * RATE)) / RATE
    return np.sin(2 * np.pi * (48 * t + 9 * (1 - np.exp(-t * 32)))) * np.exp(-t * 14) + 0.25 * np.exp(-t * 900)


def _snare(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(0.22 * RATE)) / RATE
    return 0.6 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 26) + 0.55 * rng.standard_normal(len(t)) * np.exp(-t * 20)


def _cymbal(rng: np.random.Generator, seconds: float, decay: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    noise = rng.standard_normal(len(t))
    return (noise - _lowpass(noise, 6500)) * np.exp(-t * decay)


def stems() -> dict[str, np.ndarray]:
    """The song's parts as mono arrays: drums, bass and guitar."""
    rng = np.random.default_rng(7)
    bars = sum(n for _, n in FORM)
    total = int((bars * 4 * BEAT + 2.0) * RATE)
    out = {name: np.zeros(total) for name in ("drums", "bass", "guitar")}

    def put(name: str, beat: float, sound: np.ndarray, gain: float) -> None:
        start = int(round(beat * BEAT * RATE))
        out[name][start:start + len(sound)] += gain * sound[: total - start]

    kick, snare = _kick(), _snare(rng)
    hat, crash = _cymbal(rng, 0.09, 55), _cymbal(rng, 1.4, 3.2)
    first = 0
    for part, count in FORM:
        put("drums", first * 4, crash, 0.35)
        for i in range(count):
            at = (first + i) * 4
            root = {"intro": INTRO, "verse": VERSE, "chorus": CHORUS}[part][i % 4]
            kicks = (0, 1.5, 2, 2.5) if part == "chorus" else (0, 2, 2.5)
            fill = i == count - 1
            for b in kicks:
                put("drums", at + b, kick, 0.9)
            for b in (1, 3, *((3.25, 3.5, 3.75) if fill else ())):
                put("drums", at + b, snare, 0.6)
            for b in np.arange(0, 3 if fill else 4, 0.5):
                put("drums", at + b, hat, 0.28 if b % 1 == 0 else 0.18)
            for b in np.arange(0, 4, 0.5 if part == "chorus" else 1):
                length = 0.5 if part == "chorus" else 1
                low = root - 12 if root > 6 else root
                put("bass", at + b, _string(A1 * 2 ** (low / 12), length * BEAT * 0.95, 2.2, 6), 0.42)
            if part == "chorus":
                hits = [(0, 1.5), (1.5, 0.5), (2, 1), (3, 1)]
                for b, length in hits:
                    f = 2 * A1 * 2 ** (root / 12)
                    chord = sum(_string(f * r, length * BEAT * 0.97, 0.9) for r in (1, 1.5, 2))
                    put("guitar", at + b, _lowpass(np.tanh(2.6 * chord), 4200), 0.3)
            else:
                for b, step in RIFF:
                    note = _string(2 * A1 * 2 ** ((root + step) / 12), 0.5 * BEAT * 0.95, 1.6)
                    put("guitar", at + b, _lowpass(np.tanh(3.0 * note), 4600), 0.34)
        first += count
    return out


def write_demo_song(path: Path) -> Path:
    """Mix the parts to stereo and write them as FLAC."""
    parts = stems()
    left = parts["drums"] + parts["bass"] + 1.15 * parts["guitar"]
    right = parts["drums"] + parts["bass"] + 0.85 * parts["guitar"]
    mix = np.stack([left, right], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), 0.9 * mix / np.abs(mix).max(), RATE, format="FLAC", subtype="PCM_16")
    return path
