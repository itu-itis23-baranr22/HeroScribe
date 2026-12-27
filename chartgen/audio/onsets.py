"""Note onset detection on a single stem.

Stems contain bleed from other instruments, which an ordinary onset detector
turns into false notes. Two defences work together:

* a noise gate relative to the stem's own loud level, which removes quiet bleed;
* an adaptive threshold following local activity, which removes small peaks that
  ride on a busy passage.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import find_peaks

from chartgen.audio.io import ANALYSIS_SAMPLERATE

HOP_LENGTH = 256
N_FFT = 1024
ENVELOPE_LATENCY_S = 0.014
"""Envelope peaks trail the attack: measured 9 ms on clicks, 17-20 ms on plucked tones."""
_SILENT_RMS = 1e-4
_BEFORE_FRAMES = 6
_PEAK_FRAMES = 3


@dataclass(frozen=True)
class OnsetConfig:
    gate_db: float = -32.0
    """Frames quieter than this, relative to the stem's 95th percentile RMS, are gated."""
    threshold_window_s: float = 1.5
    """Length of the sliding window the adaptive threshold looks at."""
    threshold_mad_k: float = 3.0
    """How many median absolute deviations above the local median a peak must reach. Higher
    values cost real notes: at 6, a real guitar stem lost 13 points of a human chart's notes."""
    local_ratio: float = 1.75
    """A peak must also reach this multiple of the local median, which is what rejects
    stationary noise: its envelope has a high floor, a guitar's does not."""
    min_rise: float = 0.7
    """The level at a peak must reach this share of the level shortly before it. The end of a
    note can spike the envelope as well, but only an attack does not lose energy. Comparing
    with the level after the peak instead would reject short hits, which are gone by then."""
    floor_ratio: float = 0.08
    """Peaks below this fraction of the stem's strongest onsets are always rejected."""
    min_strength: float = 1.5
    """Absolute envelope floor. The envelope is level-independent, so sustained sounds leave
    ripple that a purely relative threshold would accept: steady tones stay below 0.1. Real
    music needs it this low: at 2.0, a real guitar stem lost 15 points of the human chart's
    notes."""
    min_gap_s: float = 0.05
    """Minimum distance between two detected onsets."""
    latency_s: float = ENVELOPE_LATENCY_S
    """Subtracted from every detected time."""


@dataclass(frozen=True)
class HoleConfig:
    """Where a stem plays on without a detected onset, and how such a hole is filled (SPEC 58)."""

    min_hole_s: float = 0.45
    """Onsets further apart than this leave a hole."""
    level_db: float = -12.0
    """A hole counts only if its median level is above this, relative to the stem's 95th percentile RMS:
    the instrument is really playing, not ringing out."""
    min_gap_s: float = 0.14
    """Minimum distance of a filled onset from every other onset."""


@dataclass(frozen=True)
class OnsetResult:
    times: np.ndarray
    strengths: np.ndarray


def onset_envelope(mono: np.ndarray, samplerate: int = ANALYSIS_SAMPLERATE) -> np.ndarray:
    """Return the spectral-flux onset strength, one value per :data:`HOP_LENGTH` samples."""
    return librosa.onset.onset_strength(
        y=mono, sr=samplerate, hop_length=HOP_LENGTH, n_fft=N_FFT
    )


def detect_onsets(
    mono: np.ndarray,
    samplerate: int = ANALYSIS_SAMPLERATE,
    config: OnsetConfig | None = None,
) -> OnsetResult:
    """Detect onsets in a mono stem. A silent stem yields no onsets."""
    cfg = config or OnsetConfig()
    empty = OnsetResult(np.empty(0), np.empty(0))
    if mono.size < N_FFT:
        return empty

    rms = librosa.feature.rms(y=mono, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    level = float(np.percentile(rms, 95))
    if level < _SILENT_RMS:
        return empty

    envelope = onset_envelope(mono, samplerate)
    frames = min(len(envelope), len(rms))
    envelope, rms = envelope[:frames].copy(), rms[:frames]

    # Look a few frames ahead so that the gate does not cut off the attack itself.
    gate_open = maximum_filter1d(rms, size=5, origin=-2) >= level * 10.0 ** (cfg.gate_db / 20.0)
    envelope[~gate_open] = 0.0

    window = max(3, int(cfg.threshold_window_s * samplerate / HOP_LENGTH)) | 1
    local_median = median_filter(envelope, size=window, mode="nearest")
    local_mad = median_filter(np.abs(envelope - local_median), size=window, mode="nearest")
    strong = envelope[envelope > 0]
    if strong.size == 0:
        return empty
    floor = max(cfg.floor_ratio * float(np.percentile(strong, 99)), cfg.min_strength)
    threshold = np.maximum(local_median + cfg.threshold_mad_k * local_mad, floor)
    threshold = np.maximum(threshold, cfg.local_ratio * local_median)

    distance = max(1, int(cfg.min_gap_s * samplerate / HOP_LENGTH))
    peaks, _ = find_peaks(envelope, height=threshold, distance=distance)
    before = rms[np.maximum(peaks - _BEFORE_FRAMES, 0)]
    around = np.array([rms[peak : peak + _PEAK_FRAMES].max() for peak in peaks])
    peaks = peaks[around >= cfg.min_rise * before] if peaks.size else peaks
    times = librosa.frames_to_time(peaks, sr=samplerate, hop_length=HOP_LENGTH) - cfg.latency_s
    keep = times >= 0
    return OnsetResult(times[keep], envelope[peaks][keep])


def loud_holes(
    mono: np.ndarray,
    times: np.ndarray,
    end_s: float,
    samplerate: int = ANALYSIS_SAMPLERATE,
    config: HoleConfig | None = None,
) -> list[tuple[float, float]]:
    """Return the stretches between ``times`` (and from the last one to ``end_s``) where the stem plays on."""
    cfg = config or HoleConfig()
    if times.size == 0 or mono.size < N_FFT:
        return []
    rms = librosa.feature.rms(y=mono, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    loud = float(np.percentile(rms, 95)) * 10.0 ** (cfg.level_db / 20.0)
    per_second = samplerate / HOP_LENGTH
    holes = []
    for start, end in zip(times, np.r_[times[1:], end_s]):
        if end - start <= cfg.min_hole_s:
            continue
        inside = rms[int(start * per_second) : int(end * per_second)]
        if inside.size and float(np.median(inside)) > loud:
            holes.append((float(start), float(end)))
    return holes


def fill_holes(
    onsets: OnsetResult, looser: OnsetResult, holes: list[tuple[float, float]], config: HoleConfig | None = None
) -> OnsetResult:
    """Add to ``onsets`` those of ``looser`` that fall in ``holes``, the strongest first.

    A looser threshold everywhere costs precision everywhere. In a hole the instrument is known to play and
    the chart is known to be empty, so the weaker evidence is worth taking only there.
    """
    cfg = config or HoleConfig()
    times, strengths = list(onsets.times), list(onsets.strengths)
    for start, end in holes:
        taken = [start, end]
        inside = np.flatnonzero((looser.times > start) & (looser.times < end))
        for index in inside[np.argsort(-looser.strengths[inside], kind="stable")]:
            time = float(looser.times[index])
            if min(abs(time - other) for other in taken) >= cfg.min_gap_s:
                taken.append(time)
                times.append(time)
                strengths.append(float(looser.strengths[index]))
    order = np.argsort(times, kind="stable")
    return OnsetResult(np.asarray(times)[order], np.asarray(strengths)[order])
