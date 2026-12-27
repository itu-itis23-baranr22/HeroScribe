"""Holes in the guitar chart where the stem plays on (SPEC 58): weak strums become notes, a held chord stays
one sustain, and what is quiet stays empty. Bass, drums and keys do not use it."""

import numpy as np

from chartgen.audio.onsets import HoleConfig, OnsetResult, fill_holes, loud_holes
from chartgen.chart.charter import build_expert_track
from chartgen.chart.instruments import GUITAR_ONSETS, GUITAR_REATTACKS, HOLE_SETTINGS
from chartgen.core.model import Instrument
from chartgen.core.timing import TempoEvent, TempoMap, TimeSignatureEvent

SR = 22050
SECONDS = 4.0
TEMPO = TempoMap([TempoEvent(0, 120.0)], [TimeSignatureEvent(0, 4, 4)], resolution=192)


def tone(level: float = 0.3) -> np.ndarray:
    t = np.arange(int(SECONDS * SR)) / SR
    return (level * sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((110.0, 220.0, 330.0), 1))).astype(np.float32)


def heard(*times: float, strength: float = 2.0) -> OnsetResult:
    return OnsetResult(np.array(times, dtype=float), np.full(len(times), strength))


def expert(monkeypatch, charted: OnsetResult, looser: OnsetResult, hole_config: HoleConfig | None):
    """Chart a steady tone with these onsets heard, so only what is done with them is tested."""
    monkeypatch.setattr(
        "chartgen.chart.charter.detect_onsets", lambda mono, samplerate, config: looser if config is GUITAR_REATTACKS else charted
    )
    track = build_expert_track(
        Instrument.GUITAR, tone(), TEMPO, SECONDS, onset_config=GUITAR_ONSETS, reattack_config=GUITAR_REATTACKS, hole_config=hole_config
    ).track
    lengths: dict[int, int] = {}
    for note in track.notes:
        lengths[note.tick] = max(lengths.get(note.tick, 0), note.length)
    return lengths


def test_only_guitar_fills_holes():
    assert set(HOLE_SETTINGS) == {Instrument.GUITAR}


def test_a_hole_is_long_and_loud():
    mono = tone()
    assert loud_holes(mono, np.array([0.5, 0.9, 2.0]), SECONDS, SR) == [(0.9, 2.0), (2.0, SECONDS)]
    mono[int(0.95 * SR) : int(2.0 * SR)] *= 0.05  # 26 dB down: ringing out, not playing
    assert loud_holes(mono, np.array([0.5, 0.9, 2.0]), SECONDS, SR) == [(2.0, SECONDS)]
    assert loud_holes(mono, np.empty(0), SECONDS, SR) == []


def test_the_strongest_weak_onsets_fill_a_hole_and_keep_their_distance():
    onsets = heard(1.0, 2.0)
    looser = OnsetResult(np.array([0.5, 1.05, 1.4, 1.5, 1.95]), np.array([9.0, 9.0, 1.0, 2.0, 9.0]))
    filled = fill_holes(onsets, looser, [(1.0, 2.0)])
    assert filled.times.tolist() == [1.0, 1.5, 2.0], "0.5 is outside; 1.05, 1.4 and 1.95 are too close to another"
    assert fill_holes(onsets, looser, []).times.tolist() == [1.0, 2.0]


def test_weak_strums_in_a_hole_become_notes(monkeypatch):
    charted, looser = heard(0.5, 2.5), heard(0.5, 1.0, 1.5, 2.0, 2.5)
    assert sorted(expert(monkeypatch, charted, looser, None)) == [192, 960]
    assert sorted(expert(monkeypatch, charted, looser, HoleConfig())) == [192, 384, 576, 768, 960]


def test_a_held_chord_is_not_cut_by_ripple_right_after_its_start(monkeypatch):
    """Hit Dalaşı, 2026-12-27: a chord ringing 2.3 s was cut after 0.4 s by a re-attack that got no note."""
    charted, looser = heard(0.5, 2.5), heard(0.5, 0.62, 2.5)  # 0.62 is too close to be a note of its own
    before = expert(monkeypatch, charted, looser, None)
    after = expert(monkeypatch, charted, looser, HoleConfig())
    assert before[192] == 0
    assert sorted(after) == [192, 960] and after[192] >= 3 * 192, "held until just before the next note"
