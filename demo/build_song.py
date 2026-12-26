"""Build the demo's song folder: ``python -m demo.build_song``. Runs once, when the demo is deployed.

The song is written in code (``demo_song.py``) and its true parts stand in for Demucs, so no recording is
shipped and torch is not needed. The slowed-down copies for "Keep pitch" are made here too, because the free
server has too little memory and processor time to make them while someone waits.
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from chartgen.audio.io import AudioData
from chartgen.audio.separation import STEM_NAMES
from chartgen.core.model import Instrument, SongMetadata
from chartgen.editor.stretch import CACHE_DIR, SPEEDS, stretched
from chartgen.pipeline import BuildConfig, build_song
from demo.demo_song import RATE, stems, write_demo_song

SONGS = Path(__file__).with_name("songs")
LEVEL = 0.6
"""Brings the parts to about the level that Demucs gives them."""


class TrueParts:
    """HeroScribe's separator interface, answered with the parts the song was made from."""

    cache_id = "none-synthesized-parts"

    def separate(self, audio: AudioData) -> tuple[int, dict[str, np.ndarray]]:
        parts = stems()
        silence = np.zeros(audio.frames)
        return RATE, {
            name: np.repeat(LEVEL * parts.get(name, silence)[:, None], 2, axis=1).astype(np.float32)
            for name in STEM_NAMES
        }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    shutil.rmtree(SONGS, ignore_errors=True)
    with tempfile.TemporaryDirectory() as work:
        source = write_demo_song(Path(work) / "HeroScribe - Demo Song.flac")
        result = build_song(
            BuildConfig(
                input_path=source,
                metadata=SongMetadata(name="Demo Song", artist="HeroScribe", charter="HeroScribe"),
                instruments=frozenset(Instrument),
                output_dir=SONGS,
                cache_dir=Path(work) / "stems",
            ),
            TrueParts(),
        )
    for file in sorted(result.folder.glob("*.ogg")):
        for speed in SPEEDS:
            stretched(file, speed, SONGS / CACHE_DIR / "stretch")
    print(f"Demo song ready: {result.folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
