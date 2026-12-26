"""The online demo (demo/): every visitor has a private copy, and the page's changed sentences are still there."""

from __future__ import annotations

import asyncio

import httpx
import pytest

pytest.importorskip("fastapi")

from chartgen.editor import server  # noqa: E402


@pytest.fixture
def demo(tmp_path, monkeypatch):
    songs = tmp_path / "songs"
    folder = songs / "Someone - Song"
    folder.mkdir(parents=True)
    (folder / "notes.chart").write_text("[Song]\n{\n}\n", encoding="utf-8")
    (folder / "song.ini").write_text("[song]\nname = Song\nartist = Someone\n", encoding="utf-8")
    monkeypatch.setattr("demo.build_song.SONGS", songs)
    import demo.server as module

    return module, module.Demo(songs)


def test_visitors_get_separate_copies_and_a_cookie(demo):
    module, app = demo

    async def run():
        transport = httpx.ASGITransport(app=app)
        tokens = []
        for _ in range(2):
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                assert "HeroScribe" in (await client.get("/")).text
                tokens.append(client.cookies[module.COOKIE])
                assert (await client.get("/api/songs")).json()["songs"][0]["name"] == "Song"
        return tokens

    first, second = asyncio.run(run())
    assert first != second
    assert app.visitors[first].root != app.visitors[second].root


def test_the_oldest_visitor_makes_room(demo, monkeypatch):
    module, app = demo
    monkeypatch.setattr(module, "MAX_VISITORS", 2)

    async def run():
        roots = [(await app.visitor(token * 32)).root for token in "abc"]
        return roots

    roots = asyncio.run(run())
    assert set(app.visitors) == {"b" * 32, "c" * 32}
    assert not roots[0].exists() and roots[2].exists()


def test_the_page_says_it_is_a_demo(demo, tmp_path):
    module, _ = demo
    page = module.demo_page(tmp_path / "page")
    assert module.REPO in (page / "app.js").read_text(encoding="utf-8")
    assert "still running" not in (page / "api.js").read_text(encoding="utf-8")
    assert module.REPO not in (server.STATIC / "app.js").read_text(encoding="utf-8")
