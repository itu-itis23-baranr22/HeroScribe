"""The editor as an online demo: ``uvicorn demo.server:app``.

``chartgen edit`` is made for one person on their own computer. Here every visitor gets the same editor over a
private, temporary copy of the demo song, found by a random cookie, so nobody sees or undoes anyone else's edits.
The editor's own checks stay on; only the host name they accept changes, to the one Render gives the service.
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import shutil
import tempfile
import time
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

from chartgen.editor import server
from chartgen.editor.songs import SongLibrary
from chartgen.editor.stretch import CACHE_DIR
from demo.build_song import SONGS

REPO = "https://github.com/itu-itis23-baranr22/HeroScribe"
COOKIE = "heroscribe_demo"
IDLE_S = 45 * 60
MAX_VISITORS = 20
MAX_BODY = 256 * 1024
_TOKEN = re.compile(r"[0-9a-f]{32}")

HOST = os.environ.get("RENDER_EXTERNAL_HOSTNAME", "")
if HOST:
    server.ALLOWED_HOSTS[:] = [HOST]

_LINK = f'<a href="{REPO}" target="_blank" rel="noopener">HeroScribe on GitHub</a>'
_WAKING = "The demo server does not answer. It sleeps when nobody uses it: wait a minute, then reload the page."
PAGE_CHANGES: dict[str, list[tuple[str, str]]] = {
    "app.js": [
        (
            'Song folders in <span class="num">${esc(data.root)}</span>, built by HeroScribe.',
            "This is an online demo with one song, synthesized in code. Open it, play it and change anything: you work "
            f"on your own copy, which is deleted after {IDLE_S // 60} minutes without use. To chart your own songs, get {_LINK}.",
        ),
        ("the editor server is not reachable. Is chartgen edit still running?", _WAKING),
        ("Kept while chartgen edit runs and in a draft beside the songs; Save writes them to the song folder",
         "Kept in your temporary copy of the demo song; Save writes them to its song folder"),
    ],
    "api.js": [("The editor server is not reachable. Is `chartgen edit` still running?", _WAKING)],
    "index.html": [
        ("<title>HeroScribe editor</title>", "<title>HeroScribe editor demo</title>"),
        ("Widen the window, or zoom the page out with Ctrl and minus.</p>",
         f"Open this demo on a computer, or widen the window.</p><p>{_LINK}</p>"),
    ],
}
"""The words that only make sense on the owner's computer, and what the demo says instead."""
DEMO_CSS = """
/* The online demo: there is no game to copy to. */
.top .copy { display: none; }
.list .sub { max-width: 72ch; }
.list .sub a, .too-narrow a { color: inherit; text-decoration: underline; }
"""


def demo_page(target: Path) -> Path:
    """A copy of the editor's page with the demo's words. Raises if a sentence to replace is not there."""
    shutil.copytree(server.STATIC, target)
    for name, changes in PAGE_CHANGES.items():
        path = target / name
        text = path.read_text(encoding="utf-8")
        for old, new in changes:
            if text.count(old) != 1:
                raise RuntimeError(f"{name}: expected once, found {text.count(old)} times: {old!r}")
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8", newline="\n")
    with (target / "style.css").open("a", encoding="utf-8", newline="\n") as style:
        style.write(DEMO_CSS)
    return target


def _share(source: Path, target: Path) -> None:
    """Link to ``source``, or copy it where links are not allowed (Windows without developer mode)."""
    try:
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    except OSError:
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, target)


class Visitor:
    """One visitor's copy of the songs and the editor that serves it."""

    def __init__(self, parent: Path, songs: Path, page: Path) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="visitor-", dir=parent))
        self.seen = time.monotonic()
        for folder in SongLibrary(songs).folders():
            own = self.root / folder.name
            own.mkdir()
            for file in folder.iterdir():
                if file.suffix == ".ogg":
                    _share(file, own / file.name)  # never written by the editor
                elif file.is_file():
                    shutil.copy2(file, own / file.name)
        if (songs / CACHE_DIR).is_dir():
            _share(songs / CACHE_DIR, self.root / CACHE_DIR)
        self.app = server.create_app(SongLibrary(self.root), static=page)

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class Demo:
    """Sends ``/api`` to the visitor's own editor and everything else to one shared page."""

    def __init__(self, songs: Path = SONGS) -> None:
        if not SongLibrary(songs).folders():
            raise RuntimeError(f"No demo song in {songs}: run python -m demo.build_song first")
        self.songs = songs
        self.work = Path(tempfile.mkdtemp(prefix="heroscribe-demo-"))
        self.page = demo_page(self.work / "page")
        self.shared = server.create_app(SongLibrary(songs), static=self.page)
        self.visitors: dict[str, Visitor] = {}
        self.lock = asyncio.Lock()

    async def visitor(self, token: str) -> Visitor:
        async with self.lock:
            now = time.monotonic()
            idle = [key for key, one in self.visitors.items() if now - one.seen > IDLE_S]
            if token not in self.visitors and len(self.visitors) - len(idle) >= MAX_VISITORS:
                waiting = [key for key in self.visitors if key not in idle]
                idle.append(min(waiting, key=lambda key: self.visitors[key].seen))
            for key in idle:
                await asyncio.to_thread(self.visitors.pop(key).close)
            if token not in self.visitors:
                self.visitors[token] = await asyncio.to_thread(Visitor, self.work, self.songs, self.page)
            self.visitors[token].seen = now
            return self.visitors[token]

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            return
        path, headers = scope["path"], dict(scope["headers"])
        if path == "/healthz":
            await _answer(send, 200, b"ok")
            return
        if scope["method"] not in ("GET", "HEAD"):
            length = headers.get(b"content-length", b"")
            if not length.isdigit() or int(length) > MAX_BODY:
                await _answer(send, 413, b"request too large")
                return
        token, new = _token(headers)

        async def send_with_cookie(message) -> None:
            if new and message["type"] == "http.response.start":
                secure = "; Secure" if HOST else ""
                cookie = f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax{secure}"
                message = {**message, "headers": [*message.get("headers", []), (b"set-cookie", cookie.encode("ascii"))]}
            await send(message)

        app = (await self.visitor(token)).app if path.startswith("/api/") else self.shared
        await app(scope, receive, send_with_cookie)

    async def _lifespan(self, receive, send) -> None:
        while True:
            message = await receive()
            await send({"type": f"{message['type']}.complete"})
            if message["type"] == "lifespan.shutdown":
                shutil.rmtree(self.work, ignore_errors=True)
                return


def _token(headers: dict[bytes, bytes]) -> tuple[str, bool]:
    """The visitor's cookie, or a new one and True."""
    try:
        found = SimpleCookie(headers.get(b"cookie", b"").decode("latin-1")).get(COOKIE)
    except CookieError:
        found = None
    if found and _TOKEN.fullmatch(found.value):
        return found.value, False
    return secrets.token_hex(16), True


async def _answer(send, status: int, body: bytes) -> None:
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": body})


app = Demo()
