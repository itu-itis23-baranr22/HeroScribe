# Online demo of the editor

The web editor with one synthesized song, for Render's free plan. Every visitor edits a private, temporary copy.

| Setting | Value |
|:--|:--|
| Build command | `pip install ".[editor]" && python -m demo.build_song` |
| Start command | `uvicorn demo.server:app --host 0.0.0.0 --port $PORT --no-access-log` |
| Health check path | `/healthz` |
| Environment | `PYTHON_VERSION=3.12.12` |

On your own computer: `python -m demo.build_song`, then `uvicorn demo.server:app --port 8765` and open http://127.0.0.1:8765.

The demo cannot chart an uploaded song: stem separation needs far more memory than the free plan has.
