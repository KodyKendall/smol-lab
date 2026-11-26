"""FastAPI app: OpenAI-compatible API + lab API + the single-page UI."""
from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .db import RunStore
from .lab_api import router as lab_router
from .models import Registry
from .openai_api import router as openai_router
from .worker import Worker

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")


def create_app(registry: Registry | None = None, store: RunStore | None = None,
               preload: list[str] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.worker = Worker()
        app.state.registry = registry or Registry()
        app.state.store = store or RunStore()
        for model_id in preload or []:
            print(f"[smol-lab] loading {model_id}...", flush=True)
            await app.state.worker.call(app.state.registry.engine, model_id)
        print(f"[smol-lab] run log: {app.state.store.path}", flush=True)
        yield
        app.state.worker.shutdown()

    app = FastAPI(title="smol-lab", version=__version__, lifespan=lifespan,
                  description="OpenAI-compatible SmolLM3 server with an LLM inspector.")
    # Local tool: let browser-based chat UIs on other ports call the API.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])
    app.include_router(openai_router)
    app.include_router(lab_router)

    @app.get("/health")
    async def health():
        return {"ok": True, "version": __version__, "loaded": app.state.registry.loaded()}

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def main():
    p = argparse.ArgumentParser(description="smol-lab: OpenAI-compatible SmolLM3 server + LLM inspector")
    p.add_argument("--host", default="127.0.0.1",
                   help="Use 0.0.0.0 so Docker apps (e.g. LibreChat) can reach it")
    p.add_argument("--port", type=int, default=None,
                   help="Default: 8765, or the next free port if it is taken")
    p.add_argument("--preload", default="smollm3",
                   help="Comma-separated model ids to load at startup ('' for none)")
    p.add_argument("--db", default=None, help="SQLite path (default ~/.smol-lab/runs.sqlite3)")
    args = p.parse_args()

    import uvicorn
    port = args.port or _free_port(args.host, 8765)
    preload = [m for m in args.preload.split(",") if m]
    app = create_app(store=RunStore(args.db) if args.db else None, preload=preload)
    shown = "localhost" if args.host == "0.0.0.0" else args.host
    print(f"[smol-lab] UI:  http://{shown}:{port}")
    print(f"[smol-lab] API: http://{shown}:{port}/v1   (OpenAI-compatible)")
    uvicorn.run(app, host=args.host, port=port, log_level="warning")


def _free_port(host: str, start: int, tries: int = 50) -> int:
    import socket
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port in {start}-{start + tries - 1}; pass --port")


if __name__ == "__main__":
    main()
