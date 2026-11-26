"""One background thread owns all model work.

MLX (and the KV cache) must not be used from several threads at once, so every
model call is queued onto a single worker. Async request handlers await results
or consume a stream of events from it.
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

_DONE = object()


class Worker:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smol-model")

    async def call(self, fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, lambda: fn(*args, **kwargs))

    async def stream(self, job):
        """Run job(emit, cancel) on the worker; yield every event it emits.
        If the consumer stops early (client disconnected), `cancel` is set."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()

        def emit(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def run():
            try:
                job(emit, cancel)
            except Exception as e:  # surfaced to the consumer as an event
                emit({"type": "error", "error": e})
            finally:
                emit(_DONE)

        loop.run_in_executor(self.executor, run)
        try:
            while True:
                event = await queue.get()
                if event is _DONE:
                    return
                yield event
        finally:
            cancel.set()

    def shutdown(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
