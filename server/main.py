"""服务入口：``python -m server.main``

环境变量：
- ``HOST``（默认 0.0.0.0）、``PORT``（默认 8000）
- ``TOTAL_BLOCKS``（默认 40）、``BLOCK_SIZE``（默认 8）
- ``MAX_BATCH_SLOTS``（默认 8）、``TICK_INTERVAL_MS``（默认 20）
- ``URGENCY_WINDOW_MS``（默认 120）、``TIME_SCALE``（默认 1，测试用 0）
"""
from __future__ import annotations

import asyncio
import logging
import os
import pathlib

from .http_server import App
from .scheduler import Scheduler, SchedulerConfig


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


async def amain() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = SchedulerConfig(
        total_blocks=_env_int("TOTAL_BLOCKS", 40),
        block_size=_env_int("BLOCK_SIZE", 8),
        max_batch_slots=_env_int("MAX_BATCH_SLOTS", 8),
        tick_interval_ms=_env_float("TICK_INTERVAL_MS", 20.0),
        urgency_window_ms=_env_float("URGENCY_WINDOW_MS", 120.0),
        time_scale=_env_float("TIME_SCALE", 1.0),
    )
    scheduler = Scheduler(config)
    scheduler.start()

    web_root = str(pathlib.Path(__file__).resolve().parent.parent / "web")
    app = App(scheduler, web_root)
    host = os.environ.get("HOST", "0.0.0.0")
    port = _env_int("PORT", 8000)
    await app.start(host, port)
    try:
        await app.serve_forever()
    finally:
        app.close()
        await scheduler.stop()


if __name__ == "__main__":
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        pass
