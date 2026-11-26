"""仅依赖标准库的异步 HTTP/1.1 服务器。

提供：
- JSON API（提交 / 取消 / 状态 / 重置）
- SSE 流：``/requests/{id}/stream``（单请求逐 token 流）、``/events``（全局事件）
- 静态网页（``/web`` 目录）

客户端在 SSE 连接上断开会被立刻检测到，并等价于取消该请求 ——
这也是“取消后资源回收”的一条触发路径。
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from .scheduler import Scheduler

log = logging.getLogger("httpserver")

MAX_BODY = 64 * 1024
SSE_HEARTBEAT_SECONDS = 15.0


@dataclass
class HTTPRequest:
    method: str
    path: str
    headers: dict
    body: bytes


class App:
    def __init__(self, scheduler: Scheduler, web_root: str) -> None:
        self.scheduler = scheduler
        self.web_root = web_root
        self._server: Optional[asyncio.AbstractServer] = None

    async def start(self, host: str, port: int) -> None:
        self._server = await asyncio.start_server(
            self._handle_connection, host, port)
        sock = self._server.sockets[0].getsockname()
        log.info("推理服务监听 http://%s:%s", sock[0], sock[1])

    async def serve_forever(self) -> None:
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    def close(self) -> None:
        if self._server:
            self._server.close()

    # ------------------------------------------------------------------ #
    # 连接与请求解析
    # ------------------------------------------------------------------ #
    async def _handle_connection(self, reader: asyncio.StreamReader,
                                 writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        # 同一个 StreamReader 不能有两个协程并发 readline()；
        # 连接内所有读取（请求解析 + SSE 期间的断连探测）都经此锁串行化。
        read_lock = asyncio.Lock()
        disconnect_event = asyncio.Event()

        async def watch_transport() -> None:
            # 传输层关闭/EOF 时立即置位；不读取任何数据，故不与业务读取冲突。
            # 轮询作为兜底，transport 回调负责低延迟。
            transport = writer.transport
            orig_eof = getattr(transport, "eof_received", None)

            def _on_eof(*_a, **_kw):
                disconnect_event.set()
                if callable(orig_eof):
                    return orig_eof()
                return None

            try:
                transport.eof_received = _on_eof
            except Exception:
                pass
            try:
                while not disconnect_event.is_set():
                    if transport.is_closing() or reader.at_eof():
                        disconnect_event.set()
                        return
                    await asyncio.sleep(0.05)
            except Exception:
                disconnect_event.set()

        watcher = asyncio.create_task(watch_transport())
        try:
            while True:
                async with read_lock:
                    line = await reader.readline()
                if not line:
                    break
                try:
                    method, raw_path, _version = line.decode().rstrip(
                        "\r\n").split(" ", 2)
                except ValueError:
                    await self._send_simple(writer, 400, b"bad request")
                    break
                path = raw_path.split("?", 1)[0]
                headers: dict = {}
                while True:
                    async with read_lock:
                        hline = await reader.readline()
                    if hline in (b"\r\n", b"", b"\n"):
                        break
                    if b":" in hline:
                        k, v = hline.decode().split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                body = b""
                length = int(headers.get("content-length", 0) or 0)
                if length:
                    if length > MAX_BODY:
                        await self._send_simple(writer, 413, b"body too large")
                        break
                    async with read_lock:
                        body = await reader.readexactly(length)
                close = headers.get("connection", "").lower() == "close"
                await self._route(method, path, headers, body, reader, writer,
                                  read_lock, disconnect_event)
                if close:
                    break
        except (asyncio.IncompleteReadError, ConnectionResetError,
                BrokenPipeError):
            pass
        except Exception:
            log.exception("连接处理异常 peer=%s", peer)
        finally:
            watcher.cancel()
            disconnect_event.set()
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionError, RuntimeError):
                pass

    async def _route(self, method: str, path: str, headers: dict,
                     body: bytes, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter,
                     read_lock: asyncio.Lock,
                     disconnect_event: asyncio.Event) -> None:
        # ---------- 静态资源 ----------
        if method == "GET" and (path == "/" or path == "/index.html"):
            return await self._serve_static(writer, "index.html")
        if method == "GET" and path.startswith("/static/"):
            return await self._serve_static(
                writer, path[len("/static/"):])

        # ---------- JSON API ----------
        if method == "POST" and path == "/requests":
            return await self._handle_submit(writer, body)
        if method == "POST" and path.startswith("/requests/") \
                and path.endswith("/cancel"):
            return await self._handle_cancel(writer, path)
        if method == "GET" and path == "/state":
            return self._send_json(writer, 200, self.scheduler.get_state())
        if method == "POST" and path == "/reset":
            self.scheduler.reset()
            return self._send_json(writer, 200, {"ok": True})

        # ---------- SSE ----------
        if method == "GET" and path.startswith("/requests/") \
                and path.endswith("/stream"):
            return await self._handle_request_stream(
                writer, path, disconnect_event)
        if method == "GET" and path == "/events":
            return await self._handle_global_events(writer, disconnect_event)

        await self._send_simple(writer, 404, b"not found")

    # ------------------------------------------------------------------ #
    # JSON API handlers
    # ------------------------------------------------------------------ #
    async def _handle_submit(self, writer: asyncio.StreamWriter,
                             body: bytes) -> None:
        try:
            payload = json.loads(body or b"{}")
            prompt_tokens = int(payload["prompt_tokens"])
            max_tokens = int(payload.get("max_tokens", 8))
            sla_ms = float(payload.get("sla_ms", 500))
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
            return self._send_json(writer, 400, {"error": f"参数错误: {e}"})
        if not (1 <= prompt_tokens <= 10_000) or not (1 <= max_tokens <= 256) \
                or not (10 <= sla_ms <= 60_000):
            return self._send_json(writer, 400,
                                   {"error": "参数超出允许范围"})
        req = self.scheduler.submit(prompt_tokens, max_tokens, sla_ms)
        self._send_json(writer, 202, {
            "request_id": req.id,
            "stream_url": f"/requests/{req.id}/stream",
        })

    async def _handle_cancel(self, writer: asyncio.StreamWriter,
                             path: str) -> None:
        rid = self._extract_id(path, "/requests/", "/cancel")
        if rid is None:
            return self._send_json(writer, 400, {"error": "bad request id"})
        ok = self.scheduler.cancel(rid, reason="user_cancel")
        self._send_json(writer, 200 if ok else 409,
                        {"ok": ok, "request_id": rid})

    # ------------------------------------------------------------------ #
    # SSE handlers
    # ------------------------------------------------------------------ #
    def _write_sse_header(self, writer: asyncio.StreamWriter) -> None:
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream; charset=utf-8\r\n"
            b"Cache-Control: no-cache\r\n"
            b"Connection: keep-alive\r\n"
            b"X-Accel-Buffering: no\r\n"
            b"\r\n"
        )

    async def _handle_request_stream(self, writer: asyncio.StreamWriter,
                                     path: str,
                                     disconnect_event: asyncio.Event) -> None:
        rid = self._extract_id(path, "/requests/", "/stream")
        req = self.scheduler._all.get(rid) if rid is not None else None
        if req is None:
            return await self._send_simple(writer, 404, b"unknown request")

        self._write_sse_header(writer)
        await writer.drain()

        try:
            while True:
                if disconnect_event.is_set():
                    # 浏览器关掉流 = 取消请求；调度器只回收它自己的资源
                    self.scheduler.cancel(rid, reason="client_disconnect")
                    break
                try:
                    event = await asyncio.wait_for(
                        req.event_queue.get(),
                        timeout=SSE_HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    if disconnect_event.is_set():
                        self.scheduler.cancel(
                            rid, reason="client_disconnect")
                        break
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
                    continue
                writer.write(f"event: {event['type']}\n".encode())
                writer.write(b"data: " + json.dumps(
                    event, ensure_ascii=False).encode() + b"\n\n")
                await writer.drain()
                if event["type"] in ("finished", "canceled", "rejected",
                                     "reset"):
                    break
        except (ConnectionResetError, BrokenPipeError):
            self.scheduler.cancel(rid, reason="client_disconnect")

    async def _handle_global_events(self, writer: asyncio.StreamWriter,
                                    disconnect_event: asyncio.Event) -> None:
        q = self.scheduler.subscribe()
        self._write_sse_header(writer)
        await writer.drain()
        try:
            while not disconnect_event.is_set():
                try:
                    event = await asyncio.wait_for(
                        q.get(), timeout=SSE_HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    if disconnect_event.is_set():
                        break
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
                    continue
                writer.write(f"event: {event['type']}\n".encode())
                writer.write(b"data: " + json.dumps(
                    event, ensure_ascii=False).encode() + b"\n\n")
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            self.scheduler.unsubscribe(q)

    # ------------------------------------------------------------------ #
    # 静态资源与通用响应
    # ------------------------------------------------------------------ #
    async def _serve_static(self, writer: asyncio.StreamWriter,
                            rel: str) -> None:
        import os
        # 防目录穿越
        rel = rel.lstrip("/")
        full = os.path.normpath(os.path.join(self.web_root, rel))
        if not full.startswith(os.path.abspath(self.web_root)) or \
                not os.path.isfile(full):
            return await self._send_simple(writer, 404, b"not found")
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".svg": "image/svg+xml",
        }.get(os.path.splitext(full)[1], "application/octet-stream")
        with open(full, "rb") as f:
            data = f.read()
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            + f"Content-Type: {ctype}\r\n".encode()
            + f"Content-Length: {len(data)}\r\n".encode()
            + b"Cache-Control: no-store\r\n\r\n"
        )
        writer.write(data)
        await writer.drain()

    def _send_json(self, writer: asyncio.StreamWriter,
                   status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode()
        reason = {200: "OK", 202: "Accepted", 400: "Bad Request",
                  404: "Not Found", 409: "Conflict", 413: "Payload Too Large",
                  500: "Internal Server Error"}.get(status, "OK")
        writer.write(
            f"HTTP/1.1 {status} {reason}\r\n".encode()
            + b"Content-Type: application/json; charset=utf-8\r\n"
            + f"Content-Length: {len(data)}\r\n".encode()
            + b"Connection: keep-alive\r\n\r\n"
        )
        writer.write(data)

    async def _send_simple(self, writer: asyncio.StreamWriter,
                           status: int, text: bytes) -> None:
        reason = {400: "Bad Request", 404: "Not Found",
                  413: "Payload Too Large"}.get(status, "Error")
        writer.write(
            f"HTTP/1.1 {status} {reason}\r\n".encode()
            + b"Content-Type: text/plain; charset=utf-8\r\n"
            + f"Content-Length: {len(text)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
        )
        writer.write(text)
        await writer.drain()

    @staticmethod
    def _extract_id(path: str, prefix: str, suffix: str) -> Optional[int]:
        try:
            middle = path[len(prefix):]
            middle = middle[:-len(suffix)] if suffix else middle
            return int(middle.strip("/"))
        except (ValueError, IndexError):
            return None
