"""端到端测试：真实起 HTTP 服务，用裸 socket 验证 JSON API 与 SSE 流、
显式取消、断连回收。仅使用标准库。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.http_server import App
from server.scheduler import Scheduler, SchedulerConfig


class RawClient:
    """最小 HTTP/1.1 客户端（keep-alive），用于精确控制连接断开。"""

    def __init__(self):
        self.reader = None
        self.writer = None

    async def connect(self, port):
        self.reader, self.writer = await asyncio.open_connection(
            "127.0.0.1", port)

    async def post(self, path, payload):
        body = json.dumps(payload).encode()
        self.writer.write(
            f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nConnection: keep-alive\r\n\r\n".encode()
            + body)
        await self.writer.drain()
        return await self._read_json_response()

    async def get_json(self, path):
        self.writer.write(
            f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n".encode())
        await self.writer.drain()
        return await self._read_json_response()

    async def get_sse(self, path):
        """打开 SSE，返回 (status_line, reader_helper)。"""
        self.writer.write(
            f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n".encode())
        await self.writer.drain()
        status = (await self.reader.readline()).decode().rstrip()
        headers = {}
        while True:
            line = await self.reader.readline()
            if line in (b"\r\n", b""):
                break
            k, v = line.decode().split(":", 1)
            headers[k.strip().lower()] = v.strip()
        assert "text/event-stream" in headers.get("content-type", "")

        async def next_event(timeout=2.0):
            event_type = None
            data_line = None
            while True:
                line = await asyncio.wait_for(self.reader.readline(), timeout)
                if line == b"":
                    raise ConnectionError("SSE 连接关闭")
                line = line.decode().rstrip("\r\n")
                if line.startswith(":") or line == "":
                    if line == "" and event_type is not None:
                        return event_type, json.loads(data_line)
                    continue
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    data_line = line[5:].strip()

        return status, next_event

    async def _read_json_response(self):
        status = (await self.reader.readline()).decode().rstrip()
        headers = {}
        while True:
            line = await self.reader.readline()
            if line in (b"\r\n", b""):
                break
            k, v = line.decode().split(":", 1)
            headers[k.strip().lower()] = v.strip()
        n = int(headers.get("content-length", 0))
        body = await self.reader.readexactly(n) if n else b""
        return status, json.loads(body or b"{}")

    def close(self):
        if self.writer:
            self.writer.close()


async def main():
    # time_scale=1：前向模拟耗时真实生效（每步几毫秒），
    # 这样测试协程才能在请求生成途中可靠地插入取消/断连
    cfg = SchedulerConfig(total_blocks=40, block_size=8,
                          max_batch_slots=8, tick_interval_ms=5,
                          time_scale=1.0)
    sch = Scheduler(cfg)
    sch.start()
    web_root = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "web")
    app = App(sch, web_root)
    server = await asyncio.start_server(app._handle_connection,
                                        "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    try:
        # ---- 静态页 ----
        c0 = RawClient()
        await c0.connect(port)
        status, _ = await c0.get_json("/state")
        assert status.startswith("HTTP/1.1 200"), status
        c0.writer.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        await c0.writer.drain()
        head = await c0.reader.read(200)
        assert b"200 OK" in head and b"text/html" in head
        c0.close()
        print("✓ HTTP: 静态页面与 /state 正常")

        # ---- 提交 + SSE 流式收到 first_token / token / finished ----
        c1 = RawClient()
        await c1.connect(port)
        status, data = await c1.post("/requests",
                                     {"prompt_tokens": 48, "max_tokens": 4,
                                      "sla_ms": 2000})
        assert status == "HTTP/1.1 202 Accepted", status
        rid = data["request_id"]
        status, next_event = await c1.get_sse(data["stream_url"])
        assert status.startswith("HTTP/1.1 200")

        seen = []
        tokens = 0
        while True:
            etype, edata = await next_event()
            seen.append(etype)
            if etype == "token":
                tokens += 1
            if etype in ("finished", "canceled", "rejected"):
                break
        assert "first_token" in seen and seen[-1] == "finished"
        assert tokens == 3  # first_token + 3 个 token 事件 = 4 个 token
        assert edata["blocks_freed"] > 0
        print(f"✓ SSE: 请求 #{rid} 流式收到 {seen}，结束回收 {edata['blocks_freed']} 块")
        c1.close()

        # ---- 显式取消运行中的请求（两个 SSE 流各用独立连接）----
        c2 = RawClient()   # 提交请求用
        await c2.connect(port)
        _, d2 = await c2.post("/requests",
                              {"prompt_tokens": 40, "max_tokens": 20,
                               "sla_ms": 5000})
        _, d3 = await c2.post("/requests",
                              {"prompt_tokens": 40, "max_tokens": 20,
                               "sla_ms": 5000})
        s2 = RawClient()   # 请求 2 的 SSE 连接
        await s2.connect(port)
        s3 = RawClient()   # 请求 3 的 SSE 连接
        await s3.connect(port)
        _, ev2 = await s2.get_sse(d2["stream_url"])
        _, ev3 = await s3.get_sse(d3["stream_url"])
        # 各自读到 admitted
        while (await ev2())[0] != "admitted":
            pass
        while (await ev3())[0] != "admitted":
            pass
        # 等两者都进入 decode、确实持有资源
        async def read_until(helper, wanted):
            while True:
                etype, edata = await helper()
                if etype == wanted:
                    return edata
        await read_until(ev2, "first_token")
        await read_until(ev3, "first_token")
        await asyncio.sleep(0.02)
        held_other = sch.pool.blocks_of(d3["request_id"])
        used_before = sch.pool.used_blocks()

        c3 = RawClient()
        await c3.connect(port)
        status, cancel_resp = await c3.post(
            f"/requests/{d2['request_id']}/cancel", {})
        assert status.startswith("HTTP/1.1 200") and cancel_resp["ok"]

        etype, edata = await ev2()
        while etype != "canceled":
            etype, edata = await ev2()
        assert edata["blocks_freed"] > 0
        # 另一个请求资源原样保留（同一时刻快照，差值守恒）
        assert sch.pool.blocks_of(d3["request_id"]) == held_other
        assert sch.pool.used_blocks() == used_before - edata["blocks_freed"]
        print(f"✓ 取消 API: 精确回收 {edata['blocks_freed']} 块，"
              f"请求 #{d3['request_id']} 持有量不变")

        # 另一个请求可以正常跑完
        while True:
            etype, _ = await ev3()
            if etype == "finished":
                break
        assert sch.pool.used_blocks() == 0
        c2.close(); c3.close(); s2.close(); s3.close()

        # ---- 断连即取消 ----
        c4 = RawClient()
        await c4.connect(port)
        _, d4 = await c4.post("/requests",
                              {"prompt_tokens": 40, "max_tokens": 20,
                               "sla_ms": 5000})
        _, ev4 = await c4.get_sse(d4["stream_url"])
        while (await ev4())[0] != "admitted":
            pass
        await asyncio.sleep(0.05)
        assert d4["request_id"] in sch._running
        c4.close()  # 浏览器关掉标签页的等价操作
        await asyncio.sleep(0.1)
        assert d4["request_id"] not in sch._running
        assert sch.pool.blocks_of(d4["request_id"]) == 0
        print("✓ 断连回收: SSE 断开后请求被取消，block 全部归还")

        # ---- 参数校验与 404 ----
        c5 = RawClient()
        await c5.connect(port)
        status, bad = await c5.post("/requests", {"prompt_tokens": 0})
        assert status.startswith("HTTP/1.1 400") and "error" in bad
        # 404 返回纯文本，单独读原始响应
        c5.writer.write(
            b"GET /nope HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        await c5.writer.drain()
        raw = await c5.reader.read(4096)
        assert raw.startswith(b"HTTP/1.1 404")
        c5.close()
        print("✓ API: 参数校验与 404 正常")

        print("\n端到端测试全部通过 ✅")
    finally:
        server.close()
        await sch.stop()


if __name__ == "__main__":
    asyncio.run(main())
