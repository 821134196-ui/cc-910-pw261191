"""连续合批（continuous batching）调度器。

每个调度 tick 做四件事，顺序固定、行为确定：

1. **回收取消**：排队中或运行中的请求若被取消，只通过 BlockPool.release
   归还它自己的 block，同 batch 其他请求本步的结果照常生效；
2. **容量增长**：decode 请求按生成长度惰性申请新 block，不足时抢占；
3. **EDF 接纳**：等待队列按截止时间（arrival + SLA）排序接纳；
   临近截止时间仍挤不进来的紧急请求，可以抢占一个非紧急的在跑请求；
4. **一次前向**：把所有在跑请求（prefill / decode 混合）动态拼成一个
   batch 交给假模型，计算耗时由 batch 形状确定性决定。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .block_pool import BlockPool
from .fake_model import DeterministicFakeModel


# 请求生命周期状态
WAITING = "waiting"
PREFILL = "prefill"
DECODE = "decode"
FINISHED = "finished"
CANCELED = "canceled"
REJECTED = "rejected"

_TERMINAL = {FINISHED, CANCELED, REJECTED}


@dataclass
class InferenceRequest:
    id: int
    prompt_tokens: int
    max_tokens: int
    sla_ms: float                     # 首 token 截止时间相对到达时刻的预算
    arrival_loop_time: float
    deadline_loop_time: float
    event_queue: "asyncio.Queue[dict]"
    phase: str = WAITING
    generated: int = 0
    decode_step_index: int = 0
    canceled: bool = False
    cancel_reason: Optional[str] = None
    finished: bool = False
    finish_reason: Optional[str] = None
    first_token_loop_time: Optional[float] = None
    deadline_missed: bool = False
    prefill_batch_id: Optional[int] = None
    batch_count: int = 0              # 参与过多少个前向 batch
    last_batch_id: Optional[int] = None
    _grow_stalled_logged: bool = False

    def emit(self, event: dict) -> None:
        event["request_id"] = self.id
        self.event_queue.put_nowait(event)


@dataclass
class SchedulerConfig:
    total_blocks: int = 40
    block_size: int = 8
    max_batch_slots: int = 8
    tick_interval_ms: float = 20.0
    urgency_window_ms: float = 120.0
    time_scale: float = 1.0           # 模拟耗时的时间倍率（测试用 0）
    history_len: int = 60


class Scheduler:
    def __init__(self,
                 config: Optional[SchedulerConfig] = None,
                 model: Optional[DeterministicFakeModel] = None) -> None:
        self.config = config or SchedulerConfig()
        self.model = model or DeterministicFakeModel()
        self.pool = BlockPool(self.config.total_blocks, self.config.block_size)

        self._waiting: List[InferenceRequest] = []
        self._running: Dict[int, InferenceRequest] = {}
        self._all: Dict[int, InferenceRequest] = {}
        self._next_id = 1
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

        # 全局事件总线（网页 /events 用），每个订阅者一个队列
        self._subscribers: set[asyncio.Queue] = set()
        self.batch_history: List[dict] = []

        self.stats = {
            "requests_total": 0,
            "completed": 0,
            "canceled": 0,
            "rejected": 0,
            "deadline_misses": 0,
            "batches": 0,
            "preemptions": 0,
        }

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._task is None:
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task:
            await self._task
            self._task = None

    def reset(self) -> None:
        """清空全部请求与资源（网页 Reset 按钮）。"""
        for req in list(self._all.values()):
            if not req.finished:
                req.emit({"type": "reset"})
                req.finished = True
                req.finish_reason = "reset"
        self._waiting.clear()
        self._running.clear()
        self._all.clear()
        self.pool.reset()
        self.model.reset()
        self.batch_history.clear()
        for k in self.stats:
            self.stats[k] = 0
        self._next_id = 1
        self._broadcast({"type": "scheduler_reset"})

    @property
    def now_ms(self) -> float:
        return asyncio.get_running_loop().time() * 1000.0

    # ------------------------------------------------------------------ #
    # 对外 API（HTTP handler 在同一事件循环里直接调用，均为同步方法）
    # ------------------------------------------------------------------ #
    def submit(self, prompt_tokens: int, max_tokens: int,
               sla_ms: float) -> InferenceRequest:
        rid = self._next_id
        self._next_id += 1
        now = asyncio.get_running_loop().time()
        req = InferenceRequest(
            id=rid,
            prompt_tokens=int(prompt_tokens),
            max_tokens=int(max_tokens),
            sla_ms=float(sla_ms),
            arrival_loop_time=now,
            deadline_loop_time=now + float(sla_ms) / 1000.0,
            event_queue=asyncio.Queue(),
        )
        self._waiting.append(req)
        self._all[rid] = req
        self.stats["requests_total"] += 1
        req.emit({
            "type": "queued",
            "prompt_tokens": req.prompt_tokens,
            "max_tokens": req.max_tokens,
            "sla_ms": req.sla_ms,
            "arrival_ms": self._ms(now),
        })
        self._broadcast({
            "type": "request_submitted",
            "request_id": rid,
            "prompt_tokens": req.prompt_tokens,
            "sla_ms": req.sla_ms,
        })
        return req

    def cancel(self, request_id: int, reason: str = "user_cancel") -> bool:
        """请求取消。只打标记，真正的资源释放在下一个 tick 统一做，
        保证“只释放它占用的资源”这一语义集中在一个地方实现。"""
        req = self._all.get(request_id)
        if req is None or req.finished or req.canceled:
            return False
        req.canceled = True
        req.cancel_reason = reason
        return True

    def get_state(self) -> dict:
        now = asyncio.get_running_loop().time()
        return {
            "config": {
                "total_blocks": self.config.total_blocks,
                "block_size": self.config.block_size,
                "max_batch_slots": self.config.max_batch_slots,
                "urgency_window_ms": self.config.urgency_window_ms,
            },
            "pool": self.pool.snapshot(),
            "stats": dict(self.stats),
            "waiting": [self._req_public(r, now) for r in self._waiting],
            "running": [self._req_public(r, now)
                        for r in sorted(self._running.values(),
                                        key=lambda x: x.id)],
            "recent_batches": list(self.batch_history[-15:]),
            "server_time_ms": self._ms(now),
        }

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    # ------------------------------------------------------------------ #
    # 调度主循环
    # ------------------------------------------------------------------ #
    async def _run_loop(self) -> None:
        scale = self.config.time_scale
        idle_sleep = max(self.config.tick_interval_ms / 1000.0 * scale, 0.005)
        while not self._stop_event.is_set():
            loop = asyncio.get_running_loop()
            tick_start = loop.time()
            try:
                await self._tick(tick_start)
            except Exception:  # 单 tick 异常不能打死调度器
                import logging
                logging.getLogger("scheduler").exception("tick 失败")
            if not self._running and not self._waiting:
                await asyncio.sleep(idle_sleep)
            else:
                # 有负载时保持固定 tick 节拍（前向 sleep 已在 _tick 内）
                elapsed = loop.time() - tick_start
                rest = self.config.tick_interval_ms / 1000.0 * scale - elapsed
                if rest > 0:
                    await asyncio.sleep(rest)
                else:
                    await asyncio.sleep(0)

    async def _tick(self, now: float) -> None:
        # 1) 回收取消 ----------------------------------------------------
        self._reap_canceled(now)

        # 2) 在跑请求的 block 惰性增长（不够则抢占） ----------------------
        for req in list(self._running.values()):
            if req.phase == DECODE and not req.canceled:
                self._grow(req)

        # 3) EDF 接纳 + 紧急抢占 -----------------------------------------
        self._admit(now)

        # 4) 等待超时判定 ------------------------------------------------
        self._check_waiting_deadlines(now)

        if not self._running:
            return

        # 5) 组批并执行一次前向 ------------------------------------------
        running = [r for r in self._running.values() if not r.canceled]
        prefill = [r for r in running if r.phase == PREFILL]
        decode = [r for r in running if r.phase == DECODE]
        prefill.sort(key=lambda r: r.id)
        decode.sort(key=lambda r: r.id)

        prefill_tokens = {r.id: r.prompt_tokens for r in prefill}
        decode_idx = {r.id: r.decode_step_index for r in decode}
        max_tokens = {r.id: r.max_tokens for r in running}
        generated = {r.id: r.generated for r in running}

        step = self.model.forward(
            prefill_ids=[r.id for r in prefill],
            prefill_tokens=prefill_tokens,
            decode_ids=[r.id for r in decode],
            decode_step_index=decode_idx,
            max_tokens=max_tokens,
            generated_counts=generated,
        )
        # 模拟前向计算耗时（确定性，由 batch 形状决定）
        await asyncio.sleep(step.compute_ms / 1000.0 * self.config.time_scale)

        after = asyncio.get_running_loop().time()
        self._record_batch(step, prefill, decode, after)

        # 前向 sleep 期间请求可能被取消 —— 取消者只回收自己，
        # 同 batch 其他请求的结果照常应用。
        canceled_in_step = {r.id for r in running if r.canceled}
        for result in step.results:
            req = self._running.get(result.request_id)
            if req is None or req.canceled:
                continue
            req.last_batch_id = step.batch_id
            req.batch_count += 1
            if result.phase == "prefill":
                req.phase = DECODE
                req.emit({"type": "prefill_done",
                          "batch_id": step.batch_id,
                          "compute_ms": step.compute_ms})
            else:
                req.generated += 1
                req.decode_step_index += 1
                if req.first_token_loop_time is None:
                    req.first_token_loop_time = after
                    ttft = (after - req.arrival_loop_time) * 1000.0
                    req.emit({"type": "first_token",
                              "token": result.token,
                              "ttft_ms": round(ttft, 2),
                              "batch_id": step.batch_id,
                              "sla_ms": req.sla_ms,
                              "sla_met": ttft <= req.sla_ms})
                    if ttft > req.sla_ms and not req.deadline_missed:
                        req.deadline_missed = True
                        self.stats["deadline_misses"] += 1
                else:
                    req.emit({"type": "token",
                              "token": result.token,
                              "generated": req.generated,
                              "batch_id": step.batch_id})
            if result.finished:
                self._finish(req, step.batch_id, after)

        # 处理“前向期间被取消”的在跑请求
        self._reap_canceled(after)

    # ------------------------------------------------------------------ #
    # 取消回收：唯一的资源释放路径
    # ------------------------------------------------------------------ #
    def _reap_canceled(self, now: float) -> None:
        # 排队中：本就不持有资源
        for req in list(self._waiting):
            if req.canceled:
                self._waiting.remove(req)
                self._terminate(req, CANCELED, req.cancel_reason or "canceled",
                                now, blocks_freed=0)

        # 在跑：只释放它自己的 block
        for rid, req in list(self._running.items()):
            if req.canceled:
                freed = self.pool.release(rid)
                del self._running[rid]
                self._terminate(req, CANCELED,
                                req.cancel_reason or "canceled", now,
                                blocks_freed=freed)

    def _terminate(self, req: InferenceRequest, status: str, reason: str,
                   now: float, blocks_freed: int) -> None:
        req.phase = status
        req.finished = True
        req.finish_reason = reason
        if status == CANCELED:
            self.stats["canceled"] += 1
        elif status == REJECTED:
            self.stats["rejected"] += 1
        req.emit({
            "type": status,
            "reason": reason,
            "blocks_freed": blocks_freed,
            "at_ms": self._ms(now),
        })
        self._broadcast({
            "type": f"request_{status}",
            "request_id": req.id,
            "reason": reason,
            "blocks_freed": blocks_freed,
        })

    def _finish(self, req: InferenceRequest, batch_id: int, now: float) -> None:
        freed = self.pool.release(req.id)
        self._running.pop(req.id, None)
        req.phase = FINISHED
        req.finished = True
        req.finish_reason = "max_tokens"
        self.stats["completed"] += 1
        ttft = None
        if req.first_token_loop_time is not None:
            ttft = round(
                (req.first_token_loop_time - req.arrival_loop_time) * 1000.0, 2)
        req.emit({
            "type": "finished",
            "reason": "max_tokens",
            "generated": req.generated,
            "blocks_freed": freed,
            "ttft_ms": ttft,
            "batch_id": batch_id,
            "at_ms": self._ms(now),
        })
        self._broadcast({
            "type": "request_finished",
            "request_id": req.id,
            "blocks_freed": freed,
            "generated": req.generated,
        })

    # ------------------------------------------------------------------ #
    # EDF 接纳与紧急抢占
    # ------------------------------------------------------------------ #
    def _is_urgent(self, req: InferenceRequest, now: float) -> bool:
        remaining_ms = (req.deadline_loop_time - now) * 1000.0
        return remaining_ms <= self.config.urgency_window_ms

    def _edf_key(self, req: InferenceRequest):
        # 截止时间早优先；同截止时间短 prompt 优先（短请求先跑）；再按 id
        return (req.deadline_loop_time, req.prompt_tokens, req.id)

    def _pick_victim(self, urgent_req: InferenceRequest,
                     now: float) -> Optional[InferenceRequest]:
        """选一个被抢占者：自身不紧急、释放块最多者（同量取截止时间更松者）。"""
        candidates = [
            r for r in self._running.values()
            if r.id != urgent_req.id and not self._is_urgent(r, now)
        ]
        if not candidates:
            return None
        # 先抢占持有块最多的（一次腾出最多空间）；
        # 块数相同则抢占截止时间更松（更不着急）的那个
        candidates.sort(key=lambda r: (
            -self.pool.blocks_of(r.id),
            -r.deadline_loop_time,
        ))
        return candidates[0]

    def _preempt(self, victim: InferenceRequest, now: float) -> None:
        freed = self.pool.release(victim.id)
        self._running.pop(victim.id, None)
        victim.phase = WAITING
        self._waiting.append(victim)
        self.stats["preemptions"] += 1
        victim.emit({"type": "preempted",
                     "blocks_freed": freed,
                     "at_ms": self._ms(now)})
        self._broadcast({"type": "request_preempted",
                         "request_id": victim.id,
                         "blocks_freed": freed})

    def _admit(self, now: float) -> None:
        self._waiting.sort(key=self._edf_key)
        admitted_this_tick: List[InferenceRequest] = []
        for req in list(self._waiting):
            if req.canceled:
                continue
            need = BlockPool.blocks_needed(
                req.prompt_tokens, req.generated, self.config.block_size)
            slots_free = len(self._running) < self.config.max_batch_slots

            if self.pool.free_blocks() >= need and slots_free:
                self._do_admit(req, need, now)
                admitted_this_tick.append(req)
                continue

            # 资源不足：只有“临近截止时间”的紧急请求才能触发抢占
            if not self._is_urgent(req, now):
                continue
            victim = self._pick_victim(req, now)
            if victim is None:
                continue
            self._preempt(victim, now)
            if self.pool.free_blocks() >= need and slots_free:
                self._do_admit(req, need, now)
                admitted_this_tick.append(req)

        for req in admitted_this_tick:
            if req in self._waiting:
                self._waiting.remove(req)

    def _do_admit(self, req: InferenceRequest, need: int, now: float) -> None:
        self.pool.admit(req.id, req.prompt_tokens)
        # 被抢占后重新进入时，按 prompt+已生成长度补回它应有的块
        if req.generated:
            self.pool.ensure_capacity(
                req.id, req.prompt_tokens, req.generated)
        req.phase = PREFILL
        self._running[req.id] = req
        req.emit({"type": "admitted",
                  "blocks": self.pool.blocks_of(req.id),
                  "urgent": self._is_urgent(req, now),
                  "at_ms": self._ms(now)})
        self._broadcast({"type": "request_admitted",
                         "request_id": req.id,
                         "urgent": self._is_urgent(req, now)})

    def _grow(self, req: InferenceRequest) -> None:
        """decode 长度跨过 block 边界时申请新块；不足则抢占非紧急在跑请求。

        若抢占后仍不够（极端过载、没有可抢的受害者），跳过本次增长：
        下一个 tick 会重试，绝不让异常打死调度循环。
        """
        try:
            self.pool.ensure_capacity(
                req.id, req.prompt_tokens, req.generated + 1)
            return
        except RuntimeError:
            pass
        now = asyncio.get_running_loop().time()
        victim = self._pick_victim(req, now)
        if victim is None:
            # 极端过载且无可抢占者：保持当前块数继续 decode，下个 tick 重试。
            # 同一停滞状态只记录一次，避免日志刷屏。
            if not getattr(req, "_grow_stalled_logged", False):
                req._grow_stalled_logged = True
                import logging
                logging.getLogger("scheduler").warning(
                    "请求 %s 需要新 block 但池满且无可抢占者，"
                    "保持当前容量继续", req.id)
            return
        req._grow_stalled_logged = False
        self._preempt(victim, now)
        try:
            self.pool.ensure_capacity(
                req.id, req.prompt_tokens, req.generated + 1)
        except RuntimeError:
            import logging
            logging.getLogger("scheduler").warning(
                "请求 %s 抢占后仍无足够 block，本 tick 跳过", req.id)

    def _check_waiting_deadlines(self, now: float) -> None:
        """排队到死线仍未被接纳：判定 SLA 失败并拒绝（它没持有任何块）。"""
        for req in list(self._waiting):
            if req.canceled:
                continue
            if now >= req.deadline_loop_time:
                self._waiting.remove(req)
                if not req.deadline_missed:
                    req.deadline_missed = True
                    self.stats["deadline_misses"] += 1
                self._terminate(req, REJECTED, "deadline_exceeded",
                                now, blocks_freed=0)

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def _record_batch(self, step, prefill, decode, now: float) -> None:
        self.stats["batches"] += 1
        record = {
            "batch_id": step.batch_id,
            "compute_ms": round(step.compute_ms, 2),
            "prefill_ids": [r.id for r in prefill],
            "decode_ids": [r.id for r in decode],
            "size": len(step.member_ids),
            "at_ms": self._ms(now),
        }
        self.batch_history.append(record)
        if len(self.batch_history) > self.config.history_len:
            self.batch_history = self.batch_history[-self.config.history_len:]
        self._broadcast({"type": "batch", **record})

    def _req_public(self, req: InferenceRequest, now: float) -> dict:
        remaining_ms = max(
            0.0, (req.deadline_loop_time - now) * 1000.0)
        ttft = None
        if req.first_token_loop_time is not None:
            ttft = round(
                (req.first_token_loop_time - req.arrival_loop_time) * 1000.0,
                2)
        return {
            "id": req.id,
            "phase": req.phase,
            "prompt_tokens": req.prompt_tokens,
            "max_tokens": req.max_tokens,
            "generated": req.generated,
            "sla_ms": req.sla_ms,
            "remaining_ms": round(remaining_ms, 1),
            "urgent": self._is_urgent(req, now) if not req.finished else False,
            "blocks_held": self.pool.blocks_of(req.id),
            "ttft_ms": ttft,
            "deadline_missed": req.deadline_missed,
            "batch_count": req.batch_count,
            "last_batch_id": req.last_batch_id,
            "canceled": req.canceled,
        }

    def _broadcast(self, event: dict) -> None:
        for q in tuple(self._subscribers):
            q.put_nowait(event)

    @staticmethod
    def _ms(loop_time: float) -> float:
        return round(loop_time * 1000.0, 1)
