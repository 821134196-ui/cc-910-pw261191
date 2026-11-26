"""调度器单元测试（不依赖第三方库，直接 ``python -m tests.test_scheduler``）。

测试里 ``time_scale=0``：前向模拟耗时不真睡，tick 间隔压到 1ms，
所有调度决策仍由事件循环的单调时钟驱动，结果完全确定。

零时间倍率下请求可能在几毫秒内跑完，因此所有断言都以 **请求事件流**
为准（事件在 asyncio.Queue 里缓冲，不会丢），而不是轮询内部状态。
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.block_pool import BlockPool
from server.fake_model import DeterministicFakeModel
from server.scheduler import (
    Scheduler, SchedulerConfig,
    FINISHED, CANCELED, REJECTED,
)


class EventWatcher:
    """后台抽干某个请求的事件队列，测试按事件类型做断言。"""

    def __init__(self, req):
        self.req = req
        self.events: list[dict] = []
        self.task = asyncio.create_task(self._pump())

    async def _pump(self):
        while True:
            try:
                ev = await asyncio.wait_for(
                    self.req.event_queue.get(), timeout=0.05)
            except asyncio.TimeoutError:
                # 终态后队列已抽干才退出；finished 瞬间可能还有事件在途
                if self.req.finished and self.req.event_queue.empty():
                    break
                continue
            self.events.append(ev)
            if ev["type"] in (FINISHED, CANCELED, REJECTED) and \
                    self.req.event_queue.empty():
                break

    def types(self):
        return [e["type"] for e in self.events]

    def find(self, etype):
        return next((e for e in self.events if e["type"] == etype), None)

    async def wait_for(self, etype, timeout=2.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if self.find(etype) is not None:
                return self.find(etype)
            await asyncio.sleep(0.005)
        raise AssertionError(
            f"请求 {self.req.id} 在 {timeout}s 内未等到事件 {etype}，"
            f"实际事件: {self.types()}")

    async def close(self):
        await asyncio.wait_for(self.task, timeout=2.0)


def test_block_pool_release_only_owner():
    pool = BlockPool(total_blocks=10, block_size=4)
    pool.admit(1, prompt_tokens=10)   # ceil(10/4)=3
    pool.admit(2, prompt_tokens=8)    # 2
    pool.ensure_capacity(1, 10, generated=4)  # 14 tokens -> 4 块
    assert pool.blocks_of(1) == 4
    assert pool.blocks_of(2) == 2
    assert pool.used_blocks() == 6

    freed = pool.release(1)           # 取消请求 1
    assert freed == 4
    assert pool.blocks_of(1) == 0
    assert pool.blocks_of(2) == 2     # 请求 2 一块不少
    assert pool.used_blocks() == 2
    assert pool.free_blocks() == 8
    print("✓ block pool: 取消只释放属主自己的 block")


def test_deterministic_tokens():
    m = DeterministicFakeModel()
    seq_a = [m.next_token(7, i) for i in range(6)]
    seq_b = [m.next_token(7, i) for i in range(6)]
    seq_c = [m.next_token(8, i) for i in range(6)]
    assert seq_a == seq_b
    assert seq_a != seq_c
    # 前向耗时只由 batch 形状决定
    s1 = m.forward([1], {1: 100}, [2, 3], {2: 0, 3: 1},
                   {1: 5, 2: 5, 3: 5}, {1: 0, 2: 0, 3: 1})
    s2 = m.forward([1], {1: 100}, [2, 3], {2: 0, 3: 1},
                   {1: 5, 2: 5, 3: 5}, {1: 0, 2: 0, 3: 1})
    assert s1.compute_ms == s2.compute_ms
    print(f"✓ 假模型: 输出与前向耗时 ({s1.compute_ms:.1f}ms) 均确定")


def make_scheduler(**kw):
    defaults = dict(total_blocks=40, block_size=8, max_batch_slots=8,
                    tick_interval_ms=1, time_scale=0.0)
    defaults.update(kw)
    return Scheduler(SchedulerConfig(**defaults))


async def scenario_dynamic_batching():
    sch = make_scheduler()
    sch.start()
    try:
        r1 = sch.submit(prompt_tokens=40, max_tokens=5, sla_ms=2000)
        r2 = sch.submit(prompt_tokens=80, max_tokens=5, sla_ms=2000)
        w1, w2 = EventWatcher(r1), EventWatcher(r2)
        await w1.wait_for("admitted")
        await w2.wait_for("admitted")
        await w1.wait_for(FINISHED)
        await w2.wait_for(FINISHED)
        await w1.close(); await w2.close()

        # 两个请求应共享过至少一个 batch（动态合批的直接证据）
        batches_1 = {e["batch_id"] for e in w1.events if "batch_id" in e}
        batches_2 = {e["batch_id"] for e in w2.events if "batch_id" in e}
        assert batches_1 & batches_2, "两个请求从未被合入同一 batch"

        multi = [b for b in sch.batch_history if b["size"] >= 2]
        assert multi, "没有出现 size>=2 的合批"
        # block 全部回收
        assert sch.pool.used_blocks() == 0
        assert sch.stats["completed"] == 2
        print(f"✓ 动态合批: 共享 batch {sorted(batches_1 & batches_2)}, "
              f"合批步 {len(multi)} 个, 结束后池全空闲")
    finally:
        await sch.stop()


async def scenario_cancel_running_frees_only_its_blocks():
    # 池足够大保证不发生抢占；用真实小节拍让测试协程能在生成中途插入取消
    sch = make_scheduler(total_blocks=60, max_batch_slots=8,
                         tick_interval_ms=5, time_scale=0.1)
    sch.start()
    try:
        r1 = sch.submit(40, max_tokens=40, sla_ms=4000)   # 峰值 10 块
        r2 = sch.submit(40, max_tokens=40, sla_ms=4000)   # 取消目标
        r3 = sch.submit(40, max_tokens=40, sla_ms=4000)   # 峰值 10 块
        # 3×10 = 30 < 60，且各自远小于池 → 整个场景不可能触发抢占
        w1, w2, w3 = EventWatcher(r1), EventWatcher(r2), EventWatcher(r3)
        for w in (w1, w2, w3):
            await w.wait_for("admitted")
        # 确认 r2 已进入 decode（确实在跑、持有资源）再取消
        await w2.wait_for("first_token")
        assert sch.stats["preemptions"] == 0

        # 在取消的同一时刻快照 r2 持有的块
        r2_held = sch.pool.blocks_of(r2.id)
        assert r2_held > 0

        # 取消 r2（正在 decode）
        assert sch.cancel(r2.id)
        cancel_ev = await w2.wait_for(CANCELED)
        await w2.close()
        # 没发生过抢占，r2 的块应在取消事件里一次性全部归还
        freed = cancel_ev["blocks_freed"]
        assert freed == r2_held
        assert r2.id not in sch._running
        assert sch.pool.blocks_of(r2.id) == 0

        # 同批的 r1、r3 没有被波及：取消后仍持续产出 token 并正常跑完
        gen_at_cancel_1 = r1.generated
        gen_at_cancel_3 = r3.generated
        await w1.wait_for(FINISHED)
        await w3.wait_for(FINISHED)
        assert r1.generated > gen_at_cancel_1
        assert r3.generated > gen_at_cancel_3
        await w1.close(); await w3.close()
        assert sch.pool.used_blocks() == 0
        print(f"✓ 运行中取消: 仅回收 r2 的 {freed} 块，r1/r3 同批继续生成并正常完成")
    finally:
        await sch.stop()


async def scenario_cancel_waiting_holds_no_resource():
    # r1 需要 5 块（40 token / block_size 8），池只给 6 块 → r2 必然排队。
    # 真实小节拍保证 r1 不会在测试协程动作之前瞬间跑完。
    sch = make_scheduler(total_blocks=6, max_batch_slots=2,
                         tick_interval_ms=5, time_scale=0.1)
    sch.start()
    try:
        r1 = sch.submit(40, max_tokens=30, sla_ms=4000)   # 峰值 >6 也没关系，
        r2 = sch.submit(40, max_tokens=5, sla_ms=4000)    # r2 在 r1 存活期内必然等待
        w1, w2 = EventWatcher(r1), EventWatcher(r2)
        await w1.wait_for("admitted")
        # r2 必须一直没被接纳
        assert w2.find("admitted") is None
        assert r2 in sch._waiting
        assert sch.pool.blocks_of(r2.id) == 0

        sch.cancel(r2.id)
        ev = await w2.wait_for(CANCELED)
        await w2.close()
        assert ev["blocks_freed"] == 0
        # r1 仍在跑且持有的资源不受影响
        assert r1.id in sch._running
        assert sch.pool.used_blocks() == sch.pool.blocks_of(r1.id)
        await w1.wait_for(FINISHED)
        await w1.close()
        print("✓ 排队中取消: 本来就不持块，回收 0 块，不影响在跑请求")
    finally:
        await sch.stop()


async def scenario_urgent_preemption():
    # 真实小节拍 + 大紧急窗口（2s）：紧急请求在整个测试期内始终保持紧急
    sch = make_scheduler(total_blocks=16, max_batch_slots=4,
                         urgency_window_ms=2000,
                         tick_interval_ms=5, time_scale=0.1)
    sch.start()
    try:
        # 两个请求各 40 prompt → 各 5 块；decode 增长到 48 token → 各 6 块，
        # 合计 12 块，池只剩 4 块
        big1 = sch.submit(40, max_tokens=12, sla_ms=30_000)
        big2 = sch.submit(40, max_tokens=12, sla_ms=30_000)
        wb1, wb2 = EventWatcher(big1), EventWatcher(big2)
        await wb1.wait_for("admitted")
        await wb2.wait_for("admitted")
        # 等它们 decode 增长，把池子压到 <=4 空闲
        deadline = asyncio.get_running_loop().time() + 3.0
        while sch.pool.free_blocks() > 4 and \
                asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert sch.pool.free_blocks() <= 4

        # 紧急请求：48 prompt → 6 块，4 空闲装不下 → 必须抢占一个在跑请求
        urgent = sch.submit(48, max_tokens=4, sla_ms=200)
        wu = EventWatcher(urgent)
        admitted = await wu.wait_for("admitted")
        assert admitted["urgent"] is True
        assert sch.stats["preemptions"] >= 1, "没有发生抢占"

        # 被抢占者收到 preempted 事件，块被完整释放
        ev = wb1.find("preempted") or wb2.find("preempted")
        assert ev is not None
        assert ev["blocks_freed"] >= 5
        preempted_req = big1 if wb1.find("preempted") else big2

        # 紧急请求最终能跑完，被抢占者之后也能重新接纳并跑完
        await wu.wait_for(FINISHED)
        await wu.close()
        await wb1.wait_for(FINISHED)
        await wb2.wait_for(FINISHED)
        await wb1.close(); await wb2.close()
        assert sch.pool.used_blocks() == 0
        print(f"✓ 紧急抢占: 紧急请求 {urgent.id} 被优先接纳，"
              f"请求 {preempted_req.id} 让出 {ev['blocks_freed']} 块后重跑完成")
    finally:
        await sch.stop()


async def scenario_deadline_rejection():
    # 真实小节拍 + 紧急窗口=0（死线前不算紧急，不能抢占）。
    # 唯一 slot 被 holder 占住：它的死线比 stuck 更早（EDF 先接纳它），
    # 且生成 100 token 活过 stuck 的 80ms 死线。池容量恰好容纳 holder 峰值
    # （ceil(140/8)=18 块），stuck 排队时池仍 0 空闲。
    sch = make_scheduler(total_blocks=18, block_size=8,
                         max_batch_slots=1, urgency_window_ms=0,
                         tick_interval_ms=5, time_scale=0.1)
    sch.start()
    try:
        holder = sch.submit(40, max_tokens=100, sla_ms=60)  # 死线更早，长占 slot
        stuck = sch.submit(40, max_tokens=4, sla_ms=80)     # 死线晚一点，只能排队
        wb, ws = EventWatcher(holder), EventWatcher(stuck)
        await wb.wait_for("admitted")
        ev = await ws.wait_for(REJECTED)
        await ws.close()
        assert ev["reason"] == "deadline_exceeded"
        assert ev["blocks_freed"] == 0
        assert sch.pool.blocks_of(stuck.id) == 0
        assert sch.stats["deadline_misses"] >= 1
        # big 不受影响
        await wb.wait_for(FINISHED)
        await wb.close()
        print("✓ 截止时间: 排队过死线的请求被拒绝且不占资源，在跑请求不受影响")
    finally:
        await sch.stop()


async def scenario_ttft_reported():
    sch = make_scheduler()
    sch.start()
    try:
        r = sch.submit(64, max_tokens=3, sla_ms=1000)
        w = EventWatcher(r)
        ft = await w.wait_for("first_token")
        assert ft["ttft_ms"] >= 0 and "sla_met" in ft
        assert ft["batch_id"] > 0
        await w.wait_for(FINISHED)
        await w.close()
        print(f"✓ TTFT 指标: 首 token 延迟 {ft['ttft_ms']}ms "
              f"(SLA {'满足' if ft['sla_met'] else '违反'})")
    finally:
        await sch.stop()


def main():
    test_block_pool_release_only_owner()
    test_deterministic_tokens()
    asyncio.run(scenario_dynamic_batching())
    asyncio.run(scenario_cancel_running_frees_only_its_blocks())
    asyncio.run(scenario_cancel_waiting_holds_no_resource())
    asyncio.run(scenario_urgent_preemption())
    asyncio.run(scenario_deadline_rejection())
    asyncio.run(scenario_ttft_reported())
    print("\n全部测试通过 ✅")


if __name__ == "__main__":
    main()
