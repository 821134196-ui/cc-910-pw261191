"""KV-cache 资源池与按请求的精确记账。

核心约束：**取消一个请求时，只归还它自己占用的 block，绝不动其他请求**。
因此池子里记录的是每个 block 当前的属主请求 id，释放时按属主过滤，
而不是“释放 N 个空闲块”这种含糊操作。
"""
from __future__ import annotations

from typing import Dict, List, Set


class BlockPool:
    """固定容量的 KV block 池。

    一个请求需要的 block 数::

        ceil((prompt_tokens + 已生成 token 数) / block_size)

    block 是惰性增长的：decode 每生成 block_size 个 token 才多要一个块，
    这样网页上能看到占用量随生成过程阶梯式上升。
    """

    def __init__(self, total_blocks: int, block_size: int) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        # block_index -> 属主 request id（None 表示空闲）
        self._owner: List[int | None] = [None] * total_blocks
        # request_id -> 持有的 block 下标集合
        self._allocations: Dict[int, Set[int]] = {}

    @staticmethod
    def blocks_needed(prompt_tokens: int, generated: int, block_size: int) -> int:
        total_tokens = prompt_tokens + generated
        return (total_tokens + block_size - 1) // block_size

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def free_blocks(self) -> int:
        return sum(1 for o in self._owner if o is None)

    def used_blocks(self) -> int:
        return self.total_blocks - self.free_blocks()

    def blocks_of(self, request_id: int) -> int:
        return len(self._allocations.get(request_id, ()))

    def can_admit(self, request_id: int, prompt_tokens: int) -> bool:
        need = self.blocks_needed(prompt_tokens, 0, self.block_size)
        return self.blocks_of(request_id) == 0 and need <= self.free_blocks()

    def snapshot(self) -> dict:
        return {
            "total_blocks": self.total_blocks,
            "block_size": self.block_size,
            "used_blocks": self.used_blocks(),
            "free_blocks": self.free_blocks(),
            "allocations": {
                str(rid): sorted(blocks)
                for rid, blocks in self._allocations.items()
            },
        }

    # ------------------------------------------------------------------ #
    # 变更
    # ------------------------------------------------------------------ #
    def admit(self, request_id: int, prompt_tokens: int) -> int:
        """为新请求分配 prefill 所需 block；空间不足抛 ``RuntimeError``。"""
        assert request_id not in self._allocations, "请求已在池中"
        need = self.blocks_needed(prompt_tokens, 0, self.block_size)
        if need > self.free_blocks():
            raise RuntimeError(
                f"无法接纳请求 {request_id}: 需要 {need} 块, "
                f"仅剩 {self.free_blocks()} 块"
            )
        acquired: List[int] = []
        for idx, owner in enumerate(self._owner):
            if len(acquired) == need:
                break
            if owner is None:
                self._owner[idx] = request_id
                acquired.append(idx)
        self._allocations[request_id] = set(acquired)
        return need

    def ensure_capacity(self, request_id: int,
                        prompt_tokens: int, generated: int) -> int:
        """decode 后按新长度补块（惰性增长），返回新拿到的块数。"""
        need = self.blocks_needed(prompt_tokens, generated, self.block_size)
        have = self.blocks_of(request_id)
        grow = need - have
        if grow <= 0:
            return 0
        if grow > self.free_blocks():
            raise RuntimeError(
                f"请求 {request_id} 增长需要 {grow} 块但池已满"
            )
        got = 0
        for idx, owner in enumerate(self._owner):
            if got == grow:
                break
            if owner is None:
                self._owner[idx] = request_id
                self._allocations[request_id].add(idx)
                got += 1
        return grow

    def release(self, request_id: int) -> int:
        """**只**释放该请求自己持有的 block，返回归还块数。

        无论请求处于排队、prefill 还是 decode，取消/完成都走这一个入口，
        保证其他请求的块一个都不会被碰。
        """
        blocks = self._allocations.pop(request_id, None)
        if not blocks:
            return 0
        for idx in blocks:
            # 防御性校验：块确实属于它，避免任何串号释放
            assert self._owner[idx] == request_id
            self._owner[idx] = None
        return len(blocks)

    def reset(self) -> None:
        self._owner = [None] * self.total_blocks
        self._allocations.clear()
