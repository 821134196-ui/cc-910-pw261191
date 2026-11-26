"""确定性假模型（deterministic fake model）。

真实的推理引擎在每次 ``forward`` 时要对一个 batch 的请求做一次前向计算；
这里不做任何真正的数值计算，只模拟两件对调度至关重要的事：

1. 每次前向耗时由 **batch 内 token 形状确定性决定**（prefill token / decode
   step 的数量），同样的输入形状永远得到同样的耗时，便于演示与测试；
2. 每个请求的输出 token 由请求自己的种子确定性生成，重放完全可复现。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence


@dataclass
class ModelStepResult:
    """一次前向步对单个请求产生的结果。"""

    request_id: int
    token: str                 # 本步生成的 token（解码阶段）或 ""（仅 prefill）
    finished: bool             # 本步之后该请求是否结束
    phase: str                 # "prefill" | "decode"


@dataclass
class ModelStep:
    """一次前向步的完整记录（也是网页上能看到的“实际分批”单元）。"""

    batch_id: int
    results: List[ModelStepResult]
    compute_ms: float
    member_ids: List[int] = field(default_factory=list)


class DeterministicFakeModel:
    """假模型：前向延迟与输出均为确定性函数。

    延迟模型（毫秒）::

        step_ms = base_ms + prefill_ms_per_token * Σprefill_tokens
                            + decode_ms_per_token * Σdecode_steps

    这样一个 batch 里混有长 prompt 的 prefill 与若干 decode 时，
    长 prompt 会让这一整步变慢 —— 与真实引擎中 attention 计算量
    随 token 数增长的现象一致，且完全可复现。
    """

    VOCAB = ("alpha", "bravo", "cosmos", "delta", "echo", "fable",
             "galaxy", "harbor", "index", "junction", "kernel", "lumen",
             "matrix", "nebula", "orbit", "pulse", "quartz", "river",
             "signal", "tower", "umbra", "vector", "window", "xenon",
             "yield", "zenith")

    def __init__(self,
                 base_ms: float = 8.0,
                 prefill_ms_per_token: float = 0.6,
                 decode_ms_per_token: float = 1.2) -> None:
        self.base_ms = base_ms
        self.prefill_ms_per_token = prefill_ms_per_token
        self.decode_ms_per_token = decode_ms_per_token
        self._batch_counter = 0

    # ------------------------------------------------------------------ #
    # 确定性输出
    # ------------------------------------------------------------------ #
    def seed_for(self, request_id: int) -> int:
        """每个请求固定、可复现的 RNG 种子。"""
        return 0x5EED ^ (request_id * 2654435761 & 0xFFFFFFFF)

    def next_token(self, request_id: int, step_index: int) -> str:
        """由 (请求 id, 第几步) 确定性挑一个词表 token，无需保存 RNG 状态。"""
        seed = self.seed_for(request_id)
        h = (seed ^ (step_index * 0x9E3779B1)) & 0xFFFFFFFF
        return self.VOCAB[h % len(self.VOCAB)]

    # ------------------------------------------------------------------ #
    # 前向执行
    # ------------------------------------------------------------------ #
    def forward(self,
                prefill_ids: Sequence[int],
                prefill_tokens: Dict[int, int],
                decode_ids: Sequence[int],
                decode_step_index: Dict[int, int],
                max_tokens: Dict[int, int],
                generated_counts: Dict[int, int]) -> ModelStep:
        """对一个动态拼出的 batch 执行一次前向。

        - ``prefill_ids``: 本步做 prefill 的请求（携带各自 prompt 长度）
        - ``decode_ids``:  本步做 decode 的请求（携带各自已生成步数）
        - 每个 decode 请求生成一个 token，达到 ``max_tokens`` 即结束。

        返回 :class:`ModelStep`，其中 compute_ms 是该 batch 确定性的计算耗时。
        """
        self._batch_counter += 1
        batch_id = self._batch_counter
        results: List[ModelStepResult] = []
        member_ids: List[int] = []

        prefill_total = 0
        for rid in prefill_ids:
            prefill_total += prefill_tokens[rid]
            results.append(ModelStepResult(rid, "", False, "prefill"))
            member_ids.append(rid)

        decode_total = 0
        for rid in decode_ids:
            decode_total += 1
            idx = decode_step_index[rid]
            token = self.next_token(rid, idx)
            new_count = generated_counts[rid] + 1
            finished = new_count >= max_tokens[rid]
            results.append(ModelStepResult(rid, token, finished, "decode"))
            member_ids.append(rid)

        compute_ms = (
            self.base_ms
            + self.prefill_ms_per_token * prefill_total
            + self.decode_ms_per_token * decode_total
        )
        return ModelStep(batch_id, results, compute_ms, member_ids)

    def reset(self) -> None:
        self._batch_counter = 0
