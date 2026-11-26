# 动态合批在线推理服务（确定性假模型）

一个**零第三方依赖**（仅 Python 标准库 `asyncio`）的在线推理演示服务，
模拟真实 LLM 推理引擎的连续合批调度，并提供可交互网页直观看到：

- **首个输出延迟（TTFT）** 与 SLA 是否满足；
- **实际分批**：每个前向步的 batch 成员、prefill/decode 构成、确定性计算耗时；
- **动态合批**：不同长度的请求在迭代级被拼进同一个 batch，先完成的先离开；
- **截止时间优先（EDF）**：临近死线的短请求紧急插队，必要时抢占非紧急请求；
- **取消回收**：取消一个请求只归还它自己占有的 KV block，同批其他请求不受影响。

## 启动

```bash
python3 -m server.main          # 默认 0.0.0.0:8000
# 或
bash run.sh
PORT=8011 TOTAL_BLOCKS=40 python3 -m server.main
```

打开 `http://localhost:8000/` 即可使用网页。

可调环境变量：`HOST` `PORT` `TOTAL_BLOCKS` `BLOCK_SIZE` `MAX_BATCH_SLOTS`
`TICK_INTERVAL_MS` `URGENCY_WINDOW_MS` `TIME_SCALE`（0 = 不模拟计算耗时，供测试）。

## 测试

```bash
python3 -m tests.test_scheduler     # 调度器/资源池 8 个场景
python3 -m tests.test_http_e2e      # 真实 HTTP+SSE 端到端（裸 socket）
```

## 架构

```
web/index.html            单文件网页：SSE 流式渲染、资源池/队列/batch 实时视图
server/fake_model.py      确定性假模型：输出由 (请求种子, 步号) 决定；
                          前向耗时 = base + prefill 量 + decode 量 的确定性函数
server/block_pool.py      KV block 池：按属主记账，release 只动该请求的块
server/scheduler.py       连续合批调度器（核心）
server/http_server.py     标准库异步 HTTP/1.1：JSON API + SSE + 静态文件
server/main.py            入口
```

### 调度器每个 tick 的固定流程

1. **回收取消**：排队中的取消不持资源；运行中的取消走 `BlockPool.release`
   只释放它自己的块，同 batch 其他请求本步的前向结果照常生效。
2. **容量增长**：decode 跨过 block 边界时惰性申请新块；不足则抢占，
   无受害者时保持容量继续、下 tick 重试（不会让异常打死调度循环）。
3. **EDF 接纳**：等待队列按 `(截止时间, prompt 长度, id)` 排序，
   满足 block 与 batch slot 约束才接纳；临近死线（`URGENCY_WINDOW_MS`）
   的紧急请求可抢占一个自身不紧急、持块最多的在跑请求，被抢占者回队重排。
4. **截止时间拒绝**：排队到死线仍未接纳的请求被拒绝，它从未持有任何块。
5. **一次前向**：所有在跑请求（prefill/decode 混合）动态拼成一个 batch，
   按 batch 形状 sleep 确定性的计算耗时，再逐请求派发 token 事件。

### 关键设计点

- **连续合批而非静态组批**：请求在任意 tick 加入/离开，batch 成员每步变化；
  prefill 与 decode 可同批，长 prompt 会按 token 量拖慢整步（贴近真实引擎）。
- **取消的唯一释放入口**：`BlockPool.release(request_id)` 按块属主过滤，
  带防御性断言杜绝串号释放；排队取消与运行取消、完成、断连全部收敛到这一处。
- **断连即取消**：SSE 连接的传输层 EOF 回调（带 50ms 轮询兜底）触发取消，
  浏览器关闭标签页等价于显式取消。
- **确定性**：同种子同输入永远得到同序列 token 与同形状同耗时，便于演示与测试。

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/requests` | 提交 `{prompt_tokens, max_tokens, sla_ms}`，返回 `request_id` 与流地址 |
| GET  | `/requests/{id}/stream` | SSE：queued/admitted/prefill_done/first_token/token/finished/canceled/rejected |
| POST | `/requests/{id}/cancel` | 显式取消，回收只涉及该请求 |
| GET  | `/events` | 全局 SSE 事件总线（batch、提交、接纳、抢占、回收……） |
| GET  | `/state` | 资源池、队列、在跑请求、近 15 个 batch、统计指标快照 |
| POST | `/reset` | 清空全部请求与资源 |

网页每 150ms 轮询 `/state` 渲染调度视图，同时用两个 SSE 连接分别接收
单请求 token 流与全局事件流。
