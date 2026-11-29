# Panda DeepSeek V4.1 批次：逐模型请求明细（2026-09-15）

对应批次：`gpt6astra-repro/logs-deepseekv4.1-subagent20-20260915-1435/`（persistent-subagent 接入，robosuite-bowl-paired20-v1，seed 2000–2019，20 个有效 trial，含第 7、16 次的有效重跑）。

**结论：现有表格、导出和日志足够，无需补测。** 批次目录内的表（`summary.csv`、`tokens-and-timing.csv`、`timing-breakdown.csv`）只到 trial 或动作决策（call）粒度；逐请求粒度由本机 opencode 会话库聚合得出——该库也是批次自身计时分析（`timing-analysis.md`）的数据来源。本目录把这一层整理成表，并附口径说明与复核数字。

## 文件

| 文件 | 内容 |
|---|---|
| `panda-deepseek-request-details.csv` | 逐请求明细，929 行；每行 = 一次模型往返（会话库中的一条 assistant 消息） |
| `panda-deepseek-session-map.csv` | 20 个有效会话的身份映射（trial ↔ 会话 ID ↔ attempt ↔ 决策数） |
| `extract_requests.py` | 只读提取脚本，可从 opencode 会话库重新生成本表 |
| `SHA256SUMS` | 上述文件的 SHA256 |

CSV 均为 UTF-8、逗号分隔、无 BOM。

## 粒度与身份

- 一行 = 一次模型请求。929 次往返分布在 361 个动作决策（`policy_call`，1–20）内，平均 2.57 次/决策；一次决策内的往返包括轮询邮箱、读图、提交决策与确认，每个工具结果都会触发一次新往返。
- `policy_call` 由邮箱命令序列（`next`/`submit --call N` 的输出）顺序归组；每轮归属消息的时间范围已与批次 `call-XX-started/ended.json` 独立核对，361/361 通过（±45 s 容差）。
- 21 行未归属到任何决策：20 行为试次结束后的总结消息（`finish=stop`），1 行为返回 TRIAL_FINISHED 的末次轮询（trial-16）；见 `flags`/`status_note`。
- 第 7、16 次为有效重跑（`attempt=2`）。两次先行无效 attempt（子 agent TLS 证书错误，调度判定 void）的会话**未纳入本表**；其 12 条 assistant 消息即批次 `timing-analysis.md` 中"941 次 assistant 消息"与本表 929 的差额来源（941 = 929 + 12）。如需该 12 条可另行提供。

## 字段字典（`panda-deepseek-request-details.csv`，43 列）

| 列 | 含义 |
|---|---|
| `trial` / `scene_seed` / `attempt` | 测试编号（1–20）、场景 seed（2000–2019）、attempt（7/16 为 2，其余为 1） |
| `session_id` / `msg_index` / `message_id` | 会话 ID、会话内 assistant 消息序号（1 起）、消息 ID |
| `policy_call` | 所属动作决策编号（1–20；空 = 未归属，见上） |
| `mailbox_ops` | 该请求内执行的邮箱操作，如 `next->call1`、`submit#3->call4`、`submit#19[error]`、`submit#5[ok·tail]->call6` |
| `request_created_ms` / `request_completed_ms` | 请求开始/结束（毫秒 epoch，UTC） |
| `request_created_utc` / `request_completed_utc` | 同上的 ISO8601 |
| `duration_s` | 请求总耗时（completed − created，秒） |
| `first_output_wait_s` | 首输出前等待 = 首个输出片段 start − created（秒）；**可直接作为 TTFT**，注意首输出是否含思考见下 |
| `first_output_kind` | 首个输出片段类型（reasoning / text） |
| `thinking_stream_s` | 思考输出阶段时长 = 各 reasoning 片段 (end−start) 之和（秒，仅完整计时片段） |
| `thinking_window_s` | 思考窗口 = 首 reasoning start → 末 reasoning end（含段间空隙） |
| `text_stream_s` / `text_window_s` | 正文片段的同口径时长/窗口（仅 224 行含正文片段） |
| `output_window_s` | **首末输出间完整时长**（首个输出片段 start → 末个输出片段 end）；可直接用于平均 TPOT |
| `inter_output_gap_s` | 相邻输出片段之间的未归属空隙之和（仅 ≥2 个输出片段的行有值） |
| `post_output_tail_s` | 末输出 → 请求结束的收尾时长 |
| `times_complete` | 0 = 该请求含 1 个无 end 时间戳的截断思考片段（全表 3 行），其 stream/gap 为下界 |
| `n_reasoning_parts` / `n_text_parts` / `n_tool_parts` / `tools` | 各类片段计数与工具名列表 |
| `tool_error` | 该请求内是否有工具执行报错 |
| `finish` | 会话库记录的结束原因：`tool-calls` 899 / `stop` 20 / `unknown` 10 |
| `flags` | 机器可读状态标记（分号分隔），见"状态与重试" |
| `status_note` | 人读状态说明 |
| `tokens_input_uncached` | 输入 token 的**未命中**部分（会话库 `input` 字段） |
| `tokens_cache_read` / `tokens_cache_write` | 输入 token 的缓存命中 / 写入（本批 write 全为 0） |
| `tokens_input_total` | 输入总量 = uncached + cache_read + cache_write；**缓存不含在 `input` 字段内**，已单列 |
| `tokens_output_visible` | 正文/工具调用输出 token |
| `tokens_reasoning` | 思考 token（与上一项分列） |
| `tokens_output_total` | 输出总量 = visible + reasoning |
| `tokens_total` | 会话库 `total` 字段 = 输入总量 + 输出总量（已逐行核对等于四项之和） |
| `cost_estimate_usd` | opencode 记录的参考成本估算（**非账单**；20 会话合计 $3.02） |
| `model_id` / `provider` / `variant` | `deepseek-v4.1-flash` / `opencode-go` / `max`（快照不可独立验证，见批次 `experiment.json`） |

## 时间口径

- 全部时间戳为 opencode **客户端记录的流式事件时间**（毫秒 epoch，UTC），非服务端时间，不含 socket 建立前的等待。
- `first_output_wait_s` 的首输出**含思考**：878/929 行的首片段是 reasoning（DeepSeek 先输出思考）；其余 51 行仅工具调用、无 reasoning/text 片段时间戳，该列为**空（未知，不补 0）**。
- 工具片段的执行时间（`state.time`）未纳入本表：属本地执行，不是模型输出窗口；如需可从会话库补提。
- 工具调用参数的流式输出窗口未单独打点，并入 `post_output_tail_s`。

## TPOT 计算建议

本表不代做单一口径的 TPOT，提供窗口与 token 原值，两种候选口径：

- 含思考：`output_window_s ÷ tokens_output_total`
- 仅正文：`text_window_s ÷ tokens_output_visible`（仅 224 行有正文窗口）

分母定义（是否减 1、是否含思考）由使用方注明。

## 状态与重试

- `finish` 分布：`tool-calls` 899 / `stop` 20 / `unknown` 10。
- **10 条 `unknown`**（trial 6/7/12/15/17/19/20）：仅有思考片段、无工具调用、usage 记录为 0 的"空转"响应，其后均正常继续；`flags=reasoning_only`。
- **提交事件**：361 次有效提交（= 361 个动作决策），另有 **13 次失败尝试**（`flags=submit_error`），失败原因：shell 引号错误（`zsh: unmatched "`）、参数被引号打散（argparse `unrecognized arguments`）、错误解释器路径（`.venv-bowl` 不存在）、过早/重复提交（`ValueError: No matching pending request` / `Response already submitted`）。均在随后重试成功，不影响批次有效性。
- **10 次提交输出被调用方用 `tail -c` 截尾**（trial-9 的 call 5–14，`flags=submit_output_trimmed_by_caller`）：输出只见请求 JSON 尾部，成功性由调用链推进确认（该 trial 后续 call 6–15 依次到达）。
- 1 次工具错误（trial-1 读图 `File not found`，`flags=tool_error`）。
- 无取消；无提交超时（`PENDING` 0 次）。

## 与批次账目的对账（复核）

- 929 行 = 20 个有效会话的 assistant 消息总数；361 个 `policy_call` = 批次 `policy_calls` 合计。
- 逐 trial 的 `tokens_total` 求和与批次 `subagent-usage.csv` **20/20 完全一致**；总计 155,501,638（cache read 147,706,880，占 95.0%）。
- `duration_s` 合计 48,965 s；中位 34.7 s、均值 52.7 s、最大 1141.6 s；>600 s 2 次、>300 s 6 次、>180 s 34 次——与批次 `timing-analysis.md` 一致（该文"48,958 s"与本表差 <0.02%，为聚合边界差异）。
- 每轮归属消息的时间范围与批次 `call-XX-started/ended.json` 独立核对：361/361 通过。

## 限制与未知项

- 无服务端逐 token 时间戳；首输出前等待为客户端口径。
- 51 行仅工具调用的请求无首输出时间（null）。
- 3 行含截断思考片段（`times_complete=0`），stream/gap 为下界。
- 模型快照不可独立验证（opencode-go 子 agent 后端）。

## 复现

```sh
python3 extract_requests.py --db <opencode.db> --session-map <输入映射.csv> --outdir <输出目录>
```

输入映射需含列：`trial, scene_seed, attempt, session_id, policy_calls, note`（本批的身份来源为批次目录的 `subagent-usage.csv`）。脚本只读，不改动任何原始记录；数据源为本机 opencode 会话库（`~/.local/share/opencode/`）。
