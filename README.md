# Embodied AI — 工作记录区

个人工作日志/总结仓库（fork 自 versatile-ai/embodied-ai，本人维护分支：Xxc33128/embodied-ai）。

## sonic-npu/ — SONIC（GR00T WholeBodyControl）→ 昇腾 NPU 迁移研究

实习期主要工作，**按周时间线组织**：每周一个目录，readme 讲本周故事，旁边是原始文档。

| 周次 | 主题 | 一句话结论 |
|---|---|---|---|
| [8/10–8/16](weeks/2026_0810-0816_环境搭建与Isaac排坑/) | 环境搭建与 Isaac 排坑 | 双引擎环境跑通；scenedb 崩溃定位到驱动版本 |
| [8/17–8/23](weeks/2026_0817-0823_Phase7接口门禁与跨引擎审计/) | Phase7 接口门禁与跨引擎审计 | Interface gate PASS 14/14；物理对齐预注册路线确定 |
| [8/24–8/30](weeks/2026_0824-0830_环境收口与Sim2Sim审查链启动/) | 环境收口 + Sim2Sim 审查链启动 | 右肘 armature 不一致确立为分叉首要因素：隔离 MAE ↓74.8% |
| [8/31–9/6](weeks/2026_0831-0906_科学验收收口与主报告定稿/) | 科学验收全链收口 + 主报告定稿 | P1 迁移成立 / P2 无增量 / P3 VALID；final v1 科学结论全过 |
| [9/7–9/13](weeks/2026_0907-0913_调研与归档/) | VLA/WAM 调研 + 远程 NPU 接入 + 修订归档 | 双调研成稿；NPU 机接入排障；② v1.8 / ① v1.5 |

（周时间线 9/14 起延续于下面三个章节，周目录均在仓库根 `weeks/`。）

## GPT-6 Astra 评测复现（9/14 起，独立于 sonic-npu）

- [`weeks/2026_0914-0920_GPT6Astra评测复现/`](weeks/2026_0914-0920_GPT6Astra评测复现/) — 复现 OpenAI × RoboCurve「GPT-6 Astra on robot arms」评测协议（inspect-robots + LLM agent，robosuite 碗任务，每模型 20 trials 统一规程）。周目标、当日记录、标准测试流程（`bowl-eval-v1/`）在内。
- [`gpt6astra-repro/`](gpt6astra-repro/) — 上项代码与结果镜像：已发表脚本快照 + 各批次精简结果（GLM/DeepSeek/Qwen 20-trial 等），图像大块与后续本机工具未上传，镜像覆盖范围见其 README。
- [`gpt-as-policy-repro/`](gpt-as-policy-repro/) — GPT-as-Policy 复现工程（LIBERO-PRO 单线，π₀.₅ 学生 + GPT Direct/Hybrid 三方法 72 格面板）：全部代码 + 264 单测 + 验收证据（240/240 case 池、逐 case 冒烟、动作探针、集成证明）。入口 `docs/acceptance/environment-handover.md`；大文件与敏感项剔除说明见其 `GITHUB_UPLOAD_NOTE.md`。

## 同机仿真与云边验证（9/21 起）

- [`weeks/2026_0921-0927_同机仿真与云边验证/`](weeks/2026_0921-0927_同机仿真与云边验证/) — 新主线「CPU MuJoCo/LIBERO＋NPU π0.5＋Mac 接入 GPT」确定与首周执行：RPent 跨节点复现（Object Swap 18/20=90%，cache 命中率与上游一致）及 Flash Mode / libero_goal 补测、GPT-6 Sol/Astra 同 seed bowl 五次对照、Token 与 Prefill/Decoder 规律分析、init0 18 格全链路记录。周 readme 为总索引。
- [`weeks/2026_0928-1004_RPent双脑对照与回馈/`](weeks/2026_0928-1004_RPent双脑对照与回馈/) — Astra/Sol 双模型 120 集结果与验收证据；历史实验记录以该周文档为准。〔E2〕
- [`weeks/2026_1005-1011_RPent推理性能分析/`](weeks/2026_1005-1011_RPent推理性能分析/) — 120 集耗时复盘、独立 8 集深度计时，以及 DeepSeek 首批接入与流式补测。〔E2/E3〕
- [`weeks/2026_1012-1018_RPent多模型性能分析/`](weeks/2026_1012-1018_RPent多模型性能分析/) — DeepSeek 计时审计、VLM＋VLA 架构调研、综合性能评估汇报（docx/pdf/pptx）、三层研究报告与 Motus 910B3 联合训练预注册。〔E2/E3〕
- [`weeks/2026_1019-1025_Qwen昇腾部署/`](weeks/2026_1019-1025_Qwen昇腾部署/) — Qwen3.8-27B 双卡原生 256K＋四并发部署归档；同期补录 DreamLab（Dream-1/RoboDojo）评测与审计、Motus 联合训练执行增量。〔E2/E3〕

## 具身调研、HomeBody／HALO 复现与 ScientistTwo 复刻（10/26 起）

- [`weeks/2026_1026-1101_具身蒸馏调研/`](weeks/2026_1026-1101_具身蒸馏调研/) — 具身蒸馏六线调研、大小脑联合后训练 RL 调研三册与综合报告；同周三条实验线：Motus LIBERO-Long 阶段报告与续训记录（9000 步 76%）、DreamLab 四瓶入桶 Dream-1 对 Astra 的对比（双方 0/3）、HomeBody 仿真复现报告（51 场 32/51）。〔E1/E2/E3〕
- [`weeks/2026_1102-1108_HomeBody复现与ScientistTwo复刻/`](weeks/2026_1102-1108_HomeBody复现与ScientistTwo复刻/) — HomeBody 51 场基线冻结、SONIC 全身动作库接入、VLM×SONIC 实验分支的设计与计划（姿态套件 60/60，其余五套正式验收未运行）与 ARDY 诊断；ScientistTwo 六阶段 agent 框架复刻（终审 GO 7/10，试跑均为模拟后端）。〔E1–E3〕
- [`weeks/2026_1109-1115_Qwen换脑与HALO调研/`](weeks/2026_1109-1115_Qwen换脑与HALO调研/) — HomeBody 换脑对照：本地 Qwen3.8-27B 36/51 对 DeepSeek 32/51，关思考则跌到 8%；Apple HALO 代码调研（方法论开源、权重不发布）与架构总结；"大模型指导具身"专题的链接清单与控制拓扑核对。〔E1/E2/E3〕
- [`weeks/2026_1116-1122_HALO复现归因与首条合格/`](weeks/2026_1116-1122_HALO复现归因与首条合格/) — HALO 复现从 Phase 0 冒烟、首批 30 集 0 合格的归因（15 去噪步做不完 TURN／SIT）到 11-19 首条合格轨迹，及回放评估器修复与四周执行包；坐稳与在线闭环仍未测。〔E2〕
- [`weeks/2026_1123-1129_HALO盲评与四周包/`](weeks/2026_1123-1129_HALO盲评与四周包/) — 旧包结项（盲评 1/2）；R16–R22 归因：batch=2 掩盖了镜像与尾段权重两个结论，R22 新自然源判决通过；交接材料上传公开仓、合作者调研报告核查。〔E2〕
- [`weeks/2026_1130-1206_HALO四周包收口与VLA转向/`](weeks/2026_1130-1206_HALO四周包收口与VLA转向/) — HALO 教师线收口：R24 归因冻结旧教师、R27 从头训练留出集 83/100 完整坐稳；VLA 转向：官方房间重渲染第二批、两机 16 rank 同步训练预演全绿（d5000 待冻结）。〔E2〕
- [`weeks/2026_1221-1227_π1调研/`](weeks/2026_1221-1227_π1调研/) — π1（Physical Intelligence，2026-12-16）调研：action-native 预训练配方（Qwen3-8B 纯文本起步、动作与未来视频同场 flow matching、价值专家的优势分位条件、任务级与运动级异步推理）、physical task horizon 评测（6 分 53 秒，π0.7 为 39 秒）、VLM 与跨本体结果、读数注意与开放状态（权重未放，openpi 仍停在 π0.5）。〔E2/E3/E4〕
- [`halo-repro/`](halo-repro/) — HALO 复现（Apple HALO 在昇腾 NPU 和 Tesla T4 上的复现；记录截至 2026-12-30）：做了什么，数据和产物在哪几台机器、怎么取怎么核，别人怎么一步步重做——数据生成、VLA（generator）训练、Tracker 训练各一份，另加环境与操作；附对上游 `35d8334` 的补丁、新增源码、复现用的入口脚本。读者是有机器权限的接手人。〔E2〕

完整周目录见 [周时间线索引](weeks/README.md)。DeepSeek 的计时有效性与阶段命名采用 [10/12 审计口径](weeks/2026_1012-1018_RPent多模型性能分析/ds-report/README.md)，前一周保留原始分析过程。

## 交接材料与数据发表（2026-11 起）

- [`huawei实习_交接材料_20261125/`](huawei实习_交接材料_20261125/) — 交接包（2026-11-25 上传）：自 2026-10-16 测试报告与原始数据归档选出的 DreamLab 报告包、HomeBody 换脑精选视频、HALO ep10000 生成回放与 R15 物理跟踪回放、RPent deep-timing 补充录像及各归档包，7,224 文件、3.52 GB，含 README 索引与 SHA256 清单；其中 1 个 tar.gz 为 API key 脱敏副本（差异见其脱敏说明）。
- [`docs/embodied-llm-survey-20261125/`](docs/embodied-llm-survey-20261125/) — 合作者具身 LLM 调研报告（v2.1，含统一视频控件）。
- [`docs/panda-deepseek-20260915-requests/`](docs/panda-deepseek-20260915-requests/) — Panda DeepSeek V4.1 批次逐请求明细（929 请求 / 361 决策；字段口径与对账见其 README）。

## 成果区（不按周拆分）

- [`sonic-npu/reports/`](sonic-npu/reports/) — 三份主报告现行版（② 原版解析 v1.8 / ③ 分支审计 v1.4 / ① B 路线 v1.5）+ `00_总览.md` 导航。**推荐阅读顺序：② → ③ → ①**（懂原版 → 盘现状 → 评新路）。
- [`sonic-npu/lectures/`](sonic-npu/lectures/) — 讲解提纲 + 三份讲稿（版本对应表在内）。
- [`sonic-npu/sim2sim-final/`](sonic-npu/sim2sim-final/) — Sim2Sim 最终交付报告子集（最终版报告、claim 矩阵、validation、指标图、代码快照）。
- [`sonic-npu/packages/`](sonic-npu/packages/) — 9 个实验反馈包（Git LFS）+ SHA256SUMS。
- [`sonic-npu/notes/`](sonic-npu/notes/)、[`sonic-npu/survey/`](sonic-npu/survey/)、[`sonic-npu/handover/`](sonic-npu/handover/) — 迁移实证笔记、知识底稿（综述/SONIC 论文精读/代码解析）、交接类文档。
- [`sonic-npu/MANIFEST.md`](sonic-npu/MANIFEST.md) — 完整内容索引 + 未上传大文件（1.75GB final zip 等）的 SHA256 与保存位置。

## 收录规则

周目录只收录**结论/报告/预注册类**文档（审查裁决、验收结论、调研结论、根因归档、实验计划）；执行指令与交接类不入时间线（交接文档在 `handover/`，工具类仅在周 readme 留索引行）。

## 历史

- 原 DreamZero NPU 训练交付物已于 2026-09-08 清理：报告保留在本仓库 git 历史（`git show b62887c:dreamzero/final_report.html` 可找回）；代码改动在独立仓库 zhangqin200182/dreamzero。
