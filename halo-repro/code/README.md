# 代码：补丁、新增源码、入口脚本

上游是 Apple 的 [`apple-aiml-research/ml-halo`](https://github.com/apple-aiml-research/ml-halo)，基线提交 `35d8334`（仓库的第三次提交：初始发布之后只多了一个 `.nojekyll` 和 arXiv 链接；也是 12-30 时的最新一次）。我们没有 fork，机器上是一份检出加本地改动；**不向上游提 PR**。本目录是这些改动的可分发形式，按“改了什么”分三样：

| 样子 | 在哪 | 是什么 | 多大 |
|---|---|---|---|
| 对上游 14 个文件的修改 | [`patches/0001-generator-datagen-tracker-changes.patch`](patches/0001-generator-datagen-tracker-changes.patch) | 工作树相对 `35d8334` 的 `git diff`，+1,511 / −70 行 | 120 KB |
| 新增的 10 个源码文件 | [`src/`](src/) | 整份收录，保持仓库里的相对路径；[`src/MANIFEST`](src/MANIFEST) 记两份 SHA-256 | 188 KB |
| 复现要用的入口脚本 | [`ops/`](ops/) | 275 个脚本的**脱敏副本**（§7 说收了哪些，§10 说和原件差在哪），另加 [`host_roles.sh`](ops/host_roles.sh)、[`hosts.env.example`](ops/hosts.env.example) 和清单 [`MANIFEST`](ops/MANIFEST) | 1.25 MB |

另有三个配置在 [`configs/`](configs/)（§8）。**逐字节和机器上一样的原件**在每台机器的 `/data/halo/halo-repo`（工作树）和 `/data/halo/ops`（脚本全量，含没进这里的被取代版本和诊断脚本），以及共享盘上的代码快照（§1）。在机器上做事用原件，读这份公开副本就够了。

## 1. 怎么拿到能跑的代码

**有机器权限**：直接用机器上那份，或者从共享盘的代码快照取（`/data/halo/data/halo-repro-20261230/`，位置、内容和核对办法见 [01](../01-数据与产物在哪.md) §9）。机器上四台的布局相同：

| 路径 | 内容 |
|---|---|
| `/data/halo/halo-repo/` | 上游 `35d8334` 加本地改动和新源码。操作机上是补丁加 `src/` 的结果。两台 T4 上的 tracker 源码与它逐字节相同（补丁后的三个文件、新增的五个都在），`datagen/` 只差动作生成入口——那里是上游原版，T4 上用不到；**NPU 上是较早的一份拷贝**（没有 `.git`，见 §9） |
| `/data/halo/ops/` | 我们的脚本：每条线的入口脚本、被取代的旧版本、诊断脚本 |
| `/data/halo/envs/`、`/data/halo/opt/` | 环境与第三方件（[05](../05-环境与操作.md)） |
| `/data/halo/data/`、`/data/halo/diag/` | 数据与运行目录（[01](../01-数据与产物在哪.md)） |

NPU 两台 `/data` 是同一块共享盘，`halo-repo`、`ops`、数据只有一份；两台 T4 各自一份。

**只有 GitHub**：从基线重建。补丁在 12-30 用 `git apply --check` 对 `35d8334` 的导出核过，套上以后 14 个文件与工作树逐字节相同。

```bash
git clone https://github.com/apple-aiml-research/ml-halo halo-repo
cd halo-repo && git checkout 35d8334
git apply <本目录>/patches/0001-generator-datagen-tracker-changes.patch
( cd <本目录>/src && tar cf - --exclude MANIFEST . ) | tar xf -      # 新源码落到各自的相对路径
( cd <本目录>/src && awk '!/^#/ {print $1 "  " $2}' MANIFEST ) | sha256sum -c   # 应全部 OK
```

依赖按上游的说明装；我们在两种加速器上另装的件见 [05](../05-环境与操作.md) §2。

## 2. 角色名与 `hosts.env`

机器在脚本里一律用角色名：**NPU-A**、**NPU-B**、**GPU-A**、**GPU-B**（是什么、管什么见[总览](../README.md) §4）。真实主机、地址、连接方式在随附的私有说明里，不进公开仓。

原件里写的是真实别名；公开副本里把它们换成了变量：

| 变量 | 是什么 | 谁用 |
|---|---|---|
| `NPU_A` `NPU_B` `GPU_A` `GPU_B` | 四台机器的短别名。这一行把它写进**文件名和标签**：账本目录 `diag/vla2/<别名>/`、释放标记 `release/done_<别名>`、控制文件 `<别名>_addr`、回放数组 `it<N>_<别名>.json.npz` | 主机侧脚本和 Python 入口 |
| `NPU_A_SSH` `GPU_A_SSH` | 操作机的 ssh 配置里到 NPU-A、GPU-A 的名字 | 操作机侧脚本 |
| `GPU_B_ADDR` | GPU-B 的地址。GPU-B 只能从 NPU-A 连到，操作机经 NPU-A 跳过去 | 操作机侧脚本 |
| `HALO_WORKSPACE` | 操作机上放本仓库的工作区 | 操作机侧脚本 |
| `CROSSNET_SUBNET` `SYNC5K_CROSS_IP` | 两台 NPU 之间隧道的网段，和我们的容器在隧道上的地址（[03](../03-VLA训练.md) §8 的跨机通路） | `ops/sync5k_crossnet.sh` |

值的来源主要是 `hosts.env`，一个文件两侧共用，模板是 [`ops/hosts.env.example`](ops/hosts.env.example)。最后那两个隧道变量和各脚本自己要求的 `A5_ADDR`（另一台 NPU 的地址）、`SYNC5K_PEER` 一样，是调用时带进环境的；机器上的 `hosts.env` 只有四个别名时尤其如此。

- **主机侧**（NPU、T4 上跑的脚本）：每个脚本开头一行 `. …/host_roles.sh`，它读同目录的 `hosts.env`（或 `$HALO_HOSTS` 指的文件）并导出四个别名。所以每台机器的 `/data/halo/ops/hosts.env` 里只要有那四行。没有这个文件时用占位值 `npu-a` 等，读不到任何已有文件——这是有意的，别拿占位值跑。
- **操作机侧**：每个脚本开头一行 `. …/hosts.env`，要全部变量；没有这个文件脚本直接退出并提示。文件可以放在别处，用 `HALO_HOSTS=<路径>` 指过来——含地址的文件不想放进仓库目录时就这么用。**直接运行 Python 入口**（不经 `.sh`）之前先 `. /data/halo/ops/host_roles.sh`（主机上）或 `. hosts.env`（操作机上），否则别名是占位值。
- `hosts.env` 的每一行都是 `export 变量=值`，所以 `. hosts.env` 之后启动的 Python 也看得到。

**别名要用真实值**。盘上的文件名带的就是真实别名，比如回放数组叫 `it<N>_<GPU-A 的别名>.json.npz`；填成别的名字，脚本就找不到已有的账本、标记和控制文件。

## 3. 部署

在已有机器上什么都不用部署：原件都在。把公开副本部署到一套新机器时：

1. 按 §1 重建 `halo-repo`，放到 `/data/halo/halo-repo`。
2. `ops/` 放到 `/data/halo/ops`：`mkdir -p /data/halo/ops && cp -R <本目录>/ops/. /data/halo/ops/`。
3. 写 `/data/halo/ops/hosts.env`（§2），四台都放，操作机的脚本目录里放全量的一份。
4. 操作机的 ssh 配置里要有 `NPU_A_SSH`、`GPU_A_SSH` 这两个名字。
5. 环境按 [05](../05-环境与操作.md) §2 装；数据按 [02](../02-数据生成.md) 生成，或从 [01](../01-数据与产物在哪.md) 的位置取。

脚本里的路径都是 `/data/halo/…` 的绝对路径；换盘要整体改。

操作机侧的脚本按 `$(dirname "$0")` 找同目录和上一级里的产物目录（`ops/r27_t4/video/raw/`、`ops/pair3/` 等），所以它们在 `halo-repo/ops/` 里原地运行；公开副本里没有这些产物目录，取回的东西会落到脚本自己建的目录里。

## 4. 改了名的文件

13 个文件名带主机别名，公开副本里把别名换成角色字母，机器上仍是原名。文档里一律用公开名；原名就是照下表反过来，把角色字母换成那台机器的真实别名（§2）。

| 公开名 | 机器上的原名 |
|---|---|
| `pair3_states_batch_gpu_a.sh` / `_gpu_b.sh` | `gpu_a`、`gpu_b` 处是两台 T4 的真实别名 |
| `pair3_batch_gpu_a.sh` / `_gpu_b.sh` | 同上 |
| `r27_video_batch_gpu_a.sh` / `_gpu_b.sh` | 同上 |
| `r27_video_batch2_gpu_a.sh` / `_gpu_b.sh` | 同上 |
| `r27_gpu_b_pull.sh`、`r27_gpu_b_setup.sh` | `gpu_b` 处是第二台 T4 的真实别名 |
| `vla2_scale_b.sh`、`vla2_scale_b_host.sh` | `b` 处是第二台 NPU 的真实别名 |
| `daily/run_gpu_a.sh` | `gpu_a` 处是第一台 T4 的真实别名 |

## 5. 补丁改了上游的什么

| 文件 | 行数 | 改了什么 | 用在哪 |
|---|---|---|---|
| `datagen/motion_gen/generate_sit_traj.py` | +26 −4 | 坐下动作生成的三个参数：`--turn-steps`、`--sit-steps`（分段去噪步数）、`--local-eps`（一个进程连做同一分片的若干条） | [02](../02-数据生成.md) §2 |
| `datagen/scene_gen/blender_util.py` | +4 −1 | Cycles 烘焙在有 GPU 时不把 CPU 加进采样设备（8 核机上 CPU 那一份是最慢的长尾） | 02 §3 |
| `generator/configs/config.py` | +15 | 新开关：`quat_sign_canon`、`frames_mmap`、`max_updates`（按更新数计的预算）、`snapshot_updates` | [03](../03-VLA训练.md) |
| `generator/data/dataset.py` | +115 −22 | 窗口的真实帧数 `real_len`（片段末尾之后重复末帧）、四元数统一符号、帧缓存走 mmap（同机多个进程共享一份）、按登记的样本顺序出批并记账 | 03 |
| `generator/data/traj_extract.py` | +19 | 取窗口时一并给出前导真实帧数 | 03 |
| `generator/data/transforms.py` | +45 −2 | 骨盆四元数按窗口统一符号的变换 | 03 |
| `generator/models/motion_generator.py` | +11 −5 | 采样时可传入初始噪声，配对评估给两个模型同一份 | 03 |
| `generator/scripts/eval_openloop.py` | +28 −3 | 尾段指标：从前缀之后起算的误差 | 03 |
| `generator/scripts/train.py` | +293 −10 | 单卡训练脚本：样本顺序清单、`--arm`、R15/R16 的归因参数、`--mirror-augment`、`--tail-loss-weight`，模型、归一化器和数据的 SHA-256 写进记录 | 03 §3 |
| `generator/training/flow_matching.py` | +9 −2 | 损失接受逐位置的权重 | 03 |
| `generator/training/trainer.py` | +143 −8 | 片段末尾重复帧的权重、按成功更新计的预算和学习率、中途快照、运行记录 | 03 |
| `tracker/training/scripts/rsl_rl/play.py` | +610 −9 | 回放：每环境一条、钉住起始帧、配对评估的影子量和判据记录、`--seed`，修了不退出 | [04](../04-Tracker训练.md) |
| `tracker/training/scripts/rsl_rl/train.py` | +56 | `--freeze-at-t0-prob`、R26 的臂与钩子、`--motion-report`、续训时迭代计数累加（R27 的累计轮数） | 04 |
| `tracker/…/tracking/g1/mdp/commands.py` | +137 −4 | 钉住起始帧（`MOTION_PIN_START_FRAME`、`_IDX`、`_PROB`）、每环境一条（`MOTION_PIN_ENV_CLIP`）、动作张量留在主机内存（`MOTION_STORE=cpu`） | 04 |

奖励、终止、观测的配置文件没有改（04 §2）。

## 6. 新增的源码

| 文件 | 行数 | 是什么 | 用在哪 |
|---|---|---|---|
| `generator/data/mirror_augment.py` | 123 | 训练时即时做的矢状面镜像增广（R16 起的配方项） | 03 §3 |
| `generator/data/r16_views.py` | 175 | R16 配对评估用的冻结镜像视图的读取 | 03（归因串） |
| `generator/data/sync_order.py` | 145 | 同步训练的全局样本顺序：每个 epoch 一个全池排列，种子按 epoch 定 | 03 §5 |
| `generator/scripts/train_sync.py` | 414 | 同步训练的入口：起 W 个进程、校验代码指纹、拒绝越过预算的续训 | 03 §5 |
| `generator/training/sync_trainer.py` | 701 | 多 rank 的训练器：一卡多 rank 的梯度经共享内存求和、跨卡 HCCL、各 rank 商定停止、可续训的检查点 | 03 §5 |
| `tracker/training/scripts/rsl_rl/r27_eval.py` | 324 | R27 的回放：每环境一条、从第一帧起、逐步记录判据和接触力 | 04 §6 |
| `tracker/training/scripts/rsl_rl/r27_video.py` | — | R27 的录像：同一条轨迹的参考动作或跟踪器回放，两个机位，逐步记录 | 04 §7 |
| `tracker/training/scripts/rsl_rl/pair3_states.py` | 227 | 回放一条并逐步写下机器人全部状态（把执行结果画回房间用） | 03 §7 |
| `tracker/training/scripts/rsl_rl/r26_hooks.py` | 398 | R26 的训练钩子：严格肢体规则的记录、回合账本 | 04（R26） |
| `tracker/training/scripts/rsl_rl/return_sampling.py` | 156 | SuperMimic 的按回报重置采样（R26 臂 B 用），只加了三行说明 | 04（R26） |

`src/MANIFEST` 的四列：这里这份的 SHA-256、仓库里的路径、工作树原件的 SHA-256、备注。只有 `r16_views.py` 两份不同：模块说明里的一处主机别名换成了角色名。其余九个与工作树逐字节相同。

## 7. 入口脚本

[`ops/`](ops/) 收的是复现要用的：每条线最终配方的入口和它们调到的东西，外加几个在机器上常驻、需要知道怎么停的。分法和各线的“一步步复现”对应：

| 组 | 主要入口 | 看哪 |
|---|---|---|
| 环境 | `install_tracker_env.sh`、`patch_kimodo_aarch64.py`、`s4_merge_mntp.py`、`build_blender_aarch64.sh`、`r22_env.sh`、`r27_t4_env.sh` | [05](../05-环境与操作.md) §2 |
| 动作生成 | `fast/motion_gen/generate_sit_traj.py`（加速启动器）、`r22_launch.sh`、`r22b_launch.sh`、`vla2_gen_drive3.sh`、`r27_launch.sh` 及各自的 `*_slot*.sh`、`*_one.sh`、`*_recheck*`、`r22_scan.py` | [02](../02-数据生成.md) §2、§6 |
| 房间（两台 T4） | `scene_shard_launch.sh`、`scene_shard_queue4.sh`、`scene_queue_feed.sh`、`scene_share2.sh`、`scene_release_gc.sh`、`room_tmp_cleanup.sh` | 02 §3 |
| 渲染、农庄、释放、下载 | `vla2_render_scene2.sh`、`vla2_farm.py`、`vla2_farm_ext.py`、`vla2_room_pull2.sh`、`vla2_release_loop2.sh`、`vla2_room_release2.py`、`vla2_offload.py` | 02 §4 |
| 数据集与评估集 | `vla_merge.py`、`vla2_staged_subsets.py`、`vla_manifest_build.py`、`vla2_eval_set.py`、`r22_scan.py` | 02 §5 |
| 扩量看护 | `vla3_keeper.py`、`vla3_keeper_restart.sh`、`vla_ext_status.sh` | 02 §7 |
| VLA：单卡配方与评估 | `r22_recipe/`、`vla2_scale_*.sh`、`vla_eval.py`、`r22_eval.sh`、`r22_report.py` | [03](../03-VLA训练.md) §3–§4 |
| VLA：同步训练 | `sync5k_prep.py` → `sync5k_crossnet.sh` → `sync5k_formal.sh` → `sync5k_final.sh`；看护和读数 `sync5k_supervisor.sh`、`sync5k_readout.sh`、`sync5k_plot_curve.py` | 03 §5、§8 |
| 开环回放与配对测试 | `vla_playback_*.py`、`pair3_*.py`、`pair3_fetch.sh` | 03 §7 |
| Tracker：接口与训练 | `r23_*`、`r27_csv.sh`、`r27_npz*.sh`、`r27_split.py`、`r27_driver.sh`、`r27_worker.sh`、`r27_disk_guard.sh`、`r27_cleanup.sh` | [04](../04-Tracker训练.md) §3–§5 |
| Tracker：评估、录像、搬运 | `r27_eval_*.py`、`r27_extra_eval.sh`、`r27_final.sh`、`r27_video.sh`、`r27_archive_*` | 04 §6–§7 |
| 操作机侧 | `r27_start.sh`、`r27_resume.sh`、`r27_unpause.sh`、`r27_status.sh`、`r27_curve_pull.sh`、`*_fetch.sh`、`*_compose*.py`、`daily/` | 04 §7、03 §8 |

每个脚本的头注释写了用法。[`ops/MANIFEST`](ops/MANIFEST) 一行一个文件：公开副本的 SHA-256、公开名、原件的 SHA-256（三列，两个空格分开）。核对手上这一份是不是公开副本：

```bash
( cd ops && awk '{print $1 "  " $2}' MANIFEST | sha256sum -c ) | grep -vc ': OK$'      # 应打印 0
```

在机器上核对没改名的原件用第三列（`awk '{print $3 "  /data/halo/ops/" $2}' MANIFEST | sha256sum -c --ignore-missing`）；改名过的 13 个按原名另查。

**275 个是怎么来的**（12-31 拿共享盘快照里两台 T4 的 `/data/halo/ops` 逐文件对过，§9）：

- 按上表挑出的入口 223 个。
- 入口脚本调到、第一版漏收的 31 个：扩量的看护、审计与释放（`vla2_gen_audit*`、`vla2_gen_fixup.sh`、`vla2_gen_slot2.sh`、`vla2_release_loop.sh`、`vla2_render_scene.sh`、`vla2_room_release.py`、`vla2_room_verify.py`、`vla2_test_gids.py`、`vla_watch.*`、`vla2_watch.*`、`vla_scale_cfg.py`），R22、R25 的看护与读数（`r22_watch.*`、`r25_cfg.py`、`r25_eval.py`、`r25_train.sh`、`r25_used.py`、`r25_watch.py`、`perf_eq_report.py`），R27 的看护与槽位（`r27_monitor.sh`、`r27_slot.sh`、`r27_watch.*`），房间（`scene_share.sh`、`scene_shard_queue.sh`、`scene_shard_queue2.sh`），和读环境标定记录的 `t4_env_ladder_parse.py`。第一版漏了它们，照公开副本部署到一套新机器上时，调用它们的入口会找不到文件。
- 只在两台 T4 上才有的 21 个早期脚本：R01–R14 的 tracker 训练、回放、探针（`tier1.sh`–`tier3.sh`、`lafan_train.sh`、`c500_eval.sh`、`c1000_evals.sh`、`c2000_evals.sh`、`play_*.sh`、`r08play.sh`、`r09probe*.sh`、`r11contrast.sh`、`r12pair.sh`、`r13terr.sh`、`r14arms.sh`、`r14evals.sh`、`f0diag.sh`）和 12-02 那一版 `scene_shard_stop2.sh`。操作机上没有它们的副本，文档和别的脚本也都不引用；收进来只是为了留一份。

**公开的脚本之间核过两遍**（12-31）。一遍按路径和文件名找引用；另一遍不靠写死的模式：把四棵脚本目录（操作机 2,228 个文件、NPU 375 个、GPU-A 109 个、GPU-B 85 个）里没公开的文件，逐个拿文件名在 275 个脚本的全文里搜。结果：

- 没有哪个公开脚本调到没公开的脚本。唯一的命中是 `vla2_gen_chunk.sh` 的注释里提到被它取代的 `vla2_gen_one.sh`。
- 脚本之间传的清单都是公开脚本自己写的：`r27_split.py` 写 `split.json`、`dev_list.txt`、`test_list.txt`，`r22b_manifest.py` 写 `manifest_b2.json`，`vla_playback_select.py` 写 `selection.json`、`metrics.json`，`batch2_ids.txt` 出自 `r22b_select.py` 的输出。其余被提到的是运行记录和状态文件。
- 从别的目录读的配置只有 `/data/halo/diag/r20/cfg/h3_m_t0_s42.yaml`（`vla_mirror_test.py`、`vla_scale_cfg.py`、`vla2_scale_cfg.py`、`r25_cfg.py` 读它）。它和 `ops/r22_recipe/r21_recipe.yaml` 逐字节相同；换到一套新机器时把它拷到那个路径。

**没收的**，原件都在共享盘快照的 `machines/gpu-a/`、`machines/gpu-b/` 里（[01](../01-数据与产物在哪.md) §9）：

- 被后来的轮次取代的实验脚本 27 个，两台 T4 上都有，和操作机 `ops/` 里的相同：R15–R26 的训练臂、回放、读数（`r15arm.sh`、`r19_*.sh`、`r25_*_t4*.sh`、`r26_*.sh`、`joint_deviation_*.py`、`resample_check.py`、`terrain_align_audit.py`、`vram_calib.sh`、`abtest/`、`scene_ab_test.sh`、`scene_gen_gpu_only.py`、`scene_snapshot.sh`）。复现用不到它们；各轮做了什么见 [04](../04-Tracker训练.md)。
- GPU-B 上六个脚本是 12-01、12-02 的旧版（§9），GPU-A 上的旧版 `scene_shard_queue.sh`，几份备份（`blender_util.py.official`、`scene_shard_stop.sh.broken-signals-own-group`、`__pycache__/`），两台都有的 `r26_wm.py`（12-30 20:46 的版本，操作机上是 21:09 的），GPU-A 上 `ops/r27_eval.py` 的一份早期版本（12-01，和 `tracker/` 里的差 33 行；入口脚本调的都是 `tracker/` 里的）。
- `sync5k_curve/d5000_s42_updates.csv`：1.4 MB 的逐步数据表，`sync5k_plot_curve.py` 默认读它。它是结果不是脚本，所以没进公开仓；在操作机的 `ops/sync5k_curve/`、共享盘的 `diag/vla2/sync5k/validation/curves/` 和快照的 `local/ops_rest.tar.gz` 里。画曲线时把它当第一个参数传给脚本。

## 8. 配置

| 文件 | 是什么 |
|---|---|
| [`configs/d5000_sync.yaml`](configs/d5000_sync.yaml) | 正式同步训练用的配置（d5000，16 卡 × 4 rank）。它是单卡的写法：全局批 5,120 是在外层按 rank 数拆成每 rank 的微批；`max_updates: 16200` 是上限，正式跑到 6,000 步停下。头注释里“smoke”字样是沿用下来的，不是冒烟配置 |
| [`configs/d1000_sync.yaml`](configs/d1000_sync.yaml) | 同上，d1000。同步训练的速度和数值验证在它上面做 |
| [`configs/eq3t.yaml`](configs/eq3t.yaml) | 开环评估的配置（评估三件套 eq3t），与台账记的评估代码指纹一起核过（03 §4） |

两份训练配置 12-30 从共享盘 `/data/halo/diag/vla2/sync5k/cfg/` 取回，SHA-256 在 [01](../01-数据与产物在哪.md)。

## 9. 哪一份代码跑出了哪个结果

12-30 在机器上逐文件算 SHA-256 核对的（E1）：

| 结果 | 跑它的代码 | 和本目录的关系 |
|---|---|---|
| 动作生成（各批） | NPU 工作树的 `datagen/motion_gen/generate_sit_traj.py` | 与补丁后的文件逐字节相同 |
| R22 单卡配方、第二批单卡臂（12-03 以前） | 当时 NPU 工作树的 `generator/`：`train.py`、`trainer.py`、`mirror_augment.py` 是较早的版本 | **和补丁不同**。补丁是后来的版本（加了同步训练要的预算、快照、记录）。当时的版本还在 NPU 工作树里，进代码快照 |
| R22 的判决评估、十房评估 | `ops/r22_eval.py`、`ops/vla_eval.py`、`eq3t.yaml` 与 `motion_generator.py`、`dataset.py`、`traj_extract.py`、`transforms.py` | 指纹与台账记的评估代码指纹一致（03 §4）；这四个源码文件与补丁后的相同 |
| 第二批嵌套集的正式同步训练（6,000 步） | 共享盘 `/data/halo/diag/vla2/sync5k/code_prev_20261208_2057_stopfix/training/`（这个目录里只有 `training/`）那一份的 `sync_trainer.py`（`45c017a4…`）：停止修复**之前**的版本 | 本目录的 `sync_trainer.py` 是停止修复之后的版本（`057d063b…`，12-08 20:57 部署到 `sync5k/code/generator`，12-30 实查与工作树逐字节相同）；此后没有再跑过正式训练 |
| Tracker R23–R27 | 两台 T4 工作树的 `tracker/`（9 个源码文件） | 与补丁后的逐字节相同 |

**NPU 工作树和补丁差在哪**（12-31 逐文件核对，24 个文件）：相同的 9 个——动作生成入口、`generator/` 的配置与数据管线（`config.py`、`dataset.py`、`traj_extract.py`、`transforms.py`、`r16_views.py`）、`motion_generator.py`、`eval_openloop.py`、`flow_matching.py`；旧版 7 个——`generator/` 的 `train.py`、`trainer.py`、`mirror_augment.py`，`datagen/scene_gen/blender_util.py`，和 tracker 的 `play.py`、`train.py`、`commands.py`（tracker 在 NPU 上用不到）；不在的 8 个——同步训练的 `sync_order.py`、`train_sync.py`、`sync_trainer.py`（只在 `sync5k/code/generator` 里）和 tracker 的五个新增脚本。

所以**本目录的 generator 代码比正式同步训练实际运行的多一处停止修复**（03 §5 的 12-08 14:49 事故之后加的：各 rank 在同一步停下、各存一份 rank 文件）。它不改变数值，但没有再跑过一次 6,000 步来对照。

**单卡配方的那五个权重也是旧版跑出来的**（12-31 量过，快照 `machines/npu/` 里的 NPU 工作树）：`generator/` 的三个文件和本目录差约五十行。`train.py` 多了 HCCL 初始化、设备写作 `npu:<号>` 和 `npu.manual_seed_all(seed)`；`trainer.py` 多了“一卡多 rank 时不包 DDP”的开关；`mirror_augment.py` 是同一条规则的重新整理。看起来只有随机种子那一行会影响单卡的结果，新旧两版在单卡上没有对跑过（推断）。旧版只在 NPU 工作树和快照里，没有进公开仓。

**两台 T4 上的代码和这里的关系**（12-31，拿快照 `machines/gpu-a/`、`machines/gpu-b/` 里的源码和 `/data/halo/ops` 逐文件算 SHA-256 对照；T4 上的步骤没有照着文档重跑）：

| | GPU-A | GPU-B |
|---|---|---|
| `tracker/` 源码 | 96 个文件与补丁后的工作树逐字节相同；另有装环境时生成的 4 个 `egg-info` 文件。比 GPU-B 多出的 43 个是上游的部署代码（`deploy/`、`deploy_cpp/` 等），没有用过 | 53 个文件逐字节相同；另有 4 个 `egg-info` 文件 |
| `datagen/` | 107 个文件里 106 个相同；`motion_gen/generate_sit_traj.py` 是上游原版（动作生成在 NPU 上做） | 同 GPU-A |
| `generator/` | 上游原版，只有 `data/dataset.py` 是第三个版本；generator 没有在 T4 上跑过 | 没有这个目录 |
| `/data/halo/ops` 的脚本 | 共 110 个：77 个在这里（原件的 SHA-256 与 `MANIFEST` 第三列相同），27 个是被取代的实验脚本（§7），5 个是备份和别的，1 个是旧版 `scene_shard_queue.sh` | 共 86 个：53 个在这里，24 个是被取代的实验脚本，6 个是旧版，3 个是备份和别的 |

所以 **tracker 这条线在 T4 上跑过的源码和最终配方要用的脚本，这里都有**。GPU-B 上那六个旧版分两类：

- `r27_driver.sh`、`r27_eval_run.sh`、`r27_final.sh` 是 12-01 的版本。驱动只在 GPU-A 上跑，GPU-B 上这三份没人用；这里收的是 GPU-A 上后来的版本（任务各自编号、状态文件换了路径、停进程改走 `r27_tree.sh`）。
- `scene_shard_queue.sh`、`scene_shard_stop.sh`、`scene_share.sh` 是 12-02 的版本，GPU-B 出房间用的是它自己这三份。这里收的是后来只更新到 GPU-A 的版本：`scene_shard_stop.sh` 改成按进程逐个发信号（第一版会把自己所在的进程组也发到，把 ssh 会话切断），`scene_shard_queue.sh` 认分片进程的方式变了，`scene_share.sh` 多了打包循环。

## 10. 公开副本和原件差在哪

`ops/` 里的 275 个文件是对机器上的原件做了下面这些改动得到的，别的一字未动：

1. 注释和文档说明里的主机别名换成角色名。
2. 代码里的别名换成 §2 的变量，脚本开头加一行取值。
3. 操作机脚本里从工作区文件读地址的几行，换成从 `hosts.env` 读。
4. 13 个文件改名（§4），其它脚本里对它们的引用跟着改。
5. 两个硬编码的隧道地址（`sync5k_crossnet.sh`）换成变量。

改动是逐文件定规则的，规则要求每处恰好命中写明的次数，全文不留别名、地址和 `/Users` 路径才算过；每个脚本过了 `bash -n` 或字节码编译检查。**公开副本没有在机器上跑过**——在已有机器上用原件。
