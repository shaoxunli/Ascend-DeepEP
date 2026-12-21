# DeepEP PR #14 · EP4 同机验证

在同一台 Linux 主机、同一组四卡上重新测量主线 A 和 [PR #14](https://github.com/Ascend/DeepEP/pull/14) 的 B 版本。两版使用本目录的同一份驱动、Golden、路由生成器、Profiler 解析器与汇总程序。脚本不读取历史基线。默认跑标准档，完成后直接打开输出目录里的 **report.html**。远端 Agent 可直接读取 **summary.json**、**precision.csv** 与 **comparison.csv**。

## 一键运行

准备一台已加载 CANN 环境的 Global Clos 节点，使用支持 peer UDMA 的四张空闲卡。使用现场可正常运行 DeepEP 的 Python 环境，含匹配的 PyTorch、torch_npu、Gloo、CANN profiler 及其导出依赖。双方须能写入结果目录、临时目录和 JIT 缓存。建议用短路径和本地磁盘。

### 直接从 Git 跑标准档

在已具备[仓库构建依赖](../../../docs/build.md)的环境执行。拉取子模块需要访问 GitHub 和 GitCode。所需 Python 构建包在仓库根目录的 `requirements-build.txt` 中。每次执行请用新的输出目录。

```bash
git clone --single-branch -b ep4-pr14-verify https://github.com/shaoxunli/Ascend-DeepEP.git ep4-check
cd ep4-check/benchmarks/clos/ep4_verify
bash run_ep4.sh --from-git --output /data/ep4_ab
```

`--from-git` 优先使用本次 clone 中的两份固定提交，在输出目录的 `source_A`、`source_B` 分别检出干净源码。缺少相应 Git 对象时从 fork 获取。脚本初始化锁定的 SHMEM、DeepJIT、fmt 子模块，逐一核对版本，分别构建两套 SHMEM 和 DeepEP。每份 wheel 用 `pip --no-index --no-deps --target` 装入结果目录下各自独立的路径，保留原 Python 环境。脚本所在工作树不会被切换。默认解释器为 `python3`，可用 `PYTHON=/path/to/python bash run_ep4.sh ...` 指定。

首次上机可以先测快速档，再复用构建出的 wheel 跑标准档，省去重复编译。

```bash
bash run_ep4.sh --from-git --suite smoke --output /data/ep4_smoke
bash run_ep4.sh --main /data/ep4_smoke/install_A --pr /data/ep4_smoke/install_B --output /data/ep4_standard
```

### 联网 Agent 与四卡节点分离

两侧均可读写同一共享目录时，联网 Agent 先将本仓库 clone 到 `/shared/ep4-check`。再用以下命令准备包含 Git 元数据的两份源码。四卡节点只需访问共享目录和本机的编译、运行依赖。

```bash
# 联网 Agent 执行
bash /shared/ep4-check/benchmarks/clos/ep4_verify/run_ep4.sh --fetch-only --output /shared/ep4_sources

# EP4 节点执行
bash /shared/ep4-check/benchmarks/clos/ep4_verify/run_ep4.sh \
  --main /shared/ep4_sources/source_A --pr /shared/ep4_sources/source_B --output /data/ep4_ab
```

已有匹配的 wheel 时，可直接传文件路径或各自只含一份 wheel 的目录，例如 `bash run_ep4.sh --main /data/main --pr /data/pr --output /data/ep4_ab`。也可分别放入脚本目录下的 `main/`、`pr/`，执行 `bash run_ep4.sh`，输出自动命名。

### 接受的版本输入

| 角色 | DeepEP 固定提交 | 对应的 SHMEM |
|---|---|---|
| A · Ascend 主线 | `1926aa05376da3b4125e863965e260bb09f0dc62` | `5dd4c3710b5a272f97ca18240472e1fe50635c7a` |
| B · Ascend/DeepEP PR #14 | `3bfc03608e29551d50ef7d4756700dad19c36ad1` | `ea8f263a524a8307641b3cb00ae26dab9e92981a` |

- 也可分别传安装好对应 wheel 的虚拟环境目录或 Python 可执行文件，例如 `--main /opt/main/bin/python --pr /opt/pr/bin/python`。两个环境的 Python、torch、torch_npu、编译架构、索引宽度、可见卡等需一致。请清理会改变 DeepEP 加载顺序的旧 PYTHONPATH 和外部 SHMEM 库路径。
- 也可传两个已检出上述提交、初始化好锁定子模块的 Git 源码目录。脚本会检查 HEAD、SHMEM gitlink、实际子模块 HEAD 及已跟踪改动，依次运行 `scripts/build_shmem.py` 和 `pip wheel`。此方式在各源码树内生成构建产物，默认架构为 Ascend950。`--main` 和 `--pr` 指定本地源码时不会联网更新子模块。
- 固定版本用于重现这次 PR。启动时校验两版各四个 Python 源文件指纹和实际包路径，运行时记录各 Rank 已加载的库路径和 SHA-256。wheel 自身的二进制提交来源仍需由构建方保证，文件指纹不能证明完整 Git 来源。两个版本的 SHMEM 随各自版本配套，差值反映整套改动。
- 默认使用逻辑设备 0～3，已设置 `ASCEND_RT_VISIBLE_DEVICES` 时按可见列表编号。`--first-device 4` 选择逻辑 4～7。每轮各启动一次四进程 torchrun，版本间串行。仅在已确认物理机型且拓扑探测不可用时使用 `--explicit-global-clos`。该参数跳过自动探测，不能证明机型。

## 运行档位

| 参数 | 64 AIV 时配置数 | 轮次和采样 | 用途 |
|---|---:|---|---|
| `--suite smoke` | 2 | ABBA，预热 2，每个操作 5 次，诊断 3 次 | 检查 V1 非展开、V2 展开、分配计数与 Profiler 链路，未单独估计 A/A 波动 |
| `--suite standard` | 31 | 先跑 A、A，再 A₁ B₁ B₂ A₂，预热 10，正式 50，诊断 10 | 默认验收，预计 728 条 Rank 精度记录，570 组四卡操作测量 |
| `--suite full` | 146 | 与标准档相同 | 扩展形状、核数、FP8、不同专家数、热点、K 值、Handle 快照和长循环，耗时较长 |

标准档覆盖 V1/V2、expand 0/1、带权与无权 Fresh/Cached/Combine。包含 T=129、4096、8192，H=2816、6144，BF16 主负载和 FP8 小规模验证。V2 固定 D=8 扫 N=8/16/32/64，V1 另测 PR 独有的 D=8、N=32。含掩码、零接收、对向 Rank、热点、通信流分配、同一 Handle 交替复用，部分边界配置仅测精度。`_defaultcombine` 组单测 `combine_notify=False` 的默认 Combine，其他组使用独立 Notify 便于拆分耗时。

```bash
# 仅预览，不访问 NPU，不需要安装 torch
bash run_ep4.sh --plan-only --suite standard --output /data/ep4_draft

# 精简业务配置，重点负载独立重复 3 组 ABBA
bash run_ep4.sh --main /data/main --pr /data/pr --cases cases.example.json --blocks 3 --output /data/ep4_focus

# 保留每次 CANN 导出，便于排查
bash run_ep4.sh --main /data/main --pr /data/pr --suite smoke --keep-traces --output /data/ep4_trace

# 在保留完整结果树时重新汇总，不重新执行算子
python3 -B run.py --report-only /data/ep4_ab

# 离线自测只用临时合成数据，不产出实测报告
python3 -B run.py --self-test
```

可用 `--samples`、`--warmup`、`--diagnostic-samples`、`--aa-runs`、`--blocks` 调整采样。`--max-aiv 32` 或 `48` 限制内置 Notify 扫描，Permute/Unpermute 仍取两端同样的 min(64, 设备 AIV)。`--huge-pages` 要求现场有 1 GiB 大页，`--no-flush-l2` 关闭清洗。`--timeout` 为每个配置含导出的看门狗秒数，默认 1800。默认抢占本用户本机的脚本互斥锁，不阻止其他任务使用设备。

### 自定义负载

`cases.example.json` 是可直接运行的数组。`api` 取 `v1` 或 `v2`，`t` 为每 Rank token 数，`h` 为 hidden，`k` 为 top-k，`d` 为通信 AIV，`n` 为 Fresh 逻辑通道及 Notify AIV。默认 `experts=256`、`seed=20260823`、`dtype="bf16"`、`expand=0`、`copy=true`。`copy=false` 仅用于 V2。`route` 可选 `uniform`、`hot`、`masked`、`opposite`、`local`、`zero_recv`、`group`。

`operations` 省略时全测，`[]` 表示只跑精度。可选 `fresh`、`fresh_w`、`cached`、`cached_w`、`combine`、`combine_w`，其中 `_w` 表示带权。`stress` 指定额外的 Cached/Combine 交替次数，每 32 轮及末轮核对。`allocation_stream=true` 在通信流分配。`combine_notify=false` 测默认 Combine。V1 的 D≠N 仅 PR 可运行，自定义列表至少保留一个能在主线上执行的配置。

## 如何读报告

| 文件 | 内容 |
|---|---|
| `report.html` | 本地离线打开，按配置、操作、指标、判断筛选。默认显示核心指标，选择全部可看完整分解 |
| `precision.csv` | 每轮每配置每个 Rank 的 Golden、完成检查项、首个失败阶段、路由 SHA、SHMEM 容量提示 |
| `comparison.csv` | 每配置每操作每指标的 A/B、绝对差、百分比、A/A 波动、主线漂移、各组比值、判读 |
| `runs.csv` | 每轮的时延、分配指标、时间采集器、带宽分子、实际打包区和 mapped_counts |
| `samples.csv` | 以 pass_type 区分干净计时、设备采样、分配、生命周期、V2 主机诊断的四卡聚合记录 |
| `summary.json` / `plan.json` | 完成度、异常、测试计划和版本信息 |
| `轮次/配置/rank*/操作/result.json` | 逐 Rank 原始采样、各 kernel 名称、Block Num、时间戳、阶段、分配校准和工厂分布 |

**精度先行。** 所有配置先对照独立 CPU Golden。比较路由、各类前缀、接收行、权重、发送位置、展开映射和 Combine。FP8 逐字节比较有效载荷，另检 scale。展开路径按本地专家求和后转 BF16、跨 Rank 再求和。带权 Combine 检查返回的权重，权重不乘入 payload。V2 快照模式在 Fresh 完成后覆盖原始 idx 再使用 Handle，借用模式保持输入不变。额外保留首次输出，跨多次操作后复核。

**计时相互独立。** 每次先清洗 L2，再在通信流做全 Rank 同步，计时区间不含这两步。各 Rank 同序号先取最大耗时，再统计 P50/P95。不同轮、不同时间轴的数据不可相加或相减来推算分配耗时。

- `notify_us` 是 Notify kernel 时间。Fresh、Cached、Combine 分开列。`layout_notify_us` 从 Layout 开始到 Notify 结束，`notify_gap_us` 从 Notify 结束到通信开始。V2 Fresh 另采主机等待总数、剩余专家计数、输出就绪等时间。
- `alloc_requests` 读取 NPU 缓存分配器 `allocation.all.allocated` 的调用增量。`alloc_bytes` 为分配字节增量，支持时另列 `requested_bytes`。每个操作先用一次单 Tensor 申请校准。`aten_alloc_calls` 与 `tensor_host_us` 独立统计调用线程上的 ATen empty 系列工厂，嵌套区间去重，包括 C++ 分配可见的工厂。主计时器失效会尝试 torch_npu 的 CPU 跟踪。该时间含工厂和分析器开销，可能含 CPU 工厂，不能解释为底层 aclrtMalloc 次数或耗时。
- 额外一轮记录输出中的非空 Tensor、按底层地址去重的 Storage、分配器峰值、输出存活、仅保留新 Handle、释放后相对调用前的在用显存增量。返回对象可能引用输入或旧 Handle，Storage 字节与新分配字节分别报告。计数和字节按 Rank 及调用取均值。运行时缺少可选内存计数器时对应列留空。
- `logical_GBps_rank` 的分子为四卡去重后的逻辑接收字节，含 self。Dispatch 按 X、FP8 scales、K 个索引和权重计算，Fresh 无权时扣掉权重，Cached 沿用已有基准的完整逻辑分子。Combine 只计 BF16 X。`remote_GBps_rank` 只计排除 self 的远端 X 与 scales。两项均除以 4、各次最慢 Rank 通信 kernel 时间的均值（μs）及 1000。它们不代表网卡线速。
- `submit_us` 测主机调用至 API 返回，`caller_us` 为调用流 NPU Event 时间，`api_wall_us` 从发起至完成事件同步后的主机墙钟时间。此轮关闭 Profiler 和分配诊断。V1 Fresh 包含 Layout，展开时包含外接 Permute 或 Unpermute。`combine_total_us` 汇总 Unpermute 和通信、Reduce 或融合 kernel，不含独立 Notify 及 kernel 间隔。
- 主线 V1 的 Combine 融合通信和 Reduce，没有可拆分的纯通信带宽。该项只展示 PR 数据，跨版本用 `combine_total_us` 和完整 API。主线 V1 缺带权 Cached 及独立 Notify 分核，相关 PR 项单列。默认 Combine 内部同步时没有独立 Notify 样本。

**变化率与验收。** A/A 用两次额外 A 和第一次正式 A₁ 的极差比估计波动，额外 A 不进入正式版本对照。各组按 `sqrt((B1/A1) × (B2/A2)) − 1` 计算变化率，组间取中位数。A/B 显示正式轮次中位数，绝对差是各配对差值的中位数。正百分比代表带宽提高或耗时增加。各组同方向且幅度超过 A/A 波动和 A₂ 对 A₁ 的最大漂移才提示改善或回退。临界项用 `--blocks 3` 复测。零基线与单侧能力不计算比例。采集完成只表示数据齐全，不能替代回退评估。

## 异常与范围

- 退出码 0 表示采集及必要校验完整。报告发现缺失数据时返回 2。启动、精度、超时或运行异常会非零退出，并在已有正式计划时尽量生成部分报告。先看 `summary.json`、`failure.json`、轮次下的 `run.log` 和 `failure*.json`。未执行和中途终止的 Rank 不算通过。禁止把未完成轮次作为完整 ABBA。
- 大量 CANN 原始导出可能占用较多磁盘。默认仅清理脚本成功解析、写入 result.json 后的本次临时 profiler 导出。失败导出保留，`--keep-traces` 保留所有设备原始导出。`--report-only` 需要完整结果目录。单独复制 `report.html` 即可离线查看汇总，页面中的 CSV 链接需要同目录的相应文件。
- 覆盖单机 EP4 的 eager 路径。多 Buffer 并行、NPUGraph 重放、异常输入别名、强制 SHMEM 回退、训练重叠、EP256/512 多机网络等仍需专项验证。此套 A/B 不能把整版收益单独归因到任一项优化。
- `shared/` 的 CPU Golden、路由、Profiler 采样及阶段解析基于上述 PR 的 `tests/clos/common.py` 与 `benchmarks/clos` 相关文件裁剪和适配。许可见 `shared/LICENSE`。
