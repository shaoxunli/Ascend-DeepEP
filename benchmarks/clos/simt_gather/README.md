# Ascend 950 单卡 SIMT Scale Gather

在一张 Ascend 950DT 上对比 FP8 Dispatch 的 **32 位 Scale 行收集**。A 组直接调用 [Ascend/DeepEP PR #14](https://github.com/Ascend/DeepEP/pull/14) 在 [ae5af94](https://github.com/shaoxunli/Ascend-DeepEP/commit/ae5af9456ee1477c14a70ff9baeadd5d6162d937) 的 [三个原始 VF](../../../csrc/direct/kernels/dispatch/dispatch_scale_pack.h)，B 至 H 使用相同的索引、分核、输入及输出格式。

### 一键执行

在已安装 CANN 和驱动的 Linux 节点执行。需要一张空闲的 950DT、Bisheng（支持 `-xasc --npu-arch=dav-3510`）、g++、Python 3.9+ 和 NumPy 1.24+。无需安装 DeepEP、PyTorch、SHMEM 或初始化子模块。

```bash
git clone --single-branch -b fp8-scale-simt-bench https://github.com/shaoxunli/Ascend-DeepEP.git
cd Ascend-DeepEP
bash benchmarks/clos/simt_gather/run.sh --device 0
```

脚本优先使用已有的 `ASCEND_HOME_PATH` 环境，未设置时尝试加载 `/usr/local/Ascend/cann/set_env.sh` 或 `/usr/local/Ascend/ascend-toolkit/set_env.sh`。自定义安装路径请先 source 对应版本的环境脚本。可用 `PYTHON`、`CXX`、`BISHENG` 指定工具路径。设备号遵循当前进程的逻辑编号。

脚本会独立编译、启动单进程测试并打印结果目录。默认目录为仓库下的 `benchmark-runs/simt-gather-<时间戳>/`。通过 `--output` 指定新目录可以单独保存结果。返回码 0 表示所有样本已完成、计时有效、所有输出和保护区逐 bit 一致。程序出错、漏测或精度不符返回非零。性能升降不决定退出码。

| 测试集 | 配置数 × 方案数 | 默认预热 / 采样 | 覆盖范围 |
| --- | ---: | ---: | --- |
| `--suite smoke` | 16 × 8 | 2 / 5 | 快速检查编译、四条路径、双 worker 和回退 |
| `--suite quick`（默认） | 88 × 8 | 10 / 100 | H2816、7168，含 EP4 至 EP512 |
| `--suite full` | 400 × 8 | 10 / 100 | 扩大基础矩阵，路由模式覆盖每个 EP 的 8、32 核及三个 Hidden |
| `--suite scalar` | 340 × 2 | 10 / 100 | 仅比较原始 A 和 4 B 展平 H，覆盖列连续、奇数列和源偏移 |

表中按默认 `--cache both` 计数，包含精度专测和回退。可用 `--cache fixed` 固定地址，或 `--cache rotate` 在内核中轮换四套源与目标地址。索引和前缀保持不变，轮换不保证清空缓存。默认每次启动循环 `--inner 8` 轮，轮换要求该值为 4 的倍数。其他参数包括 `--warmup`、`--iterations`、`--seed` 和 `--help`。

```bash
# 只检查环境和基本正确性
bash benchmarks/clos/simt_gather/run.sh --suite smoke

# 4 B 打包专项，同一组 A 和 H 共用输入、路由及 CPU 参考结果
bash benchmarks/clos/simt_gather/run.sh --suite scalar --device 0

# 采集更多稳态样本
bash benchmarks/clos/simt_gather/run.sh --suite full --device 0 --warmup 10 --iterations 100
```

## 对比方案

| 组 | 元素访问 | 线程组织 | 主要比较对象 |
| --- | --- | --- | --- |
| A | 4 B | 原始实现，每行 32 个线程 | 基线 |
| B | 4 B | 每行 16 个线程，超出部分循环 | 和 A 比较分组 |
| C | 8 B | 每行 32 个线程，uint2 | 和 A 比较访问宽度 |
| D | 8 B | 每行 16 个线程，uint2 | 和 C 比较分组 |
| E | 8 B | 将单个 Channel 的 uint2 展平后分配给 128 个线程 | 和 D 比较跨行排布 |
| F | 16 B | uint4，最多 32 列时每行 8 线程，其余每行 16 线程 | 观察更宽向量 |
| G | 8 B | 同 D，每个 16 线程组的首线程读 token，再用 asc_shfl 广播 | 和 D 比较索引读取 |
| H | 4 B | 按 32 位字展平每个 Channel，128 线程通过原始的两个 stride 读源数据 | 和 A 比较跨行排布 |

访问宽度为源代码中每线程每个元素的宽度。编译器可能拆分访存。若 PATH 同时提供 [msobjdump](https://asc.gitcode.com/guide/programming_guide/appendix/msobjdump_tool.html) 和支持目标架构的 `llvm-objdump`，构建脚本会尝试从最终动态库提取设备对象并生成 `device_elf/*.asm`。可按 `gather_Original`、`gather_Pair16` 等入口核对实际指令。缺少反汇编工具时仍可执行测试。

每 128 个 hidden 元素对应一个 4 B Scale。H2816 每行 22 列、88 B，可用 uint2。F 对这类行宽回退到 A。列连续、源地址偏移一个字、token 跨度为零和奇数列另设四组 131 token 的边界用例。向量条件不满足时由 Host 选择 A 并在 `effective` 中记录，回退只验证兼容路径。

## 4 B 标量专项

`scalar` 使用 4 组 131 token 的精度专测，另有 336 组计时配置。A、H 始终分别执行原始和展平内核。同一输入布局、列数和路径内交替轮换执行顺序，`summary.csv` 的 `position` 记录实际运行次序。输出按 A、H 排列。报告按输入、列数和路径汇总加速比、最小值及 H 更快的组数。

| 输入 | Scale 列数 | 源视图步长（以 4 B 为单位） |
|---|---|---|
| 列连续 | 22、56 | `(1, tokens)` |
| 奇数列 | 23、55 | `(cols, 1)`，每行无填充 |
| 源偏移 4 B | 22、56 | `(cols, 1)`，源首地址保留 4 B 对齐，未对齐到 8 B 或 16 B |

每个输入和列数均测 8、32 核预算及固定、四槽轮换两种地址模式。Direct 采用 T4096、T16384 随机索引。路由回放沿用下文 6 种 EP 配置，分别计时 Self 和对应的 Helper 或 Sender。仅比较单次启动时可用 `--suite scalar --cache fixed --inner 1 --seed 20260824`。

## 工作负载

- **Direct** 测连续、随机无重复和随机后排序的索引。三种方式各选一半源 token，后两种使用同一集合。完整矩阵为 T4096/16384 × H1536/2048/2816/4096/6144/7168/8192 × 1/8/32 AIV。quick 使用 T4096 和 H2816/7168。
- **Self、Helper、Sender** 复用 [路由生成器](../route_workloads.py) 为 rank 0 生成 TopK=8 的均匀路由，默认种子 20260823。按目标 rank 去重后生成 32 个 Channel 的计划。EP4/8/16/32 使用 T4096，每 rank 32 个专家。EP256/512 使用 T16384，总计 1024 个专家。full 的路由用例使用 H2816/6144/7168。
- 每个路由配置各测一次本卡 Self 和一次远端打包。有空闲核就走 Helper，否则走 Sender。Sender 实际复用 [WorkerPeer](../../../csrc/direct/common/udma_schedule.h) 和 [DispatchWorkerChannels](../../../csrc/direct/common/dispatch_channel_metadata.h)。`aiv` 是原通信核预算，`active_aiv` 是单独执行该任务的核数。例如 EP4、8 核时 Helper 只启动 5 核。EP8、8 核时 Sender 使用双 worker。大 EP 保留原始 peer 之间的目标地址跨度，EP512、H7168 的单份远端输出约 1.75 GiB。

## 如何读结果

先看 `summary.md` 的精度结论和逐组加速比，再按相同的 Hidden、路径、核数和地址模式对照 `summary.csv`。加速比为同组 A 的 P50 除以当前方案的 P50，大于 1 表示更快。边界、回退和精度失败项不计入排名。若 A 失败，整组不计算加速比。

| 文件或字段 | 含义 |
| --- | --- |
| `samples.csv` | 每次启动的原始 Event 耗时（µs）和所有活跃 AIV 中最长的本地时钟差 |
| `launch_us_p50` | 同一 stream 的 [ACL Event](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta2/API/runtimeapi/aclcppdevg_03_0090.html) 测得的一次完整启动时间中位数 |
| `kernel_us_p50/p95` | 每次 Event 耗时除以 inner 后的分位数。包含 UB 准备、VF 调用、同步、时钟写回及启动间隙的摊销 |
| `gather_cycles_p50/p95` | 每次取最大核内 GetSystemCycle 差值，再除以 inner。覆盖索引、Gather 和对应同步，排除 Sender 前缀预加载及时间戳写回 |
| `effective_gbps` | `2 × rows × scale_cols × 4 / kernel_us_p50 / 1000`，按有效 Scale 读写字节计算，未计索引或缓存的物理流量 |
| `rows_per_us` | 每微秒处理的有效行数 |
| `speedup / gather_speedup` | 完整启动摊销和内部 Gather 的两种相对加速比 |
| `report.json` | 提交、运行参数、完成数、精度失败数、详细结果和中断原因 |
| `build.log` | 编译工具版本、命令及错误 |

输入包含随机 32 位数据、负零、NaN 和 Inf 的位模式。CPU 根据原始行索引独立取值，逐字比较每个槽在采样后的全部有效行和每个 peer 前后各 128 B 的保护区。失败时记录不一致的字数、首个槽号、槽内回读字偏移和十六进制值。未采集的 peer 间大块空洞不参与比较。

测试隔离了 SIMT 搬运和相关同步。单卡结果可筛选实现，多卡 Dispatch 的通信带宽与端到端收益还需另外实测。

## 数据与同步约定

- 只模拟一个源 rank（0）。输入、索引、前缀和输出均在本卡 GM，完全不启动网络通信。每次 VF 使用 128 个线程。每个输出元素均按 32 bit 原样拷贝。
- H 沿用 A 的核间分工、GM 区间和 UB 布局。在每个核负责的一段输出中，线程 `t` 写入字序号 `i = t + 128 * k`，只处理 `i < count * cols`。各线程的余数不同，写入互不重叠。源行由 `plan[i // cols]` 给出，源列为 `i % cols`。读写只要求 4 B 对齐，沿用原有栅栏，不增加额外缓存。
- 每份输入是一个独立的行连续或列连续视图。地址为 `src + slot * src_pitch + src_offset + token * token_stride + col * scale_stride`，单位为 32 bit 字。源、目标和每行步长都满足 8/16 字节对齐后才能用相应短向量。索引按 `[peer, channel, plan_stride]` 存放，Channel 内 token 升序，stride 补到 8 个 int32。Prefix 是每个 peer 各 Channel 的包含式行数前缀和。
- 输出每个槽从 `slot * dst_pitch + 32` 个字开始。远端第 p 个 peer 从 `p * tokens * scales` 个字开始，行区间由相邻前缀确定。稀疏场景用 peer 空余空间放轮换槽，只在所有槽与保护区都放得下时使用。否则整块轮换。各槽独立，头尾保留检查区。
- 基础模式按行切分，Self 模式按 Channel 轮转，Helper 模式按 `peer * 32 + channel` 轮转，Sender 模式按仓库 WorkerPeer 选 peer，双 worker 各处理连续一半 Channel。任一有效输出行只属于一个 AIV。每个核独立重复，不需要跨核或跨卡 barrier。
- Sender 每核 UB 从 0 开始缓存最多 64 × 32 个 int32 的前缀（8192 B），随后 512 B 为批次描述符，最后 32 B 用于输出时间戳。MTE2 加载前缀后经 MTE2_S 等待，标量写完描述符后经 S_V 交给 VF。每次 VF 末尾保留 asc_threadfence 和 V_S，全部结束后用独立的 32 B 通过 S_MTE3 和 MTE3_S 写回时钟。没有 ping-pong 槽、共享内存实例或跨核复用。
