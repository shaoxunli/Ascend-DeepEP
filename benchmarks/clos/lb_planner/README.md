# global_clos 单卡负载均衡 Planner

在一张 Ascend 950 上回放全组专家计数。正式 Kernel 使用 1 个 AIV、1 个 32 线程 Warp，运行版本 C 的分组索引、历史候选复用和完整回查。每轮只确定一个主卡与接收卡配对。一次 Kernel 调用从读取 1024 个全局命中数开始，到写回所有接收卡的专家编号和迁移块数结束。

EP 表示模拟的逻辑 Rank 数。计时包含输入输出的 GM 搬运、初始化、索引维护、决策循环和最佳前缀提交。全局计数汇总、跨卡通信、物理 TopK 重写、权重预取、Dispatch 和梯度归并均在测量范围之外。目录独立于生产 DeepEP，运行无需初始化 Buffer、安装 PyTorch 或拉取 SHMEM 子模块。

## 单卡运行

在 Linux 环境加载 CANN，需支持 dav-3510 的 Bisheng、g++ 和 Python 3.9 以上版本。脚本会尝试加载常用 CANN 安装路径下的 `set_env.sh`。自定义路径可在运行前手动加载，或用 `BISHENG` 指定编译器绝对路径。

从仓库根目录运行以下命令。首条命令自动编译、校验和计时，第二条用 msprof 收集完整的 512 组 EP512 样本。

```bash
cd benchmarks/clos/lb_planner
./run.sh --device 0
./run.sh --device 0 --no-build --ep 512 --cases 128 --tolerance-bp 100 --msprof
```

默认使用 EP512、初始容差 1%、每类 8 组，共 32 个输入。每组预热 5 次，之后测量 3 个区间，每个区间执行 20 次正式 Kernel，最后单独执行一次诊断 Kernel。编译产物位于仓库的 `build/clos-lb-planner`。更改源码后去掉 `--no-build` 重新编译。

```bash
# 扫描不同 EP 和初始容差。100 个基点表示 1%
./run.sh --device 0 --no-build --ep 64 128 256 512 --tolerance-bp 0 50 100 200 --cases 8

# 单独压测混合负载，调整采样次数
./run.sh --device 0 --no-build --workload mixed --cases 128 --warmup 10 --samples 5 --iterations 30

# 空分配、均衡、单热点、尾块、前缀回退、相同缺口、动态目标和索引越界回查
./run.sh --device 0 --no-build --workload edge --tolerance-bp 0 100

# 使用真实全局命中数。JSON 为一个长度 1024 的整数数组，或多个这样的数组
./run.sh --device 0 --no-build --ep 512 --counts-file counts.json --out-dir /tmp/lb-real
```

输入按全局逻辑专家编号排列，填**未对齐的全组路由行数**。每卡拥有连续的 `1024 / ep_size` 个主专家、一个副本槽。负载按每个专家的行数除以 128 向上取整。合计块数须小于 `2^20`，保证比较键可用非负 int32 表示。脚本在下发前拒绝负数、超范围输入及非法形状。

## 计时与结果

默认写入仓库的 `benchmark-runs/clos-lb-planner/<时间戳>/`。每次实验使用独立输出目录。运行 `--msprof` 时需要 CANN 的 msprof 命令，原始数据保存在 `profile/` 下。

| 文件或字段 | 含义 |
|---|---|
| `config.json` | 本次执行参数 |
| `cases.csv` | 每个输入的轮次、候选命中情况、负载峰值、提交副本数和测量值 |
| `summary.csv` | 按 EP、容差和负载类型汇总均值、P50、P95、最大值，`overall` 汇总该规格 |
| `kernel_us` | 开启 msprof 后，正式 Kernel 排除预热的 Task Duration 中位数，单位 μs |
| `event_us` | 每个 ACL Event 区间耗时除以调用次数，再取多个区间的中位数，可能包含流中空隙 |
| `trace_search_us` | 诊断 Kernel 中整个串行配对循环的耗时，单位 μs |
| `trace_{load,init,index,commit,store}_us` | 诊断版输入搬运、初始化、建索引、提交和正式输出搬运的分段时间 |
| `trace_total_us` | 包含分段栅栏的诊断区间总时间，排除诊断数据自身的回传 |
| `rounds / queries` | 成功配对次数和查询次数，查询可能多一次终止检查 |
| `exact / heaviest` | 精确匹配索引及最忙卡直接选中的次数 |
| `same_gap / capacity_reuse / fallback` | 相同目标和缺口复用、容量次序复用、完整比较选中的次数 |
| `raises / committed` | 动态目标上调次数和最终提交副本数 |

判断是否达到 20～30 μs 时，优先在 `summary.csv` 查看 `overall` 行的 `kernel_us_p50` 和 `kernel_us_p95`。它们衡量不同负载输入之间的差异。各次实测值另存于 `kernel_samples_us` 或 `event_samples_us`。脚本根据单流提交顺序匹配 `op_summary*.csv` 的 Kernel 名称、EP 和调用数量。匹配失败会报错并保留 Event 数据。

正式入口 `clos_lb_plan_<ep>` 调用一次完整 SIMT VF，逐轮无计时器或调试写回。诊断入口 `clos_lb_trace_<ep>` 把相同的辅助函数拆成多个 VF，用本地流水事件和 GetSystemCycle 分段，系统计数按仓库 [dav-3510 约定](../../../csrc/direct/common/types.h) 每微秒 1000 tick 换算。正式版可重叠掩码清零和输入搬运，诊断版把清零计入建索引。诊断时间用于定位开销，不能替代正式任务耗时。

## 版本 C 的实现

1. 32 个连续 Rank 组由各自的 Lane 维护。EP512 时每组 16 张卡。初始目标为 `ceil(total_blocks / ep_size)` 加上按基点向下取整的容差，后续只允许因剩余均值而上调。
2. 每轮从组内最小值选出最轻接收卡。先检查能否复用上轮完整比较的结果。目标和缺口相同则仅更新迁出组。上轮所有候选都填不满时，旧的各组最大容量可能已经失效，只在最终胜者仍合格且最大容量小于新缺口时接受。
3. 按 `target + gap` 查找精确匹配。EP512 的两个主专家中至少一个能给足精确缺口。EP64/128/256 对每个命中再校验最大专家余量。缺少精确匹配时检查最忙主卡。索引越界或最忙卡不能填满则回到完整比较，优先级依次为可迁移量、精确匹配、超额、较小 Rank。
4. 迁出主卡更新专家余量、掩码和组内最大值。接收卡退出候选集。两个半 Warp 协作刷新变化的组。所有轮次都在同一 AIV，只有本地线程同步。
5. 最终求一次全组峰值。最后一次从高于最终峰值的主卡迁出时，即已首次达到最低峰值。只提交截至该轮的计划。空槽的专家编号为 -1，配额为 0。

每个输入的 GM 长度为 4096 B。正式输出从偏移 0 开始，先放 `ep_size` 个 int32 专家编号，随后从 `4 * ep_size` 字节处放同样数量的 int32 配额。诊断输出另附 4 列各 512 个 int32 的试算记录、16 个 int32 统计量及 8 个 uint64 时间戳。所有 GM 和 UB 区间都按 32 B 对齐。

[planner_vf.h](planner_vf.h) 的 `Offset` 定义了 UB 布局。单核工作区共 92576 B，包含 68 KiB 精确索引。每个 Lane 独占一列掩码和本组可变负载，提交输出时按 Rank 条带划分写入。掩码每次在设备清零。单 Warp 内的同步保护跨 Lane 的负载读取与更新，整个过程中没有跨核或跨卡通信。

## 正确性检查

```bash
# 无需 NPU。验证参考实现、故意注入的错误及 profiler 记录配对
python3 -B -m unittest -v
./run.sh --cpu-only --ep 512 --cases 128
```

CPU 参考按所有候选逐一比较，每轮更新真实峰值和最早最优前缀。设备运行时分别检查每个计时区间最后一次正式输出及诊断输出，并逐轮校验接收卡、迁出前负载、专家编号和迁移量。任何不一致终止本次测试。`--cpu-only` 只生成参考数据，不给出设备耗时。

合成输入使用固定种子的轻度离散、重度离散、整卡热点和混合负载，每类最多 128 组，按每 Rank 8192 个 Token、TopK 8 的路由总量构造。EP512、100 基点、每类 128 组的参考结果共 171699 次成功配对，P95 为 389 轮。输入为计数级压力测试，不保证每一组都对应真实 Router 输出。
