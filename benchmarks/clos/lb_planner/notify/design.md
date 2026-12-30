# 950DT 上的统计、规划和 Notify 联合测试

适用范围为 fresh、TopK8（int64，-1 跳过）、每卡 0 到 8192 行、1024 个逻辑专家、32 个 Channel、EP64/128/256/512、每张卡一个副本槽。保留原有 CLOS planner 的触发阈值和最佳前缀。只测通信前的路由准备，生产 Dispatch 和 Combine 的消费端保持原样。

## 运行

在仓库根目录执行。设备模式需先加载 CANN 9.2 环境，选择无其他进程的空闲卡。脚本只使用可见设备 0。

```bash
cd benchmarks/clos/lb_planner/notify
python3 -B -m unittest test_notify
python3 -B bench_notify.py --cpu --ep 64 128 256 512 --edge --cases 1 --out cpu-check
bash build.sh replay
ASCEND_RT_VISIBLE_DEVICES="$FREE_CARD" python3 -B bench_notify.py \
    --ep 64 128 256 512 --cases 8 --warmup 5 --iterations 20 --samples 3 --out paired
python3 -B summarize.py paired
ASCEND_RT_VISIBLE_DEVICES="$FREE_CARD" python3 -B bench_notify.py \
    --ep 64 128 256 512 --cases 1 --edge --warmup 2 --iterations 5 --samples 2 --out edges
```

使用不存在的输出目录。cases.csv 保存原始 ACL Event 样本，complete.json 只在检查通过且设备释放后生成。summary.csv 对每个输入先取各区间平均时间的中位数，再对逐输入配对差值取中位数。P95 按输入计算，取向上取整的序位。正式分组使用 balanced、at_limit 及四类倾斜分布。仅超过阈值一块、短输入和集中在八个专家上的压力测试另计。

| 计时列 | 起点 | 终点 |
|---|---|---|
| notify | 在计时前运行原版 SIMT Layout | 原版 notify_dispatch_kernel 完成 |
| layout_notify | 原版 dispatch_layout_simt_kernel | 原版 notify_dispatch_kernel 完成 |
| lb_notify | 逻辑 TopK 统计 | 规划、物理路由和新版 Notify 全部完成 |

两条对照路径直接编译仓库中的原版 Layout 和 Notify 源文件。仅回放构建把 SHMEM 地址映射到本卡预置的各来源行，把全卡同步替换成本卡 AIV 同步。原版和新版的本来源行均由设备实时生成，其余来源按各自实际路由生成。所有路径均将 count+1 写入设备缓冲区。未计入跨卡互联、慢卡等待、Host 轮询和内存分配、专家参数搬运及 Dispatch 数据发送。不同输入轮换测量顺序。计时排除回放准备、清零、校验和 D2H。

## P0 优化后的对照基线

`notify` 和 `layout_notify` 直接使用当前分支的原版 Notify，包含以下分核优化。复测时要一起重编原版和负载均衡路径，避免混用历史计时。

- 每个 AIV 负责连续一组来源，在 UB 的 64 到 128 KiB 范围分别缓存 Rank 行和按 8 项对齐的本地专家行。组内读完后批量写出两块数据。来源不能等分、行未对齐或批次超出 UB 容量时，沿用原有分组逐行读取。
- 对于 EP64、128、256、512 和 32 个 AIV 的配置，Rank 前缀按每核 32 列划分。每 32 个来源组成一段，先算段和，核内汇合后用前面各段的和作为起始值。EP512 由 0 到 15 号 AIV 各用 512 个线程并行处理 16 段 × 32 列。保留私有矩阵和对称区矩阵，写入范围互斥。
- Channel 前缀按每组 8 个目的 Rank 划分，各核从全部 Channel 取出自己负责的列，写入对应的目的行。EP512 每核负责 16 个目的 Rank。对于未按 8 个 int32 对齐的 Rank 行，保留单核写入，避免相邻列块共享写入粒度。
- 末核并行归约本地专家计数。对至多 16 列的分片，128 个线程先归约各自的来源行，再合并为 16 个部分和，最后按专家合并。与 Rank 列块计算共享原有的核间汇合点，不增加全卡同步。
- 读取接收通道前缀时，每个来源只搬运前 `channels - 1` 项，用 `DataCopyPad` 左补零，连续多行一次写出。通道数未对齐、来源不能等分或 UB 容量不足时保留逐行实现。
- 两条路径共用 `BuildDispatchPlan`。普通 Notify 读取 Layout 的逻辑 Rank 掩码，负载均衡 Notify 读取路由重写后的物理 Rank 掩码。Rank 去重、发送顺序和 `send_head` 布局保持不变。

### 位图发送计划

当 EP 至少为 64 且是 32 的倍数、对齐后的 Rank 计数不超过 1024 项、每个通道的最大行数在 8 到 2^24 之间时，使用位图。其他规格沿用通用实现。上述范围保证整行 DMA 对齐，块起始序号可以存入 24 位。显式融合时直接从 TopK 解码并在核内生成计划的路径仍复用原有分块逻辑。

1. 每个线程按 32 位字读取 4 个相邻目的 Rank 的掩码。将连续 8 行的非零位置打包成每个目的 Rank 的 8 位位图。尾块超出有效行的位为零。
2. EP64、128、256、512 的满片分别为 256、256、128、64 行。当 Rank 计数没有额外填充时，每片用 512 个线程。每个目的 Rank 分成 8、4、2、1 个连续段，每个线程最多处理 64 行。每 4 个 8 位位图组成一个 32 位字。多段时，将每段的置位数写入计数区有效列之后的 512 项，首段再加上之前分片的累计数。核内汇合后计算各段起点，按最低置位枚举并回填序号与发送列表。最后一段写回本通道累计数。满片省去独立的块前缀计算和逐块偏移回写。
3. 尾片和其他位图规格仍按 `[chunk, peer]` 排列，低 8 位为位图，高 24 位从命中数替换为该块在本通道的排他前缀。两种方式共用同一份跨片累计值。需要 `send_head` 时，用 Duplicate 将 UB 分片填成 −1，只更新命中位置，再连续写回对应的 GM 行。复用前等上一片的 MTE3 完成，最后排空真实提交的写操作。

例如，某一目的 Rank 已经收到 3 个 Token，本块第 1、4、6 行命中（行号从 0 开始）。位图为 `01010010`，这三行分别写到列表的第 3、4、5 项，其余行的 `send_head` 仍为 −1。

每组计时结束后，回放程序核对私有矩阵与对称区发布的全部有效列，再用 CPU 参考结果校验返回值。主对比看 `delta_notify_us`，即从逻辑 TopK 开始的负载均衡串联耗时减去已有 Layout 时的原版 Notify 耗时。两条路径都从逻辑 TopK 开始时看 `delta_layout_notify_us`。两列增量均按同一输入配对计算。

## 分布式入口

设置 SHMEM_ROOT 指向提供 include、src、lib 的 Ascend SHMEM SDK，执行 `bash build.sh shmem`，得到 build/lb-notify-shmem/liblb_notify_shmem.so。该模式使用真实的 aclshmem_ptr 和 aclshmemx_sync_vec_all。调用方初始化与 EP 等大的 SHMEM 实例，所有 Rank 按下列顺序调用，不要与其他 collective 交错。

1. 每卡分配 512 字节对齐的独占设备工作区 `sizeof(lb::Work)` 和同样对齐的对称区 `sizeof(lb::Publication)`。传入独立且 32 字节对齐的 TopK 地址。零行也传有效指针。配置为 `lb::Params{ep,rank,tokens,bp,instance,ffts}`，其中 bp=100 表示 1%。逻辑专家数、EP 和容差全组一致。
2. `lb_prepare_enqueue(stream,p,topk,work,symmetric)` 输出 plan、physical、mask 及本卡物理专家计数。plan 的前 ep 项为各接收卡的副本专家编号，后 ep 项为块配额，空槽为 -1 和 0。随后 8 项沿用已有 Planner 状态字段。
3. `lb_notify_from_plan_enqueue(stream,p,work,symmetric,host_counts)` 接续上一步，参数与流保持一致。result 内的 send 为各目的卡的通道累计行数，recv 为各来源的通道起始行。inclusive 和 starts 分别为来源的累计结束位置和起始行，区间为左闭右开。total[0] 为精确的 Rank 去重接收量。host_counts 可传空指针，使用 result.packed。若提供映射缓冲区，需 32 字节对齐，至少 32 个 int32，每次使用前由调用方清零。
4. `lb_notify_enqueue(stream,p,topk,work,symmetric,host_counts)` 直接串联上述两步。返回 0 表示参数校验通过且已提交调用，异步执行结果由调用方检查流完成状态。工作区使用到消费者完成为止。每次读取全局直方图后必须有对应的 Notify，不能跳过或与下一轮交错。

这里实现到接收地址分配所需的元数据。后续生产接入须把 starts 随接收地址按来源发布，并在消费旧 rank_prefix_matrix 的 Dispatch、Combine 和缓存句柄路径适配新格式。当前基准没有向已有 Python API 替换句柄。

## 局部序号

先利用相邻分块前缀确定每个逻辑专家在本 AIV 对应的全局命中区间。每个副本只占一段，主槽保留余下的一段，因此非空区间首尾归属相同时整段可直接使用该物理槽。仅当某个专家的区间跨越配额边界时，才对该专家按 token 和槽顺序计算局部序号。未触发时只修正物理槽跨度，Rank 和发送顺序不变。

## 写入归属与生命周期

- 对称区专用且 512 字节对齐。每张卡只写自己的内存。偏移 0 的 1024 个 int32 为原始直方图，偏移 4096 开始按目的卡排列 32 个 int32 的通道累计值。两个发布区不重叠，独立于历史 payload。只在各卡按同一顺序提交时使用。
- 32 AIV 部分统计与前缀复用 statistics.cpp 的 35 × 1024 工作区。各核按 32 个专家的互斥列段写本卡直方图。下一个核函数全员参加第一个 SHMEM 同步，每核批量读取 `ep / 32` 个连续来源，每行 4096 字节，至多占用 64 KiB UB，再一次写入私有 GM。全局专家统计仍按列分组、按来源分段并行归约，随后依次执行 Planner、路由、Notify。单 AIV 产生每个副本的专家编号和块数。第二次同步时所有卡已读完直方图。下一轮首次同步前不得改写通道区，所有卡抵达下一轮首次同步时旧通道读取已经完成。
- 路由核按统计核相同的 floor 分区，每 AIV 至多 256 token。一个 token 只有一个写入者。逻辑专家序号按来源、token、TopK 槽递增。对同一专家，按接收卡编号从小到大分配副本区间，按真实命中总数截断末块，其余归主槽。每卡物理跨度始终为 1024 / ep + 1，空槽为零。-1 原样输出。专家数、前缀及 host 计数按本地物理槽排列。
- 路由 UB 的前 16 KiB 存放至多 2048 个 int64。后续按 routes.cpp 的偏移枚举分配起止前缀、来源前缀、全局统计、计划、迁移量、1024 个专家各 16 个 uint32 目的位图、固定映射、分割标志、32 个 1024 列的 int16 分段计数。各段按 32 字节对齐。每段只计 64 个位置，局部合计不超过 2048。位图每位只写一次。V 完成后临时区复用为最大 128 KiB 路由掩码。MTE2 到 V，V 到 MTE3，MTE3 到 S 收尾。核内 SIMT 共享读写用块内同步。
- 位图路径的 UB 依次为 4 KiB 计数、32 KiB 掩码、16 KiB 分块信息和 128 KiB 的 `send_head`，共 180 KiB。通用路径仍使用 64 KiB 掩码。两种路径都在 UB 起点留下通道计数。GM 发送列表按目的、通道、8 对齐通道长度排列。32 个核各写一行计数，核间同步后按目的分组生成累计值，随后所有核（含空核）参加唯一一次负载均衡 Notify 跨卡同步。
- 负载均衡 Notify 必须同时得到 32 个通道起点和来源总数。每个来源只读一次，用 `DataCopyPad` 左补 1 项、右补 7 项，每行占 40 个 int32。前 32 项整批写出，第 33 项单独保存为来源总数。全核本地汇合后，核 0 的 32 个线程按连续来源分段，在 Warp 内用 shuffle 扫描段和，生成起始行、结束行和精确接收量。每卡只有 ep 个来源前缀。
- 私有 GM 以头文件内 512 对齐的结构为准。所有字段均按最大规模静态校验，临时区由基准预分配。原版独有的 ep² 前缀矩阵与 Layout 工作区只存在于对照路径。单卡回放在 HBM 中跨步模拟已发布的远端行，替换两个跨卡同步为本地核间同步。分布式构建必须使用真实 SHMEM。
