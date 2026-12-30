# Global Clos V2 负载均衡接入

## 使用方式

所有 Rank 在同一个 Buffer 上按相同的顺序执行。每个 Rank 的 Token 数可以不同。
逻辑 TopK 的有效编号从 0 开始，每个 Token 的有效专家不重复，无效位置填 -1。
开启均衡后每卡末尾固定保留一个物理副本槽。没有迁移时该槽计数为零。

```python
plan = buffer.lb_get_redundancy_mapping(topk_idx, num_experts=64, load_tolerance=0.01)
recv_x, recv_idx, recv_weights, handle, event = buffer.dispatch(
    x, topk_weights=weights, lb_plan=plan, do_expand=expand,
    expert_alignment=128 if expand else 1,
)
# 框架按物理槽组织专家计算，副本权重由调用方准备。
y, returned_weights, event = buffer.combine(expert_output, handle, topk_weights=recv_weights)
# 后续回放沿用同一物理路由
cached = buffer.dispatch(grad, handle=handle, do_expand=expand)
```

| 输入或输出 | 约定 |
|---|---|
| logical TopK | NPU 连续 int64，最多 8192 行。EP8 为 64 专家，TopK8 或 16。EP64/128/256/512 为 1024 专家，TopK8 |
| 规划配置 | 每卡一个副本槽，按 128 次命中划块。触发容差按万分比四舍五入到最近整数，默认 1% |
| physical_topk_idx | 与逻辑 TopK 同形，Gate 权重维持原来的列顺序 |
| redundancy_mapping | 按接收 Rank 排列的逻辑专家 ID，空槽为 -1 |
| transfer_blocks | 每个接收 Rank 分配到的块数。尾块按剩余有效 Token 数截断 |
| local_expert_counts | 当前卡各物理槽的实际命中数，包含副本槽 |
| triggered | 设备标量，表示超过阈值。最终保留的副本数可能为零 |
| handle | 保存物理 TopK、映射、配额、发送列表及接收前缀。回放保持相同的 do_expand 和 32 个逻辑通道 |

规划产物按只读方式使用。每次规划后应先提交对应的 fresh Dispatch，再准备下一批。
当前接入使用 UDMA、32 个 Notify 通道和动态分配的 eager 输出，首次 Dispatch 使用
`do_cpu_sync=True`。不支持同时开启快速恢复。不同 Rank 的配置应保持一致。
普通路径不传 lb_plan，保留现有 Layout 和 Notify。
参数预取、实际 GMM 和副本参数梯度归并由训练集成另行处理。

## 通信流程

1. 统计和规划后，物理 TopK 重写同时生成 Rank 掩码。LB Notify 从掩码构造发送列表和通道序号。
2. 每张接收卡只收集自己的来源列。最后一个前缀给出精确去重接收量，CPU 据此分配 recv_x。
3. 发布接收地址时，目的卡将每个来源的起点写到该来源的连续偏移表。写入发生在发布 epoch 之前，发送端在 Dispatch Begin 之后读取。统计与 Notify 各有一次全组同步。
4. 同一条路由的 payload、scale、TopK 和权重使用同一行号。该行号等于来源起点加通道起点再加通道内序号。
5. expand=0 由框架把本卡专家输出聚合到每个去重 Token 一行。expand=1 复用 Permute 和 Unpermute，空槽不占行。Combine 读取本卡接收前缀，沿原路返回和归约。

## 八卡测试

在已安装当前 wheel 且八卡空闲的环境运行。路径前缀应按运行批次区分。

```bash
bench=/path/to/DeepEP/benchmarks/clos/lb_planner
python -m torch.distributed.run --standalone --nproc-per-node=8 "$bench/test_ep8_dispatch.py" \
  --tokens 2048 --hidden 4096 --topk 8 --warmup 5 --samples 6 --iters 8 --output ep8
python "$bench/summarize_ep8.py" ep8
```

加 `--fp8` 可检查带转置 scale 的 FP8 Dispatch，Combine 保持 BF16。
`--iters 0` 只执行精度检查。性能用例的每卡 Token 数取 64 的倍数，建议至少 512。

| 测试路径 | Dispatch 覆盖范围 |
|---|---|
| original | 逻辑 TopK，原版 Layout、Notify 和通信 |
| reference | 先规划，物理 TopK 进入原版 Layout、Notify 和通信，作为第一阶段对照 |
| integrated | 先规划，直接使用 LB Notify 和一维前缀，作为第二阶段实现 |

CPU 参考按来源 Rank、Token 和 TopK 的顺序分配副本配额。
逐项检查物理路由、专家计数、Rank 去重接收数据、有效权重、展开映射、缓存回放以及 Combine 结果。
用可精确表示的专家函数代替 GMM，单独验证权重回传。填充行不参与比较。
每次计时在调用流用 NPU Event 包围多次完整 API，丢弃预热后轮换三条路径。
每个样本取八卡平均单次耗时中的最大值，再对各样本取中位数。
Dispatch 包含动态输出分配及可选的 Permute，均衡路径还包含统计、规划和重写。
Combine 使用已保存的 handle 和已准备的专家输出，包含可选的 Unpermute 和带权回传。
计时不包含测试数据生成、参考计算、模型参数搬运及专家计算。
