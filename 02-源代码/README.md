# 向量检索服务的索引压缩与自适应检索优化

> 提交包（报告 + 代码 + 数据与环境）在 `../L8-提交包/`，打包好的 `L8-提交包.zip` 在同级目录。

课程项目：《系统优化》五周作业 —— 一个可复现的性能优化案例。

**工作负载**：RAG / 语义检索中的 top-10 最近邻查询（1,000,000 × 128 维 float32 底库，L2 距离，1000 条查询）。
**约束**：recall@10 ≥ 0.95、p99 ≤ 5 ms。**技术路线**：只做检索索引自身的优化，不复现课程两个教学示例（矩阵乘法、Redis）的技术栈。

**结论摘要**

| 层 | 手段 | p50（T=1） | 收益 |
|---|---|---:|---|
| 起点 | float32 IVF，nprobe=32 | 0.907 ms | — |
| C1 数据表示 | SQ8 int8 码 + float32 精确重排 | 0.309 ms | 2.94×，recall 逐位不变 |
| C2 查询规划 | 查询自适应探测预算（α=1.05, 16~64 链） | **0.163 ms** | 1.90×，recall 0.9511 |
| C3 压缩边界 | 残差 PQ（每行 36 B） | 1.208 ms | 14.2× 内存，但慢 3.9×（负向经验） |
| C4 负结果 | 三角不等式几何剪枝 | — | 剪枝率 0，界太粗 |

单查询相对 NumPy 原型 54.5 ms → 0.163 ms（**334×**），4 线程 **9609 QPS**（相对原型 18.3 QPS 是 524×），p99 1.148 ms。

---

## 1. 一键复现

前置条件：macOS（Apple Silicon，或 arm64 / x86-64 的 Linux）、`clang`、`python3 ≥ 3.10`、`numpy`、`matplotlib`；
形式化验证可选依赖 `z3-solver`（缺失时自动跳过 z3 部分，其余检查照常执行）。

```bash
cd L8   # 本工程根目录（若改名请相应调整）
bash run_all.sh              # 全流程：编译 → 数据 → IVF → SQ8 码表 → PQ 码本 → 验证 → 基准 → 标定 → 图表
SKIP_DATA=1 bash run_all.sh  # 复用 data/，只重跑测量与出图
```

| 阶段 | 命令 | 产物 |
|---|---|---|
| 1 编译 | `build.sh` | `bin/knn_cli`、`bin/knn_cli_{O0..Ofast}`、`bin/test_topk` |
| 2 数据 | `bench/gen_data.py` | `data/base.f32`、`query.f32`、`meta.json`（含 SHA-256） |
| 3 索引 | `bench/build_ivf.py` | `data/ivf_*.{f32,i32,i64}`、`ivf_meta.json` |
| 4 SQ8 | `bench/quantize.py` | `ivf_list_i8.i8`、`ivf_list_s{,2}.f32`、`ivf_radius.f32`、`ivf_quant_meta.json` |
| 5 PQ | `bench/train_pq.py --m 32` | `ivf_pq_codes.u8`、`ivf_pq_s2.f32`、`ivf_pq_codebook.f32`、`ivf_pq_meta.json` |
| 6 真值+验证 | `knn_cli --dump-ids`、`scripts/verify.sh` | `data/gt_ids.i32`、`results/verify_report.json` |
| 7 基准 | `bench/bench.py` | `results/table{A..E}*.csv`、`results/raw/*.json`、`configs/env.json` |
| 8 标定+主表 | `bench/adapt_tune.py`、`adapt_final.py`、`headline.py`、`levels.py`、`simd_vs_auto.py`、`prune_analysis.py`、`faiss_ref.py` | `tableJ/K/L`、`tableA_headline`、`tableH`、`tableF`、`tableI`、`tableG` |
| 9 图表+报告 | `bench/plot.py`、`make_tables.py`、`tools/md2docx.py` | `report/figures/*.png`、`report/报告.docx` |

## 2. 目录

```
src/         knn.h / kernel.c（标量、NEON、AVX2、批量、IVF、SQ8 SDOT、残差 PQ 查表，pthreads）/ main.c
bench/       gen_data 数据生成 · build_ivf 建索引 · quantize SQ8 码表 · train_pq PQ 码本
             bench 统一测量 · headline 交错测量 · adapt_tune/adapt_final 自适应预算标定与对比
             prune_analysis 剪枝负结果重放 · faiss_ref FAISS 对照 · levels/simd_vs_auto 分层收益
             plot 出图 · make_tables 出表
verify/      test_topk.c top-k 单元测试 · verify.py z3 证明 + 穷举重放 + float64 参考对比
scripts/     verify.sh（含 SQ8 逐位等价、自适应 α=0 等价、PQ 码流完整性）
configs/     config.json（全部参数）· env.json（机器/工具链清单，自动生成）
data/        底库、查询、索引、码表、真值（脚本可重建，约 1.1 GiB，不进提交包）
results/     raw/*.json 原始记录 · table*.csv 汇总 · bench.log
report/      报告正文（md + docx）、figures/、tables.md
ai_assist/   AI 辅助使用记录（用在哪、怎么验、边界）
```

## 3. 参数

全部实验参数在 `configs/config.json`，命令行可覆盖：

```json
{"dataset": {"n": 1000000, "d": 128, "nq": 1000, "k": 10,
             "clusters": 2000, "zipf_alpha": 0.8, "cluster_sigma": 0.06,
             "outlier_ratio": 0.05, "query_sigma_mult": 1.30, "seed": 20261214},
 "ivf":     {"nlists": 1024, "kmeans_sample": 200000, "kmeans_iters": 25, "seed": 7},
 "bench":   {"reps": 3, "threads_sweep": [1,2,4,10],
             "nprobe_sweep": [1,2,4,8,12,16,24,32,48,64], "batch_sweep": [1,2,4]}}
```

新增命令行选项：

```
--mode ivf8                  IVF + int8 倒排表 + float32 重排
--list-i8 / --list-s2 / --list-scale   SQ8 码表、折叠项、尺度
--rerank N                   量化阶段保留的候选数（默认 64）
--adapt A --nprobe-min M     查询自适应预算：sqrt(d_L) <= A*sqrt(d_1)（A=0 关闭）
--early-term 1 --radius F    精确几何剪枝（本数据上剪枝率为 0，见报告 4.5）
--mode ivfpq                 IVF + 残差乘积量化（ADC）+ 分组下界早停
--pq-codes / --pq-codebook / --pq-s2 / --pq-m / --pq-partial
```

## 4. 复现时的注意事项

1. **数据是合成的**（`gen_data.py`，固定种子，生成参数与 SHA-256 记录在 `data/meta.json`）。
   它模拟 SIFT1M 式的簇状分布 + 重尾簇规模 + 5% 均匀噪声，**不是**公开数据集；所有 recall 结论都在该数据上成立。
2. **机器状态会漂移**：同一配置在不同时段测得 p50 可差 20–30%（DVFS、热设计、后台进程）。
   因此报告以「同一次会话内的交错测量比值」和「跨进程重复 3 次的极差」为主要口径。
3. **阈值必须重标定**：nprobe=32、α=1.05 都是在本数据、recall≥0.95 下选的；换数据集请跑 `bench/adapt_tune.py`。
4. 需要重新生成数据时删掉 `data/` 即可；`SKIP_DATA=1` 会跳过生成，直接复用。
5. **打包提交**：`data/` 约 1.1 GiB，可由脚本在约 30 秒内重建，不进包；提交包只含 `src/`、`bench/`、
   `verify/`、`scripts/`、`tools/`、`configs/`、`results/`、`report/`、`ai_assist/`。

## 5. 已知限制

* 合成数据无法覆盖真实嵌入模型的各向异性；换数据集需重新标定 nprobe 与自适应阈值。
* 单机实验，未涉及 NUMA / 网卡中断 / 内核旁路（本机单 socket、无网卡数据路径）。
* 自适应预算用长尾换中位数：p99 0.348 → 0.553 ms（T=1），报告 4.3 / 5.1 有取舍分析。
* PQ 在本负载上不是加速而是压缩（14.2× 内存换 3.9× 延迟），报告 4.4 解释了为什么。
* NEON 路径在 x86-64 上会编译为 AVX2 路径，但结论数据只在 Apple M5 上测得。
