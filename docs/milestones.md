# Milestones

## Phase 1：单机单 GPU 基线（基本完成）

目标：实现一个简单、可验证的 Qwen3 单 GPU 推理引擎。

已完成：

- RMSNorm、RoPE、Attention、SwiGLU 等基础组件
- Qwen3 Dense 模型结构
- Hugging Face 配置适配和 Safetensors 权重加载
- 连续 KV Cache
- Greedy Sampler、Generator 和基础 `LLMEngine`
- 单元测试、Qwen3 logits 对齐测试
- 单 GPU benchmark 脚本

基线版本：

```text
v0.1.0
commit: 1c080ca
```

## Phase 2：单机多 GPU Tensor Parallel（进行中）

目标：使用 `torchrun` 在一台机器的多张 GPU 上共同执行一次推理。

已完成：

- `ParallelContext` 的基础设计
- 进程组初始化和销毁接口
- `distributed_smoke.py`
- `ColumnParallelLinear`
- `RowParallelLinear`
- Column/Row 线性层正确性测试脚本
- 并行 SwiGLU MLP 组合测试脚本

下一步：

- 在远程服务器运行 2 GPU 和 8 GPU 测试
- 实现 `Qwen3TPMLP` 或可复用的 TP MLP 结构
- 实现 `QKVParallelLinear`
- 改造 Qwen3 Attention
- 完成 TP Qwen3 logits 对齐
- 补充分布式权重加载和性能 benchmark

## Phase 3：多机多 GPU 与完整运行时

目标：在两台服务器上模拟多机多 GPU，并逐步加入完整推理运行时。

计划内容：

- 多机 NCCL 初始化和启动脚本
- TP/DP process group
- 分布式 KV Cache
- Model Runner 抽象
- 请求调度和连续批处理
- 流式输出和在线服务接口
- 多机性能分析和故障处理

## Phase 4：可选高级功能

在前三期稳定后再实现：

- 量化和反量化 kernel
- 投机解码
- Prefix Cache、Paged KV Cache 等高级缓存
- Rust 前端或服务层
