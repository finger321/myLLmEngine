# mini-vLLM Architecture

## 项目定位

mini-vLLM 是一个面向学习的 Python 推理引擎。项目以 Qwen3 Dense 为主要验证模型，逐步实现从单 GPU 推理到多 GPU、再到多机推理的核心机制。

设计原则：

- 先保证与 Hugging Face 参考实现的数值一致性，再进行性能优化。
- 每个复杂功能先用独立的最小测试验证，再接入完整模型。
- 保留单 GPU 基线，作为后续分布式实现的正确性参考。
- 模型结构与执行后端尽量解耦，便于后续加入量化、并行和服务能力。

## 当前模块

```text
src/mini_vllm/
├── config.py                 # 内部 Qwen3 配置
├── layers/
│   ├── norm.py               # RMSNorm
│   ├── rotary_embedding.py   # RoPE
│   ├── attention.py          # Attention 和 GQA
│   ├── mlp.py                # SwiGLU MLP
│   └── parallel_linear.py    # Column/Row Parallel Linear
├── models/
│   └── qwen3.py              # Qwen3 模型结构
├── cache/
│   └── contiguous.py         # 连续 KV Cache
├── generation/
│   ├── sampler.py            # 采样器
│   └── generator.py          # 生成循环
├── weights/
│   └── loader.py             # Safetensors 权重加载
├── engine/
│   └── llm_engine.py         # 用户层 Engine API
└── distributed/
    └── context.py            # torchrun/NCCL 运行上下文
```

## 单 GPU 数据流

```text
文本
  ↓
Tokenizer
  ↓
input_ids
  ↓
Prefill：完整 Prompt 经过模型，建立 KV Cache
  ↓
Decode：每次输入一个新 token，读取历史 KV Cache
  ↓
Sampler
  ↓
生成 token
```

当前 `ContiguousKVCache` 是按 layer 管理的连续缓存，适用于第一期的单请求、batch size 为 1 的生成流程。

## Tensor Parallel 数据流

第二期使用 `torchrun` 启动一个 GPU 对应一个进程。当前阶段暂时令所有进程组成一个 TP 通信组：

```text
torchrun
  ├── rank 0 → GPU 0 → 权重分片 0
  ├── rank 1 → GPU 1 → 权重分片 1
  └── ...
          ↓
      局部计算
          ↓
       AllReduce/Gather
          ↓
       完整输出
```

线性层的切分方式：

- `ColumnParallelLinear`：切分输出维度，常用于 Q/K/V、gate/up 投影。
- `RowParallelLinear`：切分输入维度，局部结果通过 `AllReduce` 相加，常用于 Attention 输出投影和 MLP down 投影。
- Row Parallel 的 bias 在 `AllReduce` 之后添加一次。

Qwen3 MLP 的目标结构：

```text
Column(gate) ─┐
              ├─ SiLU(gate) * up ─→ Row(down) ─→ AllReduce
Column(up)   ─┘
```

当前分布式线性层的独立正确性测试脚本已经编写，待远程 GPU 服务器验证，尚未接入完整 Qwen3 模型。

## 后续扩展方向

- 为 TP 建立独立的 process group，支持 TP/DP 混合。
- 对 Qwen3 Attention 实现局部 QKV Head 和局部 KV Cache。
- 实现分布式权重加载，避免每个 rank 长期保存完整权重。
- 加入调度器、连续批处理和在线服务。
- 在基础架构稳定后，再考虑量化、投机解码和 Rust 前端。
