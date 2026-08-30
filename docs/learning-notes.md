# Learning Notes

## 1. Prefill、Decode 与 KV Cache

Prefill 阶段将整个 Prompt 经过模型，并保存每一层 Attention 的 K/V。Decode 阶段每次只输入一个新 token，新的 Query 与历史 K Cache 做 Attention，再使用 V Cache 得到输出。

KV Cache 保存的是每一层的 Key 和 Value，不需要保存每一层完整的 hidden states。第一期使用连续内存缓存；后续可以扩展为 Paged KV Cache。

## 2. Generator 与 Engine

`Generator` 负责 token 级生成循环：

1. Prompt tokenization 后执行 Prefill。
2. 从最后一个位置的 logits 中采样第一个 token。
3. 将新 token 逐步送入 Decode。
4. 检查 EOS 和最大生成长度。

`LLMEngine` 负责模型、tokenizer、权重和 generator 的组装，并提供面向用户的文本生成接口。这样后续可以替换 generator，而不必重写模型结构。

## 3. Column Parallel 与 Row Parallel

PyTorch 的 Linear 权重形状是 `[out_features, in_features]`，但并行层通常按照数学矩阵 `W: [in_features, out_features]` 的语义命名。

### Column Parallel

按逻辑输出维度切分：

```text
Y = X @ [W0, W1]
Y0 = X @ W0
Y1 = X @ W1
Y  = concat(Y0, Y1)
```

在 PyTorch 权重张量中通常表现为第 0 维切片。它可以返回局部输出，也可以通过 `AllGather` 拼接完整输出。

### Row Parallel

按逻辑输入维度切分：

```text
Y = X0 @ W0 + X1 @ W1
```

每个 rank 得到一个局部结果，之后使用 `AllReduce` 求和。若输入已经由前一个 Column Parallel 层切分，则使用 `input_is_parallel=True`，避免重复切分。

## 4. Bias 的处理

如果输出形状是 `[batch, out_features]`，标准 Linear 的 bias 形状是 `[out_features]`，会广播到每一行。

- Column Parallel：bias 也按输出维度切分。
- Row Parallel：每个 rank 保存完整 bias，但必须在 AllReduce 之后添加，否则会重复累加。

## 5. 分布式 rank

`torchrun` 会为每个进程注入环境变量：

```text
RANK              全局进程编号
LOCAL_RANK        当前机器上的 GPU 编号
WORLD_SIZE        所有机器的进程总数
LOCAL_WORLD_SIZE  当前机器的进程数
```

`rank` 和 `local_rank` 不能混用。多机环境中，不同节点的 `local_rank` 可能相同，但全局 `rank` 必须不同。

## 6. 当前测试策略

分布式模块采用“先独立验证，再接入模型”的方式：

```text
通信 Smoke Test
      ↓
Column Linear Test
      ↓
Row Linear Test
      ↓
并行 SwiGLU MLP Test
      ↓
接入 Qwen3 MLP
      ↓
接入 Qwen3 Attention
```

每个测试都使用普通 PyTorch 运算作为参考实现，比较最大误差，而不是只检查程序是否运行。

## 7. 当前未完成事项

- 尚未在远程 4090 服务器上运行分布式测试。
- `ColumnParallelLinear` 和 `RowParallelLinear` 尚未接入完整 Qwen3。
- 尚未实现 QKV 合并投影、分布式权重加载和 TP KV Cache。
- 尚未实现 TP/DP 混合、多机启动和在线服务。
