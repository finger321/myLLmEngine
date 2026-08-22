# mini-vLLM

一个用于学习大语言模型推理引擎原理的 Python 项目。

当前目标是完成第一期：在单机单 GPU 上，从基础模型组件开始，独立实现 Qwen3 Dense 的前向推理，并将输出 logits 与 Hugging Face 参考实现进行对齐。

## 当前阶段

- M1：基础模型组件与 logits 正确性
- M2：KV Cache 与基础 Engine
- M3：单机多 GPU、分布式和更多推理优化
- M4：在线服务与可选的 Rust 前端

`nano-vllm` 和 Hugging Face Transformers 仅作为学习和正确性参考，项目代码将逐步独立实现。

## 项目结构

- `src/mini_vllm/layers/`：模型基础组件
- `src/mini_vllm/models/`：完整模型结构
- `src/mini_vllm/weights/`：权重加载
- `tests/`：单元测试和集成测试
- `examples/`：手动运行示例
- `docs/`：架构和学习记录

模型权重、虚拟环境和运行产物不会提交到 Git。

