# Appendix B: References and Further Reading

## MLX ecosystem

- [MLX documentation](https://ml-explore.github.io/mlx/build/html/index.html) — API reference plus walkthrough examples (including [LLM inference](https://ml-explore.github.io/mlx/build/html/examples/llama-inference.html))
- [mlx-examples](https://github.com/ml-explore/mlx-examples) — standalone examples: [mnist](https://github.com/ml-explore/mlx-examples/tree/main/mnist), [cifar](https://github.com/ml-explore/mlx-examples/tree/main/cifar), [transformer_lm](https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm), [lora](https://github.com/ml-explore/mlx-examples/tree/main/lora), and more
- [mlx-lm](https://github.com/ml-explore/mlx-lm) — LLM generation, fine-tuning (LoRA/QLoRA), and quantization toolkit
- [mlx-vlm](https://github.com/ml-explore/mlx-vlm) — vision-language models in MLX
- [Hugging Face mlx-community](https://huggingface.co/mlx-community) — ready-made MLX-format model weights
- [MLX paper](https://arxiv.org/abs/2402.12226) — Hannun et al., "MLX: Efficient and flexible machine learning on Apple silicon"
- [Apple Machine Learning Research](https://machinelearning.apple.com/research) — MLX benchmarks and announcements

## ML fundamentals (the papers behind this guide)

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., 2017; the transformer
- [Deep Residual Learning](https://arxiv.org/abs/1512.03385) — He et al., 2015; ResNets for images
- [Dropout](https://arxiv.org/abs/1207.0580) — Srivastava et al., 2014
- [He initialization](https://arxiv.org/abs/1502.01852) — He et al., 2015
- [Learning-rate range test](https://arxiv.org/abs/1803.09820) — Smith, 2017
- [Adam](https://arxiv.org/abs/1412.6980) — Kingma & Ba, 2014

## FAQ

**MLX vs PyTorch?** Same ideas (`nn.Module`, `value_and_grad`, optimizers), different execution model: MLX is lazy and runs on unified memory, so there is no `.to(device)`/`.cuda()` — arrays live in shared memory and ops pick the device via `stream=` or the default device. Shapes are dynamic: no recompilation when batch sizes change.

**Why does my loss print but training seems stuck?** You forgot `mx.eval` in the loop (see [chapter 7](07-the-training-loop.md) §7.2) — the graph grows but nothing executes.

**Can I run this on Linux?** Yes: `pip install "mlx[cuda]"` on a machine with an NVIDIA GPU, or `pip install "mlx[cpu]"` for CPU-only (see [chapter 2](02-prerequisites-and-setup.md)).

**Where do big models come from?** Converted weights on [Hugging Face mlx-community](https://huggingface.co/mlx-community), or convert your own with mlx-lm — then load with `load_weights` as in [chapter 10](10-mlx-internals.md).

---

[← Back to the guide index](../README.md)
