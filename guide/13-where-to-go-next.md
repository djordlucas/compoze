# 13. Where to Go Next

> **In this chapter:** A concrete roadmap for scaling up from here, from MNIST to a tiny transformer.

A suggested roadmap, smallest to largest:

1. **MNIST with an MLP** — load the digits, train `784 → 128 → 10` with cross-entropy, target >97% accuracy. *Resource: [mlx-examples MNIST](https://github.com/ml-explore/mlx-examples/tree/main/mnist).*
2. **MNIST with a CNN** — swap in `nn.Conv2d` + pooling; feel why spatial structure matters. *Resource: [mlx-examples cifar](https://github.com/ml-explore/mlx-examples/tree/main/cifar) (ResNet on CIFAR-10) and [cvae](https://github.com/ml-explore/mlx-examples/tree/main/cvae) (conv VAE on MNIST).*
3. **A tiny transformer** — implement one attention block in ~30 lines of MLX; this unlocks modern LLMs. *Resource: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), then the [LLM inference example in the MLX docs](https://ml-explore.github.io/mlx/build/html/examples/llama-inference.html).*
4. **Train a small language model** from scratch on a text corpus, or fine-tune with [mlx-lm](https://github.com/ml-explore/mlx-lm) (generation, LoRA/QLoRA fine-tuning, quantization). *Resources: [mlx-examples transformer_lm](https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm) and [lora](https://github.com/ml-explore/mlx-examples/tree/main/lora).*
5. **Quantize and deploy** — shrink your model with `nn.quantize` and run it fully offline on a Mac; browse ready-made converted models on [Hugging Face mlx-community](https://huggingface.co/mlx-community). *Resource: [mlx-lm](https://github.com/ml-explore/mlx-lm).*

**Loading real data:** datasets usually arrive as NumPy arrays or CSV. NumPy arrays convert directly — `mx.array(np_array)` — and CSVs can be loaded with NumPy (`np.loadtxt`) or the standard library `csv` module, then converted. Always shuffle before splitting (see [chapter 8](08-logistic-regression.md)), normalize features (subtract mean, divide by std), and keep the preprocessing *statistics* computed on the training set only.

Resources: [official MLX docs](https://ml-explore.github.io/mlx/build/html/index.html) (including its [examples section](https://ml-explore.github.io/mlx/build/html/examples/index.html)), [MLX examples repo](https://github.com/ml-explore/mlx-examples), [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-vlm](https://github.com/ml-explore/mlx-vlm) for vision-language models, and the [MLX paper](https://arxiv.org/abs/2402.12226).

**Key points:** Scale up: MNIST MLP → CNN → tiny transformer → small LM → quantize; load real data via NumPy/CSV and normalize it.

---

[← Previous: Key Theory Takeaways](12-key-theory-takeaways.md) | [Appendix A: Glossary →](appendix-a-glossary.md)
