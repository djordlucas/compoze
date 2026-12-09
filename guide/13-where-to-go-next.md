# 13. Where to Go Next

> **In this chapter:** A concrete roadmap for scaling up from here, from MNIST to a tiny transformer.
A suggested roadmap, smallest to largest:

1. **MNIST with an MLP** — load the digits, train `784 → 128 → 10` with cross-entropy, target >97% accuracy.
2. **MNIST with a CNN** — swap in `nn.Conv2d` + pooling; feel why spatial structure matters.
3. **A tiny transformer** — implement one attention block in ~30 lines of MLX; this unlocks modern LLMs.
4. **Train a small language model** from scratch on a text corpus, or fine-tune with [mlx-lm](https://github.com/ml-explore/mlx-lm).
5. **Quantize and deploy** — shrink your model with `nn.quantize` and run it fully offline on a Mac.

Resources: [official MLX docs](https://ml-explore.github.io/mlx/build/html/index.html), [MLX examples repo](https://github.com/ml-explore/mlx-examples), and the [MLX paper](https://arxiv.org/abs/2402.12226).

---

[← Previous: Key Theory Takeaways](12-key-theory-takeaways.md) | [Appendix A: Glossary →](appendix-a-glossary.md)
