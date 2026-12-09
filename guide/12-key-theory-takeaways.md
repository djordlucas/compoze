# 12. Key Theory Takeaways

> **In this chapter:** The six ideas to carry with you from this guide.

| # | Takeaway | Where it's taught |
|---|---|---|
| 1 | **Models are functions with learnable parameters.** Training = minimizing a loss over data: `θ* = argmin L(θ)`. | [Ch. 4](04-theory-the-math-behind-ml.md) §4.1 |
| 2 | **Gradients tell us which way to move parameters.** Backpropagation applies the chain rule backwards through the graph; `mx.grad`/`nn.value_and_grad` automate it. | [Ch. 4](04-theory-the-math-behind-ml.md) §4.4, [Ch. 5](05-first-model-linear-regression.md) |
| 3 | **Gradient descent** `θ ← θ - η·∇L(θ)` is the core update; Adam and momentum are refinements of it. | [Ch. 4](04-theory-the-math-behind-ml.md) §4.4, [Ch. 9](09-losses-metrics-optimizers.md) |
| 4 | **Watch the validation set**, not just training loss — that's how you detect overfitting. | [Ch. 4](04-theory-the-math-behind-ml.md) §4.5, [Ch. 7](07-the-training-loop.md) |
| 5 | **Lazy evaluation + graph fusion + unified memory** is why MLX is fast on Apple Silicon without host/device copies. | [Ch. 1](01-what-is-mlx.md), [Ch. 3](03-core-concepts.md), [Ch. 7](07-the-training-loop.md) |
| 6 | **Small models first**: linear/logistic regression and tiny MLPs teach every core mechanic — data, loss, gradients, optimization, evaluation — before you scale to transformers. | [Ch. 5](05-first-model-linear-regression.md), [Ch. 6](06-mlx-nn-modules.md), [Ch. 8](08-logistic-regression.md) |

**Key points:** The six core ideas, each mapped to the chapter that teaches it.

---

[← Previous: Pitfalls and Exercises](11-pitfalls-and-exercises.md) | [Next: Where to Go Next →](13-where-to-go-next.md)
