# 12. Key Theory Takeaways

> **In this chapter:** The six ideas to carry with you from this guide.
1. **Models are functions with learnable parameters.** Training = minimizing a loss over data: `θ* = argmin L(θ)`.
2. **Gradients tell us which way to move parameters.** Backpropagation applies the chain rule backwards through the graph; `mx.grad`/`nn.value_and_grad` automate it.
3. **Gradient descent** `θ ← θ - η·∇L(θ)` is the core update; Adam and momentum are refinements of it.
4. **Watch the validation set**, not just training loss — that's how you detect overfitting.
5. **Lazy evaluation + graph fusion + unified memory** is why MLX is fast on Apple Silicon without host/device copies.
6. **Small models first**: linear/logistic regression and tiny MLPs teach every core mechanic — data, loss, gradients, optimization, evaluation — before you scale to transformers.

---

[← Previous: Pitfalls and Exercises](11-pitfalls-and-exercises.md) | [Next: Where to Go Next →](13-where-to-go-next.md)
