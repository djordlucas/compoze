# 9. Losses, Metrics, and Optimizers

> **In this chapter:** The loss functions, metrics, and optimizers you'll reach for, and when to use each.
## 9.1 Losses (what we minimize)

| Loss | Formula (per example) | Use for |
|---|---|---|
| MSE | `(ŷ - y)²` | Regression |
| Binary cross-entropy | `-[y log ŷ + (1-y) log(1-ŷ)]` | Binary classification |
| Cross-entropy | `-log ŷ_{y}` (true class) | Multi-class classification |

In MLX: `nn.losses.mse_loss`, `nn.losses.binary_cross_entropy` (takes logits by default), `nn.losses.cross_entropy` (takes logits; pass `reduction="mean"` to get a scalar). You can also write any loss yourself — it's just a function of predictions and targets that returns a scalar.

## 9.2 Metrics (what we actually care about)

The loss is a training signal; metrics measure real-world quality: **accuracy**, **precision/recall**, **R²**, **perplexity**... Always track a metric on the validation set, not just the loss.

## 9.3 Optimizers (how we descend)

All optimizers in `mlx.optimizers` implement `update(model, grads)`. The two you'll use most:

- **SGD**: `θ ← θ - η·∇L`. Simple, but noisy — the noise can actually help escape bad minima. Add **momentum** (`optim.SGD(learning_rate, momentum=0.9)`) to smooth the trajectory.
- **Adam**: keeps a running average of the gradient *and* its square, adapting the step size per-parameter. `optim.Adam(learning_rate=1e-3)` is the best default for most small models — it converges fast and is forgiving of the learning rate choice.

**Learning rate schedules:** decaying η over time (e.g. cosine decay) usually improves final loss. MLX has `optim.cosine_decay` and friends you can pass as the `learning_rate`.

**Weight decay** (L2 regularization): add `λ·||θ||²` to the loss, or use `optim.AdamW(weight_decay=1e-4)` (the decoupled variant — plain `optim.Adam` has no `weight_decay` argument). Shrinks weights toward zero, fighting overfitting.

---

[← Previous: Logistic Regression](08-logistic-regression.md) | [Next: MLX Internals →](10-mlx-internals.md)
