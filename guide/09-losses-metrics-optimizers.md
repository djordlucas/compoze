# 9. Losses, Metrics, and Optimizers

> **In this chapter:** The loss functions, metrics, and optimizers you'll reach for, and when to use each.

## 9.1 Losses (what we minimize)

| Loss | Formula (per example) | MLX call | Use for |
|---|---|---|---|
| MSE | `(ŷ - y)²` | `nn.losses.mse_loss(pred, y)` | Regression |
| Binary cross-entropy | `-[y log ŷ + (1-y) log(1-ŷ)]` | `nn.losses.binary_cross_entropy(logits, y)` | Binary classification |
| Cross-entropy | `-log ŷ_{y}` (true class) | `nn.losses.cross_entropy(logits, y, reduction="mean")` | Multi-class classification |

The cross-entropy variants take **logits** (raw model outputs), not probabilities — the numerically stable sigmoid/softmax is applied inside. You can also write any loss yourself — it's just a function of predictions and targets that returns a scalar:

```python
def mse(pred, y):
    return mx.mean((pred - y) ** 2)
```

## 9.2 Metrics (what we actually care about)

The loss is a training signal; metrics measure real-world quality. Always track a metric on the validation set, not just the loss. The usual suspects:

- **Accuracy** = fraction of correct predictions — intuitive, but misleading when classes are imbalanced (a 99%-positive dataset is "99% accurate" by predicting positive always).
- **Precision / recall / F1** — for imbalanced problems: precision = of the predicted positives, how many were right; recall = of the actual positives, how many we caught; F1 = their harmonic mean.
- **R²** = fraction of target variance explained (1.0 = perfect) — the standard regression metric, used in [chapter 5](05-first-model-linear-regression.md).
- **Perplexity** — the standard language-model metric (exponentiated cross-entropy).

## 9.3 Optimizers (how we descend)

All optimizers in `mlx.optimizers` implement `update(model, grads)`. The two you'll use most:

- **SGD**: `θ ← θ - η·∇L`. Simple, but noisy — the noise can actually help escape bad minima. Add **momentum** (`optim.SGD(learning_rate, momentum=0.9)`) to smooth the trajectory.
- **Adam**: keeps a running average of the gradient *and* its square, adapting the step size per-parameter. `optim.Adam(learning_rate=1e-3)` is the best default for most small models — it converges fast and is forgiving of the learning rate choice.

**Learning rate schedules:** decaying η over time (e.g. cosine decay) usually improves final loss. MLX schedules are just callables you pass as the `learning_rate`:

```python
import mlx.optimizers as optim

# decay from 1e-3 to 1e-4 over 1000 steps
schedule = optim.cosine_decay(1e-3, 1000, 1e-4)
optimizer = optim.Adam(learning_rate=schedule)
```

**Weight decay** (L2 regularization): add `λ·||θ||²` to the loss, or use `optim.AdamW(weight_decay=1e-4)` (the decoupled variant — plain `optim.Adam` has no `weight_decay` argument). Shrinks weights toward zero, fighting overfitting.

**Label smoothing:** `nn.losses.cross_entropy(..., label_smoothing=0.1)` softens the targets (0.9 on the true class, the rest spread out), which prevents overconfident probabilities and often improves generalization.

**Dropout:** randomly zero a fraction of activations during training (`nn.Dropout(0.2)`), forcing the network not to rely on any single unit. Apply it **only in the training forward pass** — MLX's dropout is active on every call, so build your model's `__call__` to take a `training` flag:

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(1, 32)
        self.drop = nn.Dropout(0.2)
        self.l2 = nn.Linear(32, 1)
    def __call__(self, x, training=False):
        x = nn.relu(self.l1(x))
        if training:
            x = self.drop(x)
        return self.l2(x)

# training:  loss_fn = lambda m, x, y: mx.mean((m(x, training=True) - y) ** 2)
# eval:      loss_fn = lambda m, x, y: mx.mean((m(x) - y) ** 2)
```

## 9.4 Tuning hyperparameters

Hyperparameters (η, batch size, layers, weight decay) are chosen, not learned — tune them on the **validation set** with a small search:

1. **Learning rate first** — it matters most. Use the [learning-rate range test](https://arxiv.org/abs/1803.09820): train for ~100 steps while increasing η from 1e-7 to 10, plot loss vs η, and pick the point where the loss drops fastest (typically 10–100× smaller than where it diverges).
2. Then batch size, model size, and weight decay — usually in that order of impact.
3. Prefer **random search over grid search** when you have several hyperparameters: with a fixed budget, random search finds good regions faster.
4. Log every run (hyperparameters + validation metric) — a simple text file or spreadsheet is enough to start.

**Key points:** Pick the loss for the task, a metric for the goal; Adam is the forgiving default, SGD+momentum the simple one; decay η over time.

---

[← Previous: Logistic Regression](08-logistic-regression.md) | [Next: MLX Internals →](10-mlx-internals.md)
