# 11. Common Pitfalls and Exercises

> **In this chapter:** The failure modes you'll actually hit, gradient clipping, and hands-on exercises with expected outcomes.
## 11.1 Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss is `nan`/`inf` | Learning rate too high, or exploding gradients | Lower η; clip gradients (see below) |
| Loss doesn't decrease | Forgot `mx.eval`, wrong gradient, lr too small | Check the loop actually runs; verify grads are nonzero |
| Train loss low, val loss high | Overfitting | More data, smaller model, dropout, weight decay |
| Model trains on GPU but is slow | Large graph not fused | Wrap the step in `mx.compile` |
| Results differ between runs | Unseeded randomness | `mx.random.seed(...)` at the top |

## 11.2 Gradient clipping

MLX optimizers don't clip gradients for you, so do it yourself between the gradient step and the update — cap each gradient element with `mx.clip` over the whole parameter tree:

```python
from mlx.utils import tree_map

loss, grads = loss_and_grad(model, X_batch, y_batch)
grads = tree_map(lambda g: mx.clip(g, -1.0, 1.0), grads)  # clip to [-1, 1]
optimizer.update(model, grads)
```

## 11.3 Exercises

1. **Linear regression**: change the true function to `y = -2x + 1` and rerun [chapter 5](05-first-model-linear-regression.md). Does it still converge? What if you set `lr = 10`?
2. **MLP capacity**: in [chapter 6.1](06-mlx-nn-modules.md), shrink the hidden size from 32 to 2. Watch the loss — this is underfitting in action. Then try 128.
3. **XOR**: generate the 4 XOR points and train an MLP (2→8→1). Confirm a single `nn.Linear` fails but the MLP succeeds.
4. **Optimizers**: train the [logistic regression](08-logistic-regression.md) with SGD vs Adam and compare steps-to-convergence.
5. **Save/load**: train the MLP, save weights, reload into a fresh model, and verify identical predictions.

---

[← Previous: MLX Internals](10-mlx-internals.md) | [Next: Key Theory Takeaways →](12-key-theory-takeaways.md)
