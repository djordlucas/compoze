# 11. Common Pitfalls and Exercises

> **In this chapter:** The failure modes you'll actually hit, gradient clipping, and hands-on exercises with expected outcomes.
## 11.1 Pitfalls

**Debugging checklist** — when something looks wrong, work through this in order:

1. Print shapes of every intermediate (`.shape`) — most bugs are broadcasting/shape bugs.
2. Print one gradient (`tree_flatten(grads)[0]`) — are they nonzero and finite?
3. Confirm the loop actually runs: is `mx.eval` called each step (see [chapter 7](07-the-training-loop.md) §7.2)?
4. Check the loss on a *single* batch with a tiny learning rate — can it overfit 32 examples?
5. Compare against a closed-form or trivial baseline if one exists (see [chapter 5](05-first-model-linear-regression.md)).
6. Only then suspect the learning rate / architecture / data.

| Symptom | Likely cause | Fix |

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss is `nan`/`inf` | Learning rate too high, or exploding gradients | Lower η; clip gradients (see below) |
| Loss doesn't decrease | Forgot `mx.eval`, wrong gradient, lr too small | Check the loop actually runs; verify grads are nonzero |
| Train loss low, val loss high | Overfitting | More data, smaller model, dropout, weight decay |
| Model trains on GPU but is slow | Large graph not fused | Wrap the step in `mx.compile` |
| Results differ between runs | Unseeded randomness | `mx.random.seed(...)` at the top |
| `ValueError` about shapes | Broadcasting failed (see [chapter 3](03-core-concepts.md)) | Print `.shape` of every intermediate; align dims from the right |
| Loss stuck at a constant | Dead activations (e.g. all ReLU outputs 0) or zero grads | Check grads are nonzero; try a smaller/larger network or different init |
| `TypeError` on a layer call | Wrong keyword names (e.g. `in_dims` vs `input_dims`) | Check the signature: `help(nn.Linear)` |

## 11.2 Gradient clipping

MLX optimizers don't clip gradients for you, so do it yourself between the gradient step and the update — cap each gradient element with `mx.clip` over the whole parameter tree:

```python
from mlx.utils import tree_map

loss, grads = loss_and_grad(model, X_batch, y_batch)
grads = tree_map(lambda g: mx.clip(g, -1.0, 1.0), grads)  # clip to [-1, 1]
optimizer.update(model, grads)
```

## 11.3 Exercises

Each exercise lists what you should observe — if you don't, revisit the linked chapter.

1. **Linear regression**: change the true function to `y = -2x + 1` and rerun [chapter 5](05-first-model-linear-regression.md). Does it still converge? What if you set `lr = 10`? *(Expect: still converges to ≈ -2 and ≈ 1; with `lr = 10` the loss diverges to `nan`.)*
2. **MLP capacity**: in [chapter 6.1](06-mlx-nn-modules.md), shrink the hidden size from 32 to 2. Watch the loss — this is underfitting in action. Then try 128. *(Expect: hidden=2 plateaus at a high loss; hidden=128 fits as well as 32.)*
3. **XOR**: generate the 4 XOR points and train an MLP (2→8→1). Confirm a single `nn.Linear` fails but the MLP succeeds. *(Expect: linear tops out near 50% accuracy; the MLP reaches 100%.)* Skeleton:

   ```python
   X = mx.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
   y = mx.array([[0.], [1.], [1.], [0.]])
   # MLP: nn.Linear(2, 8) -> relu -> nn.Linear(8, 1), BCE loss on logits
   ```
4. **Optimizers**: train the [logistic regression](08-logistic-regression.md) with SGD vs Adam and compare steps-to-convergence. *(Expect: Adam converges in far fewer steps at the same learning rate.)*
5. **Save/load**: train the MLP, save weights with `mx.save_safetensors`, reload into a fresh model, and verify identical predictions. *(Expect: exactly equal outputs.)*
6. **Learning-rate sweep**: rerun chapter 5 with `lr` in {0.001, 0.01, 0.1, 1.0} and plot or print final loss for each. *(Expect: too small barely learns, too large diverges — there's a sweet spot in between.)*
7. **Multi-class**: [chapter 8.1](08-logistic-regression.md) already does three blobs with `nn.Linear(2, 3)` + cross-entropy — rerun it with overlapping blobs (closer centers) and watch accuracy drop below 100%. What changes if you swap the linear model for a 2→16→3 MLP? *(Expect: the MLP draws curved boundaries and recovers accuracy.)*

**Key points:** Debug shapes → grads → eval → tiny-batch overfit → baseline; clip gradients; the exercises consolidate every chapter.

---

[← Previous: MLX Internals](10-mlx-internals.md) | [Next: Key Theory Takeaways →](12-key-theory-takeaways.md)
