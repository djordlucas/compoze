# 7. The Training Loop

> **In this chapter:** The reusable training-loop skeleton every model in this guide shares, plus `mx.eval` and speed tips.

Every training run is the same skeleton: **forward → loss → gradients → update**. Here it is as a reusable function with mini-batching and a validation pass — the same loop used by the examples in [chapter 6](06-mlx-nn-modules.md) and [chapter 8](08-logistic-regression.md):

```python
import mlx.core as mx
import mlx.nn as nn

def train(model, X_train, y_train, X_val, y_val, loss_fn, optimizer,
          epochs=10, batch_size=32):
    from mlx.utils import tree_flatten, tree_map

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    n = X_train.shape[0]
    best_val = float("inf")
    best_params = None

    for epoch in range(epochs):
        # Shuffle and slice into mini-batches each epoch.
        # Mini-batches are cheaper than full-batch gradients and their
        # noise often regularizes — see chapter 4, section 4.4.
        idx = mx.random.permutation(n)
        train_loss, n_batches = 0.0, 0
        for i in range(0, n, batch_size):
            b = idx[i:i + batch_size]
            loss, grads = loss_and_grad(model, X_train[b], y_train[b])
            optimizer.update(model, grads)
            mx.eval(model.parameters(), loss)   # force the lazy graph to run
            train_loss += loss.item()
            n_batches += 1

        # Validation pass (no gradients, no updates)
        val_loss = loss_fn(model, X_val, y_val)
        mx.eval(val_loss)
        val = val_loss.item()

        # Gradient norm: a cheap health check — spikes precede nan/inf
        grad_norm = mx.sqrt(sum(mx.sum(g * g) for _, g in tree_flatten(grads))).item()

        # Early stopping: keep the weights with the best validation loss
        if val < best_val:
            best_val = val
            best_params = tree_map(lambda p: p, model.parameters())

        print(f"epoch {epoch}: train loss {train_loss / n_batches:.4f}, "
              f"val loss {val:.4f}, grad norm {grad_norm:.3f}")

    if best_params is not None:
        model.update(best_params)   # restore best-validation weights
    return model
```

Usage:

```python
import mlx.optimizers as optim

optimizer = optim.SGD(learning_rate=0.1)
# or: optim.Adam(learning_rate=1e-3) — usually the better default
train(model, X_train, y_train, X_val, y_val, loss_fn, optimizer)
```

## 7.1 Reading the loop: mini-batches and early stopping

Three things to notice in the output: the **train loss is averaged over all batches** in the epoch (a single batch's loss is noisy), the **validation loss** is your generalization signal, and the **grad norm** is a cheap health check — a sudden spike usually precedes `nan`/`inf` (see the pitfalls table in [chapter 11](11-pitfalls-and-exercises.md)). If validation loss starts rising while train loss keeps falling, you're overfitting (see [chapter 4](04-theory-the-math-behind-ml.md) §4.5) — the loop above already handles this with **early stopping**: it keeps the weights from the best-validation epoch and restores them at the end.

## 7.2 Why `mx.eval`?

MLX is lazy: nothing computes until you read a value (`.item()`, `print`) or call `mx.eval`. Inside the loop we call `mx.eval` so each iteration actually executes — otherwise the graph would grow unboundedly and nothing would train. A common bug is forgetting this and watching memory climb.

## 7.3 Speeding things up

- **`mx.compile(fn)`** traces and fuses a function into an optimized graph — often a big speedup for the training step:
  ```python
  step = mx.compile(lambda m, x, y: loss_and_grad(m, x, y))
  ```
- **Mixed precision**: use `bfloat16`/`float16` arrays for large models to halve memory and increase throughput.
- **Quantization**: `mlx.nn.quantize(model, bits=4)` shrinks a trained model ~8× for cheap local inference. See [chapter 10](10-mlx-internals.md) for saving the trained weights.

**Key points:** forward → loss → grads → update, batched per epoch with `mx.eval`; log validation loss and grad norm; checkpoint best-validation weights.

---

[← Previous: `mlx.nn` Modules](06-mlx-nn-modules.md) | [Next: Logistic Regression →](08-logistic-regression.md)
