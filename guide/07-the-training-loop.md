# 7. The Training Loop

> **In this chapter:** The reusable training-loop skeleton every model in this guide shares, plus `mx.eval` and speed tips.
Every training run is the same skeleton: **forward → loss → gradients → update**. Here it is as a reusable function with mini-batching and a validation pass — the same loop used by the examples in [chapter 6](06-mlx-nn-modules.md) and [chapter 8](08-logistic-regression.md):

```python
import mlx.core as mx
import mlx.nn as nn

def train(model, X_train, y_train, X_val, y_val, loss_fn, optimizer,
          epochs=10, batch_size=32):
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    n = X_train.shape[0]

    for epoch in range(epochs):
        # Shuffle and slice into mini-batches each epoch
        idx = mx.random.permutation(n)
        for i in range(0, n, batch_size):
            b = idx[i:i + batch_size]
            loss, grads = loss_and_grad(model, X_train[b], y_train[b])
            optimizer.update(model, grads)
            mx.eval(model.parameters(), loss)   # force the lazy graph to run

        # Validation pass (no gradients, no updates)
        val_loss = loss_fn(model, X_val, y_val)
        mx.eval(val_loss)
        print(f"epoch {epoch}: train batch loss {loss.item():.4f}, "
              f"val loss {val_loss.item():.4f}")
    return model
```

Usage:

```python
import mlx.optimizers as optim

optimizer = optim.SGD(learning_rate=0.1)
# or: optim.Adam(learning_rate=1e-3) — usually the better default
train(model, X_train, y_train, X_val, y_val, loss_fn, optimizer)
```

## 7.1 Why `mx.eval`?

MLX is lazy: nothing computes until you read a value (`.item()`, `print`) or call `mx.eval`. Inside the loop we call `mx.eval` so each iteration actually executes — otherwise the graph would grow unboundedly and nothing would train. A common bug is forgetting this and watching memory climb.

## 7.2 Speeding things up

- **`mx.compile(fn)`** traces and fuses a function into an optimized graph — often a big speedup for the training step:
  ```python
  step = mx.compile(lambda m, x, y: loss_and_grad(m, x, y))
  ```
- **Mixed precision**: use `bfloat16`/`float16` arrays for large models to halve memory and increase throughput.
- **Quantization**: `mlx.nn.quantize(model, bits=4)` shrinks a trained model ~8× for cheap local inference. See [chapter 10](10-mlx-internals.md) for saving the trained weights.

---

[← Previous: `mlx.nn` Modules](06-mlx-nn-modules.md) | [Next: Logistic Regression →](08-logistic-regression.md)
