# 10. MLX Internals: Parameter Trees, Saving, Reproducibility

> **In this chapter:** How parameters are stored as a tree, how to save and load weights, and how to make runs reproducible.
## 10.1 Parameters are a tree

`model.parameters()` returns a **nested dict** of arrays (a "pytree"). Utilities in `mlx.utils` manipulate it:

```python
from mlx.utils import tree_flatten, tree_unflatten

flat = tree_flatten(model.parameters())   # [(path, array), ...]
new_params = tree_unflatten([(path, arr * 2) for path, arr in flat])
model.update(new_params)
```

The optimizer and `nn.value_and_grad` work on this tree transparently — gradients come back with the same structure as the parameters.

## 10.2 Saving and loading weights

```python
import json

# Save (safetensors format)
mx.save_safetensors("model.safetensors", model.parameters())

# Save the architecture config alongside, so the model can be rebuilt
config = {"hidden_dim": 32, "out_dim": 1}
with open("config.json", "w") as f:
    json.dump(config, f)

# Load into a fresh model of the same architecture
with open("config.json") as f:
    config = json.load(f)
model = MLP(in_dim=1, hidden_dim=config["hidden_dim"], out_dim=config["out_dim"])
model.load_weights("model.safetensors")  # strict=True by default: errors on mismatch
```

`load_weights` is **strict by default** — if the file's keys don't exactly match the model's parameter tree, it raises instead of silently loading partial weights. That's a feature: a mismatch usually means the architecture config is wrong.

## 10.2.1 Resuming training: save the optimizer state too

An optimizer like Adam keeps running averages of gradients (`optimizer.state` — step count, learning rate, per-parameter moments). To resume an interrupted run exactly, save that tree alongside the weights and restore it:

```python
from mlx.utils import tree_flatten, tree_unflatten

mx.save_safetensors("model.safetensors", model.parameters())
mx.save_safetensors("optim.safetensors",
                    {k: v for k, v in tree_flatten(optimizer.state)
                     if isinstance(v, mx.array)})

# ... later, to resume exactly:
model.load_weights("model.safetensors")
optimizer.state = tree_unflatten(tree_flatten(mx.load("optim.safetensors")))
```

(Save the trees as separate files — `save_safetensors` wants a flat dict of arrays, and the optimizer state may contain non-array entries like the step count, hence the `isinstance` filter.)

Always save after training — and save the *architecture config* (layer sizes) alongside, since weights alone don't tell you how to rebuild the model. Exercise 5 in [chapter 11](11-pitfalls-and-exercises.md) walks through a full save/load round-trip.

## 10.3 Reproducibility

Seed everything at the top of your script:

```python
mx.random.seed(42)
```

This makes `mx.random` draws deterministic, so your experiments are repeatable.

**Key points:** Parameters are a pytree; save weights + architecture config with safetensors (strict load); seed everything for reproducibility.

---

[← Previous: Losses, Metrics, Optimizers](09-losses-metrics-optimizers.md) | [Next: Pitfalls and Exercises →](11-pitfalls-and-exercises.md)
