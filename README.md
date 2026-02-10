# tiny-autograd

A scalar-valued automatic differentiation engine in pure Python (no
numpy, no frameworks) - a `Value` that records the operations applied
to it and can `.backward()` through the resulting graph via reverse
topological sort. A tiny MLP is built on top and trained on a
synthetic two-moons classification task.

    python train_moons.py

## Why

Autodiff is the one piece of machinery every neural net framework
hides behind a C++ kernel. Writing 100 lines of it end to end is the
fastest way to actually understand backprop instead of just quoting
the chain rule.

## Example

```python
from engine import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b + a ** 2
c.backward()
print(a.grad, b.grad)  # d c/d a, d c/d b
```
