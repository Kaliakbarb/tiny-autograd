"""Train a from-scratch MLP on a synthetic two-moons classification task."""
import math
import random

from engine import Value
from nn import MLP


def make_moons(n=100, noise=0.12, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        label = i % 2
        theta = rng.uniform(0, math.pi)
        if label == 0:
            x, yy = math.cos(theta), math.sin(theta)
        else:
            x, yy = 1 - math.cos(theta), 0.5 - math.sin(theta)
        x += rng.uniform(-noise, noise)
        yy += rng.uniform(-noise, noise)
        X.append([x, yy])
        y.append(1 if label == 0 else -1)
    return X, y


def loss(model, X, y, alpha=1e-4):
    inputs = [[Value(xi) for xi in row] for row in X]
    scores = [model(x) for x in inputs]
    hinge = [(1 + -yi * scorei).relu() for yi, scorei in zip(y, scores)]
    data_loss = sum(hinge) * (1.0 / len(hinge))
    reg_loss = alpha * sum(p * p for p in model.parameters())
    total = data_loss + reg_loss
    accuracy = sum((yi > 0) == (si.data > 0) for yi, si in zip(y, scores)) / len(y)
    return total, accuracy


def main():
    X, y = make_moons(n=100)
    model = MLP(2, [16, 16, 1])
    print(f"model: {sum(1 for _ in model.parameters())} parameters")

    for step in range(100):
        total_loss, acc = loss(model, X, y)
        model.zero_grad()
        total_loss.backward()
        lr = 1.0 - 0.9 * step / 100
        for p in model.parameters():
            p.data -= lr * p.grad
        if step % 10 == 0 or step == 99:
            print(f"step {step:3d}  loss {total_loss.data:.4f}  accuracy {acc * 100:5.1f}%")


if __name__ == "__main__":
    main()
