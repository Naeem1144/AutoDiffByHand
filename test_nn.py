import random
import math
from engine import Value
from nn import MLP
from typing import cast


random.seed(42)
n_samples = 50
X = [[Value(random.uniform(-2, 2)) for _ in range(2)] for _ in range(n_samples)]
y_true = [3*xi[0].data + 2*xi[1].data + random.gauss(0, 0.5) for xi in X]


model = MLP(nin=2, nouts=[4, 1])  # 2 inputs -> 4 hidden -> 1 output
learning_rate = 0.05
epochs = 200

for epoch in range(epochs):
    loss = Value(0)
    for xi, yi in zip(X, y_true):
        y_pred = model(xi)[0]
        loss += (y_pred - yi) ** 2
    loss *= 1.0 / n_samples

    model.zero_grad()
    loss.backward()

    for p in model.parameters():
        p.data -= learning_rate * p.grad

    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss.data:.4f}")

for i in range(5):
    xi = X[i]
    pred = model(xi)[0].data           # <-- index then .data
    print(f"x=({xi[0].data:.2f}, {xi[1].data:.2f}) → pred={pred:.3f} (true={y_true[i]:.3f})")
