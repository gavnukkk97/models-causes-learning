"""Маленькая нейросетевая библиотека на numpy для трека Н.

В уроках Н2–Н7 всё это пишется руками и объясняется; здесь — проверенные версии,
которые следующие уроки импортируют, чтобы не переписывать. Градиенты считаются
вручную (обратный проход для каждого слоя); как это обобщается до автоматического
дифференцирования — урок Н11.

Соглашения: X — матрица (n_объектов, n_признаков); слой хранит параметры в dict,
forward возвращает выход и кэш, backward по градиенту выхода возвращает градиент
входа и градиенты параметров.
"""
from __future__ import annotations

import numpy as np


# ---------- слои ----------
class Dense:
    """Плотный слой: y = x @ W + b."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, init: str = "he"):
        scale = np.sqrt(2.0 / n_in) if init == "he" else np.sqrt(1.0 / n_in)
        self.p = {"W": rng.normal(0, scale, size=(n_in, n_out)), "b": np.zeros(n_out)}

    def forward(self, x):
        self.x = x
        return x @ self.p["W"] + self.p["b"]

    def backward(self, gy):
        self.g = {"W": self.x.T @ gy, "b": gy.sum(axis=0)}
        return gy @ self.p["W"].T


class ReLU:
    p: dict = {}

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, gy):
        self.g = {}
        return gy * self.mask


class Sequential:
    """Последовательность слоёв."""

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, gy):
        for layer in reversed(self.layers):
            gy = layer.backward(gy)
        return gy

    def params(self):
        """Пары (словарь параметров, словарь градиентов) всех слоёв с параметрами."""
        return [(layer.p, layer.g) for layer in self.layers if getattr(layer, "p", None)]


# ---------- функции потерь ----------
def mse(pred, y):
    """Средняя квадратичная ошибка и её градиент по предсказанию."""
    d = pred - y
    return float(np.mean(d ** 2)), 2 * d / d.size


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_ce(logits, y):
    """Кросс-энтропия для меток y (целые 0..K-1) и её градиент по логитам."""
    p = softmax(logits)
    n = len(y)
    loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))
    g = p.copy()
    g[np.arange(n), y] -= 1
    return float(loss), g / n


# ---------- оптимизаторы ----------
class SGD:
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr, self.mu, self.v = lr, momentum, {}

    def step(self, params):
        for i, (p, g) in enumerate(params):
            for k in p:
                key = (i, k)
                v = self.v.get(key, 0.0)
                v = self.mu * v - self.lr * g[k]
                self.v[key] = v
                p[k] += v


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m, self.s, self.t = {}, {}, 0

    def step(self, params):
        self.t += 1
        for i, (p, g) in enumerate(params):
            for k in p:
                key = (i, k)
                m = self.b1 * self.m.get(key, 0.0) + (1 - self.b1) * g[k]
                s = self.b2 * self.s.get(key, 0.0) + (1 - self.b2) * g[k] ** 2
                self.m[key], self.s[key] = m, s
                mh = m / (1 - self.b1 ** self.t)
                sh = s / (1 - self.b2 ** self.t)
                p[k] -= self.lr * mh / (np.sqrt(sh) + self.eps)


# ---------- обучение ----------
def batches(n: int, batch_size: int, rng: np.random.Generator):
    idx = rng.permutation(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def fit(model, X, y, loss_fn, optimizer, epochs=50, batch_size=32, seed=0, X_val=None, y_val=None):
    """Обучение мини-пакетами. Возвращает историю потерь по эпохам (обучение и валидация)."""
    rng = np.random.default_rng(seed)
    hist = {"train": [], "val": []}
    for _ in range(epochs):
        for b in batches(len(X), batch_size, rng):
            out = model.forward(X[b])
            _, g = loss_fn(out, y[b])
            model.backward(g)
            optimizer.step(model.params())
        hist["train"].append(loss_fn(model.forward(X), y)[0])
        if X_val is not None:
            hist["val"].append(loss_fn(model.forward(X_val), y_val)[0])
    return hist


def numerical_grad(f, x, eps=1e-6):
    """Численный градиент f по массиву x (для проверки ручных градиентов)."""
    g = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return g
