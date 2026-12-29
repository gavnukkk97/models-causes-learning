"""Небольшие байесовские инструменты без PyMC.

Здесь проверенные версии того, что в уроках трека Б сначала пишется руками:
сетка (Б1), сводки по выборкам (Б2), квадратичная аппроксимация (Б3), Метрополис (Б6).
Последующие уроки могут импортировать их, а не переписывать.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize


def grid_posterior(grid, log_prior, log_lik):
    """Апостериор на сетке. log_prior, log_lik — массивы той же длины, что grid."""
    lp = np.asarray(log_prior, float) + np.asarray(log_lik, float)
    lp -= lp.max()
    w = np.exp(lp)
    return w / w.sum()


def sample_grid(grid, post, size: int, seed: int = 0):
    """Выборка значений параметра из апостериора на сетке."""
    r = np.random.default_rng(seed)
    return r.choice(np.asarray(grid), size=size, p=post, replace=True)


def interval(samples, prob: float = 0.89):
    """Перцентильный интервал (центральный) по выборке."""
    a = (1 - prob) / 2
    return tuple(np.quantile(samples, [a, 1 - a]))


def hpdi(samples, prob: float = 0.89):
    """Самый узкий интервал, содержащий долю prob выборки (HPDI)."""
    x = np.sort(np.asarray(samples))
    n = len(x)
    k = int(np.floor(prob * n))
    widths = x[k:] - x[: n - k]
    i = int(np.argmin(widths))
    return x[i], x[i + k]


@dataclass
class Quap:
    """Результат квадратичной аппроксимации: мода и ковариация апостериора."""
    names: list
    mean: np.ndarray
    cov: np.ndarray

    def sample(self, size: int = 10_000, seed: int = 0):
        r = np.random.default_rng(seed)
        s = r.multivariate_normal(self.mean, self.cov, size=size)
        return {n: s[:, i] for i, n in enumerate(self.names)}

    def summary(self, prob: float = 0.89):
        sd = np.sqrt(np.diag(self.cov))
        z = {0.89: 1.598, 0.95: 1.960, 0.9: 1.645}.get(prob, 1.598)
        rows = []
        for i, n in enumerate(self.names):
            rows.append((n, self.mean[i], sd[i], self.mean[i] - z * sd[i], self.mean[i] + z * sd[i]))
        return rows


def _num_hessian(f, x, eps=1e-4):
    """Численный гессиан с фиксированным шагом eps.

    Шаг намеренно абсолютный: при параметрах в рублях (тысячи) оценка кривизны грубеет —
    урок Б3 показывает это и лечит пересчётом в тысячи рублей. Не менять без пересчёта Б3–Б5.
    """
    x = np.asarray(x, float)
    d = len(x)
    h = np.zeros((d, d))
    for i in range(d):
        for j in range(i, d):
            ei = np.zeros(d); ej = np.zeros(d)
            ei[i] = eps; ej[j] = eps
            v = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * eps * eps)
            h[i, j] = h[j, i] = v
    return h


def quap(neg_log_post, start, names):
    """Квадратичная (лапласова) аппроксимация: ищем моду, кривизна в ней задаёт ковариацию.

    neg_log_post(theta) — минус логарифм ненормированного апостериора.
    """
    res = optimize.minimize(neg_log_post, np.asarray(start, float), method="BFGS")
    h = _num_hessian(neg_log_post, res.x)
    cov = np.linalg.inv(h)
    cov = (cov + cov.T) / 2
    return Quap(list(names), res.x, cov)


def metropolis(log_post, start, n_iter: int = 5_000, step=0.1, seed: int = 0):
    """Случайное блуждание Метрополиса. Возвращает (цепочка, доля принятых шагов)."""
    r = np.random.default_rng(seed)
    x = np.asarray(start, float)
    lp = log_post(x)
    step = np.broadcast_to(np.asarray(step, float), x.shape)
    chain = np.empty((n_iter, len(x)))
    accepted = 0
    for t in range(n_iter):
        prop = x + r.normal(0, 1, size=x.shape) * step
        lp_prop = log_post(prop)
        if np.log(r.uniform()) < lp_prop - lp:
            x, lp = prop, lp_prop
            accepted += 1
        chain[t] = x
    return chain, accepted / n_iter


def ess(chain_1d):
    """Грубая оценка эффективного размера выборки по автокорреляциям (до первой отрицательной)."""
    x = np.asarray(chain_1d, float) - np.mean(chain_1d)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    s = 0.0
    for k in range(1, n):
        if acf[k] < 0:
            break
        s += acf[k]
    return n / (1 + 2 * s)
