import numpy as np

EPS = 1e-12


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p > 0.5) == (y == 1)))


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {"log_loss": log_loss(y, p), "brier": brier(y, p), "accuracy": accuracy(y, p), "n": int(len(y))}
