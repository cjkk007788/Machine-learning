import numpy as np

def linear_f(x, theta, b):
    return x @ theta + b

def fit_weighted(x, y, w, learning_rate, batch_size, epochs, seed=None):
    """고정된 w(샘플 가중치)로 가중 최소제곱을 SGD로 푼다."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    N, D = x.shape
    theta, b = np.zeros(D), 0.0

    for _ in range(epochs):
        idx = rng.permutation(N)
        for start in range(0, N, batch_size):
            batch = idx[start:start + batch_size]
            err = linear_f(x[batch], theta, b) - y[batch]   # (B,)
            we = w[batch] * err                              # w 곱하기
            dw = x[batch].T @ we / len(batch)                # (D,)
            db = we.sum() / len(batch)
            theta -= learning_rate * dw
            b -= learning_rate * db
    return theta, b

def predict(x, y, x_query, tau, learning_rate=0.1, batch_size=32, epochs=100, seed=None):
    x = np.asarray(x, dtype=float)
    x_query = np.asarray(x_query, dtype=float)
    # 쿼리마다 w 계산
    w = np.exp(-np.sum((x - x_query) ** 2, axis=1) / (2 * tau ** 2))
    # 그 w로 이 쿼리 전용 theta, b 학습
    theta, b = fit_weighted(x, y, w, learning_rate, batch_size, epochs, seed)
    return linear_f(x_query, theta, b)