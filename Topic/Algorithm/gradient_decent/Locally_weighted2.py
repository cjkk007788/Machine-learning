import numpy as np

def linear_f(x, theta, b):
    return x @ theta + b

def predict_closed_form(x, y, x_query, tau, ridge=1e-8):
    """
    쿼리 x_query에 대해 w를 계산하고,
    (X^T W X) theta = X^T W y 를 직접 풀어서 예측한다.
    x: (N, D), y: (N,), x_query: (D,)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    x_query = np.asarray(x_query, dtype=float)
    N, D = x.shape

    # 1. 쿼리 전용 가중치 w (N,)
    w = np.exp(-np.sum((x - x_query) ** 2, axis=1) / (2 * tau ** 2))

    # 2. bias를 theta에 포함시키기 위해 1열 추가: (N, D+1)
    Xb = np.hstack([np.ones((N, 1)), x])

    # 3. X^T W X, X^T W y (W를 대각행렬로 만들지 않고 계산)
    XtW = Xb.T * w                                   # (D+1, N)
    A = XtW @ Xb                                     # (D+1, D+1)
    rhs = XtW @ y                                    # (D+1,)

    # 4. 수치 안정성을 위한 작은 ridge 항 (w가 거의 0인 경우 대비)
    A = A + ridge * np.eye(D + 1)

    # 5. 선형 방정식 풀이 (역행렬 직접 계산보다 안정적)
    params = np.linalg.solve(A, rhs)
    b, theta = params[0], params[1:]

    return linear_f(x_query, theta, b)
