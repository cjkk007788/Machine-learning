
import numpy as np

# Support Vector Machine

def poly_kernel(X, Z, coef=0, d=2):
    return (X @ Z.T + coef)**d


class SUV:
    def __init__(self, kernel_fn, C, tol=1e-3, max_passes=10):
        self.kernel_fn = kernel_fn
        self.C = C
        self.tol = tol

        self.max_passes = max_passes

    def kernel_matrix(self, X, Z):
        return self.kernel_fn(X, Z)

    def fit(self, X, y,):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        N, D = X.shape

        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("y must contain only -1 and +1")

        # Kernel matrix: N x N
        K = self.kernel_fn(X, X)

        alpha = np.zeros(N)
        b = 0.0

        passes = 0

        # SMO outer loop

        while passes < self.max_passes:

            num_changed = 0

            # Check every possible pair
            for i in range(N):
                for j in range(N):

                    if i == j:
                        continue

                    # Current decision values and errors
                    f = (alpha * y) @ K + b

                    #업데이트 전 오류
                    E_i = f[i] - y[i]
                    E_j = f[j] - y[j]
                    
                    margin_i = y[i] * f[i]

                    # KKT violation check
                    violates = (
                        (margin_i < 1 - self.tol
                        and alpha[i] < self.C - self.tol)
                        or
                        (margin_i > 1 + self.tol
                        and alpha[i] > self.tol)
                    )

                    if not violates:
                        continue

                    alpha_1 = alpha[i]
                    alpha_2 = alpha[j]

                    # Equality constraint
                    mask = np.ones(N, dtype=bool)
                    mask[[i, j]] = False

                    zeta = -np.dot(alpha[mask], y[mask])

                    # L and H
                    if y[i] != y[j]:
                        L = max(0, alpha_2 - alpha_1)
                        H = min(
                            self.C,
                            self.C + alpha_2 - alpha_1
                        )
                    else:
                        L = max(
                            0,
                            alpha_1 + alpha_2 - self.C
                        )
                        H = min(
                            self.C,
                            alpha_1 + alpha_2
                        )

                    if L == H:
                        continue

                    # Kernel representation of v
                    S = (alpha[mask] * y[mask]) @ K[mask]
                    v = zeta * K[i] + S

                    # Eta
                    eta = K[i, i] + K[j, j] - 2 * K[i, j]

                    if eta > 1e-12:

                        # Unconstrained alpha_j
                        alpha_2_new = (
                            1 - y[i] * y[j]
                            - y[j] * (v[j] - v[i])
                        ) / eta

                        alpha_2_new = np.clip(
                            alpha_2_new, L, H
                        )

                    else:
                        continue

                    # alpha_i from equality constraint
                    alpha_1_new = (
                        zeta - alpha_2_new * y[j]
                    ) * y[i]

                    # Check whether update is meaningful
                    if abs(alpha_2_new - alpha_2) < 1e-5:
                        continue

                    # b update
                    b1 = (
                        b - E_i
                        - y[i] * (alpha_1_new - alpha_1)
                        * K[i, i]
                        - y[j] * (alpha_2_new - alpha_2)
                        * K[i, j]
                    )

                    b2 = (
                        b - E_j
                        - y[i] * (alpha_1_new - alpha_1)
                        * K[i, j]
                        - y[j] * (alpha_2_new - alpha_2)
                        * K[j, j]
                    )

                    if 0 < alpha_1_new < self.C:
                        b = b1
                    elif 0 < alpha_2_new < self.C:
                        b = b2
                    else:
                        b = (b1 + b2) / 2

                    # Update alphas
                    alpha[i] = alpha_1_new
                    alpha[j] = alpha_2_new

                    num_changed += 1

            # Convergence check
            if num_changed == 0:
                passes += 1
            else:
                passes = 0

        self.X_train = X
        self.y_train = y
        self.alpha = alpha
        self.b = b
        self.K = K

        return self

    def decision_function(self, X):

        X = np.asarray(X, dtype=float)

        K_test = self.kernel_matrix(X, self.X_train)

        return K_test @ (self.alpha * self.y_train) + self.b

    def predict(self, X):
        return np.sign(self.decision_function(X))
