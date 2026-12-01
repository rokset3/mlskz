"""Observations:
  * The eigenvectors of S = X^T X / N (centered X) and the right singular vectors of X agree
    up to sign, and lambda_i = sigma_i^2 / N.
  * They are close to the eigenvectors of the true covariance C = [[3, 1.5], [1.5, 1]]
    but not equal: S is only an estimate of C from 500 samples. The eigenvalues of C are
    2 +- sqrt(3.25), about 3.80 and 0.20; the sample ones are about 3.68 and 0.18.
  * The first principal component explains about 95% of the variance.
  * The average reconstruction error after projecting onto the first PC equals lambda_2
    (Theorem 11.16), up to rounding.
  * For the 10-dimensional data that lies near a 2-dim subspace: two eigenvalues are large
    and the other 8 are tiny (about 0.05^2 = 0.0025, the noise variance). On the log-scale
    plot there is a big gap after the 2nd eigenvalue, which shows the data is essentially
    2-dimensional."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def pca_eig(Xc):
    S = Xc.T @ Xc / len(Xc)
    lam, Q = np.linalg.eigh(S)
    return lam[::-1], Q[:, ::-1]


def pca_svd(Xc):
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return s ** 2 / len(Xc), Vt.T


def same_up_to_sign(Q1, Q2):
    return all(np.allclose(Q1[:, i], Q2[:, i]) or np.allclose(Q1[:, i], -Q2[:, i])
               for i in range(Q1.shape[1]))


def main():
    C = np.array([[3.0, 1.5], [1.5, 1.0]]) # covariance matrix
    X = rng.multivariate_normal([2, -1], C, size=500)
    N = len(X)
    mean = X.mean(axis=0)
    Xc = X - mean

    lam, Q = pca_eig(Xc)
    lam_svd, V = pca_svd(Xc)
    print("eigenvalues of S:      ", lam)
    print("sigma_i^2 / N:         ", lam_svd)
    print("same directions (up to sign):", same_up_to_sign(Q, V))
    lamC, QC = np.linalg.eigh(C)
    print("eigenvalues of C:      ", lamC[::-1])
    print("PCs of the data:\n", Q, "\neigenvectors of C:\n", QC[:, ::-1])
    print("variance explained by PC1:", lam[0] / lam.sum())

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=6, alpha=0.5)
    for i, color in enumerate(["red", "green"]):
        d = np.sqrt(lam[i]) * Q[:, i]
        ax.arrow(*mean, *d, color=color, width=0.04, length_includes_head=True)
        ax.arrow(*mean, *(-d), color=color, width=0.04, length_includes_head=True)
    ax.set_aspect("equal")
    ax.set_title("data and principal directions (scaled by sqrt(lambda))")

    q1 = Q[:, 0]
    proj = np.outer(Xc @ q1, q1)
    ax = axes[1]
    ax.scatter(X[:, 0], X[:, 1], s=6, alpha=0.25, label="data")
    ax.scatter(*(proj + mean).T, s=6, color="red", label="projected onto PC1")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title("projection onto the first principal component")
    fig.tight_layout()
    fig.savefig("p11_pca.png", dpi=130)

    err = np.mean(np.sum((Xc - proj) ** 2, axis=1))
    print("average reconstruction error:", err, " lambda_2:", lam[1])

    # 10-dim data close to a 2-dim subspace
    X = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    X = X + 0.05 * rng.normal(size=(500, 10)) # small noise
    lam10, _ = pca_eig(X - X.mean(axis=0))
    print("eigenvalues (10-dim data):", np.round(lam10, 4))
    plt.figure(figsize=(6, 4))
    plt.semilogy(np.arange(1, 11), lam10, "o-")
    plt.xlabel("i")
    plt.ylabel("lambda_i")
    plt.title("Covariance eigenvalues of 10-dim data")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("p11_eigenvalues_10d.png", dpi=130)


if __name__ == "__main__":
    main()
