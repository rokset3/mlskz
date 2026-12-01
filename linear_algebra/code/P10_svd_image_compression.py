"""
Observations:
  * The singular values drop by many orders of magnitude after the first two:
    sin(x)cos(y) has rank 1 and x/10 has rank 1, so the clean image has rank 2. After
    that the singular values flatten out at the noise level (about 0.3): sigma_1 = 143,
    sigma_2 = 118, sigma_3 = 0.31. So the decay is
    extremely fast for the smooth part, and then it stops.
  * For every k, ||A - A_k||_F equals sqrt(sigma_{k+1}^2 + ... + sigma_r^2) up to rounding
    (Eckart-Young, Theorem 11.7).
  * Storage ratio k(m+n+1)/(mn): k=1 -> 0.8%, k=5 -> 4.2%, k=20 -> 16.7%, k=50 -> 41.8%.
    For this image k=5 already looks the same as the original (the rest is mostly noise),
    so it can be stored with about 4% of the numbers.
  * ||A||_2 = sigma_1 and ||A||_F^2 = sum sigma_i^2 both check out.
"""

import sys
import numpy as np
import matplotlib
# matplotlib.use("Agg")       # remove this line to show the windows instead of saving
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def load_image():
    if len(sys.argv) > 1:
        img = plt.imread(sys.argv[1]).astype(float)
        return img.mean(axis=2) if img.ndim == 3 else img
    x = np.linspace(0, 10, 300)
    y = np.linspace(0, 10, 200)
    Xg, Yg = np.meshgrid(x, y)
    return np.sin(Xg) * np.cos(Yg) + Xg / 10 + 0.01 * rng.normal(size=Xg.shape)


def rank_k(U, s, Vt, k):
    """A_k = sum_{i<k} s_i u_i v_i^T."""
    return (U[:, :k] * s[:k]) @ Vt[:k]


def main():
    A = load_image()
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    plt.figure(figsize=(6, 4))
    plt.semilogy(np.arange(1, len(s) + 1), s, ".-")
    plt.xlabel("index i")
    plt.ylabel("singular value sigma_i")
    plt.title("Singular values (log scale)")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("p10_singular_values.png", dpi=130)
    print("first 6 singular values:", np.round(s[:6], 3))

    ks = [1, 5, 20, 50]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=(16, 3.2))
    axes[0].imshow(A, cmap="gray")
    axes[0].set_title("original")
    for ax, k in zip(axes[1:], ks):
        Ak = rank_k(U, s, Vt, k)
        err = np.linalg.norm(A - Ak) # Frobenius norm
        predicted = np.sqrt(np.sum(s[k:] ** 2))
        ratio = k * (m + n + 1) / (m * n)
        print(f"k={k:3d}  ||A-A_k||_F={err:.4f}  sqrt(sum tail)={predicted:.4f}  storage={ratio:.3f}")
        ax.imshow(Ak, cmap="gray")
        ax.set_title(f"k = {k} ({100 * ratio:.1f}% storage)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("p10_rank_k.png", dpi=130)

    print("||A||_2 =", np.linalg.norm(A, 2), " sigma_1 =", s[0])
    print("||A||_F^2 =", np.linalg.norm(A) ** 2, " sum sigma_i^2 =", np.sum(s ** 2))


if __name__ == "__main__":
    main()
