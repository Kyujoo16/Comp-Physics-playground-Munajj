from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).parent


def analyze_snapshot(label):
    data = np.load(ROOT_DIR / f"results_{label}.npz")
    c_al, c_ni, c_co, c_fe = data["c_al"], data["c_ni"], data["c_co"], data["c_fe"]

    # Order parameter: ferromagnetic Fe + Co fraction
    phi = (c_fe + c_co).T
    alpha_mask = phi > np.mean(phi)

    # 1. Phase Volume Fraction & Average Compositions
    vol_frac_alpha = np.mean(alpha_mask)
    al_alpha, al_alpha_p = np.mean(c_al[alpha_mask]), np.mean(c_al[~alpha_mask])
    fe_co_alpha, fe_co_alpha_p = np.mean(phi[alpha_mask]), np.mean(phi[~alpha_mask])

    # 2. 2D Structure Factor S(k) = |FFT(phi - mean(phi))|^2
    fluct = phi - np.mean(phi)
    S_k = np.abs(np.fft.fftshift(np.fft.fft2(fluct))) ** 2

    # 3. Directional Anisotropy Ratio (Gradient energy ratio: |dphi/dy|^2 / |dphi/dx|^2)
    # High ratio (> 1) means interfaces run horizontally -> domains elongated along x-axis
    grad_y, grad_x = np.gradient(phi)
    aspect_ratio = np.sqrt(np.mean(grad_y**2) / np.mean(grad_x**2))

    print(f"=== {label} ===")
    print(f"  Alpha (Fe-Co) Volume Fraction : {vol_frac_alpha:.3f}")
    print(f"  Alpha Phase (Fe+Co / Al)      : {fe_co_alpha:.3f} / {al_alpha:.3f}")
    print(f"  Alpha' Phase (Fe+Co / Al)     : {fe_co_alpha_p:.3f} / {al_alpha_p:.3f}")
    print(f"  Domain Elongation Ratio (Lx/Ly): {aspect_ratio:.2f}\n")

    return phi, S_k, aspect_ratio


phi_0, Sk_0, ar_0 = analyze_snapshot("Zero_Field")
phi_H, Sk_H, ar_H = analyze_snapshot("Applied_Field_Hx")

# Generate 2x2 Comparison Figure for Final Report
fig, axes = plt.subplots(2, 2, figsize=(10, 9))

# Top Row: Real-Space Microstructures
im0 = axes[0, 0].imshow(phi_0, cmap="viridis", origin="lower", vmin=0.1, vmax=0.95)
axes[0, 0].set_title(f"Zero Field ($H_0 = 0$) | Aspect Ratio = {ar_0:.2f}")
axes[0, 0].set_xlabel("x (grid units)")
axes[0, 0].set_ylabel("y (grid units)")
plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, label="Fe + Co Fraction")

im1 = axes[0, 1].imshow(phi_H, cmap="viridis", origin="lower", vmin=0.1, vmax=0.95)
axes[0, 1].set_title(f"Applied Field ($H_x > 0$) | Aspect Ratio = {ar_H:.2f}")
axes[0, 1].set_xlabel("x (grid units)")
axes[0, 1].set_ylabel("y (grid units)")
plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, label="Fe + Co Fraction")

# Bottom Row: 2D Structure Factors S(k) (Zoomed to central low-k modes)
N = phi_0.shape[0]
c, w = N // 2, 24  # Zoom window around k = 0
axes[1, 0].imshow(np.log1p(Sk_0[c - w:c + w, c - w:c + w]), cmap="inferno", origin="lower")
axes[1, 0].set_title("2D Structure Factor $S(\\mathbf{k})$ (Zero Field)")
axes[1, 0].set_xlabel("$k_x$")
axes[1, 0].set_ylabel("$k_y$")

axes[1, 1].imshow(np.log1p(Sk_H[c - w:c + w, c - w:c + w]), cmap="inferno", origin="lower")
axes[1, 1].set_title("2D Structure Factor $S(\\mathbf{k})$ (Applied Field $H_x$)")
axes[1, 1].set_xlabel("$k_x$")
axes[1, 1].set_ylabel("$k_y$")

plt.tight_layout()
plt.savefig(ROOT_DIR / "final_report_comparison.png", dpi=300)
plt.show()