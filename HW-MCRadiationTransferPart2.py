import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


C, SIGMA_T, R_SUN = 2.9979e8, 6.6525e-29, 6.9634e8
R_MAX, N0, H_SCALE = 0.9 * R_SUN, 2.5e32, 0.096 * R_SUN
SEC_PER_YEAR = 365.25 * 24 * 3600


def timed(fn):

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = fn(*args, **kwargs)
        print(f"[Timing] {fn.__name__}: {time.perf_counter() - t0:.4f} s")
        return res

    return wrapper


def mfp_sun(r):
    return 1.0 / (N0 * np.exp(-r / H_SCALE) * SIGMA_T)


def trace_slab_photon(width_mfp=10.0):
    x, total_s, mu = 0.0, 0.0, np.random.random()
    while 0.0 <= x < width_mfp:
        s = -np.log(np.random.random())
        x_next = x + s * mu
        if x_next >= width_mfp:
            return total_s + (width_mfp - x) / mu, True
        if x_next <= 0.0:
            return total_s - x / mu, False
        x, total_s, mu = x_next, total_s + s, 2.0 * np.random.random() - 1.0


@timed
def build_slab_distribution(n_runs=5000, width_mfp=10.0):
    return np.array([t for t, ok in (trace_slab_photon(width_mfp) for _ in range(n_runs)) if ok])


@timed
def simulate_solar_escape(t_samples, r_start=0.0, width_mfp=10.0, min_adapt_step=1e-4*R_SUN):
    r, t = r_start, 0.0
    r_hist, t_hist = [r / R_SUN], [0.0]
    n_samples = len(t_samples)

    while r < R_MAX:
        l_local = mfp_sun(r)

        dr = max(width_mfp * l_local, min_adapt_step)
        n_mfp = dr/l_local
        t_tilde = t_samples[np.random.randint(0, n_samples)]* (n_mfp/width_mfp)**2
        t += t_tilde * (l_local / C)
        r += dr
        r_hist.append(min(r, R_MAX) / R_SUN)
        t_hist.append(t / SEC_PER_YEAR)

    return np.array(r_hist), np.array(t_hist)


def animate_solar_escape(r_hist, t_hist, max_frames=200):
    """Animates the photon's radial escape from the Sun."""
    idx = np.linspace(0, len(r_hist) - 1, min(len(r_hist), max_frames), dtype=int)
    r_sub, t_sub = r_hist[idx], t_hist[idx]

    fig, ax = plt.subplots(figsize=(6, 6))
    for rad, col, lbl in [(0.9, "orange", "Escape (0.9 R☉)"), (1.0, "crimson", "Surface (1.0 R☉)")]:
        ax.add_patch(plt.Circle((0, 0), rad, color=col, fill=False, ls="--", lw=1.5, label=lbl))

    (trail,) = ax.plot([], [], "b-", lw=1.5, alpha=0.6)
    (photon,) = ax.plot([], [], "ro", ms=7, label="Photon")
    status = ax.text(0.03, 0.95, "", transform=ax.transAxes, va="top")

    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal", xlabel=r"$x / R_\odot$", ylabel=r"$y / R_\odot$")
    ax.set_title("Solar Photon Escape Animation")
    ax.legend(loc="lower right", fontsize=8)

    def update(frame):
        trail.set_data(r_sub[: frame + 1], np.zeros(frame + 1))
        photon.set_data([r_sub[frame]], [0.0])
        status.set_text(f"Radius: {r_sub[frame]:.3f} R☉\nTime: {t_sub[frame]:,.0f} yrs")
        return trail, photon, status

    ani = animation.FuncAnimation(fig, update, frames=len(r_sub), interval=30, blit=True)
    plt.tight_layout()
    plt.show()
    return ani


t_dist = build_slab_distribution(n_runs=1000, width_mfp=10.0)
r_path, t_path = simulate_solar_escape(t_dist, r_start=0.15 * R_SUN)
print(f"Total escape time: {t_path[-1]:,.1f} years ({len(r_path):,} steps)")
ani = animate_solar_escape(r_path, t_path)

def main():
    parser = argparse.ArgumentParser(description="Monte Carlo simulation of photon escape from the Sun.")
    parser.add_argument("-n", "--n-runs", type=int, default=5000, help="Slab MC photon runs (default: 5000)")
    parser.add_argument("-w", "--width-mfp", type=float, default=10.0, help="Slab width in MFPs (default: 10.0)")
    parser.add_argument("-r", "--r-start", type=float, default=0.0, help="Starting radius in R_sun (default: 0.0)")
    parser.add_argument("--min-adapt-steps", type=float, default=1e-4, help="Min adaptive step in R_sun (default: 1e-4)")
    parser.add_argument("--frames", type=int, default=200, help="Max animation frames (default: 200)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--save", type=str, default=None, help="Save animation to file (e.g., escape.gif)")
    parser.add_argument("--no-anim", action="store_true", help="Skip animation and only print timing/results")
    return parser.parse_args()


if __name__ == "__main__":
    main()