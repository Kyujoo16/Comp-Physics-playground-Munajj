import argparse
import time
import re
import numpy as np
import matplotlib.pyplot as plt
from pycalphad import Database, calculate
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge



ROOT_DIR = Path(__file__).parent
TDB_PATH = ROOT_DIR / "mc_fe_v2062.tdb"
SURROGATE_PATH = ROOT_DIR / "alnico_thermo_surrogate.npz"


def build_or_load_surrogate(tdb_path, surrogate_path, T=1073.15):
    """Runs pycalphad once and caches the polynomial surrogate to disk."""
    if not surrogate_path.exists():
        print("Sampling CALPHAD thermodynamics (runs once)...")
        with open(tdb_path, "r", encoding="latin-1") as f:
            raw_text = f.read()

        # Strip comments ($ to end of line)
        no_comments = "\n".join(line.split("$")[0] for line in raw_text.splitlines())

        # 1. Define the only phases you want to keep
        target_phases = ("BCC_A2", "BCC_B2")

        # Global definitions needed regardless of phase
        global_keywords = (
            "ELEMENT", "SPECIES", "FUNCTION", "TYPE_DEFINITION", "LIST_OF_REFERENCES"
        )

        # Valid pycalphad parameter types
        valid_param_regex = re.compile(
            r"^PARAMETER\s+(G|L|TC|BMAGN|V0|VA|GD|THETA|NT|B0|K0|KP|E0|G0|NU)\s*\(",
            re.IGNORECASE
        )

        clean_statements = []
        for stmt in no_comments.split("!"):
            stripped = stmt.strip()
            if not stripped:
                continue
            upper_norm = " ".join(stripped.upper().split())

            # Keep global definitions (elements, functions, type definitions)
            if upper_norm.startswith(global_keywords):
                clean_statements.append(stripped + " !")

            # Keep PHASE and CONSTITUENT lines ONLY for your target_phases
            elif upper_norm.startswith(("PHASE ", "CONSTITUENT ")):
                # Extract the phase name (second token, before any ':')
                tokens = upper_norm.split()
                if len(tokens) >= 2:
                    phase_name = tokens[1].split(":")[0]
                    if phase_name in target_phases:
                        clean_statements.append(stripped + " !")

            # Keep PARAMETER lines ONLY if valid type AND for your target_phases
            elif upper_norm.startswith("PARAMETER") and valid_param_regex.match(upper_norm):
                # Extract phase name inside PARAMETER TYPE(PHASE_NAME, ...
                inside_parens = upper_norm.split("(", 1)[1]
                phase_name = re.split(r"[,;]", inside_parens)[0].strip()
                if phase_name in target_phases:
                    clean_statements.append(stripped + " !")

        clean_tdb = "\n".join(clean_statements)
        db = Database(clean_tdb)

        comps = ["FE", "AL", "NI", "CO", "VA"]
        calc_res = calculate(db, comps, "BCC_A2", T=T, P=101325, pdens=200, output="GM")

        x_al = calc_res.X.sel(component="AL").values.flatten()
        x_ni = calc_res.X.sel(component="NI").values.flatten()
        x_co = calc_res.X.sel(component="CO").values.flatten()
        gm = calc_res.GM.values.flatten()

        valid = ~np.isnan(gm)
        x_data = np.column_stack([x_al[valid], x_ni[valid], x_co[valid]])
        y_data = gm[valid]

        poly = PolynomialFeatures(degree=4)
        x_poly = poly.fit_transform(x_data)
        model = Ridge(alpha=1e-10, fit_intercept=False).fit(x_poly, y_data)
        print(f"Surrogate R^2 score: {model.score(x_poly, y_data):.6f}")

        np.savez(surrogate_path, powers=poly.powers_, coeffs=model.coef_, T=T)

    data = np.load(surrogate_path)
    powers = data["powers"].astype(int)
    coeffs = data["coeffs"]
    return powers, coeffs, float(data["T"])


# --- 1. Load Thermodynamics Once Before Simulation ---
def get_chemical_potentials(c_al, c_ni, c_co):
    c_list = [c_al, c_ni, c_co]
    df_dc = [np.zeros_like(c_al) for _ in range(3)]
    for coeff, (p_al, p_ni, p_co) in zip(norm_coeffs, powers):
        if coeff == 0.0:
            continue
        p = [p_al, p_ni, p_co]
        for i in range(3):
            if p[i] > 0:
                term = coeff * p[i] * (c_list[i] ** (p[i] - 1))
                for j in range(3):
                    if i != j and p[j] > 0:
                        term = term * (c_list[j] ** p[j])
                df_dc[i] += term
    return df_dc[0], df_dc[1], df_dc[2]


# --- 2. Pre-Compute 2D Cubic Elastic Green's Tensor & Stiffness ---
def setup_microelasticity(N, kx, ky, k2):
    """Pre-computes 2D cubic stiffness tensor and Fourier Green's tensor G_ac(n)."""
    # Dimensionless cubic elastic constants for Fe-rich BCC Alnico (scaled by E0)
    C11, C12, C44 = 240.0, 140.0, 115.0

    # 2D stiffness tensor C[a, b, c, d]
    C = np.zeros((2, 2, 2, 2))
    C[0, 0, 0, 0] = C[1, 1, 1, 1] = C11
    C[0, 0, 1, 1] = C[1, 1, 0, 0] = C12
    C[0, 1, 0, 1] = C[0, 1, 1, 0] = C[1, 0, 0, 1] = C[1, 0, 1, 0] = C44

    # Normalized wavevectors n = k / |k|
    k_mag = np.sqrt(k2)
    nx = np.where(k_mag > 0, kx / k_mag, 0.0)
    ny = np.where(k_mag > 0, ky / k_mag, 0.0)
    n = [nx, ny]

    # Build acoustic tensor Omega_inv[a, c, ix, iy] = C[a, b, c, d] * n[b] * n[d]
    Omega_inv = np.zeros((2, 2, N, N))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    if C[a, b, c, d] != 0.0:
                        Omega_inv[a, c] += C[a, b, c, d] * n[b] * n[d]

    # Invert 2x2 matrix at every non-zero k-point to get Green's tensor G[a, c, ix, iy]
    G = np.zeros((2, 2, N, N))
    det = Omega_inv[0, 0] * Omega_inv[1, 1] - Omega_inv[0, 1] * Omega_inv[1, 0]
    mask = det > 1e-12
    G[0, 0, mask] = Omega_inv[1, 1, mask] / det[mask]
    G[1, 1, mask] = Omega_inv[0, 0, mask] / det[mask]
    G[0, 1, mask] = -Omega_inv[0, 1, mask] / det[mask]
    G[1, 0, mask] = -Omega_inv[1, 0, mask] / det[mask]

    return C, G, nx, ny


def get_elastic_potentials(c_al, c_ni, c_co, c0, eta, C, G, nx, ny):
    """Computes variational elastic driving force d(e_el)/dc_i via FFT."""
    # Local compositional eigenstrain eps* = sum(eta_i * (c_i - c0_i))
    eps_star = (
        eta[0] * (c_al - c0[0])
        + eta[1] * (c_ni - c0[1])
        + eta[2] * (c_co - c0[2])
    )
    eps_star_hat = np.fft.fft2(eps_star)

    # Eigenstress sigma*_ab = C_abcd * eps*_cd (for isotropic eps*_cd = eps* delta_cd)
    s_star_xx_hat = (C[0, 0, 0, 0] + C[0, 0, 1, 1]) * eps_star_hat
    s_star_yy_hat = (C[1, 1, 0, 0] + C[1, 1, 1, 1]) * eps_star_hat
    s_hat = [[s_star_xx_hat, np.zeros_like(eps_star_hat)],
             [np.zeros_like(eps_star_hat), s_star_yy_hat]]
    n = [nx, ny]

    # Heterogeneous strain in Fourier space: eps_ab(k) = 0.5*(n_a G_bc + n_b G_ac) * s*_cd * n_d
    eps_hat = [[np.zeros_like(eps_star_hat) for _ in range(2)] for _ in range(2)]
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    eps_hat[a][b] += 0.5 * (n[a] * G[b, c] + n[b] * G[a, c]) * s_hat[c][d] * n[d]

    eps_xx = np.real(np.fft.ifft2(eps_hat[0][0]))
    eps_yy = np.real(np.fft.ifft2(eps_hat[1][1]))

    # Local stress trace (sigma_xx + sigma_yy)
    sig_xx = C[0, 0, 0, 0] * (eps_xx - eps_star) + C[0, 0, 1, 1] * (eps_yy - eps_star)
    sig_yy = C[1, 1, 0, 0] * (eps_xx - eps_star) + C[1, 1, 1, 1] * (eps_yy - eps_star)
    sig_trace = sig_xx + sig_yy

    return -eta[0] * sig_trace, -eta[1] * sig_trace, -eta[2] * sig_trace


# --- 3. Spectral Magnetostatics Solver ---
def get_magnetic_potentials(c_al, c_ni, c_co, kx, ky, k2, H0_vec=(2.0, 0.0)):
    """Computes magnetic driving force d(e_mag)/dc_i using spectral demagnetization."""
    H0_norm = np.hypot(H0_vec[0], H0_vec[1])
    if H0_norm == 0.0:
        # Zero applied field: multi-domain state with no net directional bias
        zeros = np.zeros_like(c_al)
        return zeros, zeros, zeros

    mx, my = H0_vec[0] / H0_norm, H0_vec[1] / H0_norm

    # Nonlinear magnetization sensitivity (Fe + Co ferromagnetic, Al + Ni non-magnetic)
    # Using quadratic term ensures dMs/dc varies spatially so H0 couples to Cahn-Hilliard
    c_mag = np.clip(1.0 - c_al - c_ni, 0.0, 1.0)  # Fe + Co fraction
    Ms = c_mag ** 2
    dMs_dc_mag = 2.0 * c_mag

    # Chain rule: dMs/dc_al = -dMs/dc_mag, dMs/dc_ni = -dMs/dc_mag, dMs/dc_co = 0
    dMs_dc = [-dMs_dc_mag, -dMs_dc_mag, np.zeros_like(c_al)]

    Mx_hat = np.fft.fft2(Ms * mx)
    My_hat = np.fft.fft2(Ms * my)

    # Demagnetization field H_d(k) = -k * (k . M(k)) / k^2 (safe against k=0 division)
    k_dot_M = kx * Mx_hat + ky * My_hat
    inv_k2 = np.zeros_like(k2)
    np.divide(1.0, k2, out=inv_k2, where=(k2 > 0))

    Hdx = np.real(np.fft.ifft2(-kx * k_dot_M * inv_k2))
    Hdy = np.real(np.fft.ifft2(-ky * k_dot_M * inv_k2))

    # Effective field projection along magnetization unit vector
    H_eff = (H0_vec[0] + Hdx) * mx + (H0_vec[1] + Hdy) * my

    # Increase chi_m so magnetostatic energy competes with elastic strain energy
    chi_m = 0.35

    return (
        -chi_m * dMs_dc[0] * H_eff,
        -chi_m * dMs_dc[1] * H_eff,
        -chi_m * dMs_dc[2] * H_eff,
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="2D CALPHAD-Coupled Phase-Field Simulation of Alnico Spinodal Decomposition"
    )
    parser.add_argument(
        "--tdb", type=Path, default=ROOT_DIR / "mc_fe_v2062.tdb",
        help="Path to input .tdb thermodynamic database file (default: mc_fe_v2062.tdb)"
    )
    parser.add_argument(
        "--grid-size", "-N", type=int, default=128,
        help="Number of grid points along each 2D axis (default: 128)"
    )
    parser.add_argument(
        "--steps", type=int, default=3000,
        help="Total number of simulation time steps (default: 3000)"
    )
    parser.add_argument(
        "--dt", type=float, default=0.002,
        help="Dimensionless time step size (default: 0.002)"
    )
    parser.add_argument(
        "--hx", type=float, default=2.0,
        help="Applied external magnetic field along x-axis (default: 2.0)"
    )
    parser.add_argument(
        "--hy", type=float, default=0.0,
        help="Applied external magnetic field along y-axis (default: 0.0)"
    )
    parser.add_argument(
        "--temp", "-T", type=float, default=1073.15,
        help="Annealing temperature in Kelvin (default: 1073.15)"
    )
    parser.add_argument(
        "--label", type=str, default=None,
        help="Custom output label for saved .npz and .png files"
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Save plots without opening interactive GUI windows"
    )
    return parser.parse_args()


# --- 2. Run Main FFT Simulation Loop ---
def main(args):
    sim_start = time.perf_counter()
    label = args.label or (
        "Zero_Field" if np.hypot(args.hx, args.hy) == 0.0
        else f"Applied_Field_Hx{args.hx}_Hy{args.hy}"
    )
    N, dx, dt = args.grid_size, 1.0, args.dt
    M = [1.0, 1.0, 1.0]
    kappa = [1.5, 1.5, 1.5]
    c0 = [0.15, 0.14, 0.35]             # Nominal [Al, Ni, Co]
    eta = [0.015, -0.005, -0.004]       # Lattice mismatch coefficients [Al, Ni, Co]
    total_steps = args.steps
    H0_vec = (args.hx, args.hy)

    rng = np.random.default_rng(seed=42)
    c_al = c0[0] + 0.01 * rng.standard_normal((N, N))
    c_ni = c0[1] + 0.01 * rng.standard_normal((N, N))
    c_co = c0[2] + 0.01 * rng.standard_normal((N, N))

    k = np.fft.fftfreq(N, d=dx) * 2 * np.pi
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    k4 = k2**2

    # Pre-compute elastic Green's tensor once
    C, G, nx, ny = setup_microelasticity(N, kx, ky, k2)

    for step in range(total_steps):
        mu_chem = get_chemical_potentials(c_al, c_ni, c_co)
        mu_elas = get_elastic_potentials(c_al, c_ni, c_co, c0, eta, C, G, nx, ny)
        mu_mag = get_magnetic_potentials(c_al, c_ni, c_co, kx, ky, k2, H0_vec=H0_vec)

        fields = [c_al, c_ni, c_co]
        for i in range(3):
            mu_tot = mu_chem[i] + mu_elas[i] + mu_mag[i]
            c_hat = np.fft.fft2(fields[i])
            mu_hat = np.fft.fft2(mu_tot)
            c_hat_new = (c_hat - dt * M[i] * k2 * mu_hat) / (1.0 + dt * M[i] * kappa[i] * k4)
            fields[i] = np.clip(np.real(np.fft.ifft2(c_hat_new)), 0.001, 0.999)

        c_al, c_ni, c_co = fields

        if step % 500 == 0:
            print(f"[{label}] Step {step}/{total_steps} | Al: [{c_al.min():.3f}, {c_al.max():.3f}]")

    sim_elapsed = time.perf_counter() - sim_start
    steps_per_sec = total_steps / sim_elapsed
    print(f"[{label}] Simulation completed in {sim_elapsed:.2f} s ({steps_per_sec:.1f} steps/s)")


    # Save snapshot for post-processing & plot
    c_fe = 1.0 - (c_al + c_ni + c_co)
    np.savez(ROOT_DIR / f"results_{label}.npz", c_al=c_al, c_ni=c_ni, c_co=c_co, c_fe=c_fe)

    plt.figure(figsize=(6, 5))
    plt.imshow(c_fe + c_co, cmap="viridis", origin="lower")
    plt.colorbar(label="Fe + Co Mole Fraction (α phase)")
    plt.title(f"Alnico Microstructure ({label})")
    plt.tight_layout()
    plt.savefig(ROOT_DIR / f"microstructure_{label}.png", dpi=200)

    if not args.no_show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    total_start = time.perf_counter()
    cli_args= parse_args()
    # Update global TDB_PATH and temperature from CLI arguments before building surrogate
    TDB_PATH = cli_args.tdb
    powers, coeffs, T = build_or_load_surrogate(TDB_PATH, SURROGATE_PATH, T=cli_args.temp)
    norm_coeffs = coeffs / (8.3145 * T)
    main(cli_args)

    total_elapsed = time.perf_counter()-total_start
    print(f"Total script wall-clock runtime: {total_elapsed:.2f} s")