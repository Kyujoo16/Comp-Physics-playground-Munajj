# 2D CALPHAD-Coupled Phase-Field Simulation of Alnico Spinodal Decomposition

A 2D multicomponent Cahn–Hilliard phase-field simulation modeling spinodal decomposition and magnetic annealing in Fe–Al–Ni–Co (Alnico) alloys. The solver couples CALPHAD thermodynamics (`pycalphad`), Khachaturyan spectral microelasticity, and Fourier-space magnetostatics.

## Features
- **CALPHAD Polynomial Surrogate:** Samples the `BCC_A2` Gibbs free energy surface from `mc_fe_v2062.tdb` and caches a degree-4 Ridge regression surrogate (`alnico_thermo_surrogate.npz`) for fast vectorized evaluation.
- **Spectral Microelasticity:** Solves mechanical equilibrium in Fourier space using a 2D cubic elastic Green's tensor (C₁₁, C₁₂, C₄₄) to capture coherent lattice misfit alignment along \(\langle 100 \rangle\).
- **Spectral Magnetostatics:** Computes long-range demagnetization fields \(\mathbf{H}_d(\mathbf{r})\) via FFT projection to model shape anisotropy under an applied magnetic field \(\mathbf{H}_0\).
- **Semi-Implicit Time Integration:** Uses a Fourier spectral backward-Euler scheme to stably evolve coupled concentration fields (\(c_{\text{Al}}, c_{\text{Ni}}, c_{\text{Co}}\)).

## Requirements & Dependencies

### Third-Party Packages
- `numpy` — Vectorized array operations and 2D Fast Fourier Transforms (`fft2`/`ifft2`)
- `matplotlib` — Microstructure visualization and snapshot export
- `pycalphad` — CALPHAD thermodynamic database parsing and Gibbs energy sampling
- `scikit-learn` (`sklearn.preprocessing.PolynomialFeatures`, `sklearn.linear_model.Ridge`) — Degree-4 polynomial basis generation and L₂-regularized surrogate fitting

### Python Standard Library Modules
- `argparse` — Command-line interface configuration
- `pathlib` (`Path`) — Cross-platform file path handling
- `re` — Regular expression filtering of `.tdb` phase and parameter definitions
- `time` — Simulation step rate and wall-clock runtime benchmarking

### Installation
Install the third-party dependencies via `pip`:
```bash
pip install numpy matplotlib pycalphad scikit-learn
```

## Repository Structure
```text
Final_project/
├── main.py                  # Main phase-field simulation script
├── post_process.py          # Structure factor S(k) and domain elongation analysis
├── mc_fe_v2062.tdb          # MatCalc thermodynamic database
└── README.md                # Project documentation
```

## Usage

### 1. Run with Default Parameters (Applied Field $H_x = 2.0$, $T = 1073.15\text{ K}$)
```bash
python main.py
```

### 2. Run Zero-Field Annealing Comparison
```bash
python main.py --hx 0.0 --hy 0.0 --label Zero_Field --no-show
```

### 3. Custom Grid, Steps, and Temperature
```bash
python main.py --grid-size 256 --steps 5000 --dt 0.002 --temp 1073.15 --hx 2.0 --hy 0.0
```

## Post-Processing & Structure Factor Analysis

After running both the **Zero Field** and **Applied Field** simulations, use `post_process.py` to compute the 2D structure factor $S(\mathbf{k}) = |\hat{c}(\mathbf{k})|^2$, measure precipitate elongation (aspect ratio), and generate the 4-panel comparison figure.

### Prerequisites
Ensure both simulation snapshot files exist in the project directory before running post-processing:
- `results_Zero_Field.npz` (generated via `--hx 0.0 --hy 0.0`)
- `results_Applied_Field_Hx2.0_Hy0.0.npz` (generated via `--hx 2.0 --hy 0.0`)

### Run Post-Processing
```bash
python post_process.py
```

### Command-Line Arguments

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--tdb` | Path to input `.tdb` thermodynamic database | `mc_fe_v2062.tdb` |
| `-N`, `--grid-size` | Number of grid points along each 2D axis | `128` |
| `--steps` | Total number of simulation time steps | `3000` |
| `--dt` | Dimensionless time step size | `0.002` |
| `--hx` | Applied external magnetic field along x-axis | `2.0` |
| `--hy` | Applied external magnetic field along y-axis | `0.0` |
| `-T`, `--temp` | Annealing temperature in Kelvin | `1073.15` |
| `--label` | Custom label for output `.npz` and `.png` files | Auto-generated |
| `--no-show` | Save plots without opening interactive GUI windows | `False` |

## Outputs
Each simulation run saves:
- `alnico_thermo_surrogate.npz` — Cached polynomial coefficients and powers from `pycalphad`.
- `results_<label>.npz` — Final 2D composition arrays (`c_al`, `c_ni`, `c_co`, `c_fe`) for post-processing.
- `microstructure_<label>.png` — Visualization of the ferromagnetic $\alpha_1$ ($\text{Fe} + \text{Co}$) phase morphology.