import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

l = 150.0  # lambda mean free path
Slab_width = 1000  # width of slab
photon_num = 40  # number of photons



def simulate_photon_path(l, slab_width):
    x, y = [0.0], [0.0]  # Start at the left boundary

    while 0 <= x[-1] < slab_width:
        # 1. Sample physical step size from an exponential distribution
        u1 = np.random.rand()
        d = -l * np.log(1.0 - u1)

        # 2. Sample isotropic scattering direction (uniform in cos(\theta))
        u2 = np.random.rand()
        cos_theta = 2.0 * u2 - 1.0
        sin_theta = np.sin(np.arccos(cos_theta))

        # 3. Calculate new coordinates
        new_x = x[-1] + d * cos_theta
        new_y = y[-1] + d * sin_theta

        x.append(new_x)
        y.append(new_y)

    # Determine result
    transmitted = x[-1] >= slab_width
    return np.array(x), np.array(y), transmitted


def main():
    # --- Command Line Argument Parsing ---
    parser = argparse.ArgumentParser(
        description="Monte Carlo Radiative Transfer Simulation: Photon random travel through an electron slab."
    )
    parser.add_argument(
        "-l", "--mfp",
        type=float,
        default=150.0,
        help="Mean free path of the photon in meters (default: 150.0)"
    )
    parser.add_argument(
        "-w", "--width",
        type=float,
        default=1000.0,
        help="Slab thickness width in meters (default: 1000.0)"
    )
    parser.add_argument(
        "-n", "--num-photons",
        type=int,
        default=40,
        help="Number of photons to simulate and animate sequentially (default: 40)"
    )
    parser.add_argument(
        "-s", "--seed",
        type=int,
        default=50,
        help="Random seed for reproducibility (default: 52)"
    )
    parser.add_argument(
        "-i", "--interval",
        type=int,
        default=100,
        help="Animation step refresh interval delay in milliseconds (default: 100)"
    )

    args = parser.parse_args()

    # Apply configuration parameters from arguments
    np.random.seed(args.seed)
    mean_free_path = args.mfp
    slab_width = args.width
    num_photons = args.num_photons

    print(f"Starting simulation parameters:")
    print(f"  - Mean Free Path: {mean_free_path} m")
    print(f"  - Slab Width:     {slab_width} m")
    print(f"  - Total Photons:  {num_photons}")


# Pre-generate paths for the animation
    photon_paths = [simulate_photon_path(l, Slab_width) for _ in range(photon_num)]

# --- Set up the Plot & Animation Background ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(-100, Slab_width + 100)

# Dynamically calculate Y limits based on the maximum drift of all photons
    all_y = np.concatenate([path[1] for path in photon_paths])
    y_max = max(abs(all_y.min()), abs(all_y.max())) * 1.1
    ax.set_ylim(-y_max, y_max)

# Visual boundaries for the slab
    ax.axvspan(0, Slab_width, color='lightblue', alpha=0.2, label='Electron Slab')
    ax.axvline(0, color='gray', linestyle='--', linewidth=1.5)
    ax.axvline(Slab_width, color='gray', linestyle='--', linewidth=1.5)

    ax.set_title("Monte Carlo Radiative Transfer: Photon Travel", fontsize=14)
    ax.set_xlabel("Slab Width ($X$) [meters]", fontsize=12)
    ax.set_ylabel("Drift ($Y$) [meters]", fontsize=12)

# Artistic elements to animate
    lines = []
    markers = []
    for _, _, transmitted in photon_paths:
        color = 'crimson' if not transmitted else 'forestgreen'
        line, = ax.plot([], [], color=color, alpha=0.7, linewidth=1.5)
        marker, = ax.plot([], [], color=color, marker='o', markersize=6)
        lines.append(line)
        markers.append(marker)

# Add a text box to track metrics
    status_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=10,
                      bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

# Flatten out the total number of frames needed to animate all steps sequentially
    frames_map = []
    for p_idx, (x, _, _) in enumerate(photon_paths):
        for step in range(len(x)):
            frames_map.append((p_idx, step))


    def update(frame):
        photon_idx, step_idx = frames_map[frame]

    # Update all photons up to the current active one
        for idx in range(photon_idx + 1):
            x, y, transmitted = photon_paths[idx]

            if idx == photon_idx:
            # Current photon is actively step-walking
                lines[idx].set_data(x[:step_idx + 1], y[:step_idx + 1])
                markers[idx].set_data([x[step_idx]], [y[step_idx]])

                result = "Simulating..."
                if step_idx == len(x) - 1:
                    result = "TRANSMITTED!" if transmitted else "REFLECTED! ↩️"

                status_text.set_text(
                    f"Photon: {idx + 1}/{photon_num}\n"
                    f"Current Step: {step_idx}\n"
                    f"Position: X={x[step_idx]:.1f}m, Y={y[step_idx]:.1f}m\n"
                    f"Status: {result}"
                )
            else:

                lines[idx].set_data(x, y)
                markers[idx].set_data([x[-1]], [y[-1]])

        return lines + markers + [status_text]


# Run the animation
    ani = animation.FuncAnimation(
        fig, update, frames=len(frames_map), interval=100, blit=True, repeat=False
    )

    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()

if __name__ == "__main__":
    main()