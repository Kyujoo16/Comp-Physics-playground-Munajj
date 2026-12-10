import argparse
import numpy as np
import matplotlib.pyplot as plt

G = 1.0
M = 10.0
L = 2.0


def rod_orbit_ode(t, state):
  x, y, vx, vy = state
  r2 = x**2 + y**2
  denom = r2 * np.sqrt(r2 + 0.25 * L**2)
  ax = -G * M * x / denom
  ay = -G * M * y / denom
  return np.array([vx, vy, ax, ay])


# Time grid setup
dt = 0.01
t = np.arange(0.0, 10.0 + dt, dt)
states = np.zeros((len(t), 4))
states[0] = [1.0, 0.0, 0.0, 1.0]

# Explicit 4th-order Runge-Kutta loop
def rk4_integrate(t, state0, G, M, L):
    states = np.zeros((len(t), 4))
    states[0] = state0
    for i in range(len(t) - 1):
        ti = t[i]
        yi = states[i]

        k1 = rod_orbit_ode(ti, yi)
        k2 = rod_orbit_ode(ti + 0.5 * dt, yi + 0.5 * dt * k1)
        k3 = rod_orbit_ode(ti + 0.5 * dt, yi + 0.5 * dt * k2)
        k4 = rod_orbit_ode(ti + dt, yi + dt * k3)

        states[i + 1] = yi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    return states


def parse_args():
  parser = argparse.ArgumentParser(
      description="Simulate a ball-bearing orbiting a finite rod using RK4."
  )
  parser.add_argument(
      "--G", type=float, default=1.0, help="Gravitational constant (default: 1.0)"
  )
  parser.add_argument(
      "--M", type=float, default=10.0, help="Mass of the rod (default: 10.0)"
  )
  parser.add_argument(
      "--L", type=float, default=2.0, help="Length of the rod (default: 2.0)"
  )
  parser.add_argument(
      "--x0", type=float, default=1.0, help="Initial x position (default: 1.0)"
  )
  parser.add_argument(
      "--y0", type=float, default=0.0, help="Initial y position (default: 0.0)"
  )
  parser.add_argument(
      "--vx0", type=float, default=0.0, help="Initial x velocity (default: 0.0)"
  )
  parser.add_argument(
      "--vy0", type=float, default=1.0, help="Initial y velocity (default: 1.0)"
  )
  parser.add_argument(
      "--t-max", type=float, default=10.0, help="Total simulation time (default: 10.0)"
  )
  parser.add_argument(
      "--dt", type=float, default=0.01, help="RK4 time step size (default: 0.01)"
  )
  parser.add_argument(
      "--save",
      type=str,
      default=None,
      help="Optional file path to save the plot (e.g., orbit.png)",
  )
  return parser.parse_args()


def main():
  args = parse_args()

  t = np.arange(0.0, args.t_max + args.dt, args.dt)
  state0 = [args.x0, args.y0, args.vx0, args.vy0]
  states = rk4_integrate(t, state0, args.G, args.M, args.L)

  x, y = states[:, 0], states[:, 1]

  plt.figure(figsize=(6, 6))
  plt.plot(x, y, label=f"RK4 Orbit (dt={args.dt})")
  plt.scatter([0], [0], marker="o", label="Rod midpoint")
  plt.scatter([x[0]], [y[0]], marker="s", label="Start")
  plt.scatter([x[-1]], [y[-1]], marker="^", label="End")
  plt.xlabel("x")
  plt.ylabel("y")
  plt.title(f"Precessing Orbit (G={args.G}, M={args.M}, L={args.L})")
  plt.axis("equal")
  plt.grid(True)
  plt.legend()
  plt.show()


if __name__ == "__main__":
  main()