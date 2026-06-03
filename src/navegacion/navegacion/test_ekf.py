"""
Test del EKF: círculo con dead reckoning + GPS simulado.

Genera tres trayectorias para comparar:
  - Verde:   verdadera (el robot realmente fue por acá)
  - Roja:    dead reckoning (solo IMU, sin corrección → se pierde)
  - Azul:    EKF (IMU + GPS → se mantiene cerca de la verdadera)
  - Naranja: mediciones GPS (puntos ruidosos)
  - Elipses: incerteza del EKF (más grandes = más perdido)
"""

import numpy as np
import matplotlib.pyplot as plt
from ekf import EKF


def plot_ellipse(ax, center, P, n_std=2, n_points=50, **kwargs):
    """Dibuja elipse de incerteza n_std·σ (como Fig 6.4 del libro)"""
    eigvals, eigvecs = np.linalg.eigh(P)
    angle = np.arctan2(eigvecs[1, 0], eigvecs[0, 0])

    t = np.linspace(0, 2 * np.pi, n_points)
    a = n_std * np.sqrt(max(eigvals[0], 0))
    b = n_std * np.sqrt(max(eigvals[1], 0))

    ellipse = np.array([a * np.cos(t), b * np.sin(t)])
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
    ellipse = R @ ellipse

    ax.plot(center[0] + ellipse[0], center[1] + ellipse[1], **kwargs)


def test_ekf_circulo():
    # ── Parámetros de la trayectoria ──
    R_circle = 5.0     # radio del círculo (m)
    omega = 0.3        # velocidad angular (rad/s)
    v = R_circle * omega  # velocidad lineal (m/s)
    dt = 0.05          # paso de tiempo (s)
    duration = 2 * 2 * np.pi / omega  # 2 vueltas completas
    N = int(duration / dt)

    # ── Parámetros de ruido ──
    # Estos valores los ajustás según tu sensor real
    sigma_d = 0.02         # error en distancia por paso (m)
    sigma_theta = 0.005    # error en ángulo por paso (rad) ~0.3°
    sigma_gps = 0.5        # error del GPS (m)

    V = np.diag([sigma_d**2, sigma_theta**2])   # 2×2 ruido odometría
    W = np.diag([sigma_gps**2, sigma_gps**2])   # 2×2 ruido GPS

    GPS_RATE = 10  # el GPS llega cada 10 pasos de IMU

    # ── Inicializar ──
    ekf = EKF(V, W)
    dr_x = np.zeros(3)  # dead reckoning (sin corrección, para comparar)

    true_traj = []
    dr_traj = []
    gps_measurements = []

    # ── Simular ──
    for i in range(N):
        t = i * dt

        # Posición verdadera (la que realmente recorre el robot)
        px_true = R_circle * np.sin(omega * t)
        py_true = R_circle * (1 - np.cos(omega * t))
        true_traj.append([px_true, py_true])

        # Odometría ruidosa (lo que mediría el IMU)
        d_noisy = v * dt + np.random.normal(0, sigma_d)
        dtheta_noisy = omega * dt + np.random.normal(0, sigma_theta)

        # --- EKF predict ---
        ekf.predict(v=d_noisy / dt, omega=dtheta_noisy / dt, dt=dt)

        # --- Dead reckoning (misma odometría, sin corrección) ---
        theta_dr = dr_x[2]
        dr_x = dr_x + np.array([
            d_noisy * np.cos(theta_dr + dtheta_noisy),
            d_noisy * np.sin(theta_dr + dtheta_noisy),
            dtheta_noisy
        ])
        dr_traj.append(dr_x[:2].copy())

        # --- GPS update (a menor frecuencia) ---
        if i % GPS_RATE == 0 and i > 0:
            z = np.array([px_true, py_true]) + np.random.normal(0, sigma_gps, 2)
            ekf.update(z)
            gps_measurements.append(z)

    # ── Extraer resultados ──
    true_traj = np.array(true_traj)
    dr_traj = np.array(dr_traj)
    ekf_traj = np.array([h['x'][:2] for h in ekf.history])
    gps_meas = np.array(gps_measurements)

    # ── Error ──
    n = min(len(true_traj), len(ekf_traj))
    err_ekf = np.sqrt(np.sum((true_traj[:n] - ekf_traj[:n])**2, axis=1))
    err_dr = np.sqrt(np.sum((true_traj[:n] - dr_traj[:n])**2, axis=1))

    # ── Plot ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    ax.plot(true_traj[:, 0], true_traj[:, 1], 'g-', lw=2, label='Verdadera')
    ax.plot(dr_traj[:, 0], dr_traj[:, 1], 'r--', lw=1, alpha=0.7, label='Dead Reckoning')
    ax.plot(ekf_traj[:, 0], ekf_traj[:, 1], 'b-', lw=1.5, label='EKF')
    ax.scatter(gps_meas[:, 0], gps_meas[:, 1],
               c='orange', s=15, zorder=5, label='GPS', alpha=0.6)

    # Elipses de incerteza cada ciertos pasos
    for j in range(0, len(ekf.history), GPS_RATE * 3):
        h = ekf.history[j]
        P_xy = h['P'][:2, :2]
        plot_ellipse(ax, h['x'][:2], P_xy,
                     n_std=2, color='green', alpha=0.4, linewidth=0.8)

    ax.set_aspect('equal')
    ax.grid(True)
    ax.legend(loc='upper left')
    ax.set_title('Trayectorias')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')

    # Error temporal
    ax2 = axes[1]
    ax2.plot(err_dr, 'r-', alpha=0.7, label='Error Dead Reckoning')
    ax2.plot(err_ekf, 'b-', label='Error EKF')
    ax2.set_title('Error de posición')
    ax2.set_xlabel('Paso')
    ax2.set_ylabel('Error [m]')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('ekf_test.png', dpi=120)
    plt.show()

    print(f"Dead Reckoning — error final: {err_dr[-1]:.2f} m")
    print(f"EKF            — error final: {err_ekf[-1]:.2f} m")


if __name__ == '__main__':
    np.random.seed(42)  # reproducible
    test_ekf_circulo()