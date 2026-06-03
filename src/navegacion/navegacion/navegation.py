import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
# from tests_trayectorias import *

def skew_symmetric(v):
    """Matriz antisimétrica para un vector v = [vx, vy, vz]"""
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

class Navegation():
    def __init__(self):
        self.t_old = 0.0
        
        self.q_old = np.array([1.0, 0.0, 0.0, 0.0]) 
        self.v_old = np.array([0.0, 0.0, 0.0])
        self.p_old = np.array([0.0, 0.0, 0.0])

        self.trayectoria = []

    def quaternion_multiply(self, q1, q2):
        """Multiplicación de cuaterniones q1 * q2"""
        n = q1[0]
        e = q1[1:]
        ex = skew_symmetric(e)

        L = np.block([
            [n, -e.reshape(1,3)],
            [e.reshape(3,1), ex + n * np.eye(3)]
        ])
        return (L @ q2).flatten() # Asi se obtiene un vector y se puede usar directamente
    
    def quat_norm(self, q):
        """Normaliza el cuaternión"""
        return q / np.linalg.norm(q) 

    def update_rot(self, w_new, T):
        """Cálculo del cuaternión incremental delta_q"""
        phi = T * np.array(w_new)
        norm_phi = np.linalg.norm(phi)
        
        if norm_phi < 1e-9: 
            return np.array([1.0, 0.0, 0.0, 0.0])

        real_part = np.cos(norm_phi / 2)
        img_part = (phi / norm_phi) * np.sin(norm_phi / 2)
        return np.array([real_part, img_part[0], img_part[1], img_part[2]])
    
    def apply_quaternion_rotation(self, q, v):
        """Rota un vector v usando el cuaternión q: v' = q * v * q_conjugate"""

        q_conjugate = np.array([q[0], -q[1], -q[2], -q[3]])
        v_quat = np.hstack([0, v]) 

        rotated_v_quat = self.quaternion_multiply(q, self.quaternion_multiply(v_quat, q_conjugate))
        return rotated_v_quat[1:]

    def navegation(self, w_new, f_new, t_new):
        """Actualiza la posición, velocidad y orientación del sistema basado en las nuevas mediciones"""
        T = abs(t_new - self.t_old)
        if T <= 0: return

        # Actualiza rotación
        delta_q = self.update_rot(w_new, T)
        q_updated = self.quaternion_multiply(self.q_old, delta_q)
        q_updated = self.quat_norm(q_updated) 

        f_inercial = self.apply_quaternion_rotation(q_updated, f_new)

        # datos ya contemplan gravedad
        v_updated = self.v_old + (f_inercial) * T

        p_updated = self.p_old + self.v_old * T

        self.save(p_updated, v_updated, q_updated, t_new)
        
    def save(self, p, v, r, t):
        self.trayectoria.append(p)
        self.p_old = p
        self.v_old = v
        self.q_old = r
        self.t_old = t

    def plot_trayectoria(self):
        trac = np.array(self.trayectoria)
        plt.figure(figsize=(8, 6))
        plt.plot(trac[:, 0], trac[:, 1], label='Trayectoria Estimada')
        plt.axis('equal') # Crucial para ver círculos y rectas reales
        plt.grid(True)
        plt.xlabel('X [m]')
        plt.ylabel('Y [m]')
        plt.title('Navegación Inercial 2D')
        plt.legend()
        plt.show()

    def read_csv(self, filename):
        """Lee un archivo CSV con columnas: t, ax, ay, az, wx, wy, wz"""
        data = np.genfromtxt(filename, delimiter=',', skip_header=1)
        for row in data:
            t_new = row[0]
            f_new = row[1:4] 
            w_new = row[4:7] 
            self.navegation(w_new, f_new, t_new)

def navegation_from_csv(filepath):
    df = pd.read_csv(filepath, header=None)

    t = df[0] + df[1] / 1e9
    t = t - t.iloc[0]

    w = df[[16, 17, 18]].values   # rad/s
    f = df[[28, 29, 30]].values   # m/s² 

    nav = Navegation()
    for i in range(1, len(df)):
        nav.navegation(w[i], f[i], t.iloc[i])

    nav.plot_trayectoria()
    return nav



def main():
    # Hacemos pruebas con trayectorias conocidas para testear que el codigo está bien implementado.
    # test_linea_recta(v=2.0, duration=15.0, dt=0.1)
    # test_circulo(R=5.0, omega=0.5, n_vueltas=2, dt=0.01)
    # test_infinito(A=5.0, omega=0.3, n_ciclos=2, dt=0.005)

    # Usamos el csv con los datos de la imu para ver la trayectoria.
    navegation_from_csv('/home/draxfluss/Desktop/Robotica Avanzada/Repositorio/datos_imu.csv')


if __name__ == '__main__':
    main()
