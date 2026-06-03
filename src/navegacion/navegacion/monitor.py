"""
Monitor: compara EKF vs ground truth en terminal y grafica al cerrar (Ctrl+C).

Suscribe a:
  /ekf_odom       → pose del EKF
  /ground_truth   → pose real

Uso:
  ros2 run navegacion monitor
"""

import rclpy
import numpy as np
import matplotlib.pyplot as plt
from rclpy.node import Node
from nav_msgs.msg import Odometry


class Monitor(Node):

    def __init__(self):
        super().__init__('monitor')

        self.create_subscription(Odometry, '/ekf_odom', self.ekf_cb, 10)
        self.create_subscription(Odometry, '/ground_truth', self.gt_cb, 10)

        self.gt_pos = None  # última posición real conocida

        # Listas para graficar al final
        self.ekf_xs, self.ekf_ys = [], []
        self.gt_xs, self.gt_ys = [], []
        self.errors = []
        self.p_diags = []

        self.get_logger().info('Monitor escuchando /ekf_odom y /ground_truth')

    def gt_cb(self, msg: Odometry):
        self.gt_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y
        ])
        self.gt_xs.append(self.gt_pos[0])
        self.gt_ys.append(self.gt_pos[1])

    def ekf_cb(self, msg: Odometry):
        ekf_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y
        ])

        self.ekf_xs.append(ekf_pos[0])
        self.ekf_ys.append(ekf_pos[1])

        # Covarianza
        cov = msg.pose.covariance
        p_diag = [cov[0], cov[7], cov[35]]
        self.p_diags.append(p_diag)

        # ↓ SACAMOS LA IMPRESIÓN AFUERA DEL IF PARA QUE SIEMPRE VEAS INFO
        self.get_logger().info(
            f'EKF ({ekf_pos[0]:6.2f}, {ekf_pos[1]:6.2f}) | '
            f'P_diag=({p_diag[0]:.4f}, {p_diag[1]:.4f}, {p_diag[2]:.4f})'
        )

        # El error solo se calcula si eventualmente llega el ground truth
        if self.gt_pos is not None:
            err = np.linalg.norm(ekf_pos - self.gt_pos)
            self.errors.append(err)
            

    def plot(self):
        if not self.ekf_xs:
            self.get_logger().warn('Sin datos para graficar')
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Trayectoria
        ax = axes[0, 0]
        if self.gt_xs:
            ax.plot(self.gt_xs, self.gt_ys, 'g-', lw=2, label='Ground Truth')
        ax.plot(self.ekf_xs, self.ekf_ys, 'b-', lw=1.5, label='EKF')
        ax.set_aspect('equal')
        ax.grid(True)
        ax.legend()
        ax.set_title('Trayectoria')

        # Error
        ax = axes[0, 1]
        if self.errors:
            ax.plot(self.errors, 'r-')
            ax.set_title(f'Error (final={self.errors[-1]:.3f}m)')
            ax.set_ylabel('Error [m]')
            ax.grid(True)

        # P diagonal
        if self.p_diags:
            p = np.array(self.p_diags)
            ax = axes[1, 0]
            ax.plot(p[:, 0], label='σ²(x)')
            ax.plot(p[:, 1], label='σ²(y)')
            ax.set_title('Covarianza P (posición)')
            ax.legend()
            ax.grid(True)

            ax = axes[1, 1]
            ax.plot(p[:, 2], label='σ²(θ)', color='purple')
            ax.set_title('Covarianza P (heading)')
            ax.legend()
            ax.grid(True)

        plt.tight_layout()
        plt.savefig('monitor_output.png', dpi=100)
        plt.show()


def main(args=None):
    rclpy.init(args=args)
    node = Monitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('Generando gráficos...')
        node.plot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()