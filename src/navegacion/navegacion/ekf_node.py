"""
Nodo EKF para ROS2.

Suscribe a:
  /odom            (nav_msgs/Odometry)    → v, omega para PREDICT
  /ground_truth    (nav_msgs/Odometry)    → x, y para UPDATE

Publica:
  /ekf_path        (nav_msgs/Path)        → trayectoria estimada (para RViz)
  /ekf_odom        (nav_msgs/Odometry)    → pose actual + covarianza
"""

import rclpy
import numpy as np
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from navegacion.ekf import EKF


class EKFNode(Node):

    def __init__(self):
        super().__init__('ekf_node')

        # ── Covarianzas ──
        # V: ruido de la odometría (predict). ¿Cuánto error tiene /odom?
        # W: ruido de la corrección (update). ¿Cuánto error tiene el "GPS"?
        sigma_d = 0.02       # error en distancia por paso (m)
        sigma_theta = 0.005  # error en ángulo por paso (rad)
        sigma_gps = 0.5      # error de la corrección (m)

        V = np.diag([sigma_d**2, sigma_theta**2])
        W = np.diag([sigma_gps**2, sigma_gps**2])

        self.ekf = EKF(V, W)
        self.t_old = None

        # Subscribers

        # PREDICT: odometría del robot (v, omega de ruedas)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # UPDATE: pose real de la simulación (actúa como GPS)
        self.create_subscription(Odometry, '/ground_truth', self.correction_callback, 10)

        # Publishers
        self.path_pub = self.create_publisher(Path, '/ekf_path', 10)
        self.odom_pub = self.create_publisher(Odometry, '/ekf_odom', 10)

        self.path_msg = Path()
        self.path_msg.header.frame_id = 'odom'

        self.get_logger().info('EKF Node iniciado')
        self.get_logger().info('  Predict  ← /odom')
        self.get_logger().info('  Update   ← /ground_truth')
        self.get_logger().info('  Publica  → /ekf_path, /ekf_odom')


    def odom_callback(self, msg: Odometry): # Llega un mensaje de odometría, hacemos PREDICT
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.t_old is None:
            self.t_old = t
            return

        dt = t - self.t_old
        if dt <= 0:
            return
        self.t_old = t

        v = msg.twist.twist.linear.x
        omega = msg.twist.twist.angular.z

        self.ekf.predict(v, omega, dt) # Hacemos el paso de predicción del EKF con la odometría
        self._publish(msg.header.stamp)

    def correction_callback(self, msg: Odometry): # Llega un mensaje de "GPS", hacemos UPDATE
        z = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y
        ])
        
        self.ekf.update(z)

        # Log para debug
        P_diag = np.diag(self.ekf.P)
        self.get_logger().info(
            f'Update | pos=({self.ekf.x[0]:.2f}, {self.ekf.x[1]:.2f}) '
            f'| P_diag=[{P_diag[0]:.4f}, {P_diag[1]:.4f}, {P_diag[2]:.4f}]'
        )

    def _publish(self, stamp):
        x = self.ekf.state

        # Odometry
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = float(x[0])
        odom.pose.pose.position.y = float(x[1])
        odom.pose.pose.orientation.z = float(np.sin(x[2] / 2))
        odom.pose.pose.orientation.w = float(np.cos(x[2] / 2))

        # Meter la covarianza en el mensaje (para RViz y monitor)
        P = self.ekf.P
        # pose.covariance es array de 36 (6×6), llenamos la parte 2D
        cov = [0.0] * 36
        cov[0] = P[0, 0]   # var(x)
        cov[1] = P[0, 1]   # cov(x,y)
        cov[6] = P[1, 0]   # cov(y,x)
        cov[7] = P[1, 1]   # var(y)
        cov[35] = P[2, 2]  # var(θ)
        odom.pose.covariance = cov
        self.odom_pub.publish(odom)

        # Path
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = 'odom'
        pose.pose = odom.pose.pose
        self.path_msg.header.stamp = stamp
        self.path_msg.poses.append(pose)
        self.path_pub.publish(self.path_msg)


def main(args=None):
    rclpy.init(args=args)
    node = EKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()