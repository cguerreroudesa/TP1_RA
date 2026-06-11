from geometry_msgs import msg
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import Quaternion
import time
import numpy as np

import math
from typing import Optional
from rclpy.node import Node

from sensor_msgs.msg import JointState
from irobot_create_msgs.msg import WheelTicks
from geometry_msgs.msg import TransformStamped, Quaternion, PoseStamped, Twist
from tf2_ros import TransformBroadcaster


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
        

class ControlNode(Node):

    def __init__(self):
        super().__init__('control_node')
        self.goal_position = None
        self.goal_orientation = None
        self.range_orientation = 15*np.pi/180 #15 grados de tolerancia para la orientación
        self.range_distance = 0.15

        self.pub_giro = self.create_publisher(Twist, '/tb4_0/cmd_vel', 10)

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub_goal_pose = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_pose_callback,
            qos_profile=qos_profile)


        self.sub_tb_pose = self.create_subscription(
            Odometry,
            '/tb4_0/odom',
            self.turtlebot_pose_callback,
            qos_profile=qos_profile)



    def goal_pose_callback(self, msg: PoseStamped):
        self.get_logger().info(f"Goal llegó: {msg.pose.position.x} - {msg.pose.position.y}")
        if self.goal_position is None:
            self.goal_position = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
            self.goal_orientation = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]

    def turtlebot_pose_callback(self, msg: Odometry):
        if self.goal_position is None:
            return
        self.turtlebot_position = [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z]
        self.turtlebot_orientation = [msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w]

        self._logger.info(f"tb callback: {self.turtlebot_position} - {self.turtlebot_orientation}")
        
        (roll, pitch, yaw) = self.quat_to_euler(self.turtlebot_orientation)
        #yaw += np.pi

        dif_distance = math.sqrt((self.goal_position[0] - self.turtlebot_position[0])**2 + (self.goal_position[1] - self.turtlebot_position[1])**2)
        dif_orientation = math.atan2(self.goal_position[1] - self.turtlebot_position[1], self.goal_position[0] - self.turtlebot_position[0]) # - yaw

        dif_orientation = normalize_angle(dif_orientation - yaw)


        # como hay error en odom, hay que verificar que si se desvía de yaw (error yaw), que se detenga y gire a objetivo
        # ver error al normalizar ángulos - 
        if dif_orientation > self.range_orientation:
            self._logger.info(f"dif orientation: {dif_orientation} - range: {self.range_orientation}")
            self.girar()
            return


        if dif_distance > self.range_distance:
            self.avanzar()
            return

    def quat_to_euler(self, q):
        """Convierte cuaternión a ángulos de Euler [roll, pitch, yaw] en radianes.
        Esto es muy útil cuando uno quiere mostrar la orientación. Es fácil de ver en términos
        de varaiciṕon de pitch, roll y yaw. Sin embargo, para la navegación inercial, es mejor trabajar con cuaterniones directamente, 
        porque no hay singularidades ni ambigüedades, y porque numéricamente es más conveniente al poder normalizar"""

        w, x, y, z = q
        roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
        yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        return np.array([roll, pitch, yaw])

    def girar(self):
        #rotation_speed = 0.25*np.pi/180
        self.publish_giro()


    def avanzar(self):
        self.publish_avanzar()

    def publish_avanzar(self):
        # Crear mensaje Odometry
        msg = Twist()

        msg.linear.x = 0.2
        msg.linear.y = 0.0
        msg.linear.z = 0.0
        
        msg.angular.x = 0.0
        msg.angular.y = 0.0
        msg.angular.z = 0.0

        self.pub_giro.publish(msg)
        self._logger.info(f"Publicando avance: {msg.linear.x} m/s")

    def publish_giro(self):
        # Crear mensaje Odometry
        msg = Twist()

        msg.linear.x = 0.0
        msg.linear.y = 0.0
        msg.linear.z = 0.0

        msg.angular.x = 0.0
        msg.angular.y = 0.0
        msg.angular.z = 0.05*180/np.pi # 0.1 rad/s de giro

        self.pub_giro.publish(msg)
        self._logger.info(f"Publicando giro: {msg.angular.z} rad/s")

def main(args=None):
    rclpy.init(args=args)
    node = ControlNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
