from geometry_msgs import msg
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import Quaternion
import math
from tf_transformations import quaternion_from_euler
import time
import numpy as np

#!/usr/bin/env python3

import math
from typing import Optional

from sensor_msgs.msg import JointState
from irobot_create_msgs.msg import WheelTicks
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped, Quaternion
from tf2_ros import TransformBroadcaster

def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
        

class DifferentialOdometryNode(Node):

    def __init__(self):
        super().__init__('differential_odometry')

        self.R = 0.036
        self.L = 0.342
        self.P = 508.8 #ppr

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.vx = 0.0
        self.wyaw = 0.0

        # self.goal = #una coordenada

        self.first_reading = True
        self.last_left_ticks = 0
        self.last_right_ticks = 0
        self.last_time = self.get_clock().now()

        self.current_time = 0.0

        self.odom_frame = 'odom'

        
        self.pub_odom = self.create_publisher(Odometry, '/tb4_3/odom', 10)


        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.sub_joint_states = self.create_subscription(
            WheelTicks,
            '/tb4_3/wheel_ticks',
            self.on_ticks,
            qos_profile=qos_profile)

    def run_callback_(self, msg):
        self.get_logger().info( f'Ticks -> Izquierdo: {msg.ticks_left} | Derecho: {msg.ticks_right}' )

    def on_ticks(self, msg):
        self.get_logger().info("¡Acaban de llegar ticks de las ruedas!")
        
        left_ticks = msg.ticks_left
        right_ticks = msg.ticks_right
        self.current_time = rclpy.time.Time.from_msg(msg.header.stamp)

        if self.first_reading:
            self.first_reading = False
            self.last_left_ticks = left_ticks
            self.last_right_ticks = right_ticks
            self.last_time = self.current_time
            return
        
        dt = (self.current_time - self.last_time).nanoseconds / 1e9
        if dt <= 0.0:
            self.get_logger().warn("dt <= 0, ignoro muestra", throttle_duration_sec=2.0)
            return

        delta_left_ticks = left_ticks - self.last_left_ticks
        delta_right_ticks = right_ticks - self.last_right_ticks

        # Guardar estado anterior
        self.last_left_ticks = left_ticks
        self.last_right_ticks = right_ticks
        self.last_time = self.current_time
        
        # El desplazamiento de cada rueda
        delta_Q_left = delta_left_ticks * 2 * np.pi / self.P
        delta_Q_right = delta_right_ticks * 2 * np.pi / self.P

        # Lo pasamos a distancia lineal
        delta_S_left = delta_Q_left * self.R
        delta_S_right = delta_Q_right * self.R

        # Buscamos el eje
        delta_S_robot = (delta_S_left + delta_S_right)/2
        delta_Theta_robot = (delta_S_right - delta_S_left) / self.L

        # Lo llevamos a las coordenadas del mundo
        self.x += delta_S_robot * np.cos(self.theta + (delta_Theta_robot)/2)
        self.y += delta_S_robot * np.sin(self.theta + (delta_Theta_robot)/2)
        self.theta += delta_Theta_robot

        self.vx = delta_S_robot / dt
        self.wyaw = delta_Theta_robot / dt

        # self.calculate_odometry(current_time, d_left, d_right, dt)
        # self.get_logger().info( f'Posicion: {self.x, self.y} | Angulo: {self.theta}' )

        self.publish_odometry()
        self.publish_tf()


    def publish_odometry(self):
        # Crear mensaje Odometry
        odom_msg = Odometry()
        odom_msg.header.stamp = self.current_time.to_msg()
        odom_msg.header.frame_id = self.odom_frame

        odom_msg.pose.pose.position.x = self.x
        odom_msg.pose.pose.position.y = self.y
        odom_msg.pose.pose.position.z = 0.0

        q = quaternion_from_euler(0, 0, self.theta)
        odom_msg.pose.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])

        # Velocidades
        odom_msg.twist.twist.linear.x = self.vx
        odom_msg.twist.twist.angular.z = self.wyaw


        # self.get_logger().debug(f"Odometry: x={self.x}, y={self.y}, theta={self.theta}, vx={self.vx}, wyaw={self.wyaw}")
        self.pub_odom.publish(odom_msg)

    def publish_tf(self):
        if not self.publish_tf:
            return

        tf_msg = TransformStamped()
        tf_msg.header.stamp = self.current_time.to_msg()
        tf_msg.header.frame_id = self.odom_frame
        tf_msg.child_frame_id = self.base_frame

        tf_msg.transform.translation.x = self.x
        tf_msg.transform.translation.y = self.y
        tf_msg.transform.translation.z = 0.0

        q = quaternion_from_euler(0, 0, self.theta)
        tf_msg.transform.rotation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])

        self.tf_broadcaster.sendTransform(tf_msg)


    # def calculate_odometry(self, current_time, d_left, d_right, dt):
    #     # Cinemática diferencial
    #     d_center = (d_right + d_left) / 2.0
    #     d_theta = (d_right - d_left) / (self.wheel_separation)

    #     # Actualizar pose
    #     self.x += d_center * math.cos(self.theta + d_theta)
    #     self.y += d_center * math.sin(self.theta + d_theta)
    #     self.theta = normalize_angle(self.theta + d_theta)

    #     self.vx = d_center / dt
    #     self.wyaw = d_theta / dt

    #     self.current_time = current_time

    


def main(args=None):
    rclpy.init(args=args)
    node = DifferentialOdometryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
