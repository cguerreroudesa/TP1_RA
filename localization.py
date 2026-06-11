#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np

from nav_msgs.msg import Odometry
from geometry_msgs.msg import Quaternion, TransformStamped
from sensor_msgs.msg import JointState
from irobot_create_msgs.msg import WheelTicks

from tf_transformations import quaternion_from_euler
from tf2_ros import TransformBroadcaster

def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
        

class DifferentialOdometryNode(Node):

    def __init__(self):
        super().__init__('differential_odometry')

        self.wheel_radius = 0.036 #R
        self.wheel_separation = 0.342 #L
        self.pulses_per_rev = 508.8 #PPR

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.vx = 0.0
        self.angular_vel_z = 0.0


        self.first_reading = True
        self.last_left_ticks = 0
        self.last_right_ticks = 0
        self.last_left_position = 0.0
        self.last_right_position = 0.0

        self.last_time = self.get_clock().now()
        self.current_time = self.get_clock().now()

        self.odom_frame = 'odom'
        self.base_frame = 'base_link'

        self.tf_broadcaster = TransformBroadcaster(self)
        self.declare_parameter('robot_model', 'tb3')
        robot = self.get_parameter('robot_model').get_parameter_value().string_value

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        if robot == 'tb3':
            self.wheel_radius = 0.033
            self.wheel_separation = 0.16
            
            self.pub_odom = self.create_publisher(Odometry, '/odom', 10)

            self.sub_joint_states = self.create_subscription(
                JointState,
                '/joint_states',
                self.on_joint_states,
                qos_profile=qos_profile)
            
        elif robot == 'tb4':
            self.pub_odom = self.create_publisher(Odometry, '/tb4_0/odom', 10)

            self.sub_ticks = self.create_subscription(
                WheelTicks,
                '/tb4_0/wheel_ticks',
                self.on_ticks,
                qos_profile=qos_profile)
        
        else:
            raise ValueError(f"robot_model '{robot}' no reconocido. Valores válidos: 'tb3', 'tb4'")


    def on_joint_states(self, msg):

        try:
            left_wheel_position = msg.position[msg.name.index('wheel_left_joint')]
            right_wheel_position = msg.position[msg.name.index('wheel_right_joint')]
        except ValueError:
            return  # Si el mensaje no trae las ruedas todavía, ignoramos
        
        self.current_time = rclpy.time.Time.from_msg(msg.header.stamp)

        if self.first_reading:
            self.first_reading = False
            self.last_left_position = left_wheel_position
            self.last_right_position = right_wheel_position
            self.last_time = self.current_time
            return
        
        dt = (self.current_time - self.last_time).nanoseconds / 1e9
        if dt <= 0.0:
            self.get_logger().warn("dt <= 0, ignoro muestra", throttle_duration_sec=2.0)
            return
        
        # Ya en radianes
        delta_left_position = left_wheel_position - self.last_left_position
        delta_right_position = right_wheel_position - self.last_right_position

        self.last_left_position = left_wheel_position
        self.last_right_position = right_wheel_position
        self.last_time = self.current_time

        self.update_robot_pose(dt, delta_left_position, delta_right_position)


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
        delta_angle_left = delta_left_ticks * 2 * np.pi / self.pulses_per_rev
        delta_angle_right = delta_right_ticks * 2 * np.pi / self.pulses_per_rev

        self.update_robot_pose(dt, delta_angle_left, delta_angle_right)

    def update_robot_pose(self, dt, delta_angle_left, delta_angle_right):

        left_wheel_displacement = delta_angle_left * self.wheel_radius
        right_wheel_displacement = delta_angle_right * self.wheel_radius

        # Buscamos el eje
        robot_displacement = (left_wheel_displacement + right_wheel_displacement)/2
        change_in_orientation = (right_wheel_displacement - left_wheel_displacement) / self.wheel_separation

        # Lo llevamos a las coordenadas del mundo
        self.x += robot_displacement * np.cos(self.theta + (change_in_orientation)/2)
        self.y += robot_displacement * np.sin(self.theta + (change_in_orientation)/2)
        self.theta = normalize_angle(self.theta + change_in_orientation)

        # Velocidades
        self.vx = robot_displacement / dt
        self.angular_vel_z = change_in_orientation / dt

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
        odom_msg.twist.twist.angular.z = self.angular_vel_z

        self.pub_odom.publish(odom_msg)

    def publish_tf(self):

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
    


def main(args=None):
    rclpy.init(args=args)
    node = DifferentialOdometryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
