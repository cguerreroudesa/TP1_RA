import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped

from navegacion.navegation import Navegation

class NavNode(Node):
    def __init__(self):
        super().__init__('imu_nav_node')
    
        self.nav = Navegation()

        self.sub = self.create_subscription(Imu, '/imu', self.imu_callback, 10)

        # Publishers
        self.odom_pub = self.create_publisher(Odometry, '/imu_odom', 10)
        self.path_pub = self.create_publisher(Path, '/imu_path', 10)

        self.path_msg = Path()
        self.path_msg.header.frame_id = 'odom'

        self.get_logger().info(f'Suscripto a /imu')

    def imu_callback(self, msg: Imu):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        w = [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z]
        f = [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z]

        self.nav.navegation(w, f, t)

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose.position.x = float(self.nav.p_old[0])
        pose.pose.position.y = float(self.nav.p_old[1])
        pose.pose.position.z = float(self.nav.p_old[2])

        self.path_msg.poses.append(pose)
        self.path_pub.publish(self.path_msg)


def main(args=None):
    rclpy.init(args=args)       
    node = NavNode()
    rclpy.spin(node)            
    node.destroy_node()
    rclpy.shutdown()