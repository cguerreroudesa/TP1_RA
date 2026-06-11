import math
import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Header
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid

from tf2_ros import TransformException, StaticTransformBroadcaster
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from tf_transformations import euler_from_quaternion
from geometry_msgs.msg import TransformStamped


class MetricGrid:
    def __init__(self, width, height, resolution):
        """
        Grilla métrica 2D.

        Args:
            width (float): ancho en metros
            height (float): alto en metros
            resolution (float): tamaño de celda en metros/celda
        """
        self.width = float(width)
        self.height = float(height)
        self.resolution = float(resolution)

        self.cols = int(np.ceil(self.width / self.resolution))
        self.rows = int(np.ceil(self.height / self.resolution))

        # Grilla inicializada en -1
        self.grid = np.full((self.rows, self.cols), -1, dtype=np.int16)

        # Centro del mundo en el centro de la grilla
        self.origin_x = self.width / 2.0
        self.origin_y = self.height / 2.0

    def world_to_grid(self, x, y):
        """
        Convierte coordenadas del mundo (m) a índices de grilla (fila, columna).
        """
        col = int((x + self.origin_x) / self.resolution)
        row = int((y + self.origin_y) / self.resolution)
        return row, col

    def is_inside(self, row, col):
        """
        Verifica si una celda está dentro de la grilla.
        """
        return 0 <= row < self.rows and 0 <= col < self.cols

    def insert_points(self, points_h):
        """
        Inserta una nube de puntos homogénea 3xN.
        Suma +1 a cada celda impactada, con máximo 100.

        Args:
            points_h (np.ndarray): matriz 3xN de puntos homogéneos
        """
        if points_h.shape[0] != 3:
            raise ValueError("points_h debe tener forma 3xN")

        for i in range(points_h.shape[1]):
            x = points_h[0, i]
            y = points_h[1, i]

            row, col = self.world_to_grid(x, y)

            if self.is_inside(row, col):
                # Si estaba desconocido (-1), lo llevamos primero a 0
                if self.grid[row, col] < 0:
                    self.grid[row, col] = 0

                self.grid[row, col] = min(100, self.grid[row, col] + 1) # suma 1 en celda donde pega el rayo, con máximo 100

    def trace_rays(self, points_h, center_xy):
        """
        Traza rayos desde center_xy hacia cada punto de la nube.
        Por cada celda recorrida, descuenta 1 con mínimo 0.

        Args:
            points_h (np.ndarray): matriz 3xN de puntos homogéneos
            center_xy (tuple): (x, y) del punto central en metros
        """
        if points_h.shape[0] != 3:
            raise ValueError("points_h debe tener forma 3xN")

        cx, cy = center_xy
        start_row, start_col = self.world_to_grid(cx, cy)

        if not self.is_inside(start_row, start_col):
            raise ValueError("El punto central está fuera de la grilla")

        for i in range(points_h.shape[1]):
            x = points_h[0, i]
            y = points_h[1, i]

            end_row, end_col = self.world_to_grid(x, y)

            cells = self._bresenham(start_row, start_col, end_row, end_col)

            # Recorremos las celdas del rayo.
            # Excluimos la última porque suele ser la celda ocupada por el obstáculo.
            for row, col in cells[:-1]:
                if self.is_inside(row, col):
                    # Solo descontamos si la celda ya es conocida
                    if self.grid[row, col] < 0:
                        self.grid[row, col] = 0
                    else:
                        self.grid[row, col] = max(0, self.grid[row, col] - 1)

    def _bresenham(self, row0, col0, row1, col1):
        """
        Algoritmo de Bresenham entre dos celdas.
        Retorna lista de celdas [(row, col), ...]
        """
        cells = []

        x0, y0 = col0, row0
        x1, y1 = col1, row1

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        err = dx - dy

        while True:
            cells.append((y0, x0))

            if x0 == x1 and y0 == y1:
                break

            e2 = 2 * err

            if e2 > -dy:
                err -= dy
                x0 += sx

            if e2 < dx:
                err += dx
                y0 += sy

        return cells

    def get_grid(self):
        return self.grid.copy()
    

class MapperNode(Node):
    def __init__(self):
        super().__init__('mapper_node')

        self.declare_parameter('robot_model', 'tb3')
        robot = self.get_parameter('robot_model').get_parameter_value().string_value

        if robot == 'tb3':
            self.get_logger().info("MapperNode configurado para TB3")
            laser_topic = '/scan'
        elif robot == 'tb4':
            self.get_logger().info("MapperNode configurado para TB4")
            laser_topic = '/tb4_0/scan'
        else:
            raise ValueError(f"robot_model '{robot}' no reconocido. Valores válidos: 'tb3', 'tb4'")
        
        # 24x24 metros con resolución de 0.1m genera una matriz de 240x240
        self.grid = MetricGrid(width=24.0, height=24.0, resolution=0.1)
        
        self.publisher_ = self.create_publisher(OccupancyGrid, '/map', 10)
        
        self.subscription = self.create_subscription(
            LaserScan,
            laser_topic,
            self.on_scan,
            10
        )

        self.tf_static_broadcaster = StaticTransformBroadcaster(self)
        self.publish_static_tf() # Publicamos la TF estática una vez al inicio

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)


    def create_transform_matrix(self, x, y, theta):
        """Crea una matriz de transformación homogénea 3x3"""
        return np.array([
            [math.cos(theta), -math.sin(theta), x],
            [math.sin(theta),  math.cos(theta), y],
            [0.0,             0.0,             1.0]
        ])
    
    def transform_to_matrix(self, transform):
        """Convierte un TransformStamped a una matriz de transformación homogénea 3x3"""
        
        x = transform.transform.translation.x
        y = transform.transform.translation.y
        q = transform.transform.rotation

        quat_list = [q.x, q.y, q.z, q.w]
        _, _, theta = euler_from_quaternion(quat_list)

        return self.create_transform_matrix(x, y, theta)
    

    def on_scan(self, msg):
        """Callback para procesar cada mensaje de LaserScan y actualizar la grilla"""
        frame_world = 'map'
        frame_robot = 'base_link'
        frame_sensor = msg.header.frame_id

        try:
            t_robot = self.tf_buffer.lookup_transform(frame_world, frame_robot, rclpy.time.Time() )
            t_sensor = self.tf_buffer.lookup_transform(frame_robot, frame_sensor, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"Transform no disponible: {e}")
            return
        
        local_points_h, angles = self.ranges_to_homogeneous(msg.ranges, msg.angle_min, msg.angle_max,
        msg.range_min, msg.range_max)
        # index = local_points_h.shape[1] // 2
        # self.get_logger().info(f"index:{index}")
        # self.get_logger().info(f"range:{msg.ranges[index]}")
        # self.get_logger().info(f"angle:{angles[index]}")
        # self.get_logger().info(f"homogenea:{local_points_h[:,index]}")
        
        T_world_robot = self.transform_to_matrix(t_robot) # Terna Robot a World
        T_robot_sensor = self.transform_to_matrix(t_sensor) # Terna Sensor a Robot
        T_global = np.dot(T_world_robot, T_robot_sensor) # Transformada de Sensor a World

            
        world_points_h = np.dot(T_global, local_points_h)

        # Centro del sensor en coordenadas globales
        center_sensor_x = T_global[0, 2]
        center_sensor_y = T_global[1, 2]

        # Actualizar la grilla
        self.grid.trace_rays(world_points_h, (center_sensor_x, center_sensor_y))
        self.grid.insert_points(world_points_h)
        
        self.publish_map()


    def publish_static_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = 'odom'
        
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0
        
        self.tf_static_broadcaster.sendTransform(t)


    def publish_map(self):
        msg = OccupancyGrid()
        
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map' 
        
        msg.info.resolution = 0.1
        msg.info.width = 240
        msg.info.height = 240

        # El origen de la grilla en el mundo ROS (celda que representa el 0,0 en la grilla)
        msg.info.origin.position.x = -self.grid.width / 2.0
        msg.info.origin.position.y = -self.grid.height / 2.0
        msg.info.origin.position.z = 0.0

        msg.info.origin.orientation.x = 0.0
        msg.info.origin.orientation.y = 0.0
        msg.info.origin.orientation.z = 0.0
        msg.info.origin.orientation.w = 1.0
        
        grid_data = self.grid.get_grid()
        msg.data = grid_data.flatten().tolist()
        
        self.publisher_.publish(msg)
    


    def ranges_to_homogeneous(self, ranges, angle_min, angle_max, range_min, range_max):
        """
        Convierte un array de rangos polares a coordenadas cartesianas homogéneas.

        Args:
            ranges (array-like): distancias (N elementos)
            angle_min (float): ángulo mínimo en radianes
            angle_max (float): ángulo máximo en radianes

        Returns:
            np.ndarray: matriz 3xN en coordenadas homogéneas
                        [[x1, x2, ..., xN],
                        [y1, y2, ..., yN],
                        [ 1,  1, ...,  1]]
        """
        ranges = np.asarray(ranges)

        ranges[(ranges < range_min) | (ranges > range_max)] = 0
        N = len(ranges)

        # Generar ángulos uniformemente distribuidos
        angles = np.linspace(angle_min, angle_max, N)

        # Conversión polar → cartesiana
        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)

        # Construir coordenadas homogéneas
        ones = np.ones(N)
        homogeneous_points = np.vstack((x, y, ones))

        return homogeneous_points, angles
    

def main(args=None):
    rclpy.init(args=args)
    node = MapperNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()