import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String
import math
import time
import numpy as np

# --- TUNING PARAMETERS ---
# Distance Check (The 'r' you requested)
DETECTION_RADIUS = 0.65      # Shape must be within 0.65m to trigger

# Angle Check (The +90 degree requirement)
# +90 degrees is approx 1.57 radians (Left side of robot)
TARGET_ANGLE = 1.57          
ANGLE_TOLERANCE = 0.3        # Look between roughly 75° and 105°

# Shape Identification
CLUSTER_TOLERANCE = 0.15     # Dist between points to consider one object
MIN_CLUSTER_POINTS = 5       # Ignore tiny noise specks
SHAPE_WAIT_TIME = 2.0

class ShapeDetector(Node):
    def __init__(self):
        super().__init__('shape_detector_node')

        self.sub_scan = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        self.sub_odom = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        
        self.pub_status = self.create_publisher(
            String, '/detection_status', 10)
        self.pub_cmd_vel = self.create_publisher(
            Twist, '/cmd_vel', 10)

        self.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        self.is_processing_detection = False 
        self.detected_shapes_history = [] 

    def odom_callback(self, msg):
        self.robot_pose['x'] = msg.pose.pose.position.x
        self.robot_pose['y'] = msg.pose.pose.position.y
        
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.robot_pose['yaw'] = math.atan2(siny_cosp, cosy_cosp)

    def scan_callback(self, msg):
        if self.is_processing_detection:
            return 

        points = []
        
        # --- NEW LOGIC: THE SECTOR GATE ---
        # We only collect points that meet BOTH distance and angle criteria
        
        for i, r in enumerate(msg.ranges):
            
            # 1. Distance Check (Strict 'r')
            if r > DETECTION_RADIUS or r < 0.1: 
                continue # Skip points too far or too close (self-collision)

            # Calculate angle of this specific point
            # angle_min is usually around -3.14, increment is the step per ray
            angle = msg.angle_min + i * msg.angle_increment

            # 2. Angle Check (Orientation +90 degrees)
            # We look for angles between (90 - tolerance) and (90 + tolerance)
            min_a = TARGET_ANGLE - ANGLE_TOLERANCE
            max_a = TARGET_ANGLE + ANGLE_TOLERANCE
            
            if min_a < angle < max_a:
                # This point is valid! Convert to Cartesian.
                x = r * math.cos(angle)
                y = r * math.sin(angle)
                points.append((x, y, r, angle))

        if not points:
            return

        # Rest of logic (Clustering) remains the same
        clusters = self.get_clusters(points)

        for cluster in clusters:
            shape_type = self.identify_shape(cluster)
            
            if shape_type != "Unknown":
                shape_x, shape_y = self.get_global_coords(cluster)
                
                if not self.is_duplicate(shape_x, shape_y):
                    self.execute_detection_protocol(shape_type, shape_x, shape_y)
                    break 

    def get_clusters(self, points):
        clusters = []
        current_cluster = [points[0]]
        for i in range(1, len(points)):
            prev_point = points[i-1]
            curr_point = points[i]
            dist = math.sqrt((curr_point[0] - prev_point[0])**2 + 
                             (curr_point[1] - prev_point[1])**2)
            if dist < CLUSTER_TOLERANCE:
                current_cluster.append(curr_point)
            else:
                if len(current_cluster) > MIN_CLUSTER_POINTS:
                    clusters.append(current_cluster)
                current_cluster = [curr_point]
        if len(current_cluster) > MIN_CLUSTER_POINTS:
            clusters.append(current_cluster)
        return clusters

    def identify_shape(self, cluster):
        # Refined Width Logic
        coords = np.array([(p[0], p[1]) for p in cluster])
        width = np.linalg.norm(coords[0] - coords[-1])

        # Debug print to help you tune values
        # self.get_logger().info(f"Detected Object Width: {width:.3f}")

        if 0.10 < width < 0.25: 
            return "Triangle" 
        elif 0.26 < width < 0.45:
            return "Square"
        elif width > 0.46: 
            return "Pentagon"
        return "Unknown"

    def execute_detection_protocol(self, shape_type, x, y):
        self.is_processing_detection = True
        self.get_logger().info(f"Shape: {shape_type} detected at Global {x:.2f}, {y:.2f}")

        # Stop
        stop_msg = Twist()
        self.pub_cmd_vel.publish(stop_msg)
        
        # Generate Message
        status_code = ""
        if shape_type == "Triangle": status_code = "FERTILIZER_REQUIRED"
        elif shape_type == "Square": status_code = "BAD_HEALTH"
        elif shape_type == "Pentagon": status_code = "DOCK_STATION"

        # Wait
        time.sleep(SHAPE_WAIT_TIME)
        
        # Publish
        status_msg = String()
        status_msg.data = f"{status_code},{x:.2f},{y:.2f}"
        self.pub_status.publish(status_msg)
        
        self.detected_shapes_history.append((x, y))
        self.is_processing_detection = False

    def get_global_coords(self, cluster):
        # Calculate cluster center relative to robot
        avg_dist = sum([p[2] for p in cluster]) / len(cluster)
        avg_angle = sum([p[3] for p in cluster]) / len(cluster)
        
        # Transform to global map
        global_x = self.robot_pose['x'] + avg_dist * math.cos(self.robot_pose['yaw'] + avg_angle)
        global_y = self.robot_pose['y'] + avg_dist * math.sin(self.robot_pose['yaw'] + avg_angle)
        return global_x, global_y

    def is_duplicate(self, x, y):
        for dx, dy in self.detected_shapes_history:
            dist = math.sqrt((x-dx)**2 + (y-dy)**2)
            if dist < 0.8: # Increased duplication radius slightly
                return True
        return False

def main(args=None):
    rclpy.init(args=args)
    node = ShapeDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()