import math
import numpy as np
from vector import Vector

imu_data = []

def get_imu_data():
    # Read IMU CSV data and parse it into dictionaries with time, gyro, acc, mag
    with open("data/IMUData.csv", "r") as f:
        lines = f.readlines()

    # Skip header line and parse each row
    for line in lines[1:]:
        values = line.strip().split(",")

        # Parse timestamp
        time = float(values[0])
        
        # Convert gyro from degrees/sec to radians/sec
        gyro_x = float(values[1]) * math.pi / 180
        gyro_y = float(values[2]) * math.pi / 180
        gyro_z = float(values[3]) * math.pi / 180

        # Accelerometer readings in g or m/s^2
        acc_x = float(values[4])
        acc_y = float(values[5])
        acc_z = float(values[6])

        # Magnetometer in Gauss
        mag_x = float(values[7])
        mag_y = float(values[8])
        mag_z = float(values[9])

        # Store all values in a dictionary and append to dataset
        imu_data.append({
            "time": time,
            "gyro": (gyro_x, gyro_y, gyro_z),
            "acc": (acc_x, acc_y, acc_z),
            "mag": (mag_x, mag_y, mag_z)
        })
    return imu_data

def euler_to_quaternion(roll, pitch, yaw):
    # Convert Euler angles (in radians) to quaternion representation
    cr = math.cos(roll / 2)
    sr = math.sin(roll / 2)
    cp = math.cos(pitch / 2)
    sp = math.sin(pitch / 2)
    cy = math.cos(yaw / 2)
    sy = math.sin(yaw / 2)

    # Compute quaternion components
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return (w, x, y, z)

def quaternion_to_euler(w, x, y, z):
    # Convert quaternion to Euler angles (roll, pitch, yaw)

    # Roll (x-axis)
    sinr = 2 * (w * x + y * z)
    cosr = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    # Pitch (y-axis)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    # Yaw (z-axis)
    siny = 2 * (w * z + x * y)
    cosy = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)

    return (roll, pitch, yaw)

def quaternion_conjugate(w, x, y, z):
    # Return the conjugate (inverse rotation) of a quaternion
    return (w, -x, -y, -z)

def quaternion_multiply(q1, q2):
    # Multiply two quaternions
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    )

def normalize_quaternion(q):
    # Normalize a quaternion to unit length
    w, x, y, z = q
    norm = math.sqrt(w*w + x*x + y*y + z*z)
    return (w / norm, x / norm, y / norm, z / norm)

def angular_velocity_to_quaternion(wx, wy, wz, dt):
    # Convert angular velocity (rad/s) to quaternion delta over time dt

    mag = math.sqrt(wx*wx + wy*wy + wz*wz)
    if mag == 0:
        return (1.0, 0.0, 0.0, 0.0)  # No rotation

    # Rotation angle in radians
    theta = mag * dt

    # Axis of rotation (normalized)
    axis = (wx / mag, wy / mag, wz / mag)

    sin_half = math.sin(theta / 2.0)
    cos_half = math.cos(theta / 2.0)

    return (
        cos_half,
        axis[0] * sin_half,
        axis[1] * sin_half,
        axis[2] * sin_half
    )

def dead_reckoning_gyro(imu_data):
    # Estimate orientation by integrating gyroscope data only

    orientations = []
    q = (1.0, 0.0, 0.0, 0.0)  # Initial orientation (identity quaternion)
    orientations.append(q)

    for i in range(1, len(imu_data)):
        dt = imu_data[i]['time'] - imu_data[i-1]['time']
        wx, wy, wz = imu_data[i]['gyro']

        # Convert angular velocity to quaternion
        delta_q = angular_velocity_to_quaternion(wx, wy, wz, dt)

        # Update orientation using quaternion multiplication
        q = quaternion_multiply(q, delta_q)
        q = normalize_quaternion(q)

        orientations.append(q)

    return orientations

def quaternion_to_matrix(q):
    # Convert a unit quaternion to a 4x4 rotation matrix
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*z*w,     2*x*z + 2*y*w, 0],
        [    2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z,     2*y*z - 2*x*w, 0],
        [    2*x*z - 2*y*w,     2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y, 0],
        [0, 0, 0, 1]
    ])

def accel_to_quaternion(acc):
    # Estimate orientation (tilt only) from accelerometer vector

    ax, ay, az = acc
    norm = math.sqrt(ax*ax + ay*ay + az*az)
    if norm == 0:
        return (1, 0, 0, 0)

    # Normalize the acceleration vector
    ax, ay, az = ax / norm, ay / norm, az / norm

    # Desired global down direction is (0, -1, 0)
    target = np.array([0, -1, 0])
    current = np.array([ax, ay, az])

    # Axis-angle representation: axis = cross(current, target)
    v = np.cross(current, target)
    c = np.dot(current, target)
    s = math.sqrt((1 + c) * 2)

    if s == 0:
        return (1, 0, 0, 0)

    invs = 1 / s

    qx = v[0] * invs
    qy = v[1] * invs
    qz = v[2] * invs
    qw = s * 0.5

    return normalize_quaternion((qw, qx, qy, qz))

def complementary_filter(imu_data, alpha=0.98):
    # Fuse gyroscope and accelerometer to estimate orientation

    q = (1, 0, 0, 0)  # Initial orientation
    orientations = [q]

    for i in range(1, len(imu_data)):
        dt = imu_data[i]['time'] - imu_data[i-1]['time']
        wx, wy, wz = imu_data[i]['gyro']
        ax, ay, az = imu_data[i]['acc']

        # Step 1: integrate gyro rotation
        omega_mag = math.sqrt(wx*wx + wy*wy + wz*wz)
        if omega_mag > 0:
            theta = omega_mag * dt
            axis = (wx / omega_mag, wy / omega_mag, wz / omega_mag)
            sin_half = math.sin(theta / 2)
            cos_half = math.cos(theta / 2)
            delta_q = (cos_half, axis[0]*sin_half, axis[1]*sin_half, axis[2]*sin_half)
            q = quaternion_multiply(q, delta_q)
            q = normalize_quaternion(q)

        # Step 2: tilt correction using accelerometer
        acc_q = accel_to_quaternion((ax, ay, az))

        # Complementary filter: blend gyro and accelerometer quaternions
        q = normalize_quaternion(tuple(
            alpha * np.array(q) + (1 - alpha) * np.array(acc_q)
        ))

        orientations.append(q)

    return orientations

def compute_tilt_axis_and_angle(acc):
    # Compute axis and angle between measured acceleration and global up

    # Normalize accelerometer vector
    acc_vec = Vector(*acc).normalize()

    # Define global up direction
    global_up = Vector(0, 1, 0)

    # Compute rotation axis as cross product of current vs desired up
    tilt_axis = acc_vec.cross(global_up)
    tilt_axis_norm = tilt_axis.norm()

    # Handle edge case where tilt axis is undefined (no tilt)
    if tilt_axis_norm == 0:
        return Vector(0, 0, 0), 0.0

    # Angle between vectors (using dot product)
    dot = max(-1.0, min(1.0, acc_vec * global_up))
    phi = math.acos(dot)

    return tilt_axis.normalize(), phi
