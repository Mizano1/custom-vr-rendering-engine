import numpy as np

def translation_matrix(t):
    T = np.eye(4)
    T[:3, 3] = t  # t is (tx, ty, tz)
    return T

def scaling_matrix(s):
    S = np.eye(4)
    S[0, 0], S[1, 1], S[2, 2] = s  # s is (sx, sy, sz)
    return S

def rotation_x_matrix(theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[1, 1], R[1, 2] = c, -s
    R[2, 1], R[2, 2] = s,  c
    return R

def rotation_y_matrix(theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[0, 0], R[0, 2] =  c, s
    R[2, 0], R[2, 2] = -s, c
    return R

def rotation_z_matrix(theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[0, 0], R[0, 1] = c, -s
    R[1, 0], R[1, 1] = s,  c
    return R

def model_matrix(scale=(1,1,1), rotation=(0,0,0), translation=(0,0,0)):
    S = scaling_matrix(scale)
    Rx = rotation_x_matrix(rotation[0])
    Ry = rotation_y_matrix(rotation[1])
    Rz = rotation_z_matrix(rotation[2])
    R = Rz @ Ry @ Rx
    T = translation_matrix(translation)
    return T @ R @ S

def perspective_projection_matrix(fov_deg, aspect, near, far):
    f = 1 / np.tan(np.radians(fov_deg) / 2)
    P = np.zeros((4, 4))
    P[0, 0] = f / aspect
    P[1, 1] = f
    P[2, 2] = (far + near) / (near - far)
    P[2, 3] = (2 * far * near) / (near - far)
    P[3, 2] = -1
    return P

def project_vertex(vertex, MVP, width, height):
    v = np.array([vertex.x, vertex.y, vertex.z, 1.0])
    clip = MVP @ v
    w = clip[3] if abs(clip[3]) > 1e-5 else 1e-5
    ndc = clip[:3] / w

    # Optional: Skip if outside [-1, 1] range
    if not (-1 <= ndc[0] <= 1 and -1 <= ndc[1] <= 1 and -1 <= ndc[2] <= 1):
        return None

    x = int((ndc[0] + 1) * width / 2)
    y = int((1 - ndc[1]) * height / 2)
    z = ndc[2]
    return x, y, z

