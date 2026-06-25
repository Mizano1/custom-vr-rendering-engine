import numpy as np
import cv2
import colorsys

from image import Image, Color
from model import Model
from shape import Point, Triangle
from vector import Vector
from transform import (
    perspective_projection_matrix,
    project_vertex,
    model_matrix
)
from physics import SphereBody, handle_collisions

# Generate N distinct RGB colors using HSV space
def generate_distinct_colors(n):
    colors = []
    for i in range(n):
        hue = i / n  # even spacing in hue
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 1.0)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors

# Load 3D model and normalize its geometry
headset = Model('data/headset.obj')
headset.normalizeGeometry()

# Compute vertex normals from face normals
faceNormals = {}
for face in headset.faces:
    p0, p1, p2 = [headset.vertices[i] for i in face]
    n = (p2 - p0).cross(p1 - p0).normalize()
    for idx in face:
        faceNormals.setdefault(idx, []).append(n)

# Average face normals at each vertex
def getVertexNormal(i, normals):
    acc = Vector(0, 0, 0)
    for n in normals[i]:
        acc += n
    return acc / len(normals[i])

vertexNormals = [getVertexNormal(i, faceNormals) for i in range(len(headset.vertices))]

# Define initial positions and velocities of multiple headsets
SPHERE_RADIUS = 0.6

positions = [
    [-1.5, -1.0, 0.0],
    [ 1.5, -1.0, 0.0],
    [ 0.0, -1.0, 2.0],
    [-2.0, -1.0, 1.5],
    [ 2.0, -1.0, 1.5],
]

velocities = [
    [ 2.0, 0.0,  0.0],
    [-2.0, 0.0,  0.0],
    [ 0.0, 0.0, -1.5],
    [ 1.5, 0.0, -1.0],
    [-1.5, 0.0, -1.0],
]

# Generate distinct headset colors and create sphere bodies
colors = generate_distinct_colors(len(positions))
bodies = [SphereBody(pos, vel, SPHERE_RADIUS, col) for pos, vel, col in zip(positions, velocities, colors)]

# Set up rendering parameters and video output
W, H = 512, 512
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, 30, (W, H))
proj = perspective_projection_matrix(60, W/H, 0.1, 100.0)
previous_frame = None

# Convert custom Image buffer to OpenCV format and display/write it
def show_frame(image, write=True):
    global previous_frame
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    buf = image.buffer
    for y in range(H):
        for x in range(W):
            idx = (y * (W * 4 + 1)) + 1 + x * 4
            r, g, b = buf[idx], buf[idx+1], buf[idx+2]
            arr[y, x] = [b, g, r]  # convert RGB to BGR

    # Apply temporal smoothing (motion blur-like effect)
    if previous_frame is not None:
        alpha = 0.85
        arr = cv2.addWeighted(arr, alpha, previous_frame, 1 - alpha, 0)

    previous_frame = arr.copy()
    if write:
        out.write(arr)
    cv2.imshow('Color Physics Render', arr)

# Main loop: simulate physics and render frames
FPS = 30
dt = 1.0 / FPS

for _ in range(50):  # simulate 50 frames
    for b in bodies:
        b.update(dt, friction=0.98)
    handle_collisions(bodies)

    frame = Image(W, H, Color(255, 255, 255, 255))
    zBuffer = [-float('inf')] * (W * H)

    for b in bodies:
        tx, ty, tz = b.pos
        r, g, b_base = b.color

        model_tf = model_matrix(
            scale=(1.2, 1.2, 1.2),
            rotation=(0, 0, 0),
            translation=(tx, ty, tz - 6.0)
        )
        MVP = proj @ model_tf

        for face in headset.faces:
            pts, skip = [], False
            for idx in face:
                v = headset.vertices[idx]
                n = vertexNormals[idx]
                pr = project_vertex(Vector(v.x, v.y, v.z), MVP, W, H)
                if pr is None:
                    skip = True
                    break
                sx, sy, sz = pr
                light = max(0.2, n.dot(Vector(0, 0, 1)))
                color = Color(int(r * light), int(g * light), int(b_base * light), 255)
                pts.append(Point(sx, sy, sz, color))
            if not skip:
                Triangle(*pts).draw_faster(frame, zBuffer)

    show_frame(frame)
    if cv2.waitKey(int(dt * 1000)) & 0xFF == 27:
        break

# Release video and close window
out.release()
cv2.destroyAllWindows()
