from image import Image, Color
from model import Model
from shape import Point, Triangle
from vector import Vector
import numpy as np
import math
import cv2

from transform import  perspective_projection_matrix, project_vertex
from tracking import get_imu_data, dead_reckoning_gyro, quaternion_to_matrix, complementary_filter

# ==== Image dimensions and frame buffer ====
width, height = 512, 512
image = Image(width, height, Color(255, 255, 255, 255))

# ==== Setup video writer to output rendered frames ====
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 codec
out = cv2.VideoWriter('output.mp4', fourcc, 30, (width, height))  # 30 FPS output

# ==== Load IMU tracking data and compute orientation sequences ====
imu_data = get_imu_data()
orientations_dead_reckoning = dead_reckoning_gyro(imu_data)
orientations_complementary = complementary_filter(imu_data, alpha=0.1)

# ==== Function to display and optionally write a frame ====
def show_image_opencv(image, write_frame=False):
    width = image.width
    height = image.height
    array = np.zeros((height, width, 3), dtype=np.uint8)
    buf = image.buffer

    for y in range(height):
        for x in range(width):
            idx = (y * (width * 4 + 1)) + 1 + (x * 4)
            r, g, b = buf[idx], buf[idx+1], buf[idx+2]
            array[y, x] = [b, g, r]  # Convert RGB to BGR for OpenCV

    if write_frame:
        out.write(array)

    cv2.imshow('Rendered Frame', array)

# ==== Setup perspective projection matrix ====
aspect = width / height
projection = perspective_projection_matrix(fov_deg=60, aspect=aspect, near=0.1, far=100.0)

# ==== Load and normalize the headset model ====
model = Model('data/headset.obj')
model.normalizeGeometry()

# ==== Compute face normals for the model ====
faceNormals = {}
for face in model.faces:
    p0, p1, p2 = [model.vertices[i] for i in face]
    faceNormal = (p2 - p0).cross(p1 - p0).normalize()
    for i in face:
        faceNormals.setdefault(i, []).append(faceNormal)

# ==== Compute vertex normals by averaging adjacent face normals ====
def getVertexNormal(vertIndex, faceNormalsByVertex):
    normal = Vector(0, 0, 0)
    for adjNormal in faceNormalsByVertex[vertIndex]:
        normal = normal + adjNormal
    return normal / len(faceNormalsByVertex[vertIndex])

vertexNormals = []
for vertIndex in range(len(model.vertices)):
    vertNorm = getVertexNormal(vertIndex, faceNormals)
    vertexNormals.append(vertNorm)

# ==== Render a full tracking sequence frame-by-frame ====
def render_sequence(orientations, label_prefix=""):
    step = max(1, len(orientations) // 810)  # Sample IMU data evenly for ~27 seconds at 30 FPS

    for i in range(0, len(orientations), step):
        image = Image(width, height, Color(255, 255, 255, 255))
        zBuffer = [-float('inf')] * width * height

        q = orientations[i]
        rotation_matrix = quaternion_to_matrix(q)

        # Setup model transformation matrix with rotation + translation
        translation_matrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, -3],
            [0, 0, 0, 1]
        ])
        model_transform = translation_matrix @ rotation_matrix
        MVP = projection @ model_transform

        # Iterate over each triangle and rasterize
        for face in model.faces:
            p0, p1, p2 = [model.vertices[i] for i in face]
            n0, n1, n2 = [vertexNormals[i] for i in face]
            transformedPoints = []

            # Compute dynamic light direction in model space
            lightDir_model = rotation_matrix[:3, :3].T @ np.array([0, 0, 1])

            for p, n in zip([p0, p1, p2], [n0, n1, n2]):
                intensity = max(0, n * Vector(*lightDir_model))
                gray = max(0, min(255, int(intensity * 255)))

                # Transform vertex and project to screen
                p4 = np.array([p.x, p.y, p.z, 1.0])
                p_transformed = model_transform @ p4
                screenX, screenY, z = project_vertex(Vector(*p_transformed[:3]), projection, width, height)

                transformedPoints.append(Point(screenX, screenY, z, Color(gray, gray, gray, 255)))

            # Draw triangle with Z-buffering
            Triangle(transformedPoints[0], transformedPoints[1], transformedPoints[2]).draw_faster(image, zBuffer)

        # Show and save frame
        show_image_opencv(image, write_frame=True)
        if cv2.waitKey(30) == 27:
            break  # Exit early on ESC key

# ==== Run both sequences one after the other ====
print("Rendering dead reckoning sequence...")
render_sequence(orientations_dead_reckoning)

print("Rendering complementary filter sequence...")
render_sequence(orientations_complementary)

# ==== Finalize video and clean up ====
out.release()
cv2.destroyAllWindows()
