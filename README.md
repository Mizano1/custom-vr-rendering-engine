# Custom VR Rendering Engine

Virtual Reality coursework. The project tracks the orientation of a VR headset from raw IMU sensor data and renders the headset in 3D, using a software rasterizer with no graphics library (the rendering runs in pure Python). A second scene adds a small rigid-body physics simulation.

## Demos

Headset orientation tracking (dead reckoning vs complementary filter):

![tracking demo](media/tracking.gif)

Physics scene (sphere collisions, friction, motion blur):

![physics demo](media/physics.gif)

## What it does

**Orientation tracking** (`tracking.py`): reads gyroscope, accelerometer and magnetometer data from `data/IMUData.csv` and estimates headset orientation two ways. First by dead reckoning, integrating the gyroscope with quaternions, which drifts over time. Then with a complementary filter that fuses the accelerometer to correct that drift. The estimated orientation drives the headset model in real time.

**Software rendering** (`render.py`): projects the 3D headset model to screen with a perspective projection and rasterizes it triangle by triangle into an image buffer, then writes out frames. No OpenGL or rendering engine is used.

**Physics scene** (`physics.py`, `physicsrender.py`): several headsets slide across a floor, collide using bounding-sphere detection, and slow down under friction, with a motion-blur effect produced by weighted frame blending.

## Run

Requires Python 3.8+, NumPy and OpenCV (OpenCV is used only to encode frames into a video):

```bash
pip install -r requirements.txt

python render.py          # tracking render (main coursework output)
python physicsrender.py   # physics demo
```

## What is mine vs provided

The module provided a small software-rasterizer framework, and I implemented the VR content on top of it.

Mine: `tracking.py`, `physics.py`, `physicsrender.py`, `render.py`, `transform.py`, `vector.py` (orientation tracking, quaternion math, physics, transforms, and the rendering pipeline that ties it together).

Provided framework: `image.py` (PNG image buffer), `model.py` (.obj loader), `shape.py` (point/line/triangle rasterization). These are the low-level drawing primitives the coursework supplied.

## Write-up

Full method and results are in [docs/report.pdf](docs/report.pdf).
