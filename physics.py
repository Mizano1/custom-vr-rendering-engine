import numpy as np

class SphereBody:
    def __init__(self, position, velocity, radius,color):
        # Initialize the 3D position, velocity, and bounding sphere radius
        self.pos = np.array(position, dtype=float)   # Current position [x, y, z]
        self.vel = np.array(velocity, dtype=float)   # Velocity [vx, vy, vz]
        self.radius = radius                         # Sphere radius for collision
        self.color = color  
    def update(self, dt, friction=0.98):
        # Apply friction to horizontal movement (x and z only)
        self.vel[0] *= friction  # Dampen velocity in x
        self.vel[2] *= friction  # Dampen velocity in z

        # Stop movement completely if velocity is very small (avoid jitter)
        if abs(self.vel[0]) < 0.01:
            self.vel[0] = 0
        if abs(self.vel[2]) < 0.01:
            self.vel[2] = 0

        # Update position using current velocity
        self.pos += self.vel * dt

def handle_collisions(bodies):
    # Loop over each pair of objects
    for i in range(len(bodies)):
        A = bodies[i]
        for j in range(i + 1, len(bodies)):
            B = bodies[j]

            # Vector from B to A and distance between them
            diff = A.pos - B.pos
            dist = np.linalg.norm(diff)

            # Check if the spheres are overlapping
            if dist < A.radius + B.radius:
                # Calculate collision normal (unit vector)
                nrm = diff / (dist + 1e-6)  # Add small epsilon to avoid division by zero

                # Relative velocity between A and B
                rel_vel = A.vel - B.vel

                # Check how much of the velocity is along the collision normal
                vel_along_n = np.dot(rel_vel, nrm)

                # If they're moving apart, skip resolution
                if vel_along_n > 0:
                    continue

                # Compute impulse magnitude (equal mass, elastic collision)
                impulse = -2 * vel_along_n / 2

                # Apply the impulse to both objects
                A.vel += impulse * nrm
                B.vel -= impulse * nrm
