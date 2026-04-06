from __future__ import annotations

from matplotlib.pyplot import get_cmap
import numpy as np
import pyvista as pv
import random

"""
Set seed
"""
import os
random_data = os.urandom(8)
seed = int.from_bytes(random_data, byteorder="big")
seed = 1351623819274924068
random.seed(seed)

print(seed)

"""
Set pillars
"""
pillars = []
with open("verbs.txt", "r") as fp:
    pillars.extend([f"{line.strip()} (verb)" for line in fp.readlines()])
with open("nouns.txt", "r") as fp:
    pillars.extend([f"{line.strip()} (noun)" for line in fp.readlines()])

"""
Define sphere
"""
pl = pv.Plotter()

south_dead_zone = np.pi / 5
north_dead_zone = np.pi / 5

sphere = pv.Sphere(
    radius=1,
    theta_resolution=120,
    phi_resolution=120,
    start_theta=270.001,
    end_theta=270,
)


# Initialize the texture coordinates array
sphere.active_texture_coordinates = np.zeros((sphere.points.shape[0], 2))

# Populate by manually calculating
for i in range(sphere.points.shape[0]):
    sphere.active_texture_coordinates[i] = [
        0.5 + np.arctan2(-sphere.points[i, 0], sphere.points[i, 1]) / (2 * np.pi),
        0.5 + np.arcsin(sphere.points[i, 2]) / np.pi,
    ]

tex = pv.read_texture("texture.png")

pl.add_mesh(sphere, texture=tex)

"""
Define lines
"""
num_lines = random.randint(35, 40)
lines = []
while len(lines) < num_lines:
    r = 1.01
    polar_1 = random.random() * np.pi
    polar_2 = random.random() * np.pi
    azimuth_1 = random.random() * 2 * np.pi
    azimuth_2 = random.random() * 2 * np.pi

    x1, y1, z1 = pv.spherical_to_cartesian(r, polar_1, azimuth_1)
    x2, y2, z2 = pv.spherical_to_cartesian(r, polar_2, azimuth_2)

    subdivisions = 10
    vertices = []
    vertices.append(np.array([x1, y1, z1]))
    vertices.append(np.array([x2, y2, z2]))
    for s in range(subdivisions):
        for v in range(len(vertices) - 1, 0, -1):
            x1, y1, z1 = vertices[v]
            x2, y2, z2 = vertices[v - 1]

            m = np.array([(x2 + x1) * 2, (y2 + y1) * 2, (z2 + z1) * 2])
            mag = np.sqrt(m.dot(m))
            if mag != 0:
                x_m, y_m, z_m = [m[0] / mag * r, m[1] / mag * r, m[2] / mag * r]
                vertices.insert(v, np.array([x_m, y_m, z_m]))
    
    for i in range(len(vertices) - 1, -1, -1):
        x, y, z = vertices[i]
        r, polar, azimuth = pv.cartesian_to_spherical(x, y, z)
        if polar > (np.pi - south_dead_zone / 2) and polar < (np.pi + south_dead_zone / 2):
            while i >=0:
                vertices.pop(i)
                i -= 1
            break
        if polar < (north_dead_zone / 2) and polar > (-north_dead_zone / 2):
            while i >=0:
                vertices.pop(i)
                i -= 1
            break
    
    if len(vertices) < 2:
        continue
    
    d = r * np.arccos(np.dot(vertices[0], vertices[-1]) / (np.linalg.norm(vertices[0]) * np.linalg.norm(vertices[-1])))
    if d < r:
        continue

    pl.add_mesh(pv.lines_from_points(vertices), color="0xFFFF00")

    _, polar_1, azimuth_1 = pv.cartesian_to_spherical(*vertices[0])
    _, polar_2, azimuth_2 = pv.cartesian_to_spherical(*vertices[-1])
    lines.append([np.array([1, polar_1, azimuth_1]), np.array([1, polar_2, azimuth_2])])

"""
Define pillar locations
"""
intersections = []
for i in range(len(lines)):
    for j in range(i + 1, len(lines)):
        
        # https://blog.mbedded.ninja/mathematics/geometry/spherical-geometry/finding-the-intersection-of-two-arcs-that-lie-on-a-sphere/

        p11, p12 = lines[i]
        p21, p22 = lines[j]

        p11 = pv.spherical_to_cartesian(*p11)
        p12 = pv.spherical_to_cartesian(*p12)
        p21 = pv.spherical_to_cartesian(*p21)
        p22 = pv.spherical_to_cartesian(*p22)

        n1 = np.cross(p11, p12)
        n2 = np.cross(p21, p22)

        L = np.cross(n1, n2)

        I1 = L / np.linalg.norm(L)
        I2 = -I1

        theta1 = np.arccos(np.dot(p11, I1) / (np.linalg.norm(p11) * np.linalg.norm(I1)))
        theta2 = np.arccos(np.dot(p12, I1) / (np.linalg.norm(p12) * np.linalg.norm(I1)))
        theta = np.arccos(np.dot(p11, p12) / (np.linalg.norm(p11) * np.linalg.norm(p12)))
        I1inArc1 = np.abs(theta - theta1 - theta2) < 0.000001

        theta1 = np.arccos(np.dot(p21, I1) / (np.linalg.norm(p21) * np.linalg.norm(I1)))
        theta2 = np.arccos(np.dot(p22, I1) / (np.linalg.norm(p22) * np.linalg.norm(I1)))
        theta = np.arccos(np.dot(p21, p22) / (np.linalg.norm(p21) * np.linalg.norm(p22)))
        I1inArc2 = np.abs(theta - theta1 - theta2) < 0.000001

        theta1 = np.arccos(np.dot(p11, I2) / (np.linalg.norm(p11) * np.linalg.norm(I2)))
        theta2 = np.arccos(np.dot(p12, I2) / (np.linalg.norm(p12) * np.linalg.norm(I2)))
        theta = np.arccos(np.dot(p11, p12) / (np.linalg.norm(p11) * np.linalg.norm(p12)))
        I2inArc1 = np.abs(theta - theta1 - theta2) < 0.000001

        theta1 = np.arccos(np.dot(p21, I2) / (np.linalg.norm(p21) * np.linalg.norm(I2)))
        theta2 = np.arccos(np.dot(p22, I2) / (np.linalg.norm(p22) * np.linalg.norm(I2)))
        theta = np.arccos(np.dot(p21, p22) / (np.linalg.norm(p21) * np.linalg.norm(p22)))
        I2inArc2 = np.abs(theta - theta1 - theta2) < 0.000001

        if I1inArc1 and I1inArc2:
            I1 = I1 * r
            intersections.append(I1)
        if I2inArc1 and I2inArc2:
            I2 = I2 * r
            intersections.append(I2)

intersections = pv.PolyData(intersections)
intersections["Labels"] = pillars
pl.add_point_labels(intersections, "Labels", point_color="0xFF0000", point_size=8, font_size=12)

print(intersections.n_points)

"""
Add arrow-style axes
"""
pl.add_axes()

# trans = pv.Transform().scale(2)
# axes = pv.AxesActor()
# axes.UseBoundsOff()
# axes.SetUserMatrix(pv.vtkmatrix_from_array(trans.matrix))
# pl.add_actor(axes)

pl.show()