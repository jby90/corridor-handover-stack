import numpy as np
from research.physical_clearance_audit_v1.geometry import sphere_box_gap, sphere_line_gap


def test_box_faces_corner_and_inside():
    positions = np.array([[.7, 0.], [.63, 1.54], [0., 0.]])
    np.testing.assert_allclose(sphere_box_gap(positions, np.zeros(2), 0.), [.03, -.02, -.67], atol=1e-14)


def test_rotation_translation_and_segment_endpoints():
    angle = .7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.array([[.8, 1.7], [-.8, -.1]])
    center = np.array([.4, -.9])
    np.testing.assert_allclose(sphere_box_gap(points @ rotation.T + center, center, angle),
        sphere_box_gap(points, np.zeros(2), 0.), atol=1e-14)
    np.testing.assert_allclose(sphere_line_gap(np.array([[0., .1], [3.3, .4]]), np.zeros(2), 0.), [.03, .43])
