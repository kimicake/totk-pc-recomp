"""Original RT03 receiver and directional-ray cases. Supply a ray-capable totk.exe under build/."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from rt02_scene import Draw, offscreen, path_in_build, trace
from rt03_shadows import make_rays, normalized, receiver_geometry, sun_direction, sun_disk


def test_receivers():
    near, far, z = .1, 100., 2.
    projection = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -far / (far - near), -near * far / (far - near)],
                           [0, 0, -1, 0]])
    draw = Draw({'minus_w': '0'}, np.eye(4), projection, np.array([0, 8, 8, -8, 0, 1]), None, b'')
    linear = np.full((8, 8), (z - near) / (far - near), dtype='f4')
    device = np.full_like(linear, (projection[2, 2] * -z + projection[2, 3]) / z)
    device[4, 4] = 1
    linear[2, 5] *= 2
    points, normals, good = receiver_geometry(draw, device, linear, near, far,
                                               np.array([0, 4, 5]), np.array([0, 4, 2]))
    np.testing.assert_array_equal(good, [True, False, False])
    np.testing.assert_allclose(points[0], [-1.75, 1.75, -2], atol=1e-6)
    np.testing.assert_allclose(normals[0], [0, 0, 1], atol=1e-6)


def test_light():
    c4 = np.zeros((45, 4))
    c4[44, 1] = -.5
    view = np.eye(4)[[0, 2, 1, 3]]
    camera = Draw({}, np.eye(4), np.eye(4), None, None, b'')
    shadow = Draw({}, view, np.eye(4), None, None, b'')
    np.testing.assert_array_equal(sun_direction(c4, camera, [shadow]), [0, 1, 0])
    c4[44] = 0
    try:
        sun_direction(c4, camera, [shadow])
    except ValueError:
        pass
    else:
        raise AssertionError('a missing light must use raster fallback')


def test_intersections(exe):
    ground = np.array([[[-3, 0, -3], [0, 0, 3], [3, 0, -3]]], dtype='f4')
    caster = np.array([[[-1, 2, -1], [0, 2, 1], [1, 2, -1]]], dtype='f4')
    distant = caster + np.array([0, 70, 0], dtype='f4')
    off_camera = Draw({}, np.eye(4), np.eye(4), None, caster, b'')
    assert offscreen(off_camera, off_camera)
    positions = np.zeros((3, 3))
    normals = np.array([[0., 1, 0], [1, 0, 0], [0, -1, 0]])
    up, eligible = make_rays(positions, normals, np.array([0., 1, 0]))
    np.testing.assert_array_equal(eligible, [0])
    angled, _ = make_rays(positions[:1], normals[:1], normalized(np.array([1., 1, 0])))
    root = Path(__file__).resolve().parents[1] / 'build'
    path_in_build(root)
    with tempfile.TemporaryDirectory(dir=root, prefix='rt03-fixture-') as directory:
        out = Path(directory)
        samples = np.concatenate((up, angled))
        hits = trace(exe, out, 'off-camera', np.concatenate((ground, caster, distant)), samples)
        np.testing.assert_array_equal(hits['index'], [1, 0xffffffff])
        np.testing.assert_allclose(hits['t'][0], 1.98, atol=1e-5)
        hits = trace(exe, out, 'moved', np.concatenate((ground, caster + [3., 0, 0], distant)), up)
        np.testing.assert_array_equal(hits['index'], [0xffffffff])


def test_penumbra(exe):
    sun = np.array([0., 1, 0])
    directions = sun_disk(sun)
    x = np.linspace(-.25, .25, 201)
    ground = np.stack((x, np.zeros_like(x), np.zeros_like(x)), axis=1)
    hard, _ = make_rays(ground, np.repeat(sun[None, :], len(x), axis=0), sun)
    rays = np.repeat(hard[:, None, :], len(directions), axis=1)
    rays[:, :, 4:7] = directions
    root = path_in_build(Path(__file__).resolve().parents[1] / 'build')
    with tempfile.TemporaryDirectory(dir=root, prefix='rt03-penumbra-') as directory:
        counts = []
        for distance in (1., 32.):
            mesh = np.array([[[0, distance, -2], [3, distance, -2], [0, distance, 4]]], dtype='f4')
            ideal = rays[:, :, 0] + (distance - rays[:, :, 1]) * directions[:, 0] / directions[:, 1]
            hits = trace(exe, Path(directory), f'penumbra-{int(distance)}', mesh, rays.reshape(-1, 8))
            blocked = (hits['index'] == 0).reshape(ideal.shape)
            away_from_edge = abs(ideal) > 2e-6
            np.testing.assert_array_equal(blocked[away_from_edge], ideal[away_from_edge] > 0)
            count = blocked.sum(axis=1)
            assert count[0] == 0 and count[-1] == len(directions)
            counts.append(np.count_nonzero((count > 0) & (count < len(directions))))
        assert 0 < counts[0] < counts[1]
        print(f'partial penumbra samples near/far {counts[0]}/{counts[1]}')


if __name__ == '__main__':
    test_receivers()
    test_light()
    exe = path_in_build(Path(sys.argv[1]))
    test_intersections(exe)
    test_penumbra(exe)
    print('RT03 receiver, light, off-camera, self-intersection and bounded ray fixtures passed')
