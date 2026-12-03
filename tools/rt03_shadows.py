"""Trace directional visibility from a single local RT03 capture."""

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

from rt02_scene import (CAMERA_FAMILIES, combine, homogeneous, path_in_build,
                        pixel_world, read_capture, surface_depth, trace)

WIDTH, HEIGHT = 1600, 896
STEP = 4
MAX_DISTANCE = 64.
ORIGIN_OFFSET = .02
MIN_DISTANCE = .005
MIN_COSINE = .05
SUN_HALF_ANGLE_DEGREES = .2666
SUN_SAMPLES = 64
MAX_RAYS = 131072


def normalized(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 1e-12)


def sun_direction(c4, camera, shadow):
    # The light points into the scene in view space. The cascade's view axis points back toward it.
    toward = -c4[44, :3]
    sun = normalized(camera.camera[:3, :3].T @ toward)
    if np.linalg.norm(toward) <= 1e-6 or sun[1] <= 0 or not np.allclose(
            [sun @ normalized(draw.camera[2, :3]) for draw in shadow], 1., atol=2e-4, rtol=0):
        raise ValueError('no verified directional light for the captured cascades')
    return sun


def read_lighting(folder, draws):
    mode_path = folder / 'rt03-sun-mode.raw'
    if not mode_path.is_file() or mode_path.stat().st_size != 16 * 4:
        raise ValueError('no complete captured sunlight mode block')
    mode = np.fromfile(mode_path, '<f4')
    if not (mode[9] == 1 and mode[11] > 0 and mode[5] < 1 and mode[14] > 0):
        raise ValueError('captured lighting mode preserves raster visibility')
    with (folder / 'passes.txt').open() as f:
        lighting = [line.split()[2:] for line in f if line.startswith('  rt03 lighting ')]
    if len(lighting) != 1:
        raise ValueError(f'expected one verified lighting pass, found {len(lighting)}')
    ordinal, fence_word, fence, block_word, *words = lighting[0]
    if not re.fullmatch(r'[0-9]{4}', ordinal) or fence_word != 'fence' or block_word != 'c4' or len(words) != 180:
        raise ValueError('invalid lighting pass metadata')
    c4 = np.array([float.fromhex(word) for word in words]).reshape(45, 4)
    if not np.all(np.isfinite(c4)):
        raise ValueError('invalid lighting constants')
    ordered = [d for d in draws if d.field('fence') <= int(fence) and d.field('pass') < int(ordinal)]
    camera = next((d for d in reversed(ordered) if d.record['shader'] in CAMERA_FAMILIES
                   and np.array_equal(d.camera[:3], c4[:3]) and np.array_equal(d.projection, c4[7:11])
                   and np.array_equal(d.viewport, [0, HEIGHT, WIDTH, -HEIGHT, 0, 1])), None)
    if camera is None:
        raise ValueError('lighting uses a different camera or viewport from the admitted G-buffer draws')
    shadow = [d for d in ordered if d.shadow]
    if not shadow:
        raise ValueError('lighting frame has no admitted static casters')
    near, far = c4[14, :2]
    if not 0 < near < far:
        raise ValueError('invalid camera depth range')
    sun = sun_direction(c4, camera, shadow)

    def depth(kind):
        path = folder / f'rt03-{ordinal}-{kind}.raw'
        if path.stat().st_size != 4 * WIDTH * HEIGHT:
            raise ValueError(f'invalid {kind} depth size')
        return np.fromfile(path, '<f4').reshape(HEIGHT, WIDTH)

    return camera, shadow, sun, near, far, depth('device'), depth('linear')


def receiver_geometry(camera, device, linear, near, far, x, y):
    # Use linear depth for sub-pixel slope precision. D32 rejects stale or cleared R32F samples.
    eye = np.linalg.inv(camera.camera)[:3, 3]
    vp = camera.vp
    clip_eye = vp @ homogeneous(eye)
    coords = [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
    points, ranges, valid = [], [], []
    for px, py in coords:
        px = px.clip(0, device.shape[1] - 1)
        py = py.clip(0, device.shape[0] - 1)
        raw = linear[py, px].astype('f8')
        slope = pixel_world(camera, px, py, np.full(len(px), .5)) - eye
        slope /= (-slope @ camera.camera[2, :3])[:, None]
        z = np.where(surface_depth(raw), raw * (far - near) + near, near)
        p = slope * z[:, None]
        clip = p @ vp[:, :3].T + clip_eye
        expected = clip[:, 2] / clip[:, 3]
        if camera.field('minus_w'):
            expected = .5 * expected + .5
        drawn = device[py, px]
        valid.append(surface_depth(raw) & surface_depth(drawn) & (np.abs(expected - drawn) <= 2e-7))
        points.append(p)
        ranges.append(z)
    center, left, right, top, bottom = points
    dz = np.abs(np.array(ranges[1:]) - ranges[0])
    usable = np.asarray(valid[1:]) & (dz < np.maximum(.03, .02 * ranges[0]))
    usable[0] &= x > 0
    usable[1] &= x < device.shape[1] - 1
    usable[2] &= y > 0
    usable[3] &= y < device.shape[0] - 1
    dz = np.where(usable, dz, np.inf)
    dx = np.where((dz[0] < dz[1])[:, None], center - left, right - center)
    dy = np.where((dz[2] < dz[3])[:, None], center - top, bottom - center)
    normal = normalized(np.cross(dx, dy))
    normal = np.where((np.sum(normal * center, axis=1) > 0)[:, None], -normal, normal)
    keep = valid[0] & (usable[0] | usable[1]) & (usable[2] | usable[3]) & np.any(normal != 0, axis=1)
    keep &= ranges[0] <= MAX_DISTANCE
    return center, normal, keep


def make_rays(position, normal, sun):
    lit = normal @ sun > MIN_COSINE
    selected = np.flatnonzero(lit)
    rays = np.empty((len(selected), 8), dtype='<f4')
    rays[:, :3] = position[lit] + ORIGIN_OFFSET * normal[lit]
    rays[:, 3] = MIN_DISTANCE
    rays[:, 4:7] = sun
    rays[:, 7] = MAX_DISTANCE
    return rays, selected


def sun_disk(sun):
    axis = np.eye(3)[np.argmin(np.abs(sun))]
    tangent = normalized(np.cross(sun, axis))
    bitangent = np.cross(sun, tangent)
    sample = np.arange(SUN_SAMPLES)
    radius = np.sqrt((sample + .5) / SUN_SAMPLES) * np.tan(np.deg2rad(SUN_HALF_ANGLE_DEGREES))
    angle = sample * (np.pi * (3 - np.sqrt(5)))
    return normalized(sun + (radius * np.cos(angle))[:, None] * tangent +
                      (radius * np.sin(angle))[:, None] * bitangent)


def trace_hits(exe, out, tag, triangles, rays):
    hit = trace(exe, out, tag, triangles, rays)
    ids = hit['index']
    blocked = ids < len(triangles)
    if np.any(ids[~blocked] != np.iinfo('u4').max) or np.any(
            ~(np.isfinite(hit['t'][blocked]) & (hit['t'][blocked] >= MIN_DISTANCE - 1e-7) &
              (hit['t'][blocked] <= MAX_DISTANCE))):
        raise ValueError('invalid ray results')
    return hit, blocked


def save_mask(out, valid, visibility, distance, shape, stem='directional'):
    channels = np.stack((valid, distance, visibility), axis=-1).astype('<f4')
    np.save(out / f'{stem}-mask.npy', channels.reshape(*shape, 3), allow_pickle=False)
    image = np.full((len(valid), 3), (46, 52, 66), dtype='u1')
    image[valid] = np.rint(visibility[valid, None] * 255).astype('u1')
    Image.fromarray(image.reshape(*shape, 3)).save(out / f'{stem}-visibility.png')


def reference_mask(exe, out, rect, camera, sun, near, far, device, linear, triangles):
    x0, y0, width, height = rect
    y, x = (a.ravel() for a in np.indices((height, width)))
    position, normal, receiver = receiver_geometry(camera, device, linear, near, far, x + x0, y + y0)
    central, chosen = make_rays(position[receiver], normal[receiver], sun)
    eligible = np.flatnonzero(receiver)[chosen]
    valid = np.zeros(len(x), dtype=bool)
    visibility = np.full(len(x), np.nan, dtype='f4')
    distance = visibility.copy()
    if len(central):
        rays = np.repeat(central[:, None, :], SUN_SAMPLES, axis=1)
        rays[:, :, 4:7] = sun_disk(sun)
        hit, blocked = trace_hits(exe, out, 'reference', triangles, rays.reshape(-1, 8))
        count = blocked.reshape(-1, SUN_SAMPLES).sum(axis=1)
        distances = np.where(blocked, hit['t'], np.inf).reshape(-1, SUN_SAMPLES).min(axis=1)
        valid[eligible] = True
        visibility[eligible] = 1 - count / SUN_SAMPLES
        distance[eligible] = np.where(count, distances, np.nan)
        partial = np.count_nonzero((count > 0) & (count < SUN_SAMPLES))
        print(f'{SUN_SAMPLES} sun samples per pixel, {len(eligible)} eligible reference pixels, {partial} partial shadows')
    save_mask(out, valid, visibility, distance, (height, width), 'reference')


def run(folder, exe, out, reference=None):
    shape = HEIGHT // STEP, WIDTH // STEP
    y, x = (a.ravel() * STEP + STEP // 2 for a in np.indices(shape))
    valid = np.zeros(len(x), dtype=bool)
    visibility = np.full(len(x), np.nan, dtype='f4')
    distance = visibility.copy()
    try:
        camera, shadow, sun, near, far, device, linear = read_lighting(folder, read_capture(folder))
    except ValueError as error:
        if reference:
            raise ValueError(f'cannot trace the requested reference: {error}') from error
        print(f'raster fallback: {error}')
        save_mask(out, valid, visibility, distance, shape)
        return

    position, normal, receiver = receiver_geometry(camera, device, linear, near, far, x, y)
    rays, selected = make_rays(position[receiver], normal[receiver], sun)
    pixels = np.flatnonzero(receiver)[selected]
    if len(rays) or reference:
        anchor = np.linalg.inv(camera.camera)[:3, 3]
        triangles, owners = combine(shadow, anchor)
    if len(rays):
        hit, blocked = trace_hits(exe, out, 'directional', triangles, rays)
        ids = hit['index']
        valid[pixels] = True
        distance[pixels[blocked]] = hit['t'][blocked]
        visibility[pixels] = ~blocked
        clip = homogeneous(triangles[ids[blocked]] + anchor) @ camera.vp.T
        # A primitive can be outside a side plane even when its draw contains visible triangles.
        off = np.zeros(len(clip), dtype=bool)
        for axis in (0, 1):
            for sign in (-1, 1):
                off |= np.all(sign * clip[..., axis] > clip[..., 3] + .01, axis=1)
        off_hits = np.flatnonzero(blocked)[off]
        print(f'{blocked.sum()} ray hits, {len(off_hits)} from entirely off-camera triangles')
        if len(off_hits):
            i = off_hits[len(off_hits) // 2]
            draw, prim = owners[ids[i]]
            pix = pixels[i]
            print(f'pixel {x[pix]},{y[pix]} hit static draw {draw.field("draw")}, '
                  f'pass {draw.field("pass")}, triangle {prim} at {hit["t"][i]:.4f} m')
    print(f'sun {sun}, {receiver.sum()} depth and normal matches, {valid.sum()} eligible rays, '
          f'{len(x) - valid.sum()} raster fallback samples')
    save_mask(out, valid, visibility, distance, shape)
    if reference:
        reference_mask(exe, out, reference, camera, sun, near, far, device, linear, triangles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('exe', type=Path)
    parser.add_argument('output', type=Path, help='a new directory under build/')
    parser.add_argument('--reference', nargs=4, type=int, metavar=('X', 'Y', 'W', 'H'),
                        help='trace a full-resolution crop with a 64-sample sun disk')
    args = parser.parse_args()
    if args.reference:
        x, y, width, height = args.reference
        if (min(x, y) < 0 or min(width, height) < 1 or x + width > WIDTH or y + height > HEIGHT or
                width * height * SUN_SAMPLES > MAX_RAYS):
            parser.error('reference crop is outside the scene or exceeds the ray budget')
    try:
        capture, exe, out = map(path_in_build, (args.capture, args.exe, args.output))
        out.mkdir(parents=True, exist_ok=False)
        run(capture, exe, out, args.reference)
    except (OSError, ValueError) as error:
        parser.exit(1, f'rt03: {error}\n')


if __name__ == '__main__':
    main()
