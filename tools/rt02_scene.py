"""Trace a local RT02 dump and compare it with the raster depth from the same frame.

Requires NumPy and Pillow. Keep the dump and all outputs under the repository's real build directory.
"""
import argparse
import csv
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

LIMIT_DRAWS = 1024
LIMIT_TRIANGLES = 262144
DEPTH_MATCH = 3e-6
TERRAIN = '13367fde95c1730c'
RIGID = '5882da1810e8f1b9'
CAMERA_FAMILIES = {TERRAIN, RIGID}


@dataclass
class Draw:
    record: dict[str, str]
    camera: np.ndarray
    projection: np.ndarray
    viewport: np.ndarray
    points: np.ndarray
    object_rows: bytes
    uv: np.ndarray | None = None

    def field(self, name):
        return int(self.record[name])

    @property
    def vp(self):
        return self.projection @ self.camera

    @property
    def shadow(self):
        return self.field('w') == 800 and self.field('h') == 800


def homogeneous(points):
    return np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)


def divide(points):
    if not np.all(np.isfinite(points)) or np.any(np.abs(points[..., 3]) < 1e-9):
        raise ValueError('cannot divide a non-finite or direction-only position')
    return points[..., :3] / points[..., 3:4]


def read_capture(folder, *, stem="rt02"):
    if stem not in ("rt02", "rt04"):
        raise ValueError("unknown geometry capture format")
    draws = []
    reserved = 0
    last_index = -1
    with (folder / f'{stem}.csv').open(newline='') as table:
        for record in csv.DictReader(table):
            index, size = int(record['draw']), int(record['clip_bytes'])
            width = 8 if stem == 'rt04' and int(record.get('masked', 0)) else 4
            if index <= last_index or index >= LIMIT_DRAWS or size <= 0 or size % (12 * width):
                raise ValueError('invalid draw ordinal or extent')
            last_index = index
            reserved += size
            if reserved > 32 << 20:
                raise ValueError('capture exceeds its position budget')
            positions_path = folder / f'{stem}-{index:03}.clip'
            uniform_path = folder / f'{stem}-{index:03}.ubo'
            if positions_path.stat().st_size != size or uniform_path.stat().st_size != 352:
                raise ValueError(f'bad capture size for draw {index}')
            vertices = np.fromfile(positions_path, '<f4').astype('f8').reshape(-1, 3, width)
            clip = vertices[..., :4]
            uv = vertices[..., 4:6] if width == 8 else None
            raw = uniform_path.read_bytes()
            block = np.frombuffer(raw, dtype='<f4').astype('f8').reshape(-1, 4)
            if not int(record['have']) & 1:
                raise ValueError(f'no camera snapshot for draw {index}')
            camera = np.eye(4)
            camera[:3] = block[:3]
            projection = block[7:11]
            vp = projection @ camera
            if not np.allclose(vp, block[3:7], atol=.003, rtol=2e-6):
                raise ValueError(f'camera matrices disagree for draw {index}')
            points = divide(clip @ np.linalg.inv(vp).T)
            if np.max(np.abs(points)) > 1e6:
                raise ValueError(f'out-of-range world coordinates for draw {index}')
            viewport = np.array([float(record[k]) for k in ('x', 'y', 'vpw', 'vph', 'near', 'far')])
            if not np.all(np.isfinite(viewport)) or np.any(viewport[2:4] == 0) or viewport[4] == viewport[5]:
                raise ValueError(f'invalid viewport for draw {index}')
            draws.append(Draw(record, camera, projection, viewport, points, raw[288:], uv))
    return draws


def combine(draws, anchor):
    triangles = []
    sources = []
    seen = {}
    duplicates = 0
    for draw in draws:
        key = tuple(draw.record[k] for k in ('shader', 'ib', 'vb', 'vbsize', 'va', 'stride', 'count',
                                            'itype', 'base', 'instance', 'instances', 'restart'))
        key += (draw.object_rows,)
        previous = seen.setdefault(key, [])
        if any(old.shape == draw.points.shape and np.allclose(old, draw.points, atol=.001, rtol=0)
               for old in previous):
            duplicates += 1
            continue
        previous.append(draw.points)
        points = (draw.points - anchor).astype('<f4')
        area = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        valid = np.any(area != 0, axis=1)
        triangles.append(points[valid])
        sources.extend((draw, int(prim)) for prim in np.flatnonzero(valid))
    if not sources or len(sources) > LIMIT_TRIANGLES:
        raise ValueError(f'scene has {len(sources)} triangles')
    print(f'{len(draws)} admitted draws, {duplicates} duplicate draws, {len(sources)} triangles')
    return np.concatenate(triangles), sources


def path_in_build(path):
    root = Path(__file__).resolve().parents[1] / 'build'
    if root.is_symlink() or root.is_junction():
        raise ValueError('RT02 build root must be a real directory')
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('dump and output must stay in the repository build directory')
    return resolved


def trace(exe, out, tag, triangles, rays):
    if any(separator in tag for separator in ('/', '\\', ':')):
        raise ValueError('RT02 output tag must be a file name')
    out = path_in_build(out)
    data = out / f'{tag}.rt02'
    results = out / f'{tag}.hits'
    with data.open('xb') as f:
        f.write(struct.pack('<4sIII', b'RT02', len(triangles), len(rays), 0))
        triangles.astype('<f4', copy=False).tofile(f)
        rays.astype('<f4', copy=False).tofile(f)
    env = dict(os.environ, TOTK_VK_RAY_QUERY='1', TOTK_RT02_INPUT=str(data), TOTK_RT02_OUTPUT=str(results))
    subprocess.run([str(exe), '--probe-ray-scene'], env=env, check=True)
    if results.stat().st_size != 8 * len(rays):
        raise ValueError('unexpected ray result size')
    return np.fromfile(results, [('index', '<u4'), ('t', '<f4')])


def raster_depth(folder, draw):
    w, h = draw.field('w'), draw.field('h')
    path = folder / f"pass_{draw.field('pass'):04d}_td_{w}x{h}_126_d32f.raw"
    if path.stat().st_size != 4 * w * h:
        raise ValueError('unexpected raster depth size')
    return np.fromfile(path, dtype='<f4').reshape(h, w)


def ndc(draw, x, y):
    vx, vy, vw, vh, _, _ = draw.viewport
    return (x + .5 - vx) * 2 / vw - 1, (y + .5 - vy) * 2 / vh - 1


def pixel_world(draw, x, y, z):
    xy = ndc(draw, x, y)
    _, _, _, _, lo, hi = draw.viewport
    z = (z - lo) / (hi - lo)
    if draw.field('minus_w'):
        z = z * 2 - 1
    return divide(np.stack((*xy, z, np.ones_like(z)), axis=-1) @ np.linalg.inv(draw.vp).T)


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def surface_depth(depth):
    return (depth > 0) & (depth < 1)


def camera_view(exe, folder, out, batch, basis, anchor, tag):
    ref = next((d for d in reversed(batch) if np.array_equal(d.vp, basis.vp)), batch[-1])
    batch = [d for d in batch if d.field('pass') == ref.field('pass')]
    mesh, owners = combine(batch, anchor)
    device = raster_depth(folder, ref)
    # Every fourth pixel, selected on the original target rather than resizing its depth.
    yy, xx = np.indices((device.shape[0] // 4, device.shape[1] // 4))
    yy, xx = (4 * yy + 2).ravel(), (4 * xx + 2).ravel()
    raster = device[yy, xx]
    _, _, _, _, lo, hi = ref.viewport
    eye = np.linalg.inv(ref.camera)[:3, 3]
    first = pixel_world(ref, xx, yy, np.full_like(raster, lo))
    last = pixel_world(ref, xx, yy, np.full_like(raster, hi))
    # Clip-space order can be reversed by the projection.
    reverse = np.linalg.norm(last - eye, axis=1) < np.linalg.norm(first - eye, axis=1)
    near = np.where(reverse[:, None], last, first)
    segment = np.where(reverse[:, None], first - last, last - first)
    length = np.linalg.norm(segment, axis=1)
    rays = np.zeros((len(xx), 8), dtype='<f4')
    rays[:, :3] = near - anchor
    rays[:, 4:7] = segment / length[:, None]
    rays[:, 7] = length
    hit = trace(exe, out, tag, mesh, rays)
    ids = hit['index']
    valid = ids < len(owners)
    origin = rays[valid, :3]
    point = origin + hit['t'][valid, None] * rays[valid, 4:7] + anchor
    z = divide(homogeneous(point) @ ref.vp.T)[:, 2]
    if ref.field('minus_w'):
        z = z * .5 + .5
    z = lo + z * (hi - lo)
    reference = raster[valid]
    surface = surface_depth(reference)
    aligned = surface & surface_depth(z) & (np.abs(z - reference) <= DEPTH_MATCH)
    increasing = (lo < hi) != reverse[valid]
    closer = np.where(increasing, reference < z - DEPTH_MATCH, reference > z + DEPTH_MATCH)
    foreground = surface & closer
    px = np.zeros((len(xx), 3), dtype='u1')
    px[valid] = (216, 102, 48)
    px[np.flatnonzero(valid)[foreground]] = (39, 52, 65)
    px[np.flatnonzero(valid)[aligned]] = (56, 218, 111)
    Image.fromarray(px.reshape(device.shape[0] // 4, device.shape[1] // 4, 3)).save(out / f'{tag}.png')
    summary = (f'{tag} pass {ref.field("pass")}, {int(valid.sum())} hits, '
               f'{int(aligned.sum())} raster-aligned, {int(foreground.sum())} occluded')
    if not aligned.any():
        print(summary)
        return
    i = np.flatnonzero(aligned)[np.count_nonzero(aligned) // 2]
    j = np.flatnonzero(valid)[i]
    source, triangle = owners[ids[j]]
    distance = np.linalg.norm(point[i] - eye)
    print(f'{summary}, sample {xx[j]},{yy[j]} depth {z[i]:.8f}/{reference[i]:.8f}, '
          f'ray {distance:.5f} m, draw {source.field("draw")} triangle {triangle}')


def offscreen(draw, camera):
    clip = homogeneous(draw.points) @ camera.vp.T
    return any(np.all(sign * clip[..., axis] - clip[..., 3] > .1) for axis in (0, 1) for sign in (-1, 1))


def ray_distances(origin, direction, triangles):
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    q = np.cross(direction, second)
    d = np.einsum('ij,ij->i', first, q)
    inverse = np.divide(1., d, out=np.zeros_like(d), where=np.abs(d) > 1e-10)
    edge = origin - triangles[:, 0]
    u = inverse * np.einsum('ij,ij->i', edge, q)
    crossed = np.cross(edge, first)
    v = inverse * (crossed @ direction)
    t = inverse * np.einsum('ij,ij->i', second, crossed)
    solid = (np.abs(d) > 1e-10) & (u > 1e-4) & (v > 1e-4) & (u + v < .9999) & (t > .05) & (t < 20.)
    return np.where(solid, t, np.inf)


def caster_view(exe, folder, out, draws, camera, anchor, pixel):
    x, y = pixel
    depth = raster_depth(folder, camera)
    if not (0 <= y < depth.shape[0] and 0 <= x < depth.shape[1] and surface_depth(depth[y, x])):
        raise ValueError('receiver needs a visible depth sample')
    receiver = pixel_world(camera, x, y, depth[y, x]) - anchor
    mesh, owners = combine([draw for draw in draws if draw.shadow], anchor)
    known = {}
    for draw, i in owners:
        if draw.field('draw') not in known:
            known[draw.field('draw')] = offscreen(draw, camera)
    off = np.array([known[d.field('draw')] for d, _ in owners])
    centers = mesh.mean(axis=1)
    dist = np.linalg.norm(centers - receiver, axis=1)
    eligible = np.flatnonzero(off & (dist > 1) & (dist < 18))
    order = eligible[np.argsort(dist[eligible], kind='stable')[:128]]
    for candidate in order:
        direction = unit(centers[candidate] - receiver).astype('<f4')
        t = ray_distances(receiver.astype('<f4'), direction, mesh)
        first = int(np.argmin(t))
        if np.isfinite(t[first]) and off[first]:
            break
    else:
        raise ValueError('no aimed ray from this receiver reaches an off-camera caster')
    sample = np.array([[*receiver, .05, *direction, 20.]], dtype='<f4')
    hit = trace(exe, out, 'caster', mesh, sample)[0]
    index = hit['index']
    if index >= len(owners) or not off[index] or not abs(hit['t'] - t[first]) <= .002:
        raise ValueError('GPU cast differs from the CPU intersection or hits camera-visible geometry')
    draw, primitive = owners[index]
    print(f'receiver {x},{y} in pass {camera.field("pass")}, aimed ray {hit["t"]:.6f} m, '
          f'shadow pass {draw.field("pass")} layer {draw.field("layer")}, '
          f'fence {draw.field("fence")} draw {draw.field("draw")} primitive {primitive}, '
          f'index address 0x{draw.record["ib"]}, vertex address 0x{draw.record["vb"]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dump', type=Path)
    ap.add_argument('exe', type=Path)
    ap.add_argument('out', type=Path, help='new local directory under build/')
    ap.add_argument('--receiver', nargs=2, type=int, metavar=('X', 'Y'), help='also aim a ray at a shadow caster')
    args = ap.parse_args()
    try:
        dump = path_in_build(args.dump)
        out = path_in_build(args.out)
    except ValueError as error:
        ap.error(str(error))
    draws = read_capture(dump)
    batches = {tag: [d for d in draws if d.record['shader'] == tag] for tag in (TERRAIN, RIGID)}
    camera_draws = batches[TERRAIN] or batches[RIGID]
    if not camera_draws:
        ap.error('capture has no supported camera draws')
    camera = camera_draws[0]
    anchor = np.linalg.inv(camera.camera)[:3, 3]
    out.mkdir(parents=True, exist_ok=False)
    for family, batch in batches.items():
        if batch:
            camera_view(args.exe.resolve(), dump, out, batch, camera, anchor, family)
    if args.receiver is not None:
        caster_view(args.exe.resolve(), dump, out, draws, camera, anchor, args.receiver)


if __name__ == '__main__':
    main()
