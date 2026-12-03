"""Check RT04 motion using three captures of one scene and a Vulkan scene probe."""

import argparse
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from rt02_scene import (DEPTH_MATCH, divide, homogeneous, path_in_build, pixel_world, raster_depth,
                        read_capture, surface_depth, trace)
from rt03_shadows import make_rays, read_lighting, receiver_geometry


RIGID_CAMERA = '5882da1810e8f1b9'
RIGID_CASCADE = {'71b358342e443a53', 'e73249e3045a352e'}
SKINNED_CAMERA = '881a1b9d43b264cf'
SKINNED_CASCADE = {'e279ec1dc32cd427'}
DRAW_BINDINGS = ('ib', 'vb', 'vbsize', 'va', 'stride', 'prim', 'itype', 'count', 'base',
                 'instance', 'instances', 'restart', 'shape', 'skeleton', 'skeleton_size', 'fence')
POSITION_TOLERANCE = .002


def caster_pair(draws, index, camera_shader, shadow_shaders):
    camera = next(d for d in draws if d.field('draw') == index)
    if camera.record['shader'] != camera_shader or not camera.field('have') & 8:
        raise ValueError(f'draw {index} has no RT04 camera geometry and shape origin')
    for shadow in draws:
        if shadow.record['shader'] not in shadow_shaders or not shadow.field('have') & 8:
            continue
        if (not all(shadow.record[key] == camera.record[key] for key in DRAW_BINDINGS) or
                camera.object_rows != shadow.object_rows or camera.points.shape != shadow.points.shape):
            continue
        error = np.max(np.abs(camera.points - shadow.points))
        if error <= POSITION_TOLERANCE:
            print(f'draw {index} camera and cascade {shadow.field("draw")} agree within {error:.6f} m')
            return camera, shadow
    raise ValueError(f'no same-frame cascade geometry for draw {index}')


def rigid_geometry(draw, anchor):
    matrix = np.frombuffer(draw.object_rows, '<f4')[:12].reshape(3, 4).astype('f8')
    origin = np.array([float(draw.record[f'origin_{axis}']) for axis in 'xyz'])
    matrix[:, 3] += origin - anchor
    local = (draw.points - anchor - matrix[:, 3]) @ np.linalg.inv(matrix[:, :3]).T
    if not np.all(np.isfinite(local)):
        raise ValueError('non-finite object-space rigid positions')
    return local, matrix


def verify_depth(exe, folder, out, tag, camera, anchor, *, step=1):
    vp = camera.vp
    clip = homogeneous(camera.points) @ vp.T
    if np.any(clip[..., 3] <= 0):
        raise ValueError('motion witness crosses the camera plane')
    xy = divide(clip)[..., :2].reshape(-1, 2)
    vx, vy, w, h, lo, hi = camera.viewport
    image = raster_depth(folder, camera)
    pixels = .5 * (xy + 1) * [w, h] + [vx, vy]
    left, top = np.maximum(np.floor(pixels.min(axis=0)).astype(int), 0)
    right, bottom = np.minimum(np.ceil(pixels.max(axis=0)).astype(int), image.shape[::-1])
    xs = np.arange(left + (step // 2 - left) % step, right, step)
    ys = np.arange(top + (step // 2 - top) % step, bottom, step)
    if not 0 < len(xs) * len(ys) <= 131072:
        raise ValueError('motion witness exceeds the visible test crop')
    xx, yy = np.meshgrid(xs, ys)
    x, y = xx.ravel(), yy.ravel()
    near = pixel_world(camera, x, y, np.full(len(x), lo))
    far = pixel_world(camera, x, y, np.full(len(x), hi))
    eye = np.linalg.inv(camera.camera)[:3, 3]
    if np.linalg.norm(far[0] - eye) < np.linalg.norm(near[0] - eye):
        near, far = far, near
    segment = far - near
    length = np.linalg.norm(segment, axis=1)
    rays = np.column_stack((near - anchor, np.zeros(len(x)), segment / length[:, None], length))
    hits = trace(exe, out, tag, camera.points - anchor, rays)
    hit = hits['index'] < len(camera.points)
    points = near[hit] + rays[hit, 4:7] * hits['t'][hit, None]
    depth = divide(homogeneous(points) @ vp.T)[:, 2]
    if camera.field('minus_w'):
        depth = .5 * depth + .5
    depth = lo + depth * (hi - lo)
    raster = image[y[hit], x[hit]]
    surface = surface_depth(raster)
    aligned = surface & (np.abs(depth - raster) <= DEPTH_MATCH)
    near_clip = vp @ homogeneous(near[0])
    far_clip = vp @ homogeneous(far[0])
    increasing = (near_clip[2] / near_clip[3] < far_clip[2] / far_clip[3]) == (lo < hi)
    occluded = surface & (raster < depth - DEPTH_MATCH if increasing else raster > depth + DEPTH_MATCH)
    # Vulkan rasterization snaps edges to subpixel precision. Keep these boundary samples out of the D32 check.
    tris = .5 * (xy.reshape(-1, 3, 2)[hits['index'][hit]] + 1) * [w, h] + [vx, vy]
    edges = np.roll(tris, -1, axis=1) - tris
    offsets = np.column_stack((x[hit] + .5, y[hit] + .5))[:, None] - tris
    cross = edges[..., 0] * offsets[..., 1] - edges[..., 1] * offsets[..., 0]
    edge = np.any(np.abs(cross) <= np.linalg.norm(edges, axis=-1) / 16, axis=1)
    if not hit.any() or not np.all(aligned | occluded | edge):
        raise ValueError(f'{tag} has unexplained raster depth')
    edges_only = (edge & ~(aligned | occluded)).sum()
    print(f'{tag}: {aligned.sum()} raster-aligned, {occluded.sum()} foreground-occluded, {edges_only} edge pixels')
    return int(aligned.sum())


def sun_rays(folder, draws, near_mesh, anchor, *, skinned):
    camera, _, sun, lo, hi, device, linear = read_lighting(folder, draws)
    if sun[1] <= .05:
        raise ValueError('motion witness needs an elevated sun')
    eye = np.linalg.inv(camera.camera)[:3, 3]
    slope = sun[[0, 2]] / sun[1]
    mesh = near_mesh.points.reshape(-1, 3) - eye
    # A posed actor can put a foot below the receiver while the rest of the mesh still casts onto it.
    height = mesh[:, 1].max() if skinned else mesh[:, 1].min()
    projected = mesh[:, [0, 2]] - mesh[:, 1, None] * slope
    lower, upper = projected.min(axis=0) - .03, projected.max(axis=0) + .03
    rays = []
    for top in range(0, device.shape[0], 64):
        xx, yy = np.meshgrid(np.arange(device.shape[1]), np.arange(top, min(top + 64, device.shape[0])))
        p, normals, valid = receiver_geometry(camera, device, linear, lo, hi, xx.ravel(), yy.ravel())
        shadow_plane = p[:, [0, 2]] - p[:, 1, None] * slope
        valid &= np.all((lower <= shadow_plane) & (shadow_plane <= upper), axis=1)
        valid &= p[:, 1] + .025 < height
        chunk, _ = make_rays(p[valid] + eye - anchor, normals[valid], sun)
        rays.append(chunk)
    result = np.concatenate(rays)
    if not 0 < len(result) <= 131072:
        raise ValueError('motion witness has no usable receiver batch')
    return result


def trace_sequence(exe, out, name, frames):
    data = out / f'{name}.rt04'
    result = out / f'{name}.hits'
    ray_count = max(len(rays) for _, _, rays in frames)
    miss = np.array([0, 0, 0, 0, 0, 0, -1, .001], dtype='<f4')
    with data.open('xb') as file:
        file.write(struct.pack('<4sIII', b'RT04', max(len(mesh) for mesh, _, _ in frames),
                               ray_count, len(frames)))
        for geometry, matrix, rays in frames:
            file.write(struct.pack('<II12f', 1, len(geometry), *matrix.ravel()))
            geometry.astype('<f4', copy=False).tofile(file)
            rays.astype('<f4', copy=False).tofile(file)
            np.broadcast_to(miss, (ray_count - len(rays), 8)).tofile(file)
    env = dict(os.environ, TOTK_VK_RAY_QUERY='1', TOTK_RT02_INPUT=str(data), TOTK_RT02_OUTPUT=str(result))
    subprocess.run([str(exe), '--probe-ray-scene'], env=env, cwd=exe.parent, check=True)
    return np.fromfile(result, [('index', '<u4'), ('distance', '<f4')]).reshape(len(frames), ray_count)


def verify_edge_hits(rays, triangles, indices, distances):
    """A quantized pose can flip only hits close to a projected triangle edge."""
    if not len(indices):
        return
    points = rays[:, :3] + rays[:, 4:7] * distances[:, None]
    hit_triangles = triangles[indices]
    edge = np.roll(hit_triangles, -1, axis=1) - hit_triangles
    offset = points[:, None, :] - hit_triangles
    direction = rays[:, None, 4:7]
    edge -= direction * np.sum(edge * direction, axis=2, keepdims=True)
    offset -= direction * np.sum(offset * direction, axis=2, keepdims=True)
    lengths_squared = np.sum(edge * edge, axis=2)
    t = np.sum(edge * offset, axis=2) / np.where(lengths_squared > 0, lengths_squared, 1.)
    edge_distances = np.linalg.norm(offset - np.clip(t, 0., 1.)[..., None] * edge, axis=2)
    if np.any(edge_distances.min(axis=1) > POSITION_TOLERANCE):
        raise ValueError('rigid motion changed a ray hit away from a triangle edge')


def verify_deformation(samples):
    # Strip out the best proper rotation and translation over the entire matched vertex stream.
    # A world-space displacement of articulated geometry alone can come from a single bone.
    for before, after in zip(samples, samples[1:]):
        a = before[3].points.reshape(-1, 3)
        b = after[3].points.reshape(-1, 3)
        layout = ('prim', 'itype', 'count', 'base', 'va', 'stride', 'skeleton_size')
        if a.shape != b.shape or any(before[3].record[key] != after[3].record[key] for key in layout):
            raise ValueError('deformation comparison requires a matching topology')
        a = a - a.mean(axis=0)
        b = b - b.mean(axis=0)
        left, _, right = np.linalg.svd(a.T @ b)
        signs = np.array([1., 1., np.linalg.det(left @ right)])
        error = np.linalg.norm(a @ ((left * signs) @ right) - b, axis=1)
        residual = error.max()
        if residual <= 2 * POSITION_TOLERANCE:
            raise ValueError(f'{before[0].name} to {after[0].name} shows no resolved deformation')
        print(f'{before[0].name} to {after[0].name}: {residual:.4f} m after removing rigid motion')


def verify_motion(exe, out, samples, *, skinned):
    name = 'skinned' if skinned else 'rigid'
    if skinned:
        verify_deformation(samples)
    anchor = np.linalg.inv(samples[0][2].camera)[:3, 3]
    meshes, sequence = [], []
    aligned = 0
    for i, (folder, draws, camera, shadow) in enumerate(samples):
        # Large multi-joint meshes use a fixed grid across their raster footprint.
        step = 8 if skinned and len(camera.points) > 1024 else 1
        matches = verify_depth(exe, folder, out, f'{name}-{i}-depth', camera, anchor, step=step)
        if skinned and not matches:
            raise ValueError(f'{name} frame {i} has no visible raster-depth witness')
        aligned += matches
        rays = sun_rays(folder, draws, shadow, anchor, skinned=skinned)
        if skinned:
            mesh, matrix = shadow.points - anchor, np.eye(4)[:3]
        else:
            mesh, matrix = rigid_geometry(shadow, anchor)
            if meshes and (mesh.shape != meshes[0].shape or
                           np.max(np.abs(mesh - meshes[0])) > POSITION_TOLERANCE):
                raise ValueError('rigid positions changed in object space')
        meshes.append(mesh)
        sequence.append((mesh if skinned or not i else mesh[:0], matrix, rays))
    if not aligned:
        raise ValueError(f'{name} has no visible raster-depth witness across the turn')
    movement = [np.linalg.norm(sample[3].points - samples[0][3].points, axis=-1).max() for sample in samples[1:]]
    if not all(value > .01 for value in movement):
        raise ValueError(f'{name} witness did not move through the selected frames')

    result = trace_sequence(exe, out, name, sequence)
    for i, ((_, _, _, shadow), (_, _, rays)) in enumerate(zip(samples, sequence)):
        reference = trace(exe, out, f'{name}-{i}-world', shadow.points - anchor, rays)
        moving = result[i, :len(rays)]
        hits = reference['index'] < len(shadow.points)
        moved_hits = moving['index'] < len(shadow.points)
        common = hits & moved_hits
        agree = common & (np.abs(moving['distance'] - reference['t']) < .005)
        changed = (hits | moved_hits) & ~agree
        if not agree.any():
            raise ValueError(f'{name} frame {i} has no matching sunlight hits')
        if skinned and changed.any():
            raise ValueError(f'{name} frame {i} changed the recorded pose')
        if changed.any():
            # A ray near an edge can move to another surface behind it.
            first, second = changed & hits, changed & moved_hits
            matrix = sequence[i][1]
            transformed = meshes[0] @ matrix[:, :3].T + matrix[:, 3]
            verify_edge_hits(rays[first], shadow.points - anchor, reference['index'][first], reference['t'][first])
            verify_edge_hits(rays[second], transformed, moving['index'][second], moving['distance'][second])
        print(f'{name} frame {i}: {agree.sum()} matched sunlight hits, {changed.sum()} edge rays on {len(rays)} receivers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frame', nargs=3, metavar=('CAPTURE', 'RIGID_DRAW', 'SKINNED_DRAW'),
                        action='append', required=True)
    parser.add_argument('--posed-frame', nargs=2, metavar=('CAPTURE', 'DRAW'), action='append',
                        help='use a separate sequence for the genuinely deformed caster')
    args = parser.parse_args()
    if args.posed_frame and not 3 <= len(args.posed_frame) <= 16:
        parser.error('supply 3 to 16 ordered poses')
    if len(args.frame) != 3:
        parser.error('supply three ordered frames around the camera turn')
    exe, out = map(path_in_build, (args.exe, args.output))
    out.mkdir()
    rigid, skinned = [], []
    for capture, rigid_draw, skinned_draw in args.frame:
        folder = Path(capture).resolve(strict=True)
        draws = read_capture(folder, stem='rt04')
        rigid.append((folder, draws, *caster_pair(draws, int(rigid_draw), RIGID_CAMERA, RIGID_CASCADE)))
        if not args.posed_frame:
            skinned.append((folder, draws, *caster_pair(draws, int(skinned_draw), SKINNED_CAMERA, SKINNED_CASCADE)))
    for capture, draw in args.posed_frame or ():
        folder = Path(capture).resolve(strict=True)
        draws = read_capture(folder, stem='rt04')
        skinned.append((folder, draws, *caster_pair(draws, int(draw), SKINNED_CAMERA, SKINNED_CASCADE)))
    for name, samples in (('rigid', rigid), ('posed', skinned)):
        initial = samples[0][2].camera[:3, :3]
        final = samples[-1][2].camera[:3, :3]
        angle = np.degrees(np.arccos(np.clip((np.trace(initial @ final.T) - 1) * .5, -1, 1)))
        print(f'{name} first to last camera rotation: {angle:.2f} degrees')
    verify_motion(exe, out, rigid, skinned=False)
    verify_motion(exe, out, skinned, skinned=True)


if __name__ == '__main__':
    main()
