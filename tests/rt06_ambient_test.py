"""Calibrate RT06's bounded cosine samples against original geometry and Vulkan ray queries."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rt02_scene import ray_distances, trace


def quad(a, b, c, d):
    return [[a, b, c], [a, c, d]]


def fixture(exe, output):
    shader = Path(__file__).resolve().parents[1] / "runtime/shaders/sun_visibility.comp"
    source = shader.read_text(encoding="utf-8")
    radius = float(re.search(r"const float AMBIENT_RADIUS = ([\d.]+);", source)[1])
    samples = int(re.search(r"const int AMBIENT_SAMPLES = (\d+);", source)[1])
    assert samples >= 4 and radius > 0.4

    # Y-up plane. The shader folds fixed world-space axes into its hemisphere.
    plane = quad((-8, 0, -8), (-8, 0, 8), (8, 0, 8), (8, 0, -8))
    corner = quad((.25, 0, -3), (.25, 3, -3), (.25, 3, 3), (.25, 0, 3))
    # A narrow obstacle off the right edge of the camera frustum.
    side = quad((.36, 0, -.36), (.36, .65, -.36), (.36, .65, .36), (.36, 0, .36))
    distant = (np.asarray(corner) + [radius, 0, 0]).tolist()
    seam_blocker = quad((.36, 0, -.22), (.36, .65, -.22), (.36, .65, .22), (.36, 0, .22))
    index = np.arange(samples)
    y = (index + .5) / samples
    phi = index * 2.39996323
    r = np.sqrt(1 - y * y)
    axes = np.stack((r * np.cos(phi), y, r * np.sin(phi)), axis=1)

    # Eye at (0, .25, 1), looking along -Z. Clip x < .25*z is visible.
    assert all(v[0] > .25 * (1 - v[2]) for tri in side for v in tri)
    cases = {"plane": (plane, (0, 1, 0)), "corner": (plane + corner, (0, 1, 0)),
             "off-camera": (plane + side, (0, 1, 0)), "outside-radius": (plane + distant, (0, 1, 0)),
             "pan-start": (plane + seam_blocker, (1e-5, 1, 2e-5)),
             "pan-end": (plane + seam_blocker, (2e-5, 1, 1e-5))}
    visibility = {}
    for name, (vertices, normal) in cases.items():
        n = np.asarray(normal)
        unit = n / np.linalg.norm(n)
        cosine = axes @ unit
        rays = np.zeros((samples, 8), dtype=np.float32)
        rays[:, :3] = .02 * unit
        rays[:, 3] = .005
        rays[:, 4:7] = axes * np.where(cosine < 0, -1, 1)[:, None]
        rays[:, 7] = radius
        triangles = np.asarray(vertices, dtype=np.float32)
        result = trace(exe, output, name, triangles, rays)
        hit = result["index"] != 0xffffffff
        distance = np.full(samples, radius)
        distance[hit] = result["t"][hit]
        expected = []
        for ray in rays:
            distances = ray_distances(ray[:3], ray[4:7], triangles)
            eligible = distances[(distances >= ray[3]) & (distances <= ray[7])]
            expected.append(min(eligible, default=radius))
        np.testing.assert_allclose(distance, expected, atol=1e-5, rtol=0)
        t = distance / radius
        visibility[name] = np.average(t * t * (3 - 2 * t), weights=abs(cosine))
        print(f"{name}: {sum(hit)}/{samples} hit, closest {min(distance):.3f} m, "
              f"ambient visibility {visibility[name]:.4f}")
    assert visibility["plane"] == visibility["outside-radius"] == 1
    assert .3 < visibility["corner"] < visibility["off-camera"] < .99
    assert max(visibility["pan-start"], visibility["pan-end"]) < 1
    assert abs(visibility["pan-start"] - visibility["pan-end"]) < 1 / 255
    print(f"RT06 ambient fixtures passed at {radius:.2f} m and {samples} rays")


def test_production_directions(probe, output):
    shader = Path(__file__).resolve().parents[1] / "runtime/shaders/sun_visibility.comp"
    source = shader.read_text(encoding="utf-8")
    start = source.index("vec3 ambient_direction(")
    helper = source[start:source.index("\n}", start) + 2]
    constants = "\n".join(line for line in source.splitlines()
                          if line.startswith(("const float AMBIENT_RADIUS", "const int AMBIENT_SAMPLES")))
    code = """#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 5, rgba8) uniform writeonly image2D result;
layout(push_constant) uniform Pan { vec4 proj; vec4 normals[4]; } frame;
""" + constants + "\n" + helper + """
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, imageSize(result)))) return;
    int mode = p.x % 4;
    vec3 n = normalize(frame.normals[mode].xyz), origin = .02 * n;
    float visible = 0.0, total = 0.0, hits = 0.0, nearest = AMBIENT_RADIUS;
    for (int i = 0; i < AMBIENT_SAMPLES; ++i) {
        float weight;
        vec3 ray = ambient_direction(n, i, AMBIENT_SAMPLES, weight);
        float limit = AMBIENT_RADIUS;
        // The x=.36 quad sits beyond the camera's right frustum plane.
        float t = ray.x > 0.0 ? ((mode < 2 ? .36 : .25) - origin.x) / ray.x : limit;
        vec3 hit = origin + ray * t;
        if (mode < 2 ? hit.y >= 0 && hit.y <= .65 && abs(hit.z) <= .22 :
                       hit.y >= .026 && hit.y <= .046 && abs(hit.z) <= .01)
            limit = min(limit, t);
        if (mode >= 2 && ray.z < 0.0) {
            t = (-.70 - origin.z) / ray.z;
            hit = origin + ray * t;
            if (hit.x >= .045 && hit.x <= .09 && hit.y >= .22 && hit.y <= .28)
                limit = min(limit, t);
        }
        visible += weight * smoothstep(0.0, AMBIENT_RADIUS, limit);
        total += weight;
        nearest = min(nearest, limit);
        hits += float(limit < AMBIENT_RADIUS);
    }
    imageStore(result, p, vec4(visible / total, hits / AMBIENT_SAMPLES, nearest / AMBIENT_RADIUS, 1));
}
"""
    glslc = shutil.which("glslc") or r"C:\msys64\ucrt64\bin\glslc.exe"
    source_path = output / "ambient-pan.comp"
    module = output / "ambient-pan.spv"
    source_path.write_text(code, encoding="utf-8")
    subprocess.run([glslc, "-O", str(source_path), "-o", str(module)], check=True)
    subprocess.run([str(probe.resolve(strict=True)), str(module)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reconstruct-probe", type=Path, help="compiled rt05_reconstruct_test fixture")
    args = parser.parse_args()
    args.output.mkdir()
    output = args.output.resolve(strict=True)
    fixture(args.exe.resolve(strict=True), output)
    if args.reconstruct_probe:
        test_production_directions(args.reconstruct_probe, output)
