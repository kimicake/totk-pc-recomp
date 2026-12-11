#ifndef RT10_GRID_GLSL
#define RT10_GRID_GLSL

// Traverse the pixels touched by a clipped, projected ray segment. The exit
// parameter is in screen space so it can interpolate device depth.
struct RayGrid {
    ivec2 cell, last, step;
    vec2 edge, stride;
};

bool ray_grid(vec2 from, vec2 to, ivec2 extent, out RayGrid walk) {
    if (!(all(greaterThanEqual(from, vec2(0))) && all(lessThan(from, vec2(extent))) &&
          all(greaterThanEqual(to, vec2(0))) && all(lessThan(to, vec2(extent)))))
        return false;
    vec2 direction = to - from;
    walk.cell = ivec2(floor(from));
    walk.last = ivec2(floor(to));
    walk.step = ivec2(sign(direction));
    walk.stride = 1 / max(abs(direction), vec2(1e-20));
    vec2 boundary = vec2(walk.cell) + vec2(greaterThan(walk.step, ivec2(0)));
    walk.edge = abs(boundary - from) * walk.stride;
    walk.edge = mix(walk.edge, vec2(2), equal(walk.step, ivec2(0)));
    return true;
}

float ray_grid_exit(RayGrid walk) {
    return all(equal(walk.cell, walk.last)) ? 1 : min(walk.edge.x, walk.edge.y);
}

void ray_grid_step(inout RayGrid walk) {
    // Once an axis reaches its terminal cell, it cannot advance at t=1.
    if (walk.cell.x != walk.last.x && (walk.cell.y == walk.last.y || walk.edge.x <= walk.edge.y)) {
        walk.cell.x += walk.step.x;
        walk.edge.x += walk.stride.x;
    } else {
        walk.cell.y += walk.step.y;
        walk.edge.y += walk.stride.y;
    }
}

#endif
