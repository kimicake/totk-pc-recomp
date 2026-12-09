bool diffuse_shadow_known(vec3 surface, vec3 sun, uint donor) {
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, scene, gl_RayFlagsNoOpaqueEXT, 0xff, surface, 0, sun, 64.0);
    while (rayQueryProceedEXT(ray)) {
        if (rayQueryGetIntersectionTypeEXT(ray, false) != gl_RayQueryCandidateIntersectionTriangleEXT)
            continue;
        if (rayQueryGetIntersectionInstanceCustomIndexEXT(ray, false) == 0 &&
            rayQueryGetIntersectionGeometryIndexEXT(ray, false) == 0 &&
            rayQueryGetIntersectionPrimitiveIndexEXT(ray, false) == donor)
            continue;
        rayQueryConfirmIntersectionEXT(ray);
    }
    // The partial scene cannot prove sunlight on a miss or classify a near-coincident blocker.
    return rayQueryGetIntersectionTypeEXT(ray, true) == gl_RayQueryCommittedIntersectionTriangleEXT &&
           rayQueryGetIntersectionGeometryIndexEXT(ray, true) == 0 &&
           rayQueryGetIntersectionTEXT(ray, true) > .002;
}
