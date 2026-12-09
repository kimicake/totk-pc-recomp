bool donor_visible(vec3 origin, vec3 receiver_normal, vec3 point, uint primitive, vec3 donor_normal, bool front_face) {
    vec3 segment = point - origin;
    float distance = length(segment);
    if (!(distance > 0 && distance <= 3.08 && dot(receiver_normal, segment) > 0 &&
          dot(donor_normal, segment) < 0)) return false;
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, scene, gl_RayFlagsNoneEXT, 0xff,
                          origin, 0, segment / distance, distance + .002);
    while (rayQueryProceedEXT(ray)) {
        if (rayQueryGetIntersectionTypeEXT(ray, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
            rayQueryConfirmIntersectionEXT(ray);
    }
    return rayQueryGetIntersectionTypeEXT(ray, true) == gl_RayQueryCommittedIntersectionTriangleEXT &&
           rayQueryGetIntersectionInstanceCustomIndexEXT(ray, true) == 0 &&
           rayQueryGetIntersectionGeometryIndexEXT(ray, true) == 0 &&
           rayQueryGetIntersectionPrimitiveIndexEXT(ray, true) == primitive &&
           rayQueryGetIntersectionFrontFaceEXT(ray, true) == front_face &&
           abs(rayQueryGetIntersectionTEXT(ray, true) - distance) <= .002;
}
