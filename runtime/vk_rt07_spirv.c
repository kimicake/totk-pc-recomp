#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "vk_rt07_depth.h"

// The verified point-volume shader stores the native cube visibility in %136. %433, %449 and
// %465 are the receiver in eye-relative world coordinates. %357, %344 and %370 are receiver
// minus light in those coordinates. Keep the shader's color, attenuation, and blend intact.
uint32_t *vk_rt07_light_spirv(const uint32_t *source, size_t words, uint16_t binding, size_t *result_words) {
    enum {
        CAPABILITY = 17, EXTENSION = 10, ENTRY_POINT = 15, TYPE_INT = 21, TYPE_VECTOR = 23, TYPE_RUNTIME_ARRAY = 29, TYPE_STRUCT = 30, TYPE_POINTER = 32,
        CONSTANT = 43, FUNCTION = 54, VARIABLE = 59, LOAD = 61, STORE = 62, ACCESS_CHAIN = 65, DECORATE = 71,
        MEMBER_DECORATE = 72, CONSTRUCT = 80, EXTRACT = 81, EXT_INST = 12, TO_UINT = 109,
        NEGATE = 127, IADD = 128, ADD = 129, SUB = 131, IMUL = 132, MUL = 133, DIV = 136,
        VECTOR_TIMES_SCALAR = 142, DOT = 148, AND = 167, NOT = 168, SELECT = 169, EQUAL = 170,
        LESS = 184, GREATER = 186, PHI = 245, LOOP_MERGE = 246, SELECTION_MERGE = 247,
        LABEL = 248, BRANCH = 249, BRANCH_CONDITIONAL = 250, CONVERT_AS = 4447, TYPE_RAY_QUERY = 4472,
        RAY_INIT = 4473, RAY_PROCEED = 4477, RAY_INTERSECTION = 4479, TYPE_AS = 5341,
    };
    enum {
        UINT = 1, FLOAT = 4, VEC4 = 5, BOOL = 111, VEC3 = 405, GLSL = 309, ZERO_FLOAT = 297, ONE_FLOAT = 371,
        INPUT = 1, FUNCTION_STORAGE = 7, STORAGE_BUFFER = 12,
    };
    enum {
        U2, DEPTH_ARRAY, ADDRESS_BLOCK, ADDRESS_PTR, U2_PTR, FLOAT_PTR, ADDRESS, AS_TYPE, RAY_TYPE, RAY_PTR, RAY,
        BOOL_INPUT, HELPER, IS_HELPER, RASTER_SAMPLE, ZERO, ONE, STRIDE, MAX_X, MAX_Y, DEPTH_TOLERANCE, XY_TOLERANCE, SCALE_ROW, STEP_X, STEP_Y, FLAGS, MASK,
        FRAGMENT, PIXEL_X, PIXEL_Y, CLAMP_X, CLAMP_Y, COL, ROW, ROW_OFFSET, PIXEL, D32_PTR, D32,
        FAR_PLANE, NUMERATOR, EXPECTED_DEPTH, DELTA, ABS_DELTA,
        DEPTH_MATCHES, DEPTH_PRESENT, DEPTH_POSITIVE, DEPTH_VALID, DEPTH_PROVEN,
        PIXEL_NDC_X, PIXEL_NDC_Y, SCALE_X_PTR, SCALE_Y_PTR, SCALE_X, SCALE_Y, EXPECT_X, EXPECT_Y,
        VARYING, VARY_X, VARY_Y, VARY_Z, DX, DY, DZ, ABS_X, ABS_Y, ABS_Z, X_MATCH, Y_MATCH, Z_MATCH,
        XY_MATCH, XYZ_MATCH, RECEIVER_PROVEN, PROVEN_SAMPLE,
        BIAS_START, BIAS_END, MIN_DIST, MAX_DIST, MAX_ORIGIN2, RECEIVER, FROM_LIGHT, TO_LIGHT, DISTANCE, ORIGIN2,
        NATIVE_LIT, NEAR_ENOUGH, FAR_ENOUGH, VALID_ORIGIN, VALID_DISTANCE, VALID_POSITION, VALID_SAMPLE, TRACE,
        TRACE_LABEL, PTR, ADDRESS_WORDS, SCENE, INV_DISTANCE, DIRECTION, END, LOOP, STEP, CONTINUE, FINISH,
        MORE, INTERSECTION, CLEAR, TRACED_VISIBILITY, JOIN, VISIBILITY, ID_COUNT,
    };
    *result_words = 0;
    if (words != 7223 || source[0] != 0x07230203 || source[3] != 1269) return NULL;
    uint64_t hash = 0xcbf29ce484222325ull;
    const uint8_t *bytes = (const uint8_t *)source;
    for (size_t i = 0; i < words * sizeof *source; i++)
        hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    if (hash != 0x7da836ffc48198f6ull) return NULL;

    const size_t capacity = words + 800;
    uint32_t *out = malloc(capacity * sizeof *out);
    if (!out) return NULL;
    memcpy(out, source, 5 * sizeof *out);
    out[3] += ID_COUNT;
    size_t n = 5;
    uint32_t label = 0;
    int extensions = 0, annotations = 0, declarations = 0, ray = 0, patched = 0;
#define ID(x) (source[3] + (x))
#define EMIT(op, ...) do { \
        const uint32_t args[] = {__VA_ARGS__}; \
        size_t count = sizeof args / sizeof *args; \
        if (count + 1 > capacity - n) goto fail; \
        out[n++] = (uint32_t)(count + 1) << 16 | (op); \
        memcpy(out + n, args, sizeof args); \
        n += count; \
    } while (0)
    for (size_t i = 5; i < words;) {
        const uint32_t *op = source + i;
        uint32_t length = op[0] >> 16;
        if (!length || length > words - i) goto fail;
        switch (op[0] & 0xffff) {
        case EXTENSION:
            if (extensions++) break;
            EMIT(CAPABILITY, 4472);  // RayQueryKHR
            EMIT(EXTENSION, 0x5f565053u, 0x5f52484bu, 0x5f796172u, 0x72657571u, 0x00000079u);  // SPV_KHR_ray_query
            break;
        case ENTRY_POINT:
            if (length + 1 > capacity - n) goto fail;
            memcpy(out + n, op, length * sizeof *out);
            out[n] += 1u << 16;
            n += length;
            out[n++] = ID(HELPER);
            i += length;
            continue;
        case TYPE_INT:
            if (annotations++) break;
            EMIT(DECORATE, ID(ADDRESS_BLOCK), 2);  // Block
            EMIT(MEMBER_DECORATE, ID(ADDRESS_BLOCK), 0, 35, 0);  // Offset
            EMIT(MEMBER_DECORATE, ID(ADDRESS_BLOCK), 1, 35, VK_RT07_DEPTH_OFFSET);
            EMIT(DECORATE, ID(DEPTH_ARRAY), 6, 4);  // ArrayStride
            EMIT(DECORATE, ID(ADDRESS), 33, binding);
            EMIT(DECORATE, ID(ADDRESS), 34, 0);
            EMIT(DECORATE, ID(HELPER), 11, 23);  // BuiltIn HelperInvocation
            break;
        case FUNCTION:
            if (declarations++) break;
            EMIT(TYPE_VECTOR, ID(U2), UINT, 2);
            EMIT(TYPE_RUNTIME_ARRAY, ID(DEPTH_ARRAY), FLOAT);
            EMIT(TYPE_STRUCT, ID(ADDRESS_BLOCK), ID(U2), ID(DEPTH_ARRAY));
            EMIT(TYPE_POINTER, ID(ADDRESS_PTR), STORAGE_BUFFER, ID(ADDRESS_BLOCK));
            EMIT(TYPE_POINTER, ID(U2_PTR), STORAGE_BUFFER, ID(U2));
            EMIT(TYPE_POINTER, ID(FLOAT_PTR), STORAGE_BUFFER, FLOAT);
            EMIT(VARIABLE, ID(ADDRESS_PTR), ID(ADDRESS), STORAGE_BUFFER);
            EMIT(TYPE_POINTER, ID(BOOL_INPUT), INPUT, BOOL);
            EMIT(VARIABLE, ID(BOOL_INPUT), ID(HELPER), INPUT);
            EMIT(TYPE_AS, ID(AS_TYPE));
            EMIT(TYPE_RAY_QUERY, ID(RAY_TYPE));
            EMIT(TYPE_POINTER, ID(RAY_PTR), FUNCTION_STORAGE, ID(RAY_TYPE));
            EMIT(CONSTANT, UINT, ID(ZERO), 0);
            EMIT(CONSTANT, UINT, ID(ONE), 1);
            EMIT(CONSTANT, UINT, ID(STRIDE), VK_RT07_DEPTH_W);
            const float pixel_limits[] = {VK_RT07_DEPTH_W - 1, VK_RT07_DEPTH_H - 1};
            uint32_t pixel_bits[2];
            memcpy(pixel_bits, pixel_limits, sizeof pixel_bits);
            EMIT(CONSTANT, FLOAT, ID(MAX_X), pixel_bits[0]);
            EMIT(CONSTANT, FLOAT, ID(MAX_Y), pixel_bits[1]);
            EMIT(CONSTANT, FLOAT, ID(DEPTH_TOLERANCE), 0x34800000);  // Four ULPs immediately below 1.
            const float screen_steps[] = {-2.0f / VK_RT07_DEPTH_W, -2.0f / VK_RT07_DEPTH_H, 1e-5f};
            uint32_t screen_bits[3];
            memcpy(screen_bits, screen_steps, sizeof screen_bits);
            EMIT(CONSTANT, UINT, ID(SCALE_ROW), 13);
            EMIT(CONSTANT, FLOAT, ID(STEP_X), screen_bits[0]);
            EMIT(CONSTANT, FLOAT, ID(STEP_Y), screen_bits[1]);
            EMIT(CONSTANT, FLOAT, ID(XY_TOLERANCE), screen_bits[2]);
            EMIT(CONSTANT, UINT, ID(FLAGS), 0x84);  // Cull nonopaque geometry and stop at the first opaque hit.
            EMIT(CONSTANT, UINT, ID(MASK), 0xff);
            EMIT(CONSTANT, FLOAT, ID(BIAS_START), 0x3ccccccd);  // 0.025 m
            EMIT(CONSTANT, FLOAT, ID(BIAS_END), 0x3ee66666);  // Keep the native visibility around the verified lamp housing.
            EMIT(CONSTANT, FLOAT, ID(MIN_DIST), 0x3ef33333);  // The segment must cover both endpoint margins.
            EMIT(CONSTANT, FLOAT, ID(MAX_DIST), 0x41800000);  // 16 m
            EMIT(CONSTANT, FLOAT, ID(MAX_ORIGIN2), 0x47800000);  // 256 m squared
            break;
        case LABEL:
            label = op[1];
            if (ray++) break;
            if (length > capacity - n) goto fail;
            memcpy(out + n, op, length * sizeof *out);
            n += length;
            EMIT(VARIABLE, ID(RAY_PTR), ID(RAY), FUNCTION_STORAGE);
            i += length;
            continue;
        case STORE:
            if (length != 3 || op[1] != 136 || op[2] != 559) break;
            if (!label || patched++) goto fail;
            EMIT(CONSTRUCT, VEC3, ID(RECEIVER), 433, 449, 465);
            EMIT(CONSTRUCT, VEC3, ID(FROM_LIGHT), 357, 344, 370);
            EMIT(NEGATE, VEC3, ID(TO_LIGHT), ID(FROM_LIGHT));
            EMIT(EXT_INST, FLOAT, ID(DISTANCE), GLSL, 66, ID(TO_LIGHT));  // Length
            EMIT(DOT, FLOAT, ID(ORIGIN2), ID(RECEIVER), ID(RECEIVER));
            EMIT(GREATER, BOOL, ID(NATIVE_LIT), 559, ZERO_FLOAT);
            EMIT(LESS, BOOL, ID(NEAR_ENOUGH), ID(DISTANCE), ID(MAX_DIST));
            EMIT(GREATER, BOOL, ID(FAR_ENOUGH), ID(DISTANCE), ID(MIN_DIST));
            EMIT(LESS, BOOL, ID(VALID_ORIGIN), ID(ORIGIN2), ID(MAX_ORIGIN2));
            EMIT(AND, BOOL, ID(VALID_DISTANCE), ID(NEAR_ENOUGH), ID(FAR_ENOUGH));
            EMIT(AND, BOOL, ID(VALID_POSITION), ID(VALID_DISTANCE), ID(VALID_ORIGIN));
            EMIT(LOAD, BOOL, ID(IS_HELPER), ID(HELPER));
            EMIT(NOT, BOOL, ID(RASTER_SAMPLE), ID(IS_HELPER));
            EMIT(AND, BOOL, ID(VALID_SAMPLE), ID(VALID_POSITION), ID(RASTER_SAMPLE));
            // %303 is this point draw's native linear receiver sample. Compare its native
            // depth mapping with the D32 pixel copied after the actual device-depth resolve.
            EMIT(LOAD, VEC4, ID(FRAGMENT), 40);
            EMIT(EXTRACT, FLOAT, ID(PIXEL_X), ID(FRAGMENT), 0);
            EMIT(EXTRACT, FLOAT, ID(PIXEL_Y), ID(FRAGMENT), 1);
            // Helper invocations can extend a quad outside the viewport.
            EMIT(EXT_INST, FLOAT, ID(CLAMP_X), GLSL, 43, ID(PIXEL_X), ZERO_FLOAT, ID(MAX_X));  // FClamp
            EMIT(EXT_INST, FLOAT, ID(CLAMP_Y), GLSL, 43, ID(PIXEL_Y), ZERO_FLOAT, ID(MAX_Y));
            EMIT(TO_UINT, UINT, ID(COL), ID(CLAMP_X));
            EMIT(TO_UINT, UINT, ID(ROW), ID(CLAMP_Y));
            EMIT(IMUL, UINT, ID(ROW_OFFSET), ID(ROW), ID(STRIDE));
            EMIT(IADD, UINT, ID(PIXEL), ID(ROW_OFFSET), ID(COL));
            EMIT(ACCESS_CHAIN, ID(FLOAT_PTR), ID(D32_PTR), ID(ADDRESS), ID(ONE), ID(PIXEL));
            EMIT(LOAD, FLOAT, ID(D32), ID(D32_PTR));
            // Admission verified the point camera's near plane %308 and depth span %306
            // against the device-depth resolve. %310 is the reconstructed receiver distance.
            EMIT(ADD, FLOAT, ID(FAR_PLANE), 306, 308);
            EMIT(MUL, FLOAT, ID(NUMERATOR), 303, ID(FAR_PLANE));
            EMIT(DIV, FLOAT, ID(EXPECTED_DEPTH), ID(NUMERATOR), 310);
            EMIT(SUB, FLOAT, ID(DELTA), ID(D32), ID(EXPECTED_DEPTH));
            EMIT(EXT_INST, FLOAT, ID(ABS_DELTA), GLSL, 4, ID(DELTA));  // FAbs
            EMIT(LESS, BOOL, ID(DEPTH_MATCHES), ID(ABS_DELTA), ID(DEPTH_TOLERANCE));
            EMIT(LESS, BOOL, ID(DEPTH_PRESENT), ID(D32), ONE_FLOAT);
            EMIT(GREATER, BOOL, ID(DEPTH_POSITIVE), ID(D32), ZERO_FLOAT);
            EMIT(AND, BOOL, ID(DEPTH_VALID), ID(DEPTH_POSITIVE), ID(DEPTH_PRESENT));
            EMIT(AND, BOOL, ID(DEPTH_PROVEN), ID(DEPTH_MATCHES), ID(DEPTH_VALID));
            // The native no-perspective varying %42 must describe this pixel. A valid D32
            // sample alone cannot catch a vertex constant that changes the receiver's XY ray.
            EMIT(EXT_INST, FLOAT, ID(PIXEL_NDC_X), GLSL, 50, ID(PIXEL_X), ID(STEP_X), ONE_FLOAT);
            EMIT(EXT_INST, FLOAT, ID(PIXEL_NDC_Y), GLSL, 50, ID(PIXEL_Y), ID(STEP_Y), ONE_FLOAT);
            EMIT(ACCESS_CHAIN, 264, ID(SCALE_X_PTR), 19, ID(ZERO), ID(SCALE_ROW), ID(ZERO));
            EMIT(ACCESS_CHAIN, 264, ID(SCALE_Y_PTR), 19, ID(ZERO), ID(SCALE_ROW), ID(ONE));
            EMIT(LOAD, FLOAT, ID(SCALE_X), ID(SCALE_X_PTR));
            EMIT(LOAD, FLOAT, ID(SCALE_Y), ID(SCALE_Y_PTR));
            EMIT(MUL, FLOAT, ID(EXPECT_X), ID(PIXEL_NDC_X), ID(SCALE_X));
            EMIT(MUL, FLOAT, ID(EXPECT_Y), ID(PIXEL_NDC_Y), ID(SCALE_Y));
            EMIT(LOAD, VEC4, ID(VARYING), 42);
            EMIT(EXTRACT, FLOAT, ID(VARY_X), ID(VARYING), 0);
            EMIT(EXTRACT, FLOAT, ID(VARY_Y), ID(VARYING), 1);
            EMIT(EXTRACT, FLOAT, ID(VARY_Z), ID(VARYING), 2);
            EMIT(SUB, FLOAT, ID(DX), ID(VARY_X), ID(EXPECT_X));
            EMIT(SUB, FLOAT, ID(DY), ID(VARY_Y), ID(EXPECT_Y));
            EMIT(SUB, FLOAT, ID(DZ), ID(VARY_Z), ONE_FLOAT);
            EMIT(EXT_INST, FLOAT, ID(ABS_X), GLSL, 4, ID(DX));
            EMIT(EXT_INST, FLOAT, ID(ABS_Y), GLSL, 4, ID(DY));
            EMIT(EXT_INST, FLOAT, ID(ABS_Z), GLSL, 4, ID(DZ));
            EMIT(LESS, BOOL, ID(X_MATCH), ID(ABS_X), ID(XY_TOLERANCE));
            EMIT(LESS, BOOL, ID(Y_MATCH), ID(ABS_Y), ID(XY_TOLERANCE));
            EMIT(LESS, BOOL, ID(Z_MATCH), ID(ABS_Z), ID(XY_TOLERANCE));
            EMIT(AND, BOOL, ID(XY_MATCH), ID(X_MATCH), ID(Y_MATCH));
            EMIT(AND, BOOL, ID(XYZ_MATCH), ID(XY_MATCH), ID(Z_MATCH));
            EMIT(AND, BOOL, ID(RECEIVER_PROVEN), ID(DEPTH_PROVEN), ID(XYZ_MATCH));
            EMIT(AND, BOOL, ID(PROVEN_SAMPLE), ID(VALID_SAMPLE), ID(RECEIVER_PROVEN));
            EMIT(AND, BOOL, ID(TRACE), ID(PROVEN_SAMPLE), ID(NATIVE_LIT));
            EMIT(SELECTION_MERGE, ID(JOIN), 0);
            EMIT(BRANCH_CONDITIONAL, ID(TRACE), ID(TRACE_LABEL), ID(JOIN));
            EMIT(LABEL, ID(TRACE_LABEL));
            EMIT(ACCESS_CHAIN, ID(U2_PTR), ID(PTR), ID(ADDRESS), ID(ZERO));
            EMIT(LOAD, ID(U2), ID(ADDRESS_WORDS), ID(PTR));
            EMIT(CONVERT_AS, ID(AS_TYPE), ID(SCENE), ID(ADDRESS_WORDS));
            EMIT(DIV, FLOAT, ID(INV_DISTANCE), ONE_FLOAT, ID(DISTANCE));
            EMIT(VECTOR_TIMES_SCALAR, VEC3, ID(DIRECTION), ID(TO_LIGHT), ID(INV_DISTANCE));
            EMIT(SUB, FLOAT, ID(END), ID(DISTANCE), ID(BIAS_END));
            EMIT(RAY_INIT, ID(RAY), ID(SCENE), ID(FLAGS), ID(MASK), ID(RECEIVER), ID(BIAS_START), ID(DIRECTION), ID(END));
            EMIT(BRANCH, ID(LOOP));
            EMIT(LABEL, ID(LOOP));
            EMIT(LOOP_MERGE, ID(FINISH), ID(CONTINUE), 0);
            EMIT(BRANCH, ID(STEP));
            EMIT(LABEL, ID(STEP));
            EMIT(RAY_PROCEED, BOOL, ID(MORE), ID(RAY));
            EMIT(BRANCH_CONDITIONAL, ID(MORE), ID(CONTINUE), ID(FINISH));
            EMIT(LABEL, ID(CONTINUE));
            EMIT(BRANCH, ID(LOOP));
            EMIT(LABEL, ID(FINISH));
            EMIT(RAY_INTERSECTION, UINT, ID(INTERSECTION), ID(RAY), ID(ONE));
            EMIT(EQUAL, BOOL, ID(CLEAR), ID(INTERSECTION), ID(ZERO));
            EMIT(SELECT, FLOAT, ID(TRACED_VISIBILITY), ID(CLEAR), 559, ZERO_FLOAT);
            EMIT(BRANCH, ID(JOIN));
            EMIT(LABEL, ID(JOIN));
            EMIT(PHI, FLOAT, ID(VISIBILITY), 559, label, ID(TRACED_VISIBILITY), ID(FINISH));
            EMIT(STORE, 136, ID(VISIBILITY));
            i += length;
            continue;
        }
        if (length > capacity - n) goto fail;
        memcpy(out + n, op, length * sizeof *out);
        n += length;
        i += length;
    }
#undef EMIT
#undef ID
    if (extensions && annotations && declarations == 1 && ray && patched == 1) {
        *result_words = n;
        return out;
    }
fail:
    free(out);
    return NULL;
}

