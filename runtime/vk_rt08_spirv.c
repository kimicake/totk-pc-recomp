#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// The late class-zero composite reads its environment through one explicit cube sample.
uint32_t *vk_rt08_reflection_spirv(const uint32_t *source, size_t words, size_t *written) {
    enum {
        ENTRY_POINT = 15, TYPE_INT = 21, TYPE_RUNTIME_ARRAY = 29, TYPE_STRUCT = 30,
        TYPE_POINTER = 32, CONSTANT = 43, FUNCTION = 54, VARIABLE = 59, LOAD = 61,
        ACCESS_CHAIN = 65, ARRAY_LENGTH = 68, DECORATE = 71, MEMBER_DECORATE = 72,
        SHUFFLE = 79, CONSTRUCT = 80, EXTRACT = 81, EXT_INST = 12, TO_UINT = 109,
        IADD = 128, IMUL = 132, SELECT = 169, ULESS = 176, FGREATER = 186,
    };
    enum {
        UINT = 1, FLOAT = 4, VEC4 = 5, INPUT_VEC4_PTR = 53, BOOL = 96, VEC3 = 196,
        GLSL = 320, BVEC3 = 722, CUBE = 746, CUBE_RGB = 747,
    };
    enum {
        FRAG_COORD, ARRAY, BLOCK, BLOCK_PTR, PIXEL_PTR, RESULTS,
        ZERO, STRIDE, ZERO_FLOAT, MAX_X, MAX_Y, FRAGMENT, X, Y, CLAMP_X, CLAMP_Y,
        COL, ROW, ROW_OFFSET, INDEX, LENGTH, IN_BOUNDS, SAFE_INDEX, PTR, VALUE,
        RGB, ALPHA, WEIGHT, WEIGHTS, NATIVE, MIXED, HAS_HIT, MASK, IDS,
    };
    *written = 0;
    if (words != 6686 || source[0] != 0x07230203 || source[3] != 1206) return NULL;
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    const uint8_t *bytes = (const uint8_t *)source;
    for (size_t i = 0; i < words * sizeof *source; ++i)
        hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
    if (hash != UINT64_C(0x4ce3ef553340e9d5)) return NULL;

    const size_t capacity = words + 256;
    uint32_t *out = malloc(capacity * sizeof *out);
    if (!out) return NULL;
    memcpy(out, source, 5 * sizeof *out);
    out[3] += IDS;
    size_t n = 5;
    int entry = 0, annotations = 0, declarations = 0, sample = 0;
#define ID(name) (source[3] + (name))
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
        if (!length || length > words - i || length > capacity - n) goto fail;
        switch (op[0] & 0xffff) {
        case ENTRY_POINT:
            if (entry++ || length + 1 > capacity - n) goto fail;
            memcpy(out + n, op, length * sizeof *out);
            out[n] += 1u << 16;
            n += length;
            out[n++] = ID(FRAG_COORD);
            i += length;
            continue;
        case TYPE_INT:
            if (!annotations++) {
                EMIT(DECORATE, ID(FRAG_COORD), 11, 15);   // BuiltIn FragCoord
                EMIT(DECORATE, ID(ARRAY), 6, 16);         // ArrayStride
                EMIT(DECORATE, ID(BLOCK), 2);             // Block
                EMIT(MEMBER_DECORATE, ID(BLOCK), 0, 35, 0); // Offset
                EMIT(MEMBER_DECORATE, ID(BLOCK), 0, 24); // NonWritable
                EMIT(DECORATE, ID(RESULTS), 33, 14);      // Binding
                EMIT(DECORATE, ID(RESULTS), 34, 0);       // DescriptorSet
            }
            break;
        case FUNCTION:
            if (!declarations++) {
                EMIT(VARIABLE, INPUT_VEC4_PTR, ID(FRAG_COORD), 1);
                EMIT(TYPE_RUNTIME_ARRAY, ID(ARRAY), VEC4);
                EMIT(TYPE_STRUCT, ID(BLOCK), ID(ARRAY));
                EMIT(TYPE_POINTER, ID(BLOCK_PTR), 12, ID(BLOCK));
                EMIT(TYPE_POINTER, ID(PIXEL_PTR), 12, VEC4);
                EMIT(VARIABLE, ID(BLOCK_PTR), ID(RESULTS), 12);
                EMIT(CONSTANT, UINT, ID(ZERO), 0);
                EMIT(CONSTANT, UINT, ID(STRIDE), 1600);
                EMIT(CONSTANT, FLOAT, ID(ZERO_FLOAT), 0);
                const float limits[] = {1599, 895};
                uint32_t bits[2];
                memcpy(bits, limits, sizeof bits);
                EMIT(CONSTANT, FLOAT, ID(MAX_X), bits[0]);
                EMIT(CONSTANT, FLOAT, ID(MAX_Y), bits[1]);
            }
            break;
        case SHUFFLE:
            if (length != 8 || op[1] != VEC3 || op[2] != CUBE_RGB || op[3] != CUBE || op[4] != CUBE)
                break;
            if (sample++ || !declarations) goto fail;
            EMIT(SHUFFLE, VEC3, ID(NATIVE), CUBE, CUBE, 0, 1, 2);
            EMIT(LOAD, VEC4, ID(FRAGMENT), ID(FRAG_COORD));
            EMIT(EXTRACT, FLOAT, ID(X), ID(FRAGMENT), 0);
            EMIT(EXTRACT, FLOAT, ID(Y), ID(FRAGMENT), 1);
            EMIT(EXT_INST, FLOAT, ID(CLAMP_X), GLSL, 43, ID(X), ID(ZERO_FLOAT), ID(MAX_X)); // FClamp
            EMIT(EXT_INST, FLOAT, ID(CLAMP_Y), GLSL, 43, ID(Y), ID(ZERO_FLOAT), ID(MAX_Y));
            EMIT(TO_UINT, UINT, ID(COL), ID(CLAMP_X));
            EMIT(TO_UINT, UINT, ID(ROW), ID(CLAMP_Y));
            EMIT(IMUL, UINT, ID(ROW_OFFSET), ID(ROW), ID(STRIDE));
            EMIT(IADD, UINT, ID(INDEX), ID(ROW_OFFSET), ID(COL));
            EMIT(ARRAY_LENGTH, UINT, ID(LENGTH), ID(RESULTS), 0);
            EMIT(ULESS, BOOL, ID(IN_BOUNDS), ID(INDEX), ID(LENGTH));
            EMIT(SELECT, UINT, ID(SAFE_INDEX), ID(IN_BOUNDS), ID(INDEX), ID(ZERO));
            EMIT(ACCESS_CHAIN, ID(PIXEL_PTR), ID(PTR), ID(RESULTS), ID(ZERO), ID(SAFE_INDEX));
            EMIT(LOAD, VEC4, ID(VALUE), ID(PTR));
            EMIT(SHUFFLE, VEC3, ID(RGB), ID(VALUE), ID(VALUE), 0, 1, 2);
            EMIT(EXTRACT, FLOAT, ID(ALPHA), ID(VALUE), 3);
            EMIT(SELECT, FLOAT, ID(WEIGHT), ID(IN_BOUNDS), ID(ALPHA), ID(ZERO_FLOAT));
            EMIT(CONSTRUCT, VEC3, ID(WEIGHTS), ID(WEIGHT), ID(WEIGHT), ID(WEIGHT));
            EMIT(EXT_INST, VEC3, ID(MIXED), GLSL, 46, ID(NATIVE), ID(RGB), ID(WEIGHTS)); // FMix
            EMIT(FGREATER, BOOL, ID(HAS_HIT), ID(WEIGHT), ID(ZERO_FLOAT));
            EMIT(CONSTRUCT, BVEC3, ID(MASK), ID(HAS_HIT), ID(HAS_HIT), ID(HAS_HIT));
            EMIT(SELECT, VEC3, CUBE_RGB, ID(MASK), ID(MIXED), ID(NATIVE));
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
    if (!sample || entry != 1) goto fail;
    *written = n;
    return out;
fail:
    free(out);
    return NULL;
}
