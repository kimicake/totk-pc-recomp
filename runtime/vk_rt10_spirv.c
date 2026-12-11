#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Replace covered transport before the native water compositing factor.
// Native alpha, depth testing and writes to the scene target stay in place.
uint32_t *vk_rt10_water_spirv(const uint32_t *source, size_t words, size_t *written, int caustics) {
    enum {
        ENTRY_POINT = 15, TYPE_INT = 21, TYPE_RUNTIME_ARRAY = 29, TYPE_STRUCT = 30, TYPE_POINTER = 32,
        CONSTANT = 43, FUNCTION = 54, VARIABLE = 59, LOAD = 61, ACCESS_CHAIN = 65, ARRAY_LENGTH = 68,
        DECORATE = 71, MEMBER_DECORATE = 72, EXTRACT = 81, EXT_INST = 12, TO_UINT = 109,
        IADD = 128, FADD = 129, FSUB = 131, IMUL = 132, FMUL = 133, AND = 167, SELECT = 169, ULESS = 176,
        FEQUAL = 180, FGREATER = 186, FLESS_EQUAL = 188,
    };
    enum {UINT = 1, FLOAT = 4, VEC4 = 5, INPUT_VEC4_PTR = 53, BOOL = 104, GLSL = 416};
    enum {
        FRAG_COORD, ARRAY, BLOCK, BLOCK_PTR, PIXEL_PTR, RESULTS, ZERO, STRIDE, ZERO_FLOAT, ONE,
        MAX_X, MAX_Y, FRAGMENT, X, Y, CLAMP_X, CLAMP_Y, COL, ROW, ROW_OFFSET, INDEX, LENGTH, IN_BOUNDS,
        SAFE_INDEX, PTR, VALUE, ALPHA, POSITIVE, BELOW_ONE, FINITE_WEIGHT, APPLY, REMAINDER,
        CHANNEL, MIXED = CHANNEL + 3, COVERED = MIXED + 3, IDS = COVERED + 3,
        CAUSTICS = IDS, SOLAR_LENGTH, SOLAR_BOUNDS, SOLAR_INDEX, SOLAR_PTR, SOLAR_PIXEL, SOLAR_WEIGHT,
        SOLAR_VALID, SOLAR_APPLY, DELTA_RGB, ADDED = DELTA_RGB + 3, NONNEGATIVE = ADDED + 3,
        CORRECTED = NONNEGATIVE + 3, SOLAR_IDS = CORRECTED + 3,
    };
    *written = 0;
    if (words != 9146 || source[0] != 0x07230203 || source[3] != 1642) return NULL;
    const uint8_t *bytes = (const uint8_t *)source;
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < words * sizeof *source; i++)
        hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
    if (hash != UINT64_C(0xd9c53e5912379acd)) return NULL;

    const size_t capacity = words + (caustics ? 512 : 384);
    uint32_t *out = malloc(capacity * sizeof *out);
    if (!out) return NULL;
    memcpy(out, source, 5 * sizeof *out);
    out[3] += caustics ? SOLAR_IDS : IDS;
    size_t n = 5;
    unsigned entry = 0, decorations = 0, declarations = 0, components = 0;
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
        if ((op[0] & 0xffff) == ENTRY_POINT) {
            if (entry++ || length + 1 > capacity - n) goto fail;
            memcpy(out + n, op, length * sizeof *out);
            out[n] += 1u << 16;
            n += length;
            out[n++] = ID(FRAG_COORD);
            i += length;
            continue;
        }
        if ((op[0] & 0xffff) == TYPE_INT && !decorations++) {
            EMIT(DECORATE, ID(FRAG_COORD), 11, 15);   // BuiltIn FragCoord
            EMIT(DECORATE, ID(ARRAY), 6, 16);         // ArrayStride
            EMIT(DECORATE, ID(BLOCK), 2);             // Block
            EMIT(MEMBER_DECORATE, ID(BLOCK), 0, 35, 0); // Offset
            EMIT(MEMBER_DECORATE, ID(BLOCK), 0, 24);  // NonWritable
            EMIT(DECORATE, ID(RESULTS), 33, 14);      // Binding
            EMIT(DECORATE, ID(RESULTS), 34, 0);       // DescriptorSet
            if (caustics) {
                EMIT(DECORATE, ID(CAUSTICS), 33, 15);
                EMIT(DECORATE, ID(CAUSTICS), 34, 0);
            }
        }
        if ((op[0] & 0xffff) == FUNCTION && !declarations++) {
            EMIT(VARIABLE, INPUT_VEC4_PTR, ID(FRAG_COORD), 1);
            EMIT(TYPE_RUNTIME_ARRAY, ID(ARRAY), VEC4);
            EMIT(TYPE_STRUCT, ID(BLOCK), ID(ARRAY));
            EMIT(TYPE_POINTER, ID(BLOCK_PTR), 12, ID(BLOCK));
            EMIT(TYPE_POINTER, ID(PIXEL_PTR), 12, VEC4);
            EMIT(VARIABLE, ID(BLOCK_PTR), ID(RESULTS), 12);
            if (caustics) EMIT(VARIABLE, ID(BLOCK_PTR), ID(CAUSTICS), 12);
            EMIT(CONSTANT, UINT, ID(ZERO), 0);
            EMIT(CONSTANT, UINT, ID(STRIDE), 1600);
            EMIT(CONSTANT, FLOAT, ID(ZERO_FLOAT), 0);
            EMIT(CONSTANT, FLOAT, ID(ONE), 0x3f800000);
            const float limits[] = {1599, 895};
            uint32_t bits[2];
            memcpy(bits, limits, sizeof bits);
            EMIT(CONSTANT, FLOAT, ID(MAX_X), bits[0]);
            EMIT(CONSTANT, FLOAT, ID(MAX_Y), bits[1]);
        }
        if ((op[0] & 0xffff) == FMUL && length == 5 && op[1] == FLOAT) {
            const uint32_t output[] = {1601, 1612, 1623}, native[] = {1599, 1610, 1621};
            unsigned c = op[2] == output[0] ? 0 : op[2] == output[1] ? 1 : op[2] == output[2] ? 2 : 3;
            if (c < 3) {
                if (!declarations || op[3] != native[c] || c != components++) goto fail;
                if (!c) {
                    EMIT(LOAD, VEC4, ID(FRAGMENT), ID(FRAG_COORD));
                    EMIT(EXTRACT, FLOAT, ID(X), ID(FRAGMENT), 0);
                    EMIT(EXTRACT, FLOAT, ID(Y), ID(FRAGMENT), 1);
                    EMIT(EXT_INST, FLOAT, ID(CLAMP_X), GLSL, 43, ID(X), ID(ZERO_FLOAT), ID(MAX_X));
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
                    EMIT(EXTRACT, FLOAT, ID(ALPHA), ID(VALUE), 3);
                    EMIT(FGREATER, BOOL, ID(POSITIVE), ID(ALPHA), ID(ZERO_FLOAT));
                    EMIT(FLESS_EQUAL, BOOL, ID(BELOW_ONE), ID(ALPHA), ID(ONE));
                    EMIT(AND, BOOL, ID(FINITE_WEIGHT), ID(POSITIVE), ID(BELOW_ONE));
                    EMIT(AND, BOOL, ID(APPLY), ID(IN_BOUNDS), ID(FINITE_WEIGHT));
                    EMIT(FSUB, FLOAT, ID(REMAINDER), ID(ONE), ID(ALPHA));
                    if (caustics) {
                        EMIT(ARRAY_LENGTH, UINT, ID(SOLAR_LENGTH), ID(CAUSTICS), 0);
                        EMIT(ULESS, BOOL, ID(SOLAR_BOUNDS), ID(INDEX), ID(SOLAR_LENGTH));
                        EMIT(SELECT, UINT, ID(SOLAR_INDEX), ID(SOLAR_BOUNDS), ID(INDEX), ID(ZERO));
                        EMIT(ACCESS_CHAIN, ID(PIXEL_PTR), ID(SOLAR_PTR), ID(CAUSTICS), ID(ZERO), ID(SOLAR_INDEX));
                        EMIT(LOAD, VEC4, ID(SOLAR_PIXEL), ID(SOLAR_PTR));
                        EMIT(EXTRACT, FLOAT, ID(SOLAR_WEIGHT), ID(SOLAR_PIXEL), 3);
                        EMIT(FEQUAL, BOOL, ID(SOLAR_VALID), ID(SOLAR_WEIGHT), ID(ONE));
                        EMIT(AND, BOOL, ID(SOLAR_APPLY), ID(SOLAR_BOUNDS), ID(SOLAR_VALID));
                    }
                }
                EMIT(EXTRACT, FLOAT, ID(CHANNEL) + c, ID(VALUE), c);
                EMIT(EXT_INST, FLOAT, ID(MIXED) + c, GLSL, 50, native[c], ID(REMAINDER), ID(CHANNEL) + c);
                EMIT(SELECT, FLOAT, ID(COVERED) + c, ID(APPLY), ID(MIXED) + c, native[c]);
                uint32_t selected = ID(COVERED) + c;
                if (caustics) {
                    EMIT(EXTRACT, FLOAT, ID(DELTA_RGB) + c, ID(SOLAR_PIXEL), c);
                    EMIT(FADD, FLOAT, ID(ADDED) + c, selected, ID(DELTA_RGB) + c);
                    EMIT(EXT_INST, FLOAT, ID(NONNEGATIVE) + c, GLSL, 40, ID(ADDED) + c, ID(ZERO_FLOAT));
                    EMIT(SELECT, FLOAT, ID(CORRECTED) + c, ID(SOLAR_APPLY), ID(NONNEGATIVE) + c, selected);
                    selected = ID(CORRECTED) + c;
                }
                EMIT(FMUL, FLOAT, output[c], selected, op[4]);
                i += length;
                continue;
            }
        }
        if (length > capacity - n) goto fail;
        memcpy(out + n, op, length * sizeof *out);
        n += length;
        i += length;
    }
#undef EMIT
#undef ID
    if (entry != 1 || !decorations || declarations != 1 || components != 3) goto fail;
    *written = n;
    return out;
fail:
    free(out);
    return NULL;
}


// Mark only fragments that passed the native early tests and produced direct sun.
uint32_t *vk_rt11_sunlight_spirv(const uint32_t *source, size_t words, size_t *written) {
    enum {
        ENTRY = 15, TYPE_INT = 21, RUNTIME_ARRAY = 29, TYPE_STRUCT = 30, TYPE_PTR = 32,
        CONSTANT = 43, FUNCTION = 54, VARIABLE = 59, LOAD = 61, STORE = 62, ACCESS = 65,
        DECORATE = 71, MEMBER_DECORATE = 72, EXTRACT = 81, TO_UINT = 109,
        ADD = 128, MULTIPLY = 132, SELECT = 169, GE = 190, ATOMIC_OR = 241,
    };
    enum { UINT = 1, FLOAT = 4, VEC4 = 5, BOOL = 122, ALPHA_PTR = 4021, ALPHA = 4169 };
    enum {
        COORD_PTR, COORD, ARRAY, BLOCK, BLOCK_PTR, WORD_PTR, COVERAGE, ZERO, ONE, WIDTH, THRESHOLD,
        POS, X, Y, COL, ROW, OFFSET, PIXEL, ADDRESS, SUNLIT, BIT, PREVIOUS, IDS,
    };
    *written = 0;
    if (words != 23431 || source[0] != 0x07230203 || source[3] != 4341) return NULL;
    const uint8_t *bytes = (const uint8_t *)source;
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < words * sizeof *source; i++)
        hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
    if (hash != UINT64_C(0xbfc6ac5af20e4579)) return NULL;

    const size_t capacity = words + 160;
    uint32_t *out = malloc(capacity * sizeof *out);
    if (!out) return NULL;
    memcpy(out, source, 5 * sizeof *out);
    out[3] += IDS;
    size_t n = 5;
    int decorated = 0, declared = 0, marked = 0;
#define ID(name) (source[3] + (name))
#define EMIT(op, ...) do { \
        const uint32_t args[] = {__VA_ARGS__}; \
        const size_t count = sizeof args / sizeof *args; \
        if (count + 1 > capacity - n) goto fail; \
        out[n++] = (uint32_t)(count + 1) << 16 | (op); \
        memcpy(out + n, args, sizeof args); \
        n += count; \
    } while (0)
    for (size_t i = 5; i < words;) {
        const uint32_t *op = source + i;
        uint32_t length = op[0] >> 16, opcode = op[0] & 0xffff;
        if (!length || length > words - i || length > capacity - n) goto fail;
        if (opcode == TYPE_INT && !decorated) {
            decorated = 1;
            EMIT(DECORATE, ID(COORD), 11, 15);            // BuiltIn FragCoord
            EMIT(DECORATE, ID(ARRAY), 6, 4);              // ArrayStride
            EMIT(DECORATE, ID(BLOCK), 2);                 // Block
            EMIT(MEMBER_DECORATE, ID(BLOCK), 0, 35, 0);   // Offset
            EMIT(DECORATE, ID(COVERAGE), 33, 18);         // Binding
            EMIT(DECORATE, ID(COVERAGE), 34, 0);          // DescriptorSet
        }
        if (opcode == FUNCTION && !declared) {
            declared = 1;
            EMIT(TYPE_PTR, ID(COORD_PTR), 1, VEC4);
            EMIT(VARIABLE, ID(COORD_PTR), ID(COORD), 1);
            EMIT(RUNTIME_ARRAY, ID(ARRAY), UINT);
            EMIT(TYPE_STRUCT, ID(BLOCK), ID(ARRAY));
            EMIT(TYPE_PTR, ID(BLOCK_PTR), 12, ID(BLOCK));
            EMIT(TYPE_PTR, ID(WORD_PTR), 12, UINT);
            EMIT(VARIABLE, ID(BLOCK_PTR), ID(COVERAGE), 12);
            EMIT(CONSTANT, UINT, ID(ZERO), 0);
            EMIT(CONSTANT, UINT, ID(ONE), 1);
            EMIT(CONSTANT, UINT, ID(WIDTH), 800);
            const float limit = 250.f / 255.f;
            uint32_t bits;
            memcpy(&bits, &limit, sizeof bits);
            EMIT(CONSTANT, FLOAT, ID(THRESHOLD), bits);
        }
        if (length > capacity - n) goto fail;
        memcpy(out + n, op, length * sizeof *out);
        if (opcode == ENTRY) {
            if (length == capacity - n) goto fail;
            out[n] += 1u << 16;
            out[n + length++] = ID(COORD);
            i += (op[0] >> 16);
            n += length;
            continue;
        }
        n += length;
        if (opcode == STORE && length == 3 && op[1] == ALPHA_PTR && op[2] == ALPHA) {
            if (marked++ || !declared) goto fail;
            EMIT(LOAD, VEC4, ID(POS), ID(COORD));
            EMIT(EXTRACT, FLOAT, ID(X), ID(POS), 0);
            EMIT(EXTRACT, FLOAT, ID(Y), ID(POS), 1);
            EMIT(TO_UINT, UINT, ID(COL), ID(X));
            EMIT(TO_UINT, UINT, ID(ROW), ID(Y));
            EMIT(MULTIPLY, UINT, ID(OFFSET), ID(ROW), ID(WIDTH));
            EMIT(ADD, UINT, ID(PIXEL), ID(OFFSET), ID(COL));
            EMIT(ACCESS, ID(WORD_PTR), ID(ADDRESS), ID(COVERAGE), ID(ZERO), ID(PIXEL));
            EMIT(GE, BOOL, ID(SUNLIT), ALPHA, ID(THRESHOLD));
            EMIT(SELECT, UINT, ID(BIT), ID(SUNLIT), ID(ONE), ID(ZERO));
            EMIT(ATOMIC_OR, UINT, ID(PREVIOUS), ID(ADDRESS), ID(ONE), ID(ZERO), ID(BIT));
        }
        i += length;
    }
#undef EMIT
#undef ID
    if (marked != 1 || !decorated) goto fail;
    *written = n;
    return out;
fail:
    free(out);
    return NULL;
}
