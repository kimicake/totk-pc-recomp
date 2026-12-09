// RT02 captures the pre-clipping position of a triangle as it enters rasterization.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    SPV_CAPABILITY = 17, SPV_ENTRY_POINT = 15, SPV_EXECUTION_MODE = 16,
    SPV_TYPE_FLOAT = 22, SPV_TYPE_VECTOR = 23, SPV_TYPE_STRUCT = 30,
    SPV_TYPE_POINTER = 32, SPV_VARIABLE = 59, SPV_DECORATE = 71, SPV_MEMBER_DECORATE = 72,
    SPV_VERTEX = 0, SPV_OUTPUT = 3, SPV_BUILTIN = 11, SPV_POSITION = 0, SPV_LOCATION = 30,
    SPV_XFB_MODE = 11, SPV_OFFSET = 35, SPV_XFB_BUFFER = 36, SPV_XFB_STRIDE = 37,
    SPV_XFB_CAPABILITY = 53,
};

static uint32_t *scene_xfb_spirv(const uint32_t *words, size_t count, size_t *patched_count, unsigned varying_count) {
    *patched_count = 0;
    if (count < 7 || count > SIZE_MAX / sizeof *words - 54 || words[0] != 0x07230203 ||
        words[5] != (2u << 16 | SPV_CAPABILITY))
        return NULL;

    size_t entry = 0, entry_end = 0, position = 0;
    uint32_t position_struct = 0, position_type = 0, output_pointer = 0, output = 0;
    for (size_t i = 5; i < count;) {
        uint32_t length = words[i] >> 16;
        if (!length || length > count - i) return NULL;
        const uint32_t *op = words + i;
        switch (op[0] & 0xffff) {
        case SPV_CAPABILITY:
            if (length != 2 || op[1] == SPV_XFB_CAPABILITY) return NULL;
            break;
        case SPV_ENTRY_POINT:
            if (entry || length < 5 || op[1] != SPV_VERTEX) return NULL;
            entry = i;
            entry_end = i + length;
            break;
        case SPV_EXECUTION_MODE:
            if (length < 3 || op[2] == SPV_XFB_MODE) return NULL;
            break;
        case SPV_MEMBER_DECORATE:
            if (length == 5 && op[3] == SPV_BUILTIN && op[4] == SPV_POSITION) {
                if (position || op[2] != 0) return NULL;
                position = i;
                position_struct = op[1];
            }
            break;
        case SPV_TYPE_STRUCT:
            if (position_struct && length >= 3 && op[1] == position_struct)
                position_type = op[2];
            break;
        case SPV_TYPE_POINTER:
            if (position_type && length == 4 && op[2] == SPV_OUTPUT && op[3] == position_struct) {
                if (output_pointer) return NULL;
                output_pointer = op[1];
            }
            break;
        case SPV_VARIABLE:
            if (output_pointer && length >= 4 && op[1] == output_pointer && op[3] == SPV_OUTPUT) {
                if (output) return NULL;
                output = op[2];
            }
            break;
        }
        i += length;
    }
    if (!entry || !position || entry_end > position || !output) return NULL;

    // The validated translator layout uses member zero of a single vertex output block.
    // Confirm that the selected variable is an entry-point output and the member is a 32-bit vec4.
    size_t interface = entry + 3;
    for (; interface < entry_end; ++interface) {
        uint32_t name = words[interface];
        if (!(name & 0xff) || !(name & 0xff00) || !(name & 0xff0000) || !(name & 0xff000000)) {
            ++interface;
            break;
        }
    }
    size_t interface_start = interface;
    while (interface < entry_end && words[interface] != output) ++interface;
    if (interface == entry_end) return NULL;

    uint32_t scalar = 0;
    int float32 = 0;
    for (size_t i = position; i < count; i += words[i] >> 16) {
        const uint32_t *op = words + i;
        if (op[0] == (4u << 16 | SPV_TYPE_VECTOR) && op[1] == position_type && op[3] == 4) scalar = op[2];
    }
    if (!scalar) return NULL;
    for (size_t i = position; i < count; i += words[i] >> 16) {
        const uint32_t *op = words + i;
        if (op[0] == (3u << 16 | SPV_TYPE_FLOAT) && op[1] == scalar && op[2] == 32) float32 = 1;
    }
    if (!float32) return NULL;

    const uint32_t capability[] = {2u << 16 | SPV_CAPABILITY, SPV_XFB_CAPABILITY};
    const uint32_t mode[] = {3u << 16 | SPV_EXECUTION_MODE, words[entry + 2], SPV_XFB_MODE};
    uint32_t varyings[3] = {0};
    if (varying_count) {
        uint32_t vector_pointer = 0;
        for (size_t i = position; i < count; i += words[i] >> 16) {
            const uint32_t *op = words + i;
            if (op[0] == (4u << 16 | SPV_TYPE_POINTER) && op[2] == SPV_OUTPUT && op[3] == position_type)
                vector_pointer = op[1];
            if (!vector_pointer || op[0] != (4u << 16 | SPV_VARIABLE) ||
                op[1] != vector_pointer || op[3] != SPV_OUTPUT)
                continue;
            for (size_t j = entry_end; j < count; j += words[j] >> 16) {
                if (words[j] != (4u << 16 | SPV_DECORATE) || words[j + 1] != op[2] ||
                    words[j + 2] != SPV_LOCATION || words[j + 3] >= varying_count)
                    continue;
                uint32_t location = words[j + 3];
                if (varyings[location]) return NULL;
                varyings[location] = op[2];
            }
        }
        for (unsigned location = 0; location < varying_count; ++location) {
            size_t i = interface_start;
            while (i < entry_end && words[i] != varyings[location]) ++i;
            if (!varyings[location] || i == entry_end) return NULL;
        }
    }

    const uint32_t stride = 16 * (1 + varying_count);
    uint32_t annotations[13 + 12 * 3] = {
        4u << 16 | SPV_DECORATE, output, SPV_XFB_BUFFER, 0,
        4u << 16 | SPV_DECORATE, output, SPV_XFB_STRIDE, stride,
        5u << 16 | SPV_MEMBER_DECORATE, position_struct, 0, SPV_OFFSET, 0,
    };
    size_t annotation_words = 13;
    for (unsigned location = 0; location < varying_count; ++location) {
        const uint32_t varying = varyings[location];
        const uint32_t extra[] = {
            4u << 16 | SPV_DECORATE, varying, SPV_XFB_BUFFER, 0,
            4u << 16 | SPV_DECORATE, varying, SPV_XFB_STRIDE, stride,
            4u << 16 | SPV_DECORATE, varying, SPV_OFFSET, 16 * (1 + location),
        };
        memcpy(annotations + annotation_words, extra, sizeof extra);
        annotation_words += sizeof extra / sizeof *extra;
    }
    uint32_t *result = malloc((count + 5 + annotation_words) * sizeof *words);
    if (!result) return NULL;
    memcpy(result, words, 5 * sizeof *words);
    memcpy(result + 5, capability, sizeof capability);
    memcpy(result + 7, words + 5, (entry_end - 5) * sizeof *words);
    memcpy(result + entry_end + 2, mode, sizeof mode);
    memcpy(result + entry_end + 5, words + entry_end, (position - entry_end) * sizeof *words);
    memcpy(result + position + 5, annotations, annotation_words * sizeof *words);
    memcpy(result + position + 5 + annotation_words, words + position, (count - position) * sizeof *words);
    *patched_count = count + 5 + annotation_words;
    return result;
}

uint32_t *vk_scene_xfb_spirv(const uint32_t *words, size_t count, size_t *patched_count) {
    return scene_xfb_spirv(words, count, patched_count, 0);
}

uint32_t *vk_scene_xfb_spirv_uv(const uint32_t *words, size_t count, size_t *patched_count) {
    return scene_xfb_spirv(words, count, patched_count, 1);
}

uint32_t *vk_scene_xfb_spirv_material(const uint32_t *words, size_t count, size_t *patched_count) {
    return scene_xfb_spirv(words, count, patched_count, 3);
}
