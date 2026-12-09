// Standalone RT01 fixture. No objects or submissions are shared with game replay.
#define VK_REC_IMPL
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "input.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_rt07_depth.h"
#include "sun_casters_spv.h"
#include "sun_visibility_spv.h"
#include "sun_reconstruct_spv.h"
#include "platform/platform.h"
#include "ray_query_spv.h"
#include "ray_scene_spv.h"

#define BUILD VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
#define AS_READ VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
#define AS_WRITE VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
#define COMPUTE VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT

#define CHECK(call) do { \
    VkResult result = (call); \
    if (result != VK_SUCCESS) { printf("probe-ray-query: %s failed (%d)\n", #call, (int)result); return 0; } \
} while (0)
// Vulkan can leave a failed output undefined. Only successful handles reach cleanup.
#define CREATE(handle, call) do { \
    VkResult result = (call); \
    if (result != VK_SUCCESS) { \
        (handle) = VK_NULL_HANDLE; \
        printf("probe-ray-query: %s failed (%d)\n", #call, (int)result); \
        return 0; \
    } \
} while (0)

typedef struct {
    VkBuffer handle;
    VmaAllocation allocation;
    VkDeviceAddress address;
    VkDeviceSize offset;
} RayBuffer;

typedef struct {
    VkAccelerationStructureKHR handle;
    RayBuffer storage, scratch;
} RayStructure;

typedef struct {
    VkCtx *ctx;
    PFN_vkGetAccelerationStructureBuildSizesKHR sizes;
    PFN_vkCreateAccelerationStructureKHR create;
    PFN_vkGetAccelerationStructureDeviceAddressKHR address;
    PFN_vkCmdBuildAccelerationStructuresKHR build;
    PFN_vkDestroyAccelerationStructureKHR destroy;
    VkCommandPool commands;
    VkCommandBuffer cb;
    VkFence fence;
    VkQueryPool timestamps;
    uint64_t timestamp_mask;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkPipelineLayout layout;
    VkShaderModule shader;
    VkPipeline pipeline;
    RayBuffer vertices, instances, output, rays;
    VkDeviceSize bytes_used, budget;
    RayStructure blas, tlas;
    unsigned fail_at, attempts, injected, storage_allocs, scratch_allocs, dispatches;
} RayProbe;

enum { RAY_COUNT = 5 };
typedef struct { uint32_t id; float distance; } RayHit;
_Static_assert(sizeof(RayHit) == 8, "must match GLSL std430 Hit");

static VkResult ray_buffer(RayProbe *p, RayBuffer *b, VkDeviceSize size, VkBufferUsageFlags usage,
                           VmaAllocationCreateFlags flags, VkDeviceSize address_align) {
    if (++p->attempts == p->fail_at) {
        p->injected = 1;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkDeviceSize pad = address_align ? address_align - 1 : 0;
    if (!size || size > UINT64_MAX - pad) return VK_ERROR_INITIALIZATION_FAILED;
    if (p->budget && size + pad > p->budget - p->bytes_used) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size + pad, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO, .flags = flags};
    RayBuffer buffer = {0};
    VkResult r = vmaCreateBuffer(p->ctx->vma, &bi, &ai, &buffer.handle, &buffer.allocation, NULL);
    if (r != VK_SUCCESS) return r;
    p->bytes_used += size + pad;
    *b = buffer;
    if (address_align) {
        VkBufferDeviceAddressInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b->handle};
        VkDeviceAddress base = vkGetBufferDeviceAddress(p->ctx->device, &info);
        if (!base) return VK_ERROR_INITIALIZATION_FAILED;
        b->offset = (0 - base) & pad;
        b->address = base + b->offset;
    }
    return VK_SUCCESS;
}

static int ray_structure_sized(RayProbe *p, RayStructure *as, VkAccelerationStructureBuildGeometryInfoKHR *build,
                               const uint32_t *counts) {
    VkAccelerationStructureBuildSizesInfoKHR size = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    p->sizes(p->ctx->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, build, counts, &size);
    CHECK(ray_buffer(p, &as->storage, size.accelerationStructureSize,
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                     0, 0));
    p->storage_allocs++;
    if (size.buildScratchSize) {
        CHECK(ray_buffer(p, &as->scratch, size.buildScratchSize,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         0, p->ctx->ray_scratch_alignment));
        p->scratch_allocs++;
    }
    VkAccelerationStructureCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = as->storage.handle, .size = size.accelerationStructureSize, .type = build->type};
    CREATE(as->handle, p->create(p->ctx->device, &ci, NULL, &as->handle));
    build->dstAccelerationStructure = as->handle;
    build->scratchData.deviceAddress = as->scratch.address;
    return 1;
}

static int ray_structure(RayProbe *p, RayStructure *as, VkAccelerationStructureBuildGeometryInfoKHR *build,
                         uint32_t count) {
    return ray_structure_sized(p, as, build, &count);
}

static int ray_pipeline(RayProbe *p) {
    VkDevice d = p->ctx->device;
    int scene = p->rays.handle != VK_NULL_HANDLE;
    unsigned count = scene ? 3 : 2;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo si = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = count, .pBindings = bindings};
    CREATE(p->set_layout, vkCreateDescriptorSetLayout(d, &si, NULL, &p->set_layout));
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p->set_layout};
    CREATE(p->layout, vkCreatePipelineLayout(d, &li, NULL, &p->layout));
    const VkDescriptorPoolSize counts[] = {{bindings[0].descriptorType, 1}, {bindings[1].descriptorType, count - 1}};
    VkDescriptorPoolCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = counts};
    CREATE(p->descriptors, vkCreateDescriptorPool(d, &di, NULL, &p->descriptors));
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p->descriptors, .descriptorSetCount = 1, .pSetLayouts = &p->set_layout};
    CHECK(vkAllocateDescriptorSets(d, &ai, &p->set));
    VkWriteDescriptorSetAccelerationStructureKHR as = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &p->tlas.handle};
    VkDescriptorBufferInfo output = {.buffer = p->output.handle, .range = VK_WHOLE_SIZE};
    VkDescriptorBufferInfo rays = {.buffer = p->rays.handle, .range = VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &as, .dstSet = p->set,
         .descriptorCount = 1, .descriptorType = bindings[0].descriptorType},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = 1,
         .descriptorCount = 1, .descriptorType = bindings[1].descriptorType, .pBufferInfo = &output},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = 2,
         .descriptorCount = 1, .descriptorType = bindings[2].descriptorType, .pBufferInfo = &rays}};
    vkUpdateDescriptorSets(d, count, writes, 0, NULL);
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = scene ? sizeof ray_scene_spv : sizeof ray_query_spv,
        .pCode = scene ? ray_scene_spv : ray_query_spv};
    CREATE(p->shader, vkCreateShaderModule(d, &sm, NULL, &p->shader));
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = p->layout,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = p->shader, .pName = "main"}};
    CHECK(vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pi, NULL, &p->pipeline));
    return 1;
}

static void ray_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 from, VkAccessFlags2 writes,
                        VkPipelineStageFlags2 to, VkAccessFlags2 accesses) {
    VkMemoryBarrier2 mem = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = from, .srcAccessMask = writes, .dstStageMask = to, .dstAccessMask = accesses};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mem};
    vkCmdPipelineBarrier2(cb, &dep);
}

static void ray_build(RayProbe *p, const VkAccelerationStructureBuildGeometryInfoKHR *build, uint32_t count) {
    const VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count};
    const VkAccelerationStructureBuildRangeInfoKHR *ranges[] = {&range};
    p->build(p->cb, 1, build, ranges);
}

static int ray_submit(RayProbe *p) {
    VkDevice d = p->ctx->device;
    CHECK(vkEndCommandBuffer(p->cb));
    VkCommandBufferSubmitInfo cb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = p->cb};
    VkSubmitInfo2 submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cb};
    vk_queue_lock();
    VkResult submitted = vkQueueSubmit2(p->ctx->gfx_queue, 1, &submit, p->fence);
    vk_queue_unlock();
    // Device loss still counts as a submit for resource lifetimes. Drain the fence before releasing anything.
    if (submitted != VK_ERROR_DEVICE_LOST) CHECK(submitted);
    VkResult waited = vkWaitForFences(d, 1, &p->fence, VK_TRUE, UINT64_MAX);
    if (waited != VK_SUCCESS && waited != VK_ERROR_DEVICE_LOST)
        rt_fatal("probe-ray-query: waiting for submission failed (%d)", (int)waited);
    // A lost device can finish using resources without producing readable results.
    CHECK(submitted);
    CHECK(waited);
    return 1;
}

static int ray_trace(RayProbe *p, const VkAccelerationStructureBuildGeometryInfoKHR *blas,
                     const VkAccelerationStructureBuildGeometryInfoKHR *tlas, int moved) {
    VkDevice d = p->ctx->device;
    VmaAllocator vma = p->ctx->vma;
    if (tlas) {
        VkAccelerationStructureDeviceAddressInfoKHR ai = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = p->blas.handle};
        VkDeviceAddress mesh = p->address(d, &ai);
        if (!mesh) { puts("probe-ray-query: BLAS address is zero"); return 0; }
        const VkAccelerationStructureInstanceKHR instances[] = {
            {.transform = {.matrix = {{1, 0, 0, moved ? 3 : 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
             .instanceCustomIndex = 7, .mask = 0xff, .accelerationStructureReference = mesh},
            {.transform = {.matrix = {{1, 0, 0, -3}, {0, 1, 0, 0}, {0, 0, 1, -1}}},
             .instanceCustomIndex = 19, .mask = 0xff, .accelerationStructureReference = mesh}};
        CHECK(vmaCopyMemoryToAllocation(vma, instances, p->instances.allocation, p->instances.offset, sizeof instances));
    }
    RayHit results[RAY_COUNT];
    memset(results, 0xff, sizeof results);
    CHECK(vmaCopyMemoryToAllocation(vma, results, p->output.allocation, 0, sizeof results));

    CHECK(vkResetCommandPool(d, p->commands, 0));
    CHECK(vkResetFences(d, 1, &p->fence));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                     .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(p->cb, &begin));
    if (tlas) {
        // Vertex and instance uploads are flushed before the build stage reads them.
        ray_barrier(p->cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, BUILD, VK_ACCESS_2_SHADER_READ_BIT);
        if (blas) ray_build(p, blas, 1);
        // Make the BLAS visible to the TLAS build and order prior uses of the TLAS and its scratch before rebuilding.
        ray_barrier(p->cb, BUILD | COMPUTE, AS_WRITE, BUILD, AS_READ | AS_WRITE);
        ray_build(p, tlas, 2);
    }
    ray_barrier(p->cb, BUILD, AS_WRITE, COMPUTE, AS_READ);
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    vkCmdBindDescriptorSets(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &p->set, 0, NULL);
    vkCmdDispatch(p->cb, 1, 1, 1);
    p->dispatches++;
    ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    if (!ray_submit(p)) return 0;

    CHECK(vmaCopyAllocationToMemory(vma, p->output.allocation, 0, results, sizeof results));
    const uint32_t miss = UINT32_MAX;
    const RayHit expected[RAY_COUNT] = {{moved ? miss : 7, moved ? -1 : 2}, {miss, -1},
                                      {moved ? 7 : miss, moved ? 2 : -1}, {19, 3}, {miss, -1}};
    for (unsigned i = 0; i < RAY_COUNT; i++) {
        printf("probe-ray-query: dispatch %u ray %u instance %u distance %.6f\n",
               p->dispatches, i, results[i].id, results[i].distance);
        if (results[i].id != expected[i].id || !(fabsf(results[i].distance - expected[i].distance) <= 0.00001f))
            return 0;
    }
    return 1;
}

static int ray_commands(RayProbe *p) {
    VkDevice d = p->ctx->device;
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = p->ctx->gfx_family};
    CREATE(p->commands, vkCreateCommandPool(d, &pi, NULL, &p->commands));
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = p->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(d, &ai, &p->cb));
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CREATE(p->fence, vkCreateFence(d, &fi, NULL, &p->fence));

    return 1;
}

static int ray_functions(RayProbe *p) {
    VkDevice d = p->ctx->device;
#define LOAD(member, name) p->member = (PFN_##name)vkGetDeviceProcAddr(d, #name)
    LOAD(sizes, vkGetAccelerationStructureBuildSizesKHR);
    LOAD(create, vkCreateAccelerationStructureKHR);
    LOAD(address, vkGetAccelerationStructureDeviceAddressKHR);
    LOAD(build, vkCmdBuildAccelerationStructuresKHR);
    LOAD(destroy, vkDestroyAccelerationStructureKHR);
#undef LOAD
    if (!p->sizes || !p->create || !p->address || !p->build || !p->destroy) {
        puts("probe-ray-query: missing acceleration structure entry point");
        return 0;
    }
    return 1;
}

static int ray_scene(RayProbe *p) {
    if (!ray_functions(p)) return 0;
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const float vertices[][3] = {{-1, -1, -2}, {1, -1, -2}, {0, 1, -2}};
    CHECK(ray_buffer(p, &p->vertices, sizeof vertices, input, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT, 4));
    CHECK(ray_buffer(p, &p->instances, 2 * sizeof(VkAccelerationStructureInstanceKHR), input,
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT, 16));
    CHECK(ray_buffer(p, &p->output, RAY_COUNT * sizeof(RayHit), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0));
    CHECK(vmaCopyMemoryToAllocation(p->ctx->vma, vertices, p->vertices.allocation, p->vertices.offset, sizeof vertices));
    VkAccelerationStructureGeometryKHR triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = p->vertices.address,
            .vertexStride = sizeof vertices[0], .maxVertex = 2, .indexType = VK_INDEX_TYPE_NONE_KHR}};
    VkAccelerationStructureGeometryKHR instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                               .data.deviceAddress = p->instances.address}};
    VkAccelerationStructureBuildGeometryInfoKHR blas = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, .geometryCount = 1, .pGeometries = &triangles},
        tlas = blas;
    tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlas.pGeometries = &instances;
    if (!ray_structure(p, &p->blas, &blas, 1) || !ray_structure(p, &p->tlas, &tlas, 2) || !ray_pipeline(p))
        return 0;

    if (!ray_commands(p)) return 0;

    return ray_trace(p, &blas, &tlas, 0) && ray_trace(p, NULL, NULL, 0) &&
           ray_trace(p, NULL, &tlas, 1) && ray_trace(p, NULL, NULL, 1) && ray_trace(p, NULL, &tlas, 0);
}

static void ray_release(RayProbe *p) {
    VkDevice d = p->ctx->device;
    vkDestroyCommandPool(d, p->commands, NULL);
    vkDestroyFence(d, p->fence, NULL);
    vkDestroyQueryPool(d, p->timestamps, NULL);
    vkDestroyPipeline(d, p->pipeline, NULL);
    vkDestroyShaderModule(d, p->shader, NULL);
    vkDestroyDescriptorPool(d, p->descriptors, NULL);
    vkDestroyPipelineLayout(d, p->layout, NULL);
    vkDestroyDescriptorSetLayout(d, p->set_layout, NULL);
    if (p->tlas.handle) p->destroy(d, p->tlas.handle, NULL);
    if (p->blas.handle) p->destroy(d, p->blas.handle, NULL);
    const RayBuffer *buffers[] = {&p->vertices, &p->instances, &p->output,
        &p->rays, &p->blas.storage, &p->blas.scratch, &p->tlas.storage, &p->tlas.scratch};
    for (size_t i = 0; i < sizeof buffers / sizeof *buffers; i++)
        if (buffers[i]->handle) vmaDestroyBuffer(p->ctx->vma, buffers[i]->handle, buffers[i]->allocation);
}

int probe_ray_query(void) {
    if (!vk_init()) return 1;
    VkCtx *c = vk_ctx();
    RayProbe p = {.ctx = c};
    int ok = 1;
    if (c->ray_scratch_alignment) {
        ok = ray_scene(&p);
        ray_release(&p);
        unsigned allocations = p.attempts;
        for (unsigned i = 1; ok && i <= allocations; i++) {
            RayProbe fail = {.ctx = c, .fail_at = i};
            ok = !ray_scene(&fail) && fail.injected && !fail.dispatches;
            ray_release(&fail);
            printf("probe-ray-query: injected allocation failure %u/%u, %s\n", i, allocations, ok ? "cleaned up" : "FAILED");
        }
        if (ok) {
            RayProbe retry = {.ctx = c};
            ok = ray_scene(&retry);
            ray_release(&retry);
            p.storage_allocs += retry.storage_allocs;
            p.scratch_allocs += retry.scratch_allocs;
            p.dispatches += retry.dispatches;
        }
    }
    printf("probe-ray-query: dispatches %u, AS storage allocations %u, RT scratch allocations %u (excluding injected failures)\n",
           p.dispatches, p.storage_allocs, p.scratch_allocs);
    int enabled = c->ray_scratch_alignment != 0;
    vk_mem_shutdown();
    vk_shutdown();
    long errors = vk_validation_errors_total();
    printf("probe-ray-query: %s (%ld validation errors)\n", !ok || errors ? "FAILED" : enabled ? "passed" : "skipped", errors);
    return !ok || errors;
}

enum {
    SCENE_MAGIC = 0x32305452u,   // "RT02" little endian
    DYNAMIC_SCENE_MAGIC = 0x34305452u,   // "RT04" little endian
    DYNAMIC_SCENE_MAX_STEPS = 16,
    SCENE_TRIANGLE_LIMIT = 262144,
    SCENE_RAY_LIMIT = 131072,
    SCENE_GROUP_SIZE = 32,
};

typedef struct { float vertex[3][3]; } RayTriangle;
typedef struct { float origin_min[4], direction_max[4]; } SceneRay;
_Static_assert(sizeof(RayTriangle) == 36 && sizeof(SceneRay) == 32, "RT02 binary fixture layout");

static void scene_timestamps(RayProbe *p, unsigned count_queries) {
    VkCtx *c = p->ctx;
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &count, NULL);
    VkQueueFamilyProperties *q = calloc(count, sizeof *q);
    if (!q) return;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &count, q);
    uint32_t bits = c->gfx_family < count ? q[c->gfx_family].timestampValidBits : 0;
    free(q);
    if (!bits) return;
    VkQueryPoolCreateInfo info = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = count_queries};
    VkQueryPool pool;
    if (vkCreateQueryPool(c->device, &info, NULL, &pool) != VK_SUCCESS) return;
    p->timestamps = pool;
    p->timestamp_mask = bits >= 64 ? UINT64_MAX : (1ull << bits) - 1;
}

typedef struct {
    VkAccelerationStructureGeometryKHR mesh, instance;
    VkAccelerationStructureBuildGeometryInfoKHR blas, tlas;
    VkDeviceAddress mesh_address;
} SceneBuild;

static int scene_prepare(RayProbe *p, SceneBuild *scene, uint32_t triangles, uint32_t rays) {
    VkCtx *c = p->ctx;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &as};
    vkGetPhysicalDeviceProperties2(c->phys, &props);
    uint32_t groups = (rays + SCENE_GROUP_SIZE - 1) / SCENE_GROUP_SIZE;
    if (triangles > as.maxPrimitiveCount || groups > c->props.limits.maxComputeWorkGroupCount[0] ||
        (VkDeviceSize)rays * sizeof(SceneRay) > c->props.limits.maxStorageBufferRange) {
        puts("probe-ray-scene: scene exceeds device limits");
        return 0;
    }
    if (!ray_functions(p)) return 0;
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const VmaAllocationCreateFlags upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    const VkDeviceSize vertex_bytes = (VkDeviceSize)triangles * sizeof(RayTriangle);
    const VkDeviceSize ray_bytes = (VkDeviceSize)rays * sizeof(SceneRay);
    const VkDeviceSize result_bytes = (VkDeviceSize)rays * sizeof(RayHit);
    CHECK(ray_buffer(p, &p->vertices, vertex_bytes, input, upload, 4));
    CHECK(ray_buffer(p, &p->instances, sizeof(VkAccelerationStructureInstanceKHR), input, upload, 16));
    CHECK(ray_buffer(p, &p->rays, ray_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, upload, 0));
    CHECK(ray_buffer(p, &p->output, result_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0));
    scene->mesh = (VkAccelerationStructureGeometryKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = p->vertices.address,
            .vertexStride = 3 * sizeof(float), .maxVertex = triangles * 3 - 1, .indexType = VK_INDEX_TYPE_NONE_KHR}};
    scene->instance = (VkAccelerationStructureGeometryKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = p->instances.address}};
    scene->blas = (VkAccelerationStructureBuildGeometryInfoKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR,
        .geometryCount = 1, .pGeometries = &scene->mesh};
    scene->tlas = scene->blas;
    scene->tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    scene->tlas.pGeometries = &scene->instance;
    if (!ray_structure(p, &p->blas, &scene->blas, triangles) || !ray_structure(p, &p->tlas, &scene->tlas, 1) ||
        !ray_pipeline(p) || !ray_commands(p)) return 0;
    VkAccelerationStructureDeviceAddressInfoKHR address = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = p->blas.handle};
    scene->mesh_address = p->address(c->device, &address);
    scene_timestamps(p, 3);
    return scene->mesh_address != 0;
}

static int scene_step(RayProbe *p, SceneBuild *scene, const RayTriangle *geometry, uint32_t triangles,
                      VkTransformMatrixKHR transform, int active, const SceneRay *sample, uint32_t rays,
                      RayHit *results) {
    VkCtx *c = p->ctx;
    unsigned groups = (rays + SCENE_GROUP_SIZE - 1) / SCENE_GROUP_SIZE;
    const VkDeviceSize ray_bytes = (VkDeviceSize)rays * sizeof *sample;
    const VkDeviceSize result_bytes = (VkDeviceSize)rays * sizeof *results;
    uint64_t start = kern_now_ns();
    const VkAccelerationStructureInstanceKHR instance = {
        .transform = transform, .mask = 0xff, .accelerationStructureReference = scene->mesh_address};
    if (triangles) {
        scene->mesh.geometry.triangles.maxVertex = triangles * 3 - 1;
        CHECK(vmaCopyMemoryToAllocation(c->vma, geometry, p->vertices.allocation, p->vertices.offset,
                                        (VkDeviceSize)triangles * sizeof *geometry));
    }
    CHECK(vmaCopyMemoryToAllocation(c->vma, &instance, p->instances.allocation, p->instances.offset, sizeof instance));
    CHECK(vmaCopyMemoryToAllocation(c->vma, sample, p->rays.allocation, 0, ray_bytes));
    if (p->dispatches) {
        CHECK(vkResetCommandPool(c->device, p->commands, 0));
        CHECK(vkResetFences(c->device, 1, &p->fence));
    }

    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(p->cb, &begin));
    if (p->timestamps) {
        vkCmdResetQueryPool(p->cb, p->timestamps, 0, 3);
        vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 0);
    }
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, BUILD, VK_ACCESS_2_SHADER_READ_BIT);
    if (triangles) ray_build(p, &scene->blas, triangles);
    // A TLAS still reads the previous BLAS when only the transform changes.
    ray_barrier(p->cb, BUILD, AS_WRITE, BUILD, AS_READ);
    ray_build(p, &scene->tlas, active ? 1 : 0);
    ray_barrier(p->cb, BUILD, AS_WRITE, COMPUTE, AS_READ);
    if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 1);
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    vkCmdBindDescriptorSets(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &p->set, 0, NULL);
    vkCmdDispatch(p->cb, groups, 1, 1);
    if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 2);
    p->dispatches++;
    ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    uint64_t submitted = kern_now_ns();
    if (!ray_submit(p)) return 0;
    CHECK(vmaCopyAllocationToMemory(c->vma, p->output.allocation, 0, results, result_bytes));
    printf("probe-ray-scene: %u triangles, %u rays, %llu requested buffer bytes, preparation %.3f ms, build/query/readback %.3f ms\n",
           triangles, rays, (unsigned long long)p->bytes_used, (submitted - start) / 1e6, (kern_now_ns() - submitted) / 1e6);
    uint64_t tick[3];
    if (p->timestamps && vkGetQueryPoolResults(c->device, p->timestamps, 0, 3, sizeof tick, tick, sizeof *tick,
                                               VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double ms = c->props.limits.timestampPeriod / 1e6;
        printf("probe-ray-scene: GPU build %.3f ms, query %.3f ms\n",
               ((tick[1] - tick[0]) & p->timestamp_mask) * ms, ((tick[2] - tick[1]) & p->timestamp_mask) * ms);
    }
    return 1;
}

static int scene_trace(RayProbe *p, const RayTriangle *geometry, uint32_t triangles,
                       const SceneRay *sample, uint32_t rays, RayHit *results) {
    SceneBuild scene;
    const VkTransformMatrixKHR identity = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    return scene_prepare(p, &scene, triangles, rays) &&
           scene_step(p, &scene, geometry, triangles, identity, 1, sample, rays, results);
}

static int finite_component(float value) { return fabsf(value) <= 1000000.0f; }

static int valid_scene_input(const RayTriangle *geometry, uint32_t triangles, const SceneRay *sample, uint32_t rays) {
    for (uint32_t i = 0; i < triangles; ++i)
        for (unsigned v = 0; v < 3; ++v)
            for (unsigned j = 0; j < 3; ++j)
                if (!finite_component(geometry[i].vertex[v][j])) return 0;
    for (uint32_t i = 0; i < rays; ++i) {
        float magnitude = 0;
        for (unsigned j = 0; j < 4; ++j) {
            if (!finite_component(sample[i].origin_min[j]) || !finite_component(sample[i].direction_max[j])) return 0;
            if (j < 3) magnitude += sample[i].direction_max[j] * sample[i].direction_max[j];
        }
        if (!(fabsf(magnitude - 1) < 0.0001f) || sample[i].origin_min[3] < 0 ||
            sample[i].origin_min[3] >= sample[i].direction_max[3]) return 0;
    }
    return 1;
}

static void scene_retire(RayProbe *p) {
    unsigned structures = (p->blas.handle != VK_NULL_HANDLE) + (p->tlas.handle != VK_NULL_HANDLE);
    ray_release(p);
    printf("probe-ray-scene: retired %u acceleration structures, 0 scene buffers retained\n", structures);
}

static int scene_transform_valid(const VkTransformMatrixKHR *transform) {
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 4; ++j)
            if (!finite_component(transform->matrix[i][j])) return 0;
    const float *a = transform->matrix[0], *b = transform->matrix[1], *c = transform->matrix[2];
    float det = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) +
                a[2] * (b[0] * c[1] - b[1] * c[0]);
    return isfinite(det) && fabsf(det) > 1e-8f;
}

static int scene_dynamic(RayProbe *p, FILE *f, uint32_t capacity, uint32_t rays, uint32_t steps,
                         RayTriangle *geometry, SceneRay *sample, RayHit *results) {
    SceneBuild scene;
    if (!scene_prepare(p, &scene, capacity, rays)) return 0;
    uint32_t last_generation = 0, last_count = 0, rebuilds = 0, reuses = 0, empty = 0;
    for (uint32_t step = 0; step < steps; ++step) {
        uint32_t fields[2];  // Generation zero removes the instance. Count zero reuses the active generation.
        VkTransformMatrixKHR transform;
        if (fread(fields, sizeof fields, 1, f) != 1 || fread(&transform, sizeof transform, 1, f) != 1)
            return 0;
        uint32_t generation = fields[0], count = fields[1];
        if ((!generation && count) || (generation && generation < last_generation) ||
            (generation > last_generation && !count) ||
            (generation && generation == last_generation && (!last_count || (count && count != last_count))))
            return 0;
        if (count > capacity ||
            !scene_transform_valid(&transform) || fread(geometry, sizeof *geometry, count, f) != count ||
            fread(sample, sizeof *sample, rays, f) != rays || !valid_scene_input(geometry, count, sample, rays))
            return 0;
        if (!scene_step(p, &scene, geometry, count, transform, generation != 0, sample, rays,
                        results + (size_t)step * rays)) return 0;
        if (generation) {
            last_generation = generation;
            if (count) last_count = count;
            rebuilds += count != 0;
            reuses += count == 0;
        } else {
            last_count = 0;
            empty++;
        }
        printf("probe-ray-scene: step %u instance generation %u %s\n", step, generation,
               count ? "built" : generation ? "reused" : "removed");
    }
    printf("probe-ray-scene: %u BLAS builds, %u BLAS reuses, %u empty TLAS builds, %u TLAS builds in all\n",
           rebuilds, reuses, empty, steps);
    return 1;
}

static int scene_file(VkCtx *c, const char *input, const char *output) {
    char destination[PLAT_PATH_MAX];
    if (!vk_scene_output_path(output, destination, sizeof destination, 0)) {
        fprintf(stderr, "probe-ray-scene: output must be a new file under the executable's build directory\n");
        return 0;
    }
    FILE *f = fopen(input, "rb");
    if (!f) return 0;
    uint32_t h[4] = {0};
    int have_header = fread(h, sizeof h, 1, f) == 1;
    int dynamic = h[0] == DYNAMIC_SCENE_MAGIC;
    int ok = have_header && (dynamic ? h[3] && h[3] <= DYNAMIC_SCENE_MAX_STEPS : h[0] == SCENE_MAGIC && !h[3]) &&
             h[1] && h[1] <= SCENE_TRIANGLE_LIMIT && h[2] && h[2] <= SCENE_RAY_LIMIT;
    size_t count = ok ? (size_t)h[2] * (dynamic ? h[3] : 1) : 0;
    RayTriangle *geometry = ok ? malloc(h[1] * sizeof *geometry) : NULL;
    SceneRay *sample = ok ? malloc(h[2] * sizeof *sample) : NULL;
    RayHit *results = ok ? malloc(count * sizeof *results) : NULL;
    RayProbe p = {.ctx = c, .budget = 64u << 20};
    if (ok && geometry && sample && results) {
        if (dynamic) ok = scene_dynamic(&p, f, h[1], h[2], h[3], geometry, sample, results);
        else ok = fread(geometry, sizeof *geometry, h[1], f) == h[1] &&
                  fread(sample, sizeof *sample, h[2], f) == h[2] && valid_scene_input(geometry, h[1], sample, h[2]);
        ok = ok && fgetc(f) == EOF && !ferror(f);
    } else ok = 0;
    fclose(f);
    if (ok && !dynamic) ok = scene_trace(&p, geometry, h[1], sample, h[2], results);
    if (ok) {
        f = fopen(destination, "wbx");
        if (f) {
            ok = fwrite(results, sizeof *results, count, f) == count;
            if (fclose(f)) ok = 0;
        } else ok = 0;
    }
    scene_retire(&p);
    free(results);
    free(sample);
    free(geometry);
    return ok;
}

static int scene_rebuild_fixture(VkCtx *c) {
    const SceneRay sample[] = {{{0, .01f, 0, .01f}, {0, 1, 0, 3.99f}},
                               {{0, .01f, 0, .01f}, {0, 1, 0, 6.f}}};
    RayTriangle geometry = {{{-1, 2, -1}, {0, 2, 1}, {1, 2, -1}}};
    for (unsigned pass = 0; pass < 3; ++pass) {
        const float y = pass == 1 ? 5.f : 2.f;
        for (unsigned v = 0; v < 3; ++v) geometry.vertex[v][1] = y;
        RayProbe p = {.ctx = c, .budget = 64u << 20};
        RayHit hits[2];
        int ok = scene_trace(&p, &geometry, 1, sample, 2, hits);
        scene_retire(&p);
        if (!ok || hits[0].id != (pass == 1 ? UINT32_MAX : 0) || hits[1].id != 0 ||
            !(fabsf(hits[0].distance - (pass == 1 ? -1.f : y - .01f)) <= .00001f) ||
            !(fabsf(hits[1].distance - (y - .01f)) <= .00001f)) return 0;
    }
    return 1;
}

int probe_ray_scene(void) {
    if (!vk_init()) return 1;
    VkCtx *c = vk_ctx();
    int enabled = c->ray_scratch_alignment != 0, ok = 1;
    if (enabled) {
        const char *input = cfg_get("TOTK_RT02_INPUT");
        ok = input && *input ? scene_file(c, input, cfg_get("TOTK_RT02_OUTPUT")) : scene_rebuild_fixture(c);
    }
    vk_mem_shutdown();
    vk_shutdown();
    long errors = vk_validation_errors_total();
    printf("probe-ray-scene: %s (%ld validation errors)\n", !ok || errors ? "FAILED" : enabled ? "passed" : "skipped, zero dispatches", errors);
    return !ok || errors;
}

// ---- RT03 one-frame replay integration

_Static_assert(sizeof(VkSunReceiverParams) == 100, "sun visibility push constants");
#define SUN_WIDTH 800u
#define SUN_HEIGHT 448u

typedef struct {
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipe;
} SunPipeline;

typedef struct {
    VkSunReceiverParams camera;
    float eye[3];
    VkImage target[4]; // Scene, device depth, linear depth and raster sunlight.
    uint64_t frame, level;
    int64_t world_us;
    unsigned config;
    int camera_mode;
} SunFrame;

static struct {
    RayProbe scene;
    SunPipeline casters, visibility, reconstruction;
    VkQueryPool coverage;
    int coverage_pending;
    RayBuffer history[2], contact_coverage;
    SunFrame previous;
    unsigned next_history;
    int sampled;
    RayBuffer mode, cutouts, rigid_vertices;
    RayStructure rigid;
    VkAccelerationStructureGeometryKHR mesh[2], instances, rigid_mesh;
    VkAccelerationStructureBuildGeometryInfoKHR blas, tlas, rigid_build;
    VkDeviceAddress rigid_address;
    uint32_t rigid_generation, probe_triangles;
    int rigid_action;
    unsigned local_timed;
    VkImage image[5];
    VkImageView view[5];
    VmaAllocation image_alloc[5];
    VkSampler sampler;
    PFN_vkCmdPushDescriptorSetKHR push;
    int ready, mode_copied, filter_copied, dispatched;
} sunlight;

// Span shared with sun_casters.comp. The second packed instance's mask shares word 28.
#define SUN_CASTER_OFFSET (2 * sizeof(VkAccelerationStructureInstanceKHR))
typedef struct {
    float eye[4];
    uint32_t draws, triangles, opaque, track, rigid_draw, pad[3];
    VkTransformMatrixKHR transform;
} SunCasterDispatch;
_Static_assert(SUN_CASTER_OFFSET == 128 && sizeof(SunCasterDispatch) == 96, "sun caster shader layout");

static int sun_pipeline(SunPipeline *p, const VkDescriptorType *types, uint32_t count, uint32_t push_bytes,
                        const uint32_t *code, size_t bytes) {
    VkDevice d = sunlight.scene.ctx->device;
    VkDescriptorSetLayoutBinding bindings[10];
    for (uint32_t i = 0; i < count; i++)
        bindings[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo set = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = count, .pBindings = bindings};
    CREATE(p->set, vkCreateDescriptorSetLayout(d, &set, NULL, &p->set));
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p->set, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CREATE(p->layout, vkCreatePipelineLayout(d, &layout, NULL, &p->layout));
    VkShaderModule shader = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo module = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
    CHECK(vkCreateShaderModule(d, &module, NULL, &shader));
    VkComputePipelineCreateInfo pipeline = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = shader, .pName = "main"}, .layout = p->layout};
    VkResult result = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pipeline, NULL, &p->pipe);
    vkDestroyShaderModule(d, shader, NULL);
    if (result != VK_SUCCESS) p->pipe = VK_NULL_HANDLE;
    return result == VK_SUCCESS;
}

static int sun_image(VkCtx *c, unsigned index) {
    VkImageCreateInfo img = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {SUN_WIDTH, SUN_HEIGHT, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VkImageFormatProperties properties;
    if (vkGetPhysicalDeviceImageFormatProperties(c->phys, img.format, img.imageType, img.tiling, img.usage, 0,
                                                  &properties) != VK_SUCCESS ||
        SUN_WIDTH > properties.maxExtent.width || SUN_HEIGHT > properties.maxExtent.height)
        return 0;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    CHECK(vmaCreateImage(c->vma, &img, &ai, &image, &alloc, NULL));
    sunlight.image[index] = image;
    sunlight.image_alloc[index] = alloc;
    VkImageViewCreateInfo view = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = img.format,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    CREATE(sunlight.view[index], vkCreateImageView(c->device, &view, NULL, &sunlight.view[index]));
    if (index) return 1;
    VkSamplerCreateInfo sampler = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST};
    CREATE(sunlight.sampler, vkCreateSampler(c->device, &sampler, NULL, &sunlight.sampler));
    return 1;
}

int vk_sun_shadow_mode_prepare(void) {
    RayProbe *p = &sunlight.scene;
    p->ctx = vk_ctx();
    if (sunlight.mode.handle) return 1;
    return ray_buffer(p, &sunlight.mode, 10 * 16,
                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0) == VK_SUCCESS;
}

int vk_sun_shadow_copy_mode(VkExec *ex, const VkDescriptorBufferInfo *source) {
    if (!sunlight.mode.handle || sunlight.mode_copied || !source->buffer || source->range < 4 * 16) return 0;
    rec_drain();
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy copy = {source->offset, 0, 4 * 16};
    vkCmdCopyBuffer(ex->cb, source->buffer, sunlight.mode.handle, 1, &copy);
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_HOST_READ_BIT);
    ex->recorded += 3;
    return sunlight.mode_copied = 1;
}

void vk_sun_shadow_copy_filter(VkExec *ex, const VkDescriptorBufferInfo *lighting, const VkDescriptorBufferInfo *camera) {
    if (!sunlight.mode_copied || sunlight.filter_copied) return;
    rec_drain();
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy light = {lighting->offset + 19 * 16, 4 * 16, 16};
    VkBufferCopy view = {camera->offset + 14 * 16, 5 * 16, 5 * 16};
    vkCmdCopyBuffer(ex->cb, lighting->buffer, sunlight.mode.handle, 1, &light);
    vkCmdCopyBuffer(ex->cb, camera->buffer, sunlight.mode.handle, 1, &view);
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    ex->recorded += 4;
    sunlight.filter_copied = 1;
}

static void sun_save_mode_slice(const char *directory, const char *name, VkDeviceSize offset, size_t bytes) {
    float words[20];
    if (vmaCopyAllocationToMemory(sunlight.scene.ctx->vma, sunlight.mode.allocation, offset, words, bytes) != VK_SUCCESS)
        return;
    char path[512];
    snprintf(path, sizeof path, "%s/%s.raw", directory, name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(words, 1, bytes, f);
        fclose(f);
    }
}

static void sun_save_probe_triangles(const char *directory) {
    RayProbe *p = &sunlight.scene;
    size_t bytes = sunlight.probe_triangles * 48u;
    void *geometry = malloc(bytes);
    if (!geometry) return;
    if (vmaCopyAllocationToMemory(p->ctx->vma, p->vertices.allocation, p->vertices.offset, geometry, bytes) == VK_SUCCESS) {
        char path[512];
        snprintf(path, sizeof path, "%s/rt04-probe-triangles.raw", directory);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(geometry, 1, bytes, f);
            fclose(f);
        }
    }
    free(geometry);
}

void vk_sun_shadow_save_mode(const char *directory) {
    if (sunlight.probe_triangles) sun_save_probe_triangles(directory);
    if (sunlight.mode_copied) sun_save_mode_slice(directory, "rt03-sun-mode", 0, 4 * 16);
    if (sunlight.filter_copied) {
        sun_save_mode_slice(directory, "rt03-light-filter", 4 * 16, 16);
        sun_save_mode_slice(directory, "rt03-filter-camera", 5 * 16, 5 * 16);
    }
}

int vk_sun_shadow_prepare(void) {
    if (sunlight.ready) return 1;
    VkCtx *c = vk_ctx();
    RayProbe *p = &sunlight.scene;
    p->ctx = c;
    p->budget = 64u << 20;
    if (vk_rt05_shadows && !c->has_fragment_stores) return 0;
    if (!vk_rt07_local && !vk_sun_shadow_mode_prepare()) return 0;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR limit = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &limit};
    vkGetPhysicalDeviceProperties2(c->phys, &props);
    sunlight.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    const uint32_t masked_capacity = vk_rt04_capture ? VK_SUN_MAX_CUTOUT_TRIANGLES : 0;
    if (!sunlight.push || limit.maxPrimitiveCount < VK_SUN_MAX_TRIANGLES + masked_capacity ||
        limit.maxInstanceCount < (vk_rt04_tracking ? 2u : 1u) ||
        limit.maxGeometryCount < (masked_capacity ? 2u : 1u) ||
        c->props.limits.maxComputeWorkGroupCount[0] < VK_SUN_MAX_TRIANGLES / 64 ||
        c->props.limits.maxStorageBufferRange < (32u << 20) + 4096 || !ray_functions(p))
        return 0;
    VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBufferUsageFlags build_input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VmaAllocationCreateFlags upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    VmaAllocationCreateFlags probe = vk_rt04_probe_indices ?
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT : 0;
    CHECK(ray_buffer(p, &p->vertices, VK_SUN_MAX_TRIANGLES * 48u, build_input | storage, probe, 16));
    VkDeviceSize caster_bytes = SUN_CASTER_OFFSET + VK_SUN_MAX_DRAWS * sizeof(VkSunCaster);
    if (vk_rt04_tracking) {
        CHECK(ray_buffer(p, &p->rays, caster_bytes, storage | build_input,
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 16));
        CHECK(ray_buffer(p, &sunlight.rigid_vertices, VK_SUN_MAX_RIGID_TRIANGLES * 48u, storage | build_input, 0, 16));
    } else {
        CHECK(ray_buffer(p, &p->rays, caster_bytes, storage, upload, 0));
        CHECK(ray_buffer(p, &p->instances, sizeof(VkAccelerationStructureInstanceKHR), build_input, upload, 16));
    }
    // std430 rounds the cutout record up to a multiple of 16 bytes after its screen positions.
    CHECK(ray_buffer(p, &sunlight.cutouts, (masked_capacity ? masked_capacity : 1) * 112u, storage, 0, 0));
    sunlight.mesh[0] = (VkAccelerationStructureGeometryKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = p->vertices.address,
            .vertexStride = 16, .maxVertex = VK_SUN_MAX_TRIANGLES * 3 - 1, .indexType = VK_INDEX_TYPE_NONE_KHR}};
    sunlight.mesh[1] = sunlight.mesh[0];
    sunlight.mesh[1].flags = 0;
    sunlight.instances = (VkAccelerationStructureGeometryKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = vk_rt04_tracking ? p->rays.address : p->instances.address}};
    sunlight.blas = (VkAccelerationStructureBuildGeometryInfoKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, .geometryCount = masked_capacity ? 2 : 1,
        .pGeometries = sunlight.mesh,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR};
    sunlight.tlas = sunlight.blas;
    sunlight.tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    sunlight.tlas.pGeometries = &sunlight.instances;
    sunlight.tlas.geometryCount = 1;
    const uint32_t limits[] = {VK_SUN_MAX_TRIANGLES, masked_capacity};
    if (!ray_structure_sized(p, &p->blas, &sunlight.blas, limits) ||
        !ray_structure(p, &p->tlas, &sunlight.tlas, vk_rt04_tracking ? 2 : 1))
        return 0;
    VkAccelerationStructureDeviceAddressInfoKHR handle = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = p->blas.handle};
    VkDeviceAddress address = p->address(c->device, &handle);
    if (!address) return 0;
    VkAccelerationStructureInstanceKHR identity = {
        .transform = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
        .mask = 0xff, .accelerationStructureReference = address};
    RayBuffer instance_buffer = vk_rt04_tracking ? p->rays : p->instances;
    CHECK(vmaCopyMemoryToAllocation(c->vma, &identity, instance_buffer.allocation, instance_buffer.offset, sizeof identity));
    if (vk_rt04_tracking) {
        sunlight.rigid_mesh = sunlight.mesh[0];
        sunlight.rigid_mesh.geometry.triangles.vertexData.deviceAddress = sunlight.rigid_vertices.address;
        sunlight.rigid_mesh.geometry.triangles.maxVertex = VK_SUN_MAX_RIGID_TRIANGLES * 3 - 1;
        sunlight.rigid_build = sunlight.blas;
        sunlight.rigid_build.geometryCount = 1;
        sunlight.rigid_build.pGeometries = &sunlight.rigid_mesh;
        if (!ray_structure(p, &sunlight.rigid, &sunlight.rigid_build, VK_SUN_MAX_RIGID_TRIANGLES)) return 0;
        handle.accelerationStructure = sunlight.rigid.handle;
        sunlight.rigid_address = p->address(c->device, &handle);
        if (!sunlight.rigid_address) return 0;
    }
    const VkDescriptorType caster_types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    if (!sun_pipeline(&sunlight.casters, caster_types, 4, sizeof(SunCasterDispatch), sun_casters_spv, sizeof sun_casters_spv))
        return 0;
    if (vk_rt07_local) {
        handle.accelerationStructure = p->tlas.handle;
        VkDeviceAddress tlas = p->address(c->device, &handle);
        if (!tlas) return 0;
        const uint32_t words[] = {(uint32_t)tlas, (uint32_t)(tlas >> 32)};
        CHECK(ray_buffer(p, &sunlight.mode, VK_RT07_STORAGE_BYTES,
                         storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, upload, 0));
        CHECK(vmaCopyMemoryToAllocation(c->vma, words, sunlight.mode.allocation, sunlight.mode.offset, sizeof words));
        scene_timestamps(p, 6);
        return sunlight.ready = 1;
    }
    const VkDescriptorType vis_types[] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    if (!sun_image(c, 0) || !sun_image(c, 1) || (masked_capacity && !sun_image(c, 2)) ||
        !sun_pipeline(&sunlight.visibility, vis_types, 10, sizeof(VkSunReceiverParams), sun_visibility_spv, sizeof sun_visibility_spv))
        return 0;
    if (vk_rt05_shadows) {
        const VkDescriptorType filter_types[] = {
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        for (unsigned i = 0; i < 2; i++)
            CHECK(ray_buffer(p, &sunlight.history[i], SUN_WIDTH * SUN_HEIGHT * 16u, storage, 0, 0));
        if (!sun_image(c, 3) || !sun_image(c, 4) ||
            !sun_pipeline(&sunlight.reconstruction, filter_types, 10, 128, sun_reconstruct_spv, sizeof sun_reconstruct_spv))
            return 0;
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 1};
        CREATE(sunlight.coverage, vkCreateQueryPool(c->device, &query, NULL, &sunlight.coverage));
        CHECK(ray_buffer(p, &sunlight.contact_coverage,
                         (1u + VK_RT05_COVERAGE_WIDTH * VK_RT05_COVERAGE_HEIGHT) * sizeof(uint32_t),
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT | storage, 0, 0));
        rt_log("rt05: directional history %u bytes", SUN_WIDTH * SUN_HEIGHT * 32u);
    }
    scene_timestamps(p, vk_rt05_shadows ? 4 : 3);
    return sunlight.ready = 1;
}

typedef struct {
    float projection[4], world_from_view[3][4], previous_from_view[3][4], previous_projection[4];
} SunReprojection;
_Static_assert(sizeof(SunReprojection) == 128, "sun reconstruction push constants");

static SunReprojection sun_reprojection(const SunFrame *prev, const SunFrame *now, int sampled) {
    SunReprojection motion = {0};
    memcpy(motion.projection, now->camera.projection, sizeof motion.projection);
    memcpy(motion.world_from_view, now->camera.world_from_view, sizeof motion.world_from_view);
    memcpy(motion.previous_projection, prev->camera.projection, 2 * sizeof(float));
    // Reproject relative to the eye. Both cameras have a centered projection and zero scene jitter.
    float delta[3], distance2 = 0, alignment = 0, light_alignment = 0;
    for (unsigned i = 0; i < 3; ++i) {
        delta[i] = now->eye[i] - prev->eye[i];
        distance2 += delta[i] * delta[i];
        float sun = 0, previous_sun = 0;
        for (unsigned j = 0; j < 3; ++j) {
            alignment += prev->camera.world_from_view[i][j] * now->camera.world_from_view[i][j];
            sun += now->camera.world_from_view[i][j] * now->camera.sun[j];
            previous_sun += prev->camera.world_from_view[i][j] * prev->camera.sun[j];
        }
        light_alignment += sun * previous_sun;
    }
    for (unsigned row = 0; row < 3; ++row) {
        for (unsigned k = 0; k < 3; ++k) {
            float axis = prev->camera.world_from_view[k][row];
            for (unsigned col = 0; col < 3; ++col)
                motion.previous_from_view[row][col] += axis * now->camera.world_from_view[k][col];
            motion.previous_from_view[row][3] += axis * delta[k];
        }
    }
    // The game varies the near plane during a pan. Both stored and predicted depth are already in metres.
    int same_fov = fabsf(prev->camera.projection[0] - motion.projection[0]) < 1e-5f * motion.projection[0] &&
                   fabsf(prev->camera.projection[1] - motion.projection[1]) < 1e-5f * motion.projection[1];
    // The relative rotation's trace is 1 + 2*cos(angle), including roll.
    motion.previous_projection[2] = sampled && now->camera_mode != INPUT_CAM_UNCLASSIFIED &&
        now->camera_mode == prev->camera_mode && now->level && now->level == prev->level &&
        now->frame == prev->frame + 1 && !memcmp(now->target, prev->target, sizeof now->target) &&
        now->config == prev->config && now->world_us >= prev->world_us && now->world_us - prev->world_us <= 250000 &&
        distance2 <= 100.f && alignment >= 2.64f && light_alignment >= .9998f && same_fov;
    return motion;
}

static void sun_reconstruct(RayProbe *p, const SunFrame *now, const VkDescriptorImageInfo *device_view,
                            const VkDescriptorImageInfo *linear_view, VkImageView classes) {
    SunReprojection motion = sun_reprojection(&sunlight.previous, now, sunlight.sampled);
    int continuous = motion.previous_projection[2] != 0;
    if (vk_rt05_shadows == 2) motion.previous_projection[2] = -1.f;
    motion.previous_projection[3] = (classes != VK_NULL_HANDLE) + (vk_rt06_ambient ? 2 : 0);

    const VkDescriptorImageInfo images[] = {
        {sunlight.sampler, sunlight.view[3], VK_IMAGE_LAYOUT_GENERAL}, *linear_view,
        {sunlight.sampler, classes ? classes : linear_view->imageView, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, sunlight.view[0], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, sunlight.view[1], VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, sunlight.view[4], VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorBufferInfo history[] = {{sunlight.history[sunlight.next_history ^ 1].handle, 0, VK_WHOLE_SIZE},
                                        {sunlight.history[sunlight.next_history].handle, 0, VK_WHOLE_SIZE}};
    VkDescriptorBufferInfo mask = vk_sun_composite_mask();
    VkWriteDescriptorSet writes[10];
    for (unsigned i = 0; i < 10; ++i) {
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1};
        if (i == 3 || i == 4) {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &history[i - 3];
        } else if (i == 8) {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &mask;
        } else if (i == 9) {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = device_view;
        } else {
            writes[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = &images[i < 3 ? i : i - 2];
        }
    }
    ray_barrier(p->cb, COMPUTE | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                COMPUTE, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.reconstruction.pipe);
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.reconstruction.layout, 0, 10, writes);
    vkCmdPushConstants(p->cb, sunlight.reconstruction.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof motion, &motion);
    vkCmdDispatch(p->cb, SUN_WIDTH / 8, SUN_HEIGHT / 8, 1);
    rt_log("%s: frame %llu world %lld us, %s, class %u, history %s", vk_rt06_ambient ? "rt06" : "rt05",
           (unsigned long long)now->frame, (long long)now->world_us,
           vk_rt06_ambient ? "8 spp" : vk_rt05_shadows == 2 ? "64 spp" : "1 spp", classes != VK_NULL_HANDLE,
           continuous ? "continuous" : "reset");
    if (vk_rt05_debug) rt_log("rt05: camera context %d, level %#llx, configuration %u", now->camera_mode,
                             (unsigned long long)now->level, now->config);
    sunlight.previous = *now;
    sunlight.sampled = 0;
    sunlight.next_history ^= 1;
}

int vk_sun_composite_ready(const VkExec *ex) {
    // History and contact shading must use the same direct-light draw.
    return sunlight.coverage && !sunlight.coverage_pending && !ex->oq_counting && ex->oq_open < 0;
}

VkQueryPool vk_sun_composite_query(void) {
    sunlight.coverage_pending = 1;
    return sunlight.coverage;
}

VkDescriptorBufferInfo vk_sun_composite_mask(void) {
    return (VkDescriptorBufferInfo){sunlight.contact_coverage.handle, 0,
        (1u + VK_RT05_COVERAGE_WIDTH * VK_RT05_COVERAGE_HEIGHT) * sizeof(uint32_t)};
}

int vk_sun_contact_coverage(VkRt03Contact *contact) {
    if (!sunlight.coverage_pending || !sunlight.contact_coverage.handle) return 0;
    contact->coverage = vk_sun_composite_mask();
    return 1;
}

static void sun_composite_results(VkDevice device) {
    uint64_t samples = 0;
    sunlight.sampled = 0;
    if (sunlight.coverage_pending) {
        if (vkGetQueryPoolResults(device, sunlight.coverage, 0, 1, sizeof samples, &samples, sizeof samples,
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            sunlight.sampled = samples != 0;
        rt_log(vk_rt06_ambient ? "rt06: frame %llu GPU coverage %u of 1 composites" :
                                 "rt05: frame %llu GPU coverage %u of 1 composites",
               (unsigned long long)sunlight.previous.frame, (unsigned)sunlight.sampled);
    }
    sunlight.coverage_pending = 0;
}

VkImage vk_sun_debug_image(void) {
    return sunlight.dispatched ? sunlight.image[4] : VK_NULL_HANDLE;
}

VkImage vk_sun_raw_image(void) {
    return sunlight.dispatched ? sunlight.image[3] : VK_NULL_HANDLE;
}

VkDescriptorBufferInfo vk_rt07_scene_binding(void) {
    return (VkDescriptorBufferInfo){sunlight.mode.handle, sunlight.mode.offset, VK_RT07_STORAGE_BYTES};
}

int vk_rt07_scene_built(void) {
    return vk_rt07_local && sunlight.dispatched;
}

void vk_rt07_point_timestamp(VkExec *ex, int end) {
    RayProbe *p = &sunlight.scene;
    if (!p->timestamps || sunlight.local_timed == 2) return;
    rc_vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, p->timestamps,
                         2 + 2 * sunlight.local_timed + (end != 0));
    if (end) sunlight.local_timed++;
    ex->recorded++;
}

// RT07 uses the built scene through its per-light draw and has no sunlight image to return.
VkImageView vk_sun_shadow_record(VkExec *ex, const VkSunCaster *caster, uint32_t draws, uint32_t triangles,
                                uint32_t opaque, const VkDescriptorImageInfo *opacity, const VkSunRigid *rigid,
                                VkBuffer feedback, VkDeviceSize feedback_bytes, const float eye[4], const VkSunReceiverParams *params,
                                const VkTexImage *device, const VkTexImage *linear, const VkTexImage *light, VkImageView classes, VkImage scene_image) {
    RayProbe *p = &sunlight.scene;
    if (!sunlight.ready || (!vk_rt07_local && !sunlight.mode_copied) || sunlight.dispatched || !draws || draws > VK_SUN_MAX_DRAWS ||
        !opaque || triangles > VK_SUN_MAX_TRIANGLES || opaque > triangles ||
        triangles - opaque > VK_SUN_MAX_CUTOUT_TRIANGLES ||
        (triangles != opaque && (!opacity || sunlight.blas.geometryCount != 2)))
        return VK_NULL_HANDLE;
    uint32_t masked = triangles - opaque;
    if (vmaCopyMemoryToAllocation(p->ctx->vma, caster, p->rays.allocation, p->rays.offset + SUN_CASTER_OFFSET,
                                  draws * sizeof *caster) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    unsigned action = 0;
    if (rigid) {
        action = rigid->generation == sunlight.rigid_generation ? 2 : 1;
        VkAccelerationStructureInstanceKHR instance = {
            .transform = rigid->transform, .instanceCustomIndex = rigid->generation & 0xffffff,
            .accelerationStructureReference = sunlight.rigid_address};
        if (vmaCopyMemoryToAllocation(p->ctx->vma, &instance, p->rays.allocation,
                                      p->rays.offset + sizeof instance, sizeof instance) != VK_SUCCESS)
            return VK_NULL_HANDLE;
    }
    VkDescriptorImageInfo images[6];
    const VkTexImage *inputs[] = {device, linear, light};
    for (unsigned i = 0; !vk_rt07_local && i < 3; i++) {
        const VkTexImage *t = inputs[i];
        VkImageView view = vk_exec_target_view(t, t->format, VK_IMAGE_VIEW_TYPE_2D, t->aspect, 0, 0, 1, 0);
        if (!view) return VK_NULL_HANDLE;
        images[i] = (VkDescriptorImageInfo){sunlight.sampler, view, VK_IMAGE_LAYOUT_GENERAL};
    }
    unsigned targets = sunlight.view[2] ? 3 : 2;
    for (unsigned i = 0; i < targets; i++)
        images[3 + i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, sunlight.view[i], VK_IMAGE_LAYOUT_GENERAL};

    int reconstruct = sunlight.reconstruction.pipe != VK_NULL_HANDLE;
    if (reconstruct) images[4].imageView = sunlight.view[3]; // Keep raw samples separate from the filtered contact status.
    p->cb = ex->cb;
    rec_drain();
    if (reconstruct) vkCmdResetQueryPool(p->cb, sunlight.coverage, 0, 1);
    if (reconstruct && !vk_dump_rt05_class_mask_ready(ex)) {
        VkDescriptorBufferInfo mask = vk_sun_composite_mask();
        vkCmdFillBuffer(p->cb, mask.buffer, sizeof(uint32_t), mask.range - sizeof(uint32_t), VK_RT05_EMPTY_COVERAGE);
        vkCmdFillBuffer(p->cb, mask.buffer, 0, sizeof(uint32_t), 1);
        ray_barrier(p->cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | COMPUTE,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    if (p->timestamps) {
        vkCmdResetQueryPool(p->cb, p->timestamps, 0, vk_rt07_local ? 6 : reconstruct ? 4 : 3);
        vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 0);
    }
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_2_HOST_BIT | COMPUTE,
        VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
        VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, COMPUTE,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDescriptorBufferInfo buffers[] = {{feedback, 0, feedback_bytes},
        {p->rays.handle, p->rays.offset, SUN_CASTER_OFFSET + draws * sizeof *caster},
        {p->vertices.handle, p->vertices.offset, triangles * 48u},
        {sunlight.cutouts.handle, 0, (masked ? masked : 1) * 112u}};
    VkWriteDescriptorSet writes[10] = {0};
    for (unsigned i = 0; i < 4; i++)
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffers[i]};
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.casters.pipe);
    SunCasterDispatch scene = {.draws = draws, .triangles = triangles, .opaque = opaque,
                               .rigid_draw = rigid ? rigid->draw : UINT32_MAX};
    memcpy(scene.eye, eye, sizeof scene.eye);
    if (rigid) {
        VkDescriptorBufferInfo vertices = buffers[2];
        buffers[2] = (VkDescriptorBufferInfo){sunlight.rigid_vertices.handle, sunlight.rigid_vertices.offset,
                                             VK_SUN_MAX_RIGID_TRIANGLES * 48u};
        sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.casters.layout, 0, 4, writes);
        scene.track = action;
        scene.transform = rigid->transform;
        vkCmdPushConstants(p->cb, sunlight.casters.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof scene, &scene);
        vkCmdDispatch(p->cb, 1, 1, 1);
        ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, COMPUTE,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        buffers[2] = vertices;
        scene.track = 0;
    }
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.casters.layout, 0, 4, writes);
    vkCmdPushConstants(p->cb, sunlight.casters.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof scene, &scene);
    vkCmdDispatch(p->cb, (triangles + 63) / 64, 1, 1);
    ray_barrier(p->cb, COMPUTE | VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT, BUILD, VK_ACCESS_2_SHADER_READ_BIT);
    sunlight.mesh[0].geometry.triangles.maxVertex = opaque * 3 - 1;
    sunlight.mesh[1].geometry.triangles.maxVertex = masked ? masked * 3 - 1 : 0;
    sunlight.mesh[1].geometry.triangles.vertexData.deviceAddress = p->vertices.address + (masked ? opaque * 48u : 0);
    const VkAccelerationStructureBuildRangeInfoKHR ranges[] = {{.primitiveCount = opaque}, {.primitiveCount = masked}};
    const VkAccelerationStructureBuildRangeInfoKHR *range = ranges;
    p->build(p->cb, 1, &sunlight.blas, &range);
    if (action == 1) {
        uint32_t rigid_triangles = caster[rigid->draw].range[1];
        sunlight.rigid_mesh.geometry.triangles.maxVertex = rigid_triangles * 3 - 1;
        ray_build(p, &sunlight.rigid_build, rigid_triangles);
    }
    ray_barrier(p->cb, BUILD, AS_WRITE, BUILD, AS_READ);
    ray_build(p, &sunlight.tlas, rigid ? 2 : 1);

    if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 1);
    if (vk_rt07_local) {
        ray_barrier(p->cb, BUILD, AS_WRITE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, AS_READ);
        ex->recorded += 10;
        vk_exec_draw_new_cb(ex);
        sunlight.dispatched = 1;
        rt_log("rt07: %u caster draws, %u triangle capacity, %llu bytes reserved",
               draws, triangles, (unsigned long long)p->bytes_used);
        return VK_NULL_HANDLE;
    }
    VkImageMemoryBarrier2 barriers[5];
    unsigned initialized = reconstruct ? 5 : targets;
    for (unsigned i = 0; i < initialized; i++)
        barriers[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .dstStageMask = COMPUTE, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = sunlight.image[i], .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo ready = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = initialized,
                              .pImageMemoryBarriers = barriers};
    vkCmdPipelineBarrier2(p->cb, &ready);
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, COMPUTE,
                AS_READ | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    VkWriteDescriptorSetAccelerationStructureKHR as = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &p->tlas.handle};
    writes[0] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &as, .descriptorCount = 1,
                                      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
    for (unsigned i = 1; i < 6; i++)
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = i >= 4 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &images[i - 1]};
    VkDescriptorBufferInfo mode = {sunlight.mode.handle, 0, 4 * 16};
    writes[6] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &mode};
    writes[7] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = opacity ? opacity : &images[2]};
    writes[8] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffers[3]};
    writes[9] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &images[targets + 2]};
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.visibility.pipe);
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.visibility.layout, 0, 10, writes);
    vkCmdPushConstants(p->cb, sunlight.visibility.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *params, params);
    vkCmdDispatch(p->cb, SUN_WIDTH / 8, SUN_HEIGHT / 8, 1);
    if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 2);
    if (reconstruct) {
        SunFrame now = {.camera = *params, .eye = {eye[0], eye[1], eye[2]},
            .target = {scene_image, device->image, linear->image, light->image},
            .frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1, .level = frame_step_scene(),
            .world_us = frame_step_world_us(), .config = cfg_version(), .camera_mode = input_camera_context()};
        sun_reconstruct(p, &now, &images[0], &images[1], classes);
        if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 3);
    }
    ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    unsigned probe_triangles = (params->debug & VK_SUN_DEBUG_MOTION) ? triangles : 0;
    if (rigid || probe_triangles)
        ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    ex->recorded += 15 + (reconstruct ? 6 : 0) + (rigid ? 5 + (action == 1) : 0);
    vk_exec_draw_new_cb(ex);
    sunlight.dispatched = 1;
    sunlight.probe_triangles = probe_triangles;
    sunlight.rigid_action = action;
    sunlight.rigid_generation = rigid ? rigid->generation : 0;
    rt_log("rt03: frame %llu, %u caster draws, %u triangle capacity, %llu scene buffer bytes",
           (unsigned long long)(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1), draws, triangles,
           (unsigned long long)p->bytes_used);
    return sunlight.view[0];
}

VkImage vk_sun_shadow_image(int status) {
    return sunlight.dispatched ? sunlight.image[status != 0] : VK_NULL_HANDLE;
}

VkImage vk_sun_cutout_image(void) {
    return sunlight.dispatched ? sunlight.image[2] : VK_NULL_HANDLE;
}

VkImageView vk_sun_shadow_status(void) {
    return sunlight.dispatched ? sunlight.view[1] : VK_NULL_HANDLE;
}

int vk_sun_shadow_reset(void) {
    RayProbe *p = &sunlight.scene;
    if (!p->ctx) return 0;
    VkDevice d = p->ctx->device;
    sun_composite_results(d);
    uint64_t tick[6];
    unsigned count = vk_rt07_local ? 2 + 2 * sunlight.local_timed : sunlight.reconstruction.pipe ? 4 : 3;
    if (sunlight.dispatched && p->timestamps &&
        vkGetQueryPoolResults(d, p->timestamps, 0, count, sizeof tick, tick, sizeof *tick, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double to_ms = p->ctx->props.limits.timestampPeriod / 1e6;
        if (vk_rt07_local) {
            rt_log("rt07: GPU geometry decode and build %.3f ms", ((tick[1] - tick[0]) & p->timestamp_mask) * to_ms);
            for (unsigned i = 2; i + 1 < count; i += 2)
                rt_log("rt07: GPU point draw %.3f ms", ((tick[i+1] - tick[i]) & p->timestamp_mask) * to_ms);
        } else rt_log(vk_rt06_ambient ? "rt06: GPU geometry decode and build %.3f ms, ambient trace %.3f ms" :
                                 "rt03: GPU geometry decode and build %.3f ms, sun trace %.3f ms",
               ((tick[1] - tick[0]) & p->timestamp_mask) * to_ms, ((tick[2] - tick[1]) & p->timestamp_mask) * to_ms);
        if (sunlight.reconstruction.pipe)
            rt_log("%s: GPU filter %.3f ms", vk_rt06_ambient ? "rt06" : "rt05",
                   ((tick[3] - tick[2]) & p->timestamp_mask) * to_ms);
    }
    int current = 0;
    if (sunlight.rigid_action) {
        VkAccelerationStructureInstanceKHR rigid;
        current = vmaCopyAllocationToMemory(p->ctx->vma, p->rays.allocation,
            p->rays.offset + sizeof rigid, &rigid, sizeof rigid) == VK_SUCCESS && rigid.mask == 0xff;
        rt_log("rt04: rigid instance generation %u %s, current transform (%.4f, %.4f, %.4f)",
               sunlight.rigid_generation, !current ? "rejected, using current cascade" :
               sunlight.rigid_action == 1 ? "built" : "reused",
               current ? rigid.transform.matrix[0][3] : 0, current ? rigid.transform.matrix[1][3] : 0,
               current ? rigid.transform.matrix[2][3] : 0);
    }
    if (!current) sunlight.rigid_generation = 0;
    sunlight.rigid_action = sunlight.mode_copied = sunlight.filter_copied = sunlight.dispatched = 0;
    sunlight.local_timed = 0;
    return current;
}

void vk_sun_shadow_release(void) {
    RayProbe *p = &sunlight.scene;
    if (!p->ctx) return;
    VkDevice d = p->ctx->device;
    vk_sun_shadow_reset();
    for (unsigned i = 0; i < 5; i++) {
        vkDestroyImageView(d, sunlight.view[i], NULL);
        if (sunlight.image[i]) vmaDestroyImage(p->ctx->vma, sunlight.image[i], sunlight.image_alloc[i]);
    }
    vkDestroySampler(d, sunlight.sampler, NULL);
    vkDestroyQueryPool(d, sunlight.coverage, NULL);
    if (sunlight.contact_coverage.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.contact_coverage.handle, sunlight.contact_coverage.allocation);
    for (unsigned i = 0; i < 2; ++i)
        if (sunlight.history[i].handle) vmaDestroyBuffer(p->ctx->vma, sunlight.history[i].handle, sunlight.history[i].allocation);
    const SunPipeline *pipes[] = {&sunlight.visibility, &sunlight.casters, &sunlight.reconstruction};
    for (unsigned i = 0; i < 3; i++) {
        vkDestroyPipeline(d, pipes[i]->pipe, NULL);
        vkDestroyPipelineLayout(d, pipes[i]->layout, NULL);
        vkDestroyDescriptorSetLayout(d, pipes[i]->set, NULL);
    }
    if (sunlight.mode.handle) vmaDestroyBuffer(p->ctx->vma, sunlight.mode.handle, sunlight.mode.allocation);
    if (sunlight.cutouts.handle) vmaDestroyBuffer(p->ctx->vma, sunlight.cutouts.handle, sunlight.cutouts.allocation);
    if (sunlight.rigid.handle) p->destroy(d, sunlight.rigid.handle, NULL);
    const RayBuffer rigid_buffers[] = {sunlight.rigid_vertices, sunlight.rigid.storage, sunlight.rigid.scratch};
    for (unsigned i = 0; i < sizeof rigid_buffers / sizeof *rigid_buffers; i++)
        if (rigid_buffers[i].handle) vmaDestroyBuffer(p->ctx->vma, rigid_buffers[i].handle, rigid_buffers[i].allocation);
    ray_release(p);
    memset(&sunlight, 0, sizeof sunlight);
}
