// Standalone RT01 fixture. No objects or submissions are shared with game replay.
#define VK_REC_IMPL
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "vk_exec.h"
#include "sun_casters_spv.h"
#include "sun_visibility_spv.h"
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

static int ray_structure(RayProbe *p, RayStructure *as, VkAccelerationStructureBuildGeometryInfoKHR *build,
                         uint32_t count) {
    VkAccelerationStructureBuildSizesInfoKHR size = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    p->sizes(p->ctx->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, build, &count, &size);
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
    SCENE_TRIANGLE_LIMIT = 262144,
    SCENE_RAY_LIMIT = 131072,
    SCENE_GROUP_SIZE = 32,
};

typedef struct { float vertex[3][3]; } RayTriangle;
typedef struct { float origin_min[4], direction_max[4]; } SceneRay;
_Static_assert(sizeof(RayTriangle) == 36 && sizeof(SceneRay) == 32, "RT02 binary fixture layout");

static void scene_timestamps(RayProbe *p) {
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
        .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 3};
    VkQueryPool pool;
    if (vkCreateQueryPool(c->device, &info, NULL, &pool) != VK_SUCCESS) return;
    p->timestamps = pool;
    p->timestamp_mask = bits >= 64 ? UINT64_MAX : (1ull << bits) - 1;
}

static int scene_trace(RayProbe *p, const RayTriangle *geometry, uint32_t triangles,
                       const SceneRay *sample, uint32_t rays, RayHit *results) {
    VkCtx *c = p->ctx;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &as};
    vkGetPhysicalDeviceProperties2(c->phys, &props);
    uint32_t groups = (rays + SCENE_GROUP_SIZE - 1) / SCENE_GROUP_SIZE;
    if (triangles > as.maxPrimitiveCount || groups > c->props.limits.maxComputeWorkGroupCount[0] ||
        (VkDeviceSize)rays * sizeof *sample > c->props.limits.maxStorageBufferRange) {
        puts("probe-ray-scene: scene exceeds device limits");
        return 0;
    }
    if (!ray_functions(p)) return 0;
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const VmaAllocationCreateFlags upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    const VkDeviceSize vertex_bytes = (VkDeviceSize)triangles * sizeof *geometry;
    const VkDeviceSize ray_bytes = (VkDeviceSize)rays * sizeof *sample;
    const VkDeviceSize result_bytes = (VkDeviceSize)rays * sizeof *results;
    uint64_t start = kern_now_ns();
    CHECK(ray_buffer(p, &p->vertices, vertex_bytes, input, upload, 4));
    CHECK(ray_buffer(p, &p->instances, sizeof(VkAccelerationStructureInstanceKHR), input, upload, 16));
    CHECK(ray_buffer(p, &p->rays, ray_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, upload, 0));
    CHECK(ray_buffer(p, &p->output, result_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0));
    VkAccelerationStructureGeometryKHR mesh = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = p->vertices.address,
            .vertexStride = 3 * sizeof(float), .maxVertex = triangles * 3 - 1, .indexType = VK_INDEX_TYPE_NONE_KHR}};
    VkAccelerationStructureGeometryKHR instance = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = p->instances.address}};
    VkAccelerationStructureBuildGeometryInfoKHR blas = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR, .geometryCount = 1, .pGeometries = &mesh},
        tlas = blas;
    tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlas.pGeometries = &instance;
    if (!ray_structure(p, &p->blas, &blas, triangles) || !ray_structure(p, &p->tlas, &tlas, 1) ||
        !ray_pipeline(p) || !ray_commands(p)) return 0;
    VkAccelerationStructureDeviceAddressInfoKHR address = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = p->blas.handle};
    VkDeviceAddress mesh_address = p->address(c->device, &address);
    if (!mesh_address) return 0;
    const VkAccelerationStructureInstanceKHR identity = {
        .transform = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
        .mask = 0xff, .accelerationStructureReference = mesh_address};
    CHECK(vmaCopyMemoryToAllocation(c->vma, geometry, p->vertices.allocation, p->vertices.offset, vertex_bytes));
    CHECK(vmaCopyMemoryToAllocation(c->vma, &identity, p->instances.allocation, p->instances.offset, sizeof identity));
    CHECK(vmaCopyMemoryToAllocation(c->vma, sample, p->rays.allocation, 0, ray_bytes));

    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    scene_timestamps(p);
    CHECK(vkBeginCommandBuffer(p->cb, &begin));
    if (p->timestamps) {
        vkCmdResetQueryPool(p->cb, p->timestamps, 0, 3);
        vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 0);
    }
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, BUILD, VK_ACCESS_2_SHADER_READ_BIT);
    ray_build(p, &blas, triangles);
    ray_barrier(p->cb, BUILD, AS_WRITE, BUILD, AS_READ);
    ray_build(p, &tlas, 1);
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

static int scene_file(VkCtx *c, const char *input, const char *output) {
    char destination[PLAT_PATH_MAX];
    if (!vk_scene_output_path(output, destination, sizeof destination, 0)) {
        fprintf(stderr, "probe-ray-scene: output must be a new file under the executable's build directory\n");
        return 0;
    }
    FILE *f = fopen(input, "rb");
    if (!f) return 0;
    uint32_t h[4] = {0};
    int ok = fread(h, sizeof h, 1, f) == 1 && h[0] == SCENE_MAGIC && !h[3] &&
             h[1] && h[1] <= SCENE_TRIANGLE_LIMIT && h[2] && h[2] <= SCENE_RAY_LIMIT;
    RayTriangle *geometry = ok ? malloc(h[1] * sizeof *geometry) : NULL;
    SceneRay *sample = ok ? malloc(h[2] * sizeof *sample) : NULL;
    RayHit *results = ok ? malloc(h[2] * sizeof *results) : NULL;
    ok = ok && geometry && sample && results && fread(geometry, sizeof *geometry, h[1], f) == h[1] &&
         fread(sample, sizeof *sample, h[2], f) == h[2] && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    RayProbe p = {.ctx = c, .budget = 64u << 20};
    if (ok) ok = valid_scene_input(geometry, h[1], sample, h[2]) && scene_trace(&p, geometry, h[1], sample, h[2], results);
    if (ok) {
        f = fopen(destination, "wbx");
        if (f) {
            ok = fwrite(results, sizeof *results, h[2], f) == h[2];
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

_Static_assert(sizeof(VkSunReceiverParams) == 96, "sun visibility push constants");
#define SUN_WIDTH 800u
#define SUN_HEIGHT 448u

typedef struct {
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipe;
} SunPipeline;

static struct {
    RayProbe scene;
    SunPipeline casters, visibility;
    RayBuffer mode;
    VkAccelerationStructureGeometryKHR mesh, instances;
    VkAccelerationStructureBuildGeometryInfoKHR blas, tlas;
    VkImage image[2];
    VkImageView view[2];
    VmaAllocation image_alloc[2];
    VkSampler sampler;
    PFN_vkCmdPushDescriptorSetKHR push;
    int ready, mode_copied, filter_copied, dispatched;
} sunlight;

static int sun_pipeline(SunPipeline *p, const VkDescriptorType *types, uint32_t count, uint32_t push_bytes,
                        const uint32_t *code, size_t bytes) {
    VkDevice d = sunlight.scene.ctx->device;
    VkDescriptorSetLayoutBinding bindings[7];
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

void vk_sun_shadow_save_mode(const char *directory) {
    if (sunlight.mode_copied) sun_save_mode_slice(directory, "rt03-sun-mode", 0, 4 * 16);
    if (sunlight.filter_copied) {
        sun_save_mode_slice(directory, "rt03-light-filter", 4 * 16, 16);
        sun_save_mode_slice(directory, "rt03-filter-camera", 5 * 16, 5 * 16);
    }
}

int vk_sun_shadow_prepare(void) {
    VkCtx *c = vk_ctx();
    RayProbe *p = &sunlight.scene;
    p->ctx = c;
    p->budget = 64u << 20;
    if (!vk_sun_shadow_mode_prepare()) return 0;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR limit = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &limit};
    vkGetPhysicalDeviceProperties2(c->phys, &props);
    sunlight.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!sunlight.push || limit.maxPrimitiveCount < VK_SUN_MAX_TRIANGLES ||
        c->props.limits.maxComputeWorkGroupCount[0] < VK_SUN_MAX_TRIANGLES / 64 ||
        c->props.limits.maxStorageBufferRange < (32u << 20) + 4096 || !ray_functions(p))
        return 0;
    VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBufferUsageFlags build_input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VmaAllocationCreateFlags upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    CHECK(ray_buffer(p, &p->vertices, VK_SUN_MAX_TRIANGLES * 48u, build_input | storage, 0, 16));
    CHECK(ray_buffer(p, &p->rays, VK_SUN_MAX_DRAWS * sizeof(VkSunCaster), storage, upload, 0));
    CHECK(ray_buffer(p, &p->instances, sizeof(VkAccelerationStructureInstanceKHR), build_input, upload, 16));
    sunlight.mesh = (VkAccelerationStructureGeometryKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = p->vertices.address,
            .vertexStride = 16, .maxVertex = VK_SUN_MAX_TRIANGLES * 3 - 1, .indexType = VK_INDEX_TYPE_NONE_KHR}};
    sunlight.instances = (VkAccelerationStructureGeometryKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = p->instances.address}};
    sunlight.blas = (VkAccelerationStructureBuildGeometryInfoKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, .geometryCount = 1, .pGeometries = &sunlight.mesh,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR};
    sunlight.tlas = sunlight.blas;
    sunlight.tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    sunlight.tlas.pGeometries = &sunlight.instances;
    if (!ray_structure(p, &p->blas, &sunlight.blas, VK_SUN_MAX_TRIANGLES) || !ray_structure(p, &p->tlas, &sunlight.tlas, 1))
        return 0;
    VkAccelerationStructureDeviceAddressInfoKHR handle = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = p->blas.handle};
    VkDeviceAddress address = p->address(c->device, &handle);
    if (!address) return 0;
    VkAccelerationStructureInstanceKHR identity = {
        .transform = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
        .mask = 0xff, .accelerationStructureReference = address};
    CHECK(vmaCopyMemoryToAllocation(c->vma, &identity, p->instances.allocation, p->instances.offset, sizeof identity));
    const VkDescriptorType caster_types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    const VkDescriptorType vis_types[] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
    if (!sun_image(c, 0) || !sun_image(c, 1) || !sun_pipeline(&sunlight.casters, caster_types, 3, 24, sun_casters_spv, sizeof sun_casters_spv) ||
        !sun_pipeline(&sunlight.visibility, vis_types, 7, sizeof(VkSunReceiverParams), sun_visibility_spv, sizeof sun_visibility_spv))
        return 0;
    scene_timestamps(p);
    return sunlight.ready = 1;
}

VkImageView vk_sun_shadow_record(VkExec *ex, const VkSunCaster *caster, uint32_t draws, uint32_t triangles,
                                VkBuffer feedback, VkDeviceSize feedback_bytes, const float eye[4], const VkSunReceiverParams *params,
                                const VkTexImage *device, const VkTexImage *linear, const VkTexImage *light) {
    RayProbe *p = &sunlight.scene;
    if (!sunlight.ready || !sunlight.mode_copied || sunlight.dispatched || !draws || draws > VK_SUN_MAX_DRAWS ||
        !triangles || triangles > VK_SUN_MAX_TRIANGLES)
        return VK_NULL_HANDLE;
    if (vmaCopyMemoryToAllocation(p->ctx->vma, caster, p->rays.allocation, 0, draws * sizeof *caster) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkDescriptorImageInfo images[5];
    const VkTexImage *inputs[] = {device, linear, light};
    for (unsigned i = 0; i < 3; i++) {
        const VkTexImage *t = inputs[i];
        VkImageView view = vk_exec_target_view(t, t->format, VK_IMAGE_VIEW_TYPE_2D, t->aspect, 0, 0, 1, 0);
        if (!view) return VK_NULL_HANDLE;
        images[i] = (VkDescriptorImageInfo){sunlight.sampler, view, VK_IMAGE_LAYOUT_GENERAL};
    }
    for (unsigned i = 0; i < 2; i++)
        images[3 + i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, sunlight.view[i], VK_IMAGE_LAYOUT_GENERAL};

    p->cb = ex->cb;
    rec_drain();
    if (p->timestamps) {
        vkCmdResetQueryPool(p->cb, p->timestamps, 0, 3);
        vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 0);
    }
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
        VK_ACCESS_2_HOST_WRITE_BIT, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    VkDescriptorBufferInfo buffers[] = {{feedback, 0, feedback_bytes}, {p->rays.handle, 0, draws * sizeof *caster},
        {p->vertices.handle, p->vertices.offset, triangles * 48u}};
    VkWriteDescriptorSet writes[7] = {0};
    for (unsigned i = 0; i < 3; i++)
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffers[i]};
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.casters.pipe);
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.casters.layout, 0, 3, writes);
    struct { float eye[4]; uint32_t draws, triangles; } scene = {.draws = draws, .triangles = triangles};
    memcpy(scene.eye, eye, sizeof scene.eye);
    vkCmdPushConstants(p->cb, sunlight.casters.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof scene, &scene);
    vkCmdDispatch(p->cb, (triangles + 63) / 64, 1, 1);
    ray_barrier(p->cb, COMPUTE | VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT, BUILD, VK_ACCESS_2_SHADER_READ_BIT);
    sunlight.mesh.geometry.triangles.maxVertex = triangles * 3 - 1;
    ray_build(p, &sunlight.blas, triangles);
    ray_barrier(p->cb, BUILD, AS_WRITE, BUILD, AS_READ);
    ray_build(p, &sunlight.tlas, 1);

    if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 1);
    VkImageMemoryBarrier2 barriers[2];
    for (unsigned i = 0; i < 2; i++)
        barriers[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .dstStageMask = COMPUTE, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = sunlight.image[i], .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo ready = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                              .pImageMemoryBarriers = barriers};
    vkCmdPipelineBarrier2(p->cb, &ready);
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, COMPUTE,
                AS_READ | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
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
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.visibility.pipe);
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.visibility.layout, 0, 7, writes);
    vkCmdPushConstants(p->cb, sunlight.visibility.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *params, params);
    vkCmdDispatch(p->cb, SUN_WIDTH / 8, SUN_HEIGHT / 8, 1);
    if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 2);
    ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    ex->recorded += 15;
    vk_exec_draw_new_cb(ex);
    sunlight.dispatched = 1;
    rt_log("rt03: frame %llu, %u caster draws, %u triangle capacity, %llu scene buffer bytes",
           (unsigned long long)(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1), draws, triangles,
           (unsigned long long)p->bytes_used);
    return sunlight.view[0];
}

VkImage vk_sun_shadow_image(int status) {
    return sunlight.dispatched ? sunlight.image[status != 0] : VK_NULL_HANDLE;
}

VkImageView vk_sun_shadow_status(void) {
    return sunlight.dispatched ? sunlight.view[1] : VK_NULL_HANDLE;
}

void vk_sun_shadow_release(void) {
    RayProbe *p = &sunlight.scene;
    if (!p->ctx) return;
    VkDevice d = p->ctx->device;
    uint64_t tick[3];
    if (sunlight.dispatched && p->timestamps &&
        vkGetQueryPoolResults(d, p->timestamps, 0, 3, sizeof tick, tick, sizeof *tick, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double to_ms = p->ctx->props.limits.timestampPeriod / 1e6;
        rt_log("rt03: GPU geometry decode and build %.3f ms, sun trace %.3f ms",
               ((tick[1] - tick[0]) & p->timestamp_mask) * to_ms, ((tick[2] - tick[1]) & p->timestamp_mask) * to_ms);
    }
    for (unsigned i = 0; i < 2; i++) {
        vkDestroyImageView(d, sunlight.view[i], NULL);
        if (sunlight.image[i]) vmaDestroyImage(p->ctx->vma, sunlight.image[i], sunlight.image_alloc[i]);
    }
    vkDestroySampler(d, sunlight.sampler, NULL);
    const SunPipeline *pipes[] = {&sunlight.visibility, &sunlight.casters};
    for (unsigned i = 0; i < 2; i++) {
        vkDestroyPipeline(d, pipes[i]->pipe, NULL);
        vkDestroyPipelineLayout(d, pipes[i]->layout, NULL);
        vkDestroyDescriptorSetLayout(d, pipes[i]->set, NULL);
    }
    if (sunlight.mode.handle) vmaDestroyBuffer(p->ctx->vma, sunlight.mode.handle, sunlight.mode.allocation);
    ray_release(p);
    memset(&sunlight, 0, sizeof sunlight);
}
