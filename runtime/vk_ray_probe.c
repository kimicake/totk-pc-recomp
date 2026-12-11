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
#include "rt08_hit_spv.h"
#include "rt09_fixture_spv.h"
#include "rt10_fixture_spv.h"
#include "rt10_thin_fixture_spv.h"
#include "rt11_fog_fixture_spv.h"
#include "rt11_caustic_fixture_spv.h"
#include "rt11_solar_spv.h"
#include "rt10_water_spv.h"
#include "rt10_water_scan_spv.h"
#include "rt10_water_color_spv.h"
#include "rt10_glass_spv.h"
#include "rt09_diffuse_spv.h"
#include "rt09_reconstruct_spv.h"
#include "rt08_scene_spv.h"
#include "rt08_reflection_spv.h"
#include "rt08_reflection_scan_spv.h"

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
    const uint32_t *code;
    size_t bytes, ray_size, hit_size;
} RayFixture;

typedef struct {
    VkCtx *ctx;
    const RayFixture *fixture;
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

typedef struct {
    float origin_min[4], direction_max[4], fallback[4];
    float light_direction[4], light_irradiance[4], environment_irradiance[4], reflection[4];
} Rt08Request;

typedef struct {
    float radiance_distance[4], normal_roughness[4], uv_metallic[4];
    uint32_t status[4];
} Rt08Hit;

typedef struct {
    VkDescriptorBufferInfo attributes, materials;
    VkDescriptorImageInfo base_color;
    int diffuse;
} Rt08Bindings;

_Static_assert(sizeof(Rt08Request) == 112 && sizeof(Rt08Hit) == 64, "RT08 ray buffer layout");

static int ray_pipeline(RayProbe *p, const Rt08Bindings *hit) {
    VkDevice d = p->ctx->device;
    int scene = p->rays.handle != VK_NULL_HANDLE;
    unsigned count = hit ? 6 : scene ? 3 : 2;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo si = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = count, .pBindings = bindings};
    CREATE(p->set_layout, vkCreateDescriptorSetLayout(d, &si, NULL, &p->set_layout));
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p->set_layout};
    CREATE(p->layout, vkCreatePipelineLayout(d, &li, NULL, &p->layout));
    const VkDescriptorPoolSize counts[] = {
        {bindings[0].descriptorType, 1},
        {bindings[1].descriptorType, count - 1 - (hit != NULL)},
        {bindings[5].descriptorType, 1}};
    VkDescriptorPoolCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = hit ? 3 : 2, .pPoolSizes = counts};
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
    if (hit) {
        VkWriteDescriptorSet hit_writes[] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = 3,
             .descriptorCount = 1, .descriptorType = bindings[3].descriptorType, .pBufferInfo = &hit->attributes},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = 4,
             .descriptorCount = 1, .descriptorType = bindings[4].descriptorType, .pBufferInfo = &hit->materials},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = 5,
             .descriptorCount = 1, .descriptorType = bindings[5].descriptorType, .pImageInfo = &hit->base_color}};
        vkUpdateDescriptorSets(d, 3, hit_writes, 0, NULL);
    }
    vkUpdateDescriptorSets(d, scene ? 3 : 2, writes, 0, NULL);
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = hit ? sizeof rt08_hit_spv : scene ? sizeof ray_scene_spv : sizeof ray_query_spv,
        .pCode = hit ? rt08_hit_spv : scene ? ray_scene_spv : ray_query_spv};
    if (p->fixture) {
        sm.codeSize = p->fixture->bytes;
        sm.pCode = p->fixture->code;
    } else if (hit && hit->diffuse) {
        sm.codeSize = sizeof rt09_fixture_spv;
        sm.pCode = rt09_fixture_spv;
    }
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
    if (!ray_structure(p, &p->blas, &blas, 1) || !ray_structure(p, &p->tlas, &tlas, 2) || !ray_pipeline(p, NULL))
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
    size_t request_size, hit_size;
    uint32_t material;
} SceneBuild;

static int scene_prepare(RayProbe *p, SceneBuild *scene, uint32_t triangles, uint32_t rays,
                         const Rt08Bindings *hit) {
    scene->request_size = p->fixture ? p->fixture->ray_size : hit ? sizeof(Rt08Request) : sizeof(SceneRay);
    scene->hit_size = p->fixture ? p->fixture->hit_size : hit ? sizeof(Rt08Hit) : sizeof(RayHit);
    scene->material = 0;
    VkCtx *c = p->ctx;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &as};
    vkGetPhysicalDeviceProperties2(c->phys, &props);
    uint32_t groups = (rays + SCENE_GROUP_SIZE - 1) / SCENE_GROUP_SIZE;
    if (triangles > as.maxPrimitiveCount || groups > c->props.limits.maxComputeWorkGroupCount[0] ||
        (VkDeviceSize)rays * scene->request_size > c->props.limits.maxStorageBufferRange ||
        (VkDeviceSize)rays * scene->hit_size > c->props.limits.maxStorageBufferRange) {
        puts("probe-ray-scene: scene exceeds device limits");
        return 0;
    }
    if (!ray_functions(p)) return 0;
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const VmaAllocationCreateFlags upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    const VkDeviceSize vertex_bytes = (VkDeviceSize)triangles * sizeof(RayTriangle);
    const VkDeviceSize ray_bytes = (VkDeviceSize)rays * scene->request_size;
    const VkDeviceSize result_bytes = (VkDeviceSize)rays * scene->hit_size;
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
        !ray_pipeline(p, hit) || !ray_commands(p)) return 0;
    VkAccelerationStructureDeviceAddressInfoKHR address = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = p->blas.handle};
    scene->mesh_address = p->address(c->device, &address);
    scene_timestamps(p, 3);
    return scene->mesh_address != 0;
}

static int scene_step(RayProbe *p, SceneBuild *scene, const RayTriangle *geometry, uint32_t triangles,
                      VkTransformMatrixKHR transform, int active, const void *sample, uint32_t rays,
                      void *results) {
    VkCtx *c = p->ctx;
    unsigned groups = (rays + SCENE_GROUP_SIZE - 1) / SCENE_GROUP_SIZE;
    const VkDeviceSize ray_bytes = (VkDeviceSize)rays * scene->request_size;
    const VkDeviceSize result_bytes = (VkDeviceSize)rays * scene->hit_size;
    uint64_t start = kern_now_ns();
    const VkAccelerationStructureInstanceKHR instance = {
        .transform = transform, .instanceCustomIndex = scene->material, .mask = 0xff,
        .accelerationStructureReference = scene->mesh_address};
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
    return scene_prepare(p, &scene, triangles, rays, NULL) &&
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
    if (!scene_prepare(p, &scene, capacity, rays, NULL)) return 0;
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

// Distinct mips test view-relative LOD together with sRGB decoding and channel mapping.
static int rt08_fixture_texture(VkCtx *c, VkImage *image, VmaAllocation *alloc,
                                VkImageView *view, VkSampler *sampler) {
    const VkImageCreateInfo info = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_SRGB,
        .extent = {2, 2, 1}, .mipLevels = 2, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    VkImageFormatProperties properties;
    CHECK(vkGetPhysicalDeviceImageFormatProperties(c->phys, info.format, info.imageType,
                                                   info.tiling, info.usage, 0, &properties));
    if (properties.maxMipLevels < 2 || properties.maxExtent.width < 2 || properties.maxExtent.height < 2)
        return 0;
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    VkImage created;
    VmaAllocation allocation;
    CHECK(vmaCreateImage(c->vma, &info, &ai, &created, &allocation, NULL));
    *image = created;
    *alloc = allocation;
    const VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = created,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = info.format,
        .components = {VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A},
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1}};
    CREATE(*view, vkCreateImageView(c->device, &vi, NULL, view));
    const VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .maxLod = 1};
    CREATE(*sampler, vkCreateSampler(c->device, &si, NULL, sampler));
    return 1;
}

static int rt08_fixture_mips(RayProbe *p, VkImage image) {
    const VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(p->cb, &begin));
    VkImageMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1}};
    const VkDependencyInfo dependency = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(p->cb, &dependency);
    const VkClearColorValue color[] = {{{0, 1, 0, 1}}, {{0, 0, .216f, 1}}};
    for (uint32_t mip = 0; mip < 2; ++mip) {
        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1};
        vkCmdClearColorImage(p->cb, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color[mip], 1, &range);
    }
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = COMPUTE;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier2(p->cb, &dependency);
    if (!ray_submit(p)) return 0;
    CHECK(vkResetCommandPool(p->ctx->device, p->commands, 0));
    CHECK(vkResetFences(p->ctx->device, 1, &p->fence));
    return 1;
}

typedef struct { float normal[4], uv[4]; } Rt08Vertex;
typedef struct { uint32_t mesh[4]; float surface[4], emission[4]; } Rt08Material;

_Static_assert(sizeof(Rt08Vertex) == 32 && sizeof(Rt08Material) == 48, "RT08 material buffer layout");

static int rt08_fixture(RayProbe *p, RayBuffer *attributes, RayBuffer *materials, VkImage image,
                        VkDescriptorImageInfo base_color) {
    const RayTriangle geometry[] = {
        {{{-4, -1, -2}, {-2, -1, -2}, {-3, 1, -2}}},
        {{{-1, -1, -2}, {1, -1, -2}, {0, 1, -2}}},
    };
    const Rt08Vertex vertices[] = {
        {0}, {0}, {0},
        {{1, 0, 1}, {0, 0}}, {{1, 0, 1}, {1, 0}}, {{0, 0, 1}, {.25f, 1}},
    };
    const Rt08Material material[] = {
        {0},
        {{0, 2, 0, 1}, {.3f, .25f, 1}, {0, .125f, 0}},
        {{0, 2, 0, 1}, {.6f, .25f, 0}, {0, .125f, 0}},
    };
    const unsigned upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    VkCtx *c = p->ctx;
    CHECK(ray_buffer(p, attributes, sizeof vertices, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, upload, 0));
    CHECK(ray_buffer(p, materials, sizeof material, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, upload, 0));
    CHECK(vmaCopyMemoryToAllocation(c->vma, vertices, attributes->allocation, 0, sizeof vertices));
    CHECK(vmaCopyMemoryToAllocation(c->vma, material, materials->allocation, 0, sizeof material));
    const Rt08Bindings bindings = {
        {attributes->handle, 0, sizeof vertices}, {materials->handle, 0, sizeof material}, base_color, 0};

    enum { MATERIAL_RAYS = 4, ROUGH_RAYS = 4, SEAM_RAYS = MATERIAL_RAYS + 1 + ROUGH_RAYS, RAYS = SEAM_RAYS + 2 };
    SceneBuild scene;
    if (!scene_prepare(p, &scene, 2, RAYS, &bindings) || !rt08_fixture_mips(p, image)) return 0;
    const VkTransformMatrixKHR transform = {.matrix = {{2, 0, 0, 3}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    const Rt08Request known = {.origin_min = {3, 0, 0, .01f}, .direction_max = {0, 0, -1, 4},
        .fallback = {.04f, .08f, .12f}, .light_direction = {0, 0, 1},
        .light_irradiance = {1, 1, 1}, .environment_irradiance = {.5f, .5f, .5f, 1}};
    Rt08Request samples[RAYS] = {known, known, known, known};
    samples[1].direction_max[3] = 1.5f;
    samples[2].environment_irradiance[3] = 0;
    samples[3].origin_min[0] = -3;
    // The donor lies behind the eye looking along +Z. The tilted surface redirects the eye ray to it.
    Rt08Request reflected = known;
    reflected.origin_min[0] = 0;
    reflected.direction_max[2] = 1;
    const float distance = sqrtf(13.0f);
    const float normal_length = hypotf(3, distance + 2);
    reflected.reflection[0] = 3 / normal_length;
    reflected.reflection[2] = -(distance + 2) / normal_length;
    samples[MATERIAL_RAYS] = reflected;
    reflected.reflection[3] = 1;
    for (unsigned j = 0; j < 4; j++) {
        reflected.fallback[3] = (float)j;
        samples[MATERIAL_RAYS + 1 + j] = reflected;
    }
    // These adjacent directions used to select different rough-sample axes.
    const float axis = .95f, horizontal = sqrtf(1 - axis * axis);
    for (unsigned i = 0; i < 2; ++i) {
        float y = axis + (i ? 1e-6f : -1e-6f);
        samples[SEAM_RAYS + i] = (Rt08Request){.origin_min = {3 + .7f / horizontal, -2 * axis / horizontal, 0, .01f},
            .direction_max = {0, y, -sqrtf(1 - y * y), 10}, .fallback = {.04f, .08f, .12f, 1},
            .light_direction = {0, 0, 1}, .light_irradiance = {1, 1, 1}, .environment_irradiance = {.5f, .5f, .5f, 1},
            .reflection = {1, 0, 0, 1}};
    }
    Rt08Hit hits[RAYS];
    scene.material = 1;
    if (!scene_step(p, &scene, geometry, 2, transform, 1, samples, RAYS, hits)) return 0;
    const float cosine = 1.0f / sqrtf(1.0625f);
    const float diffuse = .75f * (.5f + cosine) / 3.141592654f;
    const unsigned reasons[MATERIAL_RAYS] = {0, 1, 4, 3};
    for (unsigned i = 0; i < MATERIAL_RAYS; ++i) {
        printf("probe-rt08-hit: ray %u reason %u material %u instance %u primitive %u distance %.6f\n",
            i, hits[i].status[0], hits[i].status[1], hits[i].status[2], hits[i].status[3], hits[i].radiance_distance[3]);
        if (hits[i].status[0] != reasons[i] ||
            !(fabsf(hits[i].radiance_distance[3] - (i == 1 ? -1.0f : 2.0f)) <= 1e-5f))
            return 0;
        if (i && memcmp(hits[i].radiance_distance, known.fallback, 3 * sizeof(float))) return 0;
    }
    const Rt08Hit *mirror = &hits[MATERIAL_RAYS];
    if (mirror->status[0] || mirror->status[3] != 1 ||
        !(fabsf(mirror->radiance_distance[3] - distance) <= 1e-5f))
        return 0;
    unsigned rough_hits = 0;
    for (unsigned i = MATERIAL_RAYS + 1; i < SEAM_RAYS; ++i) {
        rough_hits += hits[i].status[0] == 0;
        if (hits[i].status[0] && memcmp(hits[i].radiance_distance, known.fallback, 3 * sizeof(float))) return 0;
    }
    if (rough_hits != 2 || hits[SEAM_RAYS].status[0] || hits[SEAM_RAYS + 1].status[0] ||
        fabsf(hits[SEAM_RAYS].radiance_distance[3] - hits[SEAM_RAYS + 1].radiance_distance[3]) > .001f) return 0;
    for (unsigned i = 0; i < 3; ++i)
        if (!(hits[1].uv_metallic[i] <= 2e-5f)) return 0;
    printf("probe-rt08-hit: rough sample continuity passed across the downward pole and old axis switch\n");
    printf("probe-rt08-hit: off-camera mirror hit at %.6f m, rough surface %u of 4 samples\n",
           mirror->radiance_distance[3], rough_hits);
    const Rt08Hit *hit = &hits[0];
    if (hit->status[1] != 1 || hit->status[2] != 1 || hit->status[3] != 1 ||
        !(fabsf(hit->normal_roughness[0] - cosine * .25f) <= 1e-5f &&
          fabsf(hit->normal_roughness[2] - cosine) <= 1e-5f &&
          fabsf(hit->normal_roughness[3] - .3f) <= 1e-5f &&
          fabsf(hit->uv_metallic[0] - .375f) <= 1e-5f && fabsf(hit->uv_metallic[1] - .5f) <= 1e-5f &&
          fabsf(hit->uv_metallic[2] - .25f) <= 1e-5f &&
          fabsf(hit->uv_metallic[3] - (1 + sqrtf(2))) <= 1e-5f &&
          fabsf(hit->radiance_distance[0] - .216f * diffuse) <= .002f &&
          fabsf(hit->radiance_distance[1] - .125f) <= 1e-5f && fabsf(hit->radiance_distance[2]) <= 1e-5f))
        return 0;

    scene.material = 2;
    if (!scene_step(p, &scene, NULL, 0, transform, 1, samples, RAYS, hits) || hits[0].status[0] ||
        hits[0].status[2] != 2 || !(fabsf(hits[0].radiance_distance[0]) <= 1e-5f &&
        fabsf(hits[0].radiance_distance[1] - (.125f + diffuse)) <= 1e-5f))
        return 0;
    scene.material = 3;
    return scene_step(p, &scene, NULL, 0, transform, 1, samples, RAYS, hits) &&
        hits[0].status[0] == 2 && hits[0].status[2] == 3 &&
        !memcmp(hits[0].radiance_distance, known.fallback, 3 * sizeof(float));
}

static int rt09_fixture(RayProbe *p, RayBuffer *attributes, RayBuffer *materials, VkImage image,
                        VkDescriptorImageInfo base_color) {
    const RayTriangle closed[] = {
        {{{0, -5, 2}, {5, -5, 2}, {5, 5, 2}}},
        {{{0, -5, 2}, {5, 5, 2}, {0, 5, 2}}},
        {{{0, -.2f, .02f}, {0, .2f, .02f}, {0, .2f, .30f}}},
        {{{0, -.2f, .02f}, {0, .2f, .30f}, {0, -.2f, .30f}}},
        {{{-5, -5, 2}, {0, -5, 2}, {0, 5, 2}}},
        {{{-5, -5, 2}, {0, 5, 2}, {-5, 5, 2}}},
    };
    Rt08Vertex vertices[18];
    for (unsigned i = 0; i < sizeof vertices / sizeof *vertices; ++i)
        vertices[i] = (Rt08Vertex){{0, 0, -1}, {.5f, .5f}};
    const Rt08Material material = {{0, 6, 0, 1}, {.3f, .25f, 1}, {0, .125f, 0}};
    const unsigned upload = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    VkCtx *c = p->ctx;
    CHECK(ray_buffer(p, attributes, sizeof vertices, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, upload, 0));
    CHECK(ray_buffer(p, materials, sizeof material, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, upload, 0));
    CHECK(vmaCopyMemoryToAllocation(c->vma, vertices, attributes->allocation, 0, sizeof vertices));
    CHECK(vmaCopyMemoryToAllocation(c->vma, &material, materials->allocation, 0, sizeof material));
    const Rt08Bindings bindings = {
        {attributes->handle, 0, sizeof vertices}, {materials->handle, 0, sizeof material}, base_color, 1};
    const Rt08Request receiver = {.origin_min = {0, 0, 0, .005f}, .direction_max = {0, 0, 1, 4},
        .fallback = {.035f, .045f, .055f, .07f}, .light_direction = {0, 0, -1, 4},
        .light_irradiance = {1, 1, 1, 2.001f}, .environment_irradiance = {.5f, .5f, .5f, 1},
        .reflection = {0, 0, 1, 8}};
    const RayTriangle wall_connections[] = {
        closed[0], closed[1], closed[2], closed[3],
        {{{.1025f, .4f, 0}, {.1025f, .6f, 0}, {.1025f, .6f, .02f}}},
        {{{.1025f, .4f, 0}, {.1025f, .6f, .02f}, {.1025f, .4f, .02f}}},
    };
    const Rt08Request connections[] = {
        {.origin_min = {.05f, 0, .025f}, .light_irradiance = {0, 0, 1}, .direction_max = {.5f, 0, 2},
         .light_direction = {0, 0, -1}, .fallback = {0, 0, 0, 1}},
        {.origin_min = {-.001f, 0, .025f}, .light_irradiance = {0, 0, 1}, .direction_max = {.5f, 0, 2},
         .light_direction = {0, 0, -1}, .fallback = {0, 0, 0, 1}},
        {.origin_min = {.1f, .5f, 0}, .light_irradiance = {0, 0, 1}, .direction_max = {.5f, .5f, 2},
         .light_direction = {0, 0, -1}, .fallback = {0, 0, 0, 1}},
        {.origin_min = {-.025f, 0, .025f}, .light_irradiance = {0, 0, 1}, .direction_max = {0, .025f, .161931f},
         .light_direction = {-1, 0, 0}, .fallback = {0, 0, 0, 2}},
        {.origin_min = {.025f, 0, .025f}, .light_irradiance = {0, 0, 1}, .direction_max = {0, .025f, .161931f},
         .light_direction = {-1, 0, 0}, .fallback = {0, 0, 0, 2}},
        {.origin_min = {.025f, 0, .025f}, .light_irradiance = {0, 0, 1}, .direction_max = {0, .025f, .161931f},
         .light_direction = {0, 0, -1}, .fallback = {0, 0, 0, 2}},
        {.origin_min = {-.025f, 0, .20f}, .light_irradiance = {0, 0, 1},
         .direction_max = {0, .025f, .161931f}, .light_direction = {-1, 0, 0}, .fallback = {0, 0, 0, 2}},
        {.origin_min = {-.025f, 0, .20f}, .light_irradiance = {0, 0, -1},
         .direction_max = {0, .025f, .161931f}, .light_direction = {-1, 0, 0}, .fallback = {0, 0, 0, 2}},
        {.origin_min = {-.05f, 0, .15f, 1}, .direction_max = {-1, 0, 0},
         .fallback = {0, 0, 0, 1}},
        {.origin_min = {-.05f, 0, .15f, 1}, .direction_max = {1, 0, 0},
         .fallback = {0, 0, 0, 1}},
    };
    enum { CASES = 4, REQUESTS = sizeof connections / sizeof *connections };
    Rt08Request requests[CASES] = {receiver, receiver, receiver, receiver};
    requests[1].reflection[3] = 256;
    requests[2].light_direction[3] = .5f;
    requests[3].environment_irradiance[3] = 0;
    Rt08Hit hits[REQUESTS];
    SceneBuild scene;
    const VkTransformMatrixKHR identity = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    if (!scene_prepare(p, &scene, 6, REQUESTS, &bindings) || !rt08_fixture_mips(p, image)) return 0;
    float error = 0;
    for (unsigned lid = 0; lid <= 1; ++lid) {
        if (!scene_step(p, &scene, closed, lid ? 6 : 4, identity, 1, requests, CASES, hits)) return 0;
        const unsigned counts[][4] = {
            {lid ? 6 : 3, lid ? 0 : 3, 2, 0},
            {lid ? 192 : 96, lid ? 0 : 96, 64, 0},
            {0, 0, 0, 8}, {0, 0, 2, 6}};
        const float wall[] = {.216f * .75f * 1.5f / 3.141592654f, .125f, 0};
        const float sky[] = {.125f, .25f, .5f};
        for (unsigned i = 0; i < CASES; ++i) {
            const Rt08Hit *hit = &hits[i];
            if (memcmp(hit->status, counts[i], sizeof hit->status)) {
                printf("probe-rt09-gi: lid %u case %u counts %u/%u/%u/%u\n",
                       lid, i, hit->status[0], hit->status[1], hit->status[2], hit->status[3]);
                return 0;
            }
            const float samples = requests[i].reflection[3];
            const float bounced = counts[i][0] / samples, visible_sky = counts[i][1] / samples;
            if (hit->radiance_distance[3] != visible_sky || hit->normal_roughness[3] != bounced + visible_sky)
                return 0;
            for (unsigned channel = 0; channel < 3; ++channel) {
                const float expected = bounced * wall[channel] + visible_sky * sky[channel] +
                    (1 - bounced - visible_sky) * receiver.fallback[channel];
                const float value = hit->radiance_distance[channel];
                if (!(fabsf(value - expected) < .002f)) return 0;
                if (!i) error = fmaxf(error, fabsf(value - hits[1].radiance_distance[channel]));
            }
        }
        printf("probe-rt09-gi: lid %s, bounce %.3f, sky %.3f, maximum 8 vs 256 ray RGB error %.6f\n",
               lid ? "closed" : "open", hits[0].status[0] / 8.0, hits[0].radiance_distance[3], error);
    }
    if (!scene_step(p, &scene, wall_connections, 6, identity, 1, connections, REQUESTS, hits)) return 0;
    const unsigned expected[REQUESTS] = {1, 0, 0, 1, 0, 0, 0, 1, 0, 1};
    for (unsigned i = 0; i < REQUESTS; ++i) {
        if (hits[i].status[0] == expected[i]) continue;
        printf("probe-rt09-gi: connection or solar blocker case %u expected %u, got %u\n",
               i, expected[i], hits[i].status[0]);
        return 0;
    }
    puts("probe-rt09-gi: nearby walls, opposite donor faces and below-hemisphere donors keep native lighting");
    puts("probe-rt09-gi: secondary sunlight accepts known blockers and falls back on an uncertified miss");
    return error < 1e-5f;
}

static int probe_hit(int diffuse) {
    if (!vk_init()) return 1;
    VkCtx *c = vk_ctx();
    RayProbe p = {.ctx = c, .budget = 64u << 20};
    RayBuffer attributes = {0}, materials = {0};
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    int enabled = c->ray_scratch_alignment != 0, ok = 1;
    if (enabled) {
        ok = rt08_fixture_texture(c, &image, &allocation, &view, &sampler);
        if (ok) {
            const VkDescriptorImageInfo color = {sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            ok = diffuse ? rt09_fixture(&p, &attributes, &materials, image, color) :
                           rt08_fixture(&p, &attributes, &materials, image, color);
        }
        ray_release(&p);
        vkDestroySampler(c->device, sampler, NULL);
        vkDestroyImageView(c->device, view, NULL);
        if (image) vmaDestroyImage(c->vma, image, allocation);
        if (attributes.handle) vmaDestroyBuffer(c->vma, attributes.handle, attributes.allocation);
        if (materials.handle) vmaDestroyBuffer(c->vma, materials.handle, materials.allocation);
    }
    vk_mem_shutdown();
    vk_shutdown();
    long errors = vk_validation_errors_total();
    printf("%s: %s (%u dispatches, %ld validation errors)\n",
           diffuse ? "probe-rt09-gi" : "probe-rt08-hit",
           !ok || errors ? "FAILED" : enabled ? "passed" : "skipped", p.dispatches, errors);
    return !ok || errors;
}

int probe_rt08_hit(void) { return probe_hit(0); }
int probe_rt09_gi(void) { return probe_hit(1); }

typedef struct {
    RayHit reflected, transmitted;
    float optics[4];
} WaterFixtureHit;

_Static_assert(sizeof(WaterFixtureHit) == 32 && offsetof(WaterFixtureHit, optics) == 16,
               "RT10 fixture output layout");

static int water_fixture(RayProbe *p) {
    static const float markers[][2] = {
        {.7500f, 1}, {.5041f, -1}, {11.3333f, 1}, {11.5006f, -2},
        {21.3333f, -1}, {30, -.5f}, {30, 1}, {50.2031f, 1}, {49.9749f, -1},
    };
    static const SceneRay samples[] = {
        {{0, 0, 0, 0}, {.6f, -.8f, 0, 4}},
        {{10, 0, 0, 0}, {.8f, -.6f, 0, 4}},
        {{20, 0, 0, 0}, {.8f, .6f, 0, 4}},
        {{30, 0, 0, 0}, {0, 1, 0, 4}},
        {{40, 0, 0, .5f}, {.6f, -.8f, 0, 4}},
        {{0, 0, 0, 0}, {.6f, -.8f, 0, .5f}},
        {{50, 0, 0, .1f}, {0, -1, 0, 4}},
    };
    // The markers are narrow enough to miss an unrefracted ray. Distances and
    // Fresnel weights follow the planar intersections and Snell's law.
    static const struct {
        RayHit reflected, transmitted;
        float fresnel, underwater;
    } expected[] = {
        {{0, 1.250000f}, {1, 1.119856f}, .0231475f, 1.119856f},
        {{2, 1.666667f}, {3, 2.500352f}, .0391496f, 2.500352f},
        {{4, 1.666667f}, {UINT32_MAX, -1}, 1, 1.666667f},
        {{5, .5f}, {6, 1}, .0203732f, .5f},
        {{UINT32_MAX, -1}, {UINT32_MAX, -1}, -1, 0},
        {{UINT32_MAX, -1}, {UINT32_MAX, -1}, .0231475f, 0},
        {{7, 1.020408f}, {8, 1.000315f}, .0203743f, 1.000315f},
    };
    enum { TRIANGLES = sizeof markers / sizeof *markers, REQUESTS = sizeof samples / sizeof *samples };
    _Static_assert(REQUESTS == sizeof expected / sizeof *expected, "one result per water request");
    RayTriangle triangles[TRIANGLES];
    for (unsigned i = 0; i < TRIANGLES; i++) {
        float x = markers[i][0], y = markers[i][1];
        triangles[i] = (RayTriangle){.vertex = {{x - .02f, y, -.02f}, {x + .02f, y, -.02f}, {x, y, .02f}}};
    }
    SceneBuild scene;
    const VkTransformMatrixKHR identity = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    WaterFixtureHit result[REQUESTS];
    if (!scene_prepare(p, &scene, TRIANGLES, REQUESTS, NULL) ||
        !scene_step(p, &scene, triangles, TRIANGLES, identity, 1, samples, REQUESTS, result))
        return 0;
    int ok = 1;
    for (unsigned i = 0; i < REQUESTS; i++) {
        int correct = result[i].reflected.id == expected[i].reflected.id &&
                      result[i].transmitted.id == expected[i].transmitted.id &&
                      fabsf(result[i].reflected.distance - expected[i].reflected.distance) < 1e-4f &&
                      fabsf(result[i].transmitted.distance - expected[i].transmitted.distance) < 1e-4f &&
                      fabsf(result[i].optics[3] - expected[i].fresnel) < 1e-5f;
        const float absorption[] = {.1f, .2f, .4f};
        for (unsigned j = 0; j < 3; j++) {
            float weight = expected[i].fresnel < 0 ? -1 : expf(-absorption[j] * expected[i].underwater);
            correct &= fabsf(result[i].optics[j] - weight) < 1e-5f;
        }
        printf("probe-rt10-water: ray %u reflected %u at %.6f m, transmitted %u at %.6f m, Fresnel %.6f (%s)\n",
               i, result[i].reflected.id, result[i].reflected.distance,
               result[i].transmitted.id, result[i].transmitted.distance, result[i].optics[3],
               correct ? "passed" : "FAILED");
        ok &= correct;
    }
    return ok;
}

typedef struct {
    float origin_thickness[4], incident_range[4];
    uint32_t type[4];
} ThinFixtureRequest;
_Static_assert(sizeof(ThinFixtureRequest) == 48, "RT10 thin fixture request layout");

static int thin_fixture(RayProbe *p) {
    // Air on both sides of the .12 and .18 m sheets. The transmitted marker
    // is narrower than its offset from the straight-through ray.
    static const float markers[][2] = {
        {.7500f, 1}, {.71237f, -1}, {11.3333f, -1}, {11.74015f, 1.4f},
        {20.7500f, 1}, {20.71237f, -1}, {20.02619f, -.06f},
    };
    enum { THIN = 1, CUTOUT = 2, BLEND = 3 };
    static const ThinFixtureRequest samples[] = {
        {{0, 0, 0, .12f}, {.6f, -.8f, 0, 4}, {THIN}},
        {{10, 0, 0, .18f}, {.8f, .6f, 0, 4}, {THIN}},
        {{0, 0, 0, .12f}, {.6f, -.8f, 0, 4}, {CUTOUT}},
        {{0, 0, 0, .12f}, {.6f, -.8f, 0, 4}, {BLEND}},
        {{20, 0, 0, .12f}, {.6f, -.8f, 0, 4}, {THIN}},
        {{0, 0, 0, 0}, {.6f, -.8f, 0, 4}, {THIN}},
        {{0, 0, 0, .12f}, {.6f, -.8f, 0, 4}, {0}},
    };
    static const struct {
        RayHit reflected, transmitted;
        float fresnel, inside;
    } expected[] = {
        {{0, 1.25f}, {1, 1.10f}, .04389474f, .13093073f},
        {{2, 1.666667f}, {3, 2.033333f}, .06452497f, .21278981f},
        {{UINT32_MAX, -1}, {UINT32_MAX, -1}, -1, 0},
        {{UINT32_MAX, -1}, {UINT32_MAX, -1}, -1, 0},
        {{4, 1.25f}, {UINT32_MAX, -1}, .04389474f, .13093073f},
        {{UINT32_MAX, -1}, {UINT32_MAX, -1}, -1, 0},
        {{UINT32_MAX, -1}, {UINT32_MAX, -1}, -1, 0},
    };
    enum { TRIANGLES = sizeof markers / sizeof *markers, REQUESTS = sizeof samples / sizeof *samples };
    _Static_assert(REQUESTS == sizeof expected / sizeof *expected, "one result per thin request");
    RayTriangle triangles[TRIANGLES];
    for (unsigned i = 0; i < TRIANGLES; i++) {
        float x = markers[i][0], y = markers[i][1];
        triangles[i] = (RayTriangle){.vertex = {{x - .012f, y, -.012f}, {x + .012f, y, -.012f}, {x, y, .012f}}};
    }
    SceneBuild scene;
    const VkTransformMatrixKHR identity = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    WaterFixtureHit result[REQUESTS];
    if (!scene_prepare(p, &scene, TRIANGLES, REQUESTS, NULL) ||
        !scene_step(p, &scene, triangles, TRIANGLES, identity, 1, samples, REQUESTS, result))
        return 0;
    int ok = 1;
    for (unsigned i = 0; i < REQUESTS; i++) {
        float f = expected[i].fresnel;
        int correct = result[i].reflected.id == expected[i].reflected.id &&
                      result[i].transmitted.id == expected[i].transmitted.id &&
                      fabsf(result[i].reflected.distance - expected[i].reflected.distance) < 1e-4f &&
                      fabsf(result[i].transmitted.distance - expected[i].transmitted.distance) < 1e-4f &&
                      fabsf(result[i].optics[3] - f) < 1e-5f;
        const float absorption[] = {.1f, .2f, .4f};
        for (unsigned j = 0; j < 3; j++) {
            float t = f < 0 ? -1 : (1 - f) * (1 - f) * expf(-absorption[j] * expected[i].inside);
            correct &= fabsf(result[i].optics[j] - t) < 1e-5f;
        }
        printf("probe-rt10-thin: ray %u reflected %u, transmitted %u at %.6f m, Fresnel %.6f (%s)\n",
               i, result[i].reflected.id, result[i].transmitted.id, result[i].transmitted.distance,
               result[i].optics[3], correct ? "passed" : "FAILED");
        ok &= correct;
    }
    return ok;
}

static int probe_rt10_interface(int thin) {
    if (!vk_init()) return 1;
    VkCtx *c = vk_ctx();
    const RayFixture fixture = thin ?
        (RayFixture){rt10_thin_fixture_spv, sizeof rt10_thin_fixture_spv, sizeof(ThinFixtureRequest), sizeof(WaterFixtureHit)} :
        (RayFixture){rt10_fixture_spv, sizeof rt10_fixture_spv, sizeof(SceneRay), sizeof(WaterFixtureHit)};
    RayProbe p = {.ctx = c, .budget = 64u << 20, .fixture = &fixture};
    int enabled = c->ray_scratch_alignment != 0;
    int ok = !enabled || (thin ? thin_fixture(&p) : water_fixture(&p));
    ray_release(&p);
    vk_mem_shutdown();
    vk_shutdown();
    long errors = vk_validation_errors_total();
    printf("probe-rt10-%s: %s (%u dispatches, %ld validation errors)\n",
           thin ? "thin" : "water", !ok || errors ? "FAILED" : enabled ? "passed" : "skipped", p.dispatches, errors);
    return !ok || errors;
}

int probe_rt10_water(void) { return probe_rt10_interface(0); }
int probe_rt10_thin(void) { return probe_rt10_interface(1); }

typedef struct {
    float eye_entry[4], view_depth[4], light_range[4], exit_density[4];
} FogFixtureSample;
_Static_assert(sizeof(FogFixtureSample) == 64, "RT11 fog fixture sample layout");

static int fog_fixture(RayProbe *p) {
    // The sheet at y=1 shades exactly the first metre of the slab at x=0.
    static const RayTriangle blocker[] = {
        {{{-.5f, 1, 0}, {.5f, 1, 0}, {.5f, 1, 2}}},
        {{{-.5f, 1, 0}, {.5f, 1, 2}, {-.5f, 1, 2}}},
    };
    static const FogFixtureSample samples[] = {
        {{0, 0, 0, 1}, {0, 0, 1, 8},  {0, 1, 0, 4},    {5, .3f}},
        {{2, 0, 0, 1}, {0, 0, 1, 8},  {0, 1, 0, 4},    {5, .3f}},
        {{0, 0, 0, 1}, {0, 0, 1, 3},  {0, 1, 0, 4},    {5, .3f}},
        {{0, 0, 0, 1}, {0, 0, 1, .5f}, {0, 1, 0, 4},    {5, .3f}},
        {{0, 0, 0, 1}, {0, 0, 1, 8},  {0, 1, 0, .75f}, {5, .3f}},
        {{0, 0, 0, 1}, {0, 0, 1, 8},  {0, 1, 0, 4},    {5, 0}},
    };
    static const float ambient[] = {.10f, .15f, .20f}, direct[] = {.60f, .40f, .25f};
    enum { TRIANGLES = sizeof blocker / sizeof *blocker, SAMPLES = sizeof samples / sizeof *samples };
    SceneBuild scene;
    float result[SAMPLES][4];
    if (!scene_prepare(p, &scene, TRIANGLES, SAMPLES, NULL)) return 0;
    int ok = 1;
    for (unsigned frame = 0; frame < 2; ++frame) {
        const VkTransformMatrixKHR transform = {.matrix = {{1, 0, 0, 2.f * frame}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
        if (!scene_step(p, &scene, blocker, frame ? 0 : TRIANGLES, transform, 1, samples, SAMPLES, result)) return 0;
        for (unsigned i = 0; i < SAMPLES; ++i) {
            const FogFixtureSample *s = &samples[i];
            float length = fmaxf(0, fminf(s->exit_density[0], s->view_depth[3]) - s->eye_entry[3]);
            float density = s->exit_density[1];
            float extinction = expf(-density * length);
            int shadow = frame ? i == 1 : i == 0 || i == 2;
            float lost = shadow ? 1 - expf(-density) : 0;
            int correct = fabsf(result[i][3] - extinction) < 1e-5f;
            for (unsigned j = 0; j < 3; ++j) {
                float expected = ambient[j] * (1 - extinction) + direct[j] * (1 - extinction - lost);
                correct &= fabsf(result[i][j] - expected) < 1e-5f;
            }
            printf("probe-rt11-fog: frame %u sample %u, red %.6f, transmittance %.6f (%s)\n",
                   frame, i, result[i][0], result[i][3], correct ? "passed" : "FAILED");
            ok &= correct;
        }
    }
    return ok;
}

typedef struct {
    float origin_range[4], incident[4], normal_energy[4];
} CausticFixtureSample;
_Static_assert(sizeof(CausticFixtureSample) == 48, "RT11 caustic fixture sample layout");

static int caustic_fixture(RayProbe *p) {
    static const RayTriangle pool[] = {
        {{{-1, -1.5f, -1}, {7, -1.5f, -1}, {7, -1.5f, 1}}},
        {{{-1, -1.5f, -1}, {7, -1.5f,  1}, {-1, -1.5f, 1}}},
        {{{5.5f, 1, -1}, {6.5f, 1, -1}, {6, 1, 1}}},
        {{{4, -.5f, -1}, {5, -.5f, -1}, {4.5f, -.5f, 1}}},
    };
    static const CausticFixtureSample controls[] = {
        {{2, 0,  0, 2.5f}, {0, -1, 0}, {0, 1, 0, 0}}, // No direct light.
        {{6, 0,  0, 2.5f}, {0, -1, 0}, {0, 1, 0, 1}}, // A blocker above the interface.
        {{0, 0,  0, 1.0f}, {0, -1, 0}, {0, 1, 0, 1}}, // Floor beyond the range.
        {{4.5f, 0, 0, 2.5f}, {0, -1, 0}, {0, 1, 0, 1}}, // First hit lacks floor eligibility.
    };
    enum { BINS = 64, CONTROLS = sizeof controls / sizeof *controls,
           SAMPLES = 2 * BINS + CONTROLS, TRIANGLES = sizeof pool / sizeof *pool };
    CausticFixtureSample samples[SAMPLES];
    float result[SAMPLES][4];
    for (unsigned i = 0; i < 2 * BINS; ++i) {
        double x = (i % BINS + .5) / 16, phase = 6.283185307179586 * x;
        double amplitude = i < BINS ? 0 : .035;
        double height = amplitude * cos(phase), slope = -6.283185307179586 * amplitude * sin(phase);
        double inverse = 1 / hypot(1, slope);
        samples[i] = (CausticFixtureSample){{x, height, 0, 2.5f}, {0, -1, 0},
                                           {-slope * inverse, inverse, 0, 1}};
    }
    memcpy(samples + 2 * BINS, controls, sizeof controls);
    SceneBuild scene;
    const VkTransformMatrixKHR identity = {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    if (!scene_prepare(p, &scene, TRIANGLES, SAMPLES, NULL) ||
        !scene_step(p, &scene, pool, TRIANGLES, identity, 1, samples, SAMPLES, result)) return 0;

    unsigned count[2][BINS] = {{0}};
    double total[2] = {0};
    for (unsigned i = 0; i < 2 * BINS; ++i) {
        const CausticFixtureSample *s = &samples[i];
        // For a vertical incident ray, the exit angle to vertical is the difference of the two angles to the normal.
        double incident = atan2(s->normal_energy[0], s->normal_energy[1]);
        double refracted = asin(sin(incident) / 1.333);
        double tilt = refracted - incident;
        double depth = (1.5 + s->origin_range[1]);
        double expected_x = s->origin_range[0] + depth * tan(tilt);
        double path = depth / cos(tilt);
        double c1 = cos(incident), c2 = cos(refracted);
        double rs = (c1 - 1.333 * c2) / (c1 + 1.333 * c2);
        double rp = (1.333 * c1 - c2) / (1.333 * c1 + c2);
        double expected_energy = (1 - .5 * (rs * rs + rp * rp)) * exp(-.12 * path);
        if (!(fabs(result[i][0] - expected_x) < 1e-5 && fabs(result[i][1] + 1.5) < 1e-5 &&
              fabs(result[i][2]) < 1e-5 && fabs(result[i][3] - expected_energy) < 1e-5 &&
              result[i][0] >= 0 && result[i][0] < BINS / 16.0f)) {
            printf("probe-rt11-caustic: sample %u missed the Snell reference (%.6f %.6f, expected %.6f %.6f)\n",
                   i, result[i][0], result[i][3], expected_x, expected_energy);
            return 0;
        }
        count[i / BINS][(unsigned)(16 * result[i][0])]++;
        total[i / BINS] += result[i][3];
    }
    unsigned focused = 0, gaps = 0;
    for (unsigned j = 0; j < BINS; ++j) {
        if (count[0][j] != 1) return 0;
        focused += count[1][j] > 1;
        gaps += count[1][j] == 0;
    }
    for (unsigned i = 2 * BINS; i < SAMPLES; ++i)
        for (unsigned j = 0; j < 4; ++j)
            if (result[i][j] != 0) return 0;

    printf("probe-rt11-caustic: flat %.6f, rippled %.6f, focused bins %u, empty bins %u\n",
           total[0], total[1], focused, gaps);
    return focused == 8 && gaps == 8 && fabs(total[1] / total[0] - 1) < .001;
}

int probe_rt11_caustic(void) {
    if (!vk_init()) return 1;
    VkCtx *c = vk_ctx();
    const RayFixture fixture = {rt11_caustic_fixture_spv, sizeof rt11_caustic_fixture_spv,
                                sizeof(CausticFixtureSample), 4 * sizeof(float)};
    RayProbe p = {.ctx = c, .budget = 64u << 20, .fixture = &fixture};
    int enabled = c->ray_scratch_alignment != 0;
    int ok = !enabled || caustic_fixture(&p);
    ray_release(&p);
    vk_mem_shutdown();
    vk_shutdown();
    long errors = vk_validation_errors_total();
    printf("probe-rt11-caustic: %s (%u dispatches, %ld validation errors)\n",
           !ok || errors ? "FAILED" : enabled ? "passed" : "skipped", p.dispatches, errors);
    return !ok || errors;
}

int probe_rt11_fog(void) {
    if (!vk_init()) return 1;
    VkCtx *c = vk_ctx();
    const RayFixture fixture = {rt11_fog_fixture_spv, sizeof rt11_fog_fixture_spv, sizeof(FogFixtureSample), 16};
    RayProbe p = {.ctx = c, .budget = 64u << 20, .fixture = &fixture};
    int enabled = c->ray_scratch_alignment != 0;
    int ok = !enabled || fog_fixture(&p);
    ray_release(&p);
    vk_mem_shutdown();
    vk_shutdown();
    long errors = vk_validation_errors_total();
    printf("probe-rt11-fog: %s (%u dispatches, %ld validation errors)\n",
           !ok || errors ? "FAILED" : enabled ? "passed" : "skipped", p.dispatches, errors);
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
    SunPipeline casters, visibility, reconstruction, material, reflection_scan, diffuse_filter, water_color;
    RayBuffer material_results, reflection_pixels, reflection_status, reflection_work, reflection_readback;
    RayBuffer diffuse_pixels, diffuse_donors, wet_guide;
    VkQueryPool wet_times;
    uint64_t wet_time_mask;
    int wet_timed;
    unsigned material_count;
    int reflection_recorded, rt10_camera_pending, rt10_color_timed;
    VkQueryPool coverage;
    int coverage_pending, diffuse_proof_synced;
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
    int rt11_fog_counted;
    SunPipeline rt11_solar;
    RayBuffer rt11_paths, rt11_solar_counts, rt11_solar_coverage;
    VkQueryPool rt11_solar_times;
    uint64_t rt11_solar_time_mask;
    int rt11_solar_tried, rt11_solar_recorded, rt11_solar_coverage_claimed;
    uint64_t rt11_caustic_fence, rt11_solar_coverage_fence;
    VkDeviceSize rt11_solar_bytes;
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
    VkDevice d = vk_ctx()->device;
    VkDescriptorSetLayoutBinding bindings[16];
    if (count > sizeof bindings / sizeof *bindings) return 0;
    for (uint32_t i = 0; i < count; i++)
        bindings[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo set = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = count, .pBindings = bindings};
    CREATE(p->set, vkCreateDescriptorSetLayout(d, &set, NULL, &p->set));
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p->set, .pushConstantRangeCount = push_bytes != 0,
        .pPushConstantRanges = push_bytes ? &push : NULL};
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

typedef struct {
    float world_from_view[3][4], sun_direction[4], sun_color[4];
    uint32_t mesh[4];
    float projection[4], clip_depth[4];
} Rt08SceneParams;

_Static_assert(sizeof(Rt08SceneParams) == 128, "RT08 material trace push constants");

#define RT08_PIXEL_BYTES ((VkDeviceSize)VK_RT08_PIXELS * 16)
#define RT08_BUILD_BOUNDS UINT32_C(0x80000000)
#define RT08_NO_DIAGNOSTICS UINT32_C(0x40000000)
#define RT_SCREEN_SCAN UINT32_C(0x20000000)
#define RT10_CAMERA_DONOR UINT32_C(0x10000000)
#define RT10_NATIVE_OPAQUE UINT32_C(0x08000000)
#define RT10_OPAQUE_GUIDE_PLANE ((VkDeviceSize)800 * 448 * sizeof(uint32_t))
#define RT10_OPAQUE_GUIDE_BYTES (4 * RT10_OPAQUE_GUIDE_PLANE + (VkDeviceSize)VK_RT08_PIXELS * sizeof(float))
#define RT09_PIXELS (VK_RT08_PIXELS / 16)
#define RT09_PIXEL_BYTES ((VkDeviceSize)RT09_PIXELS * 16)
#define RT09_OUTPUT_HEADER 16u
#define RT09_OUTPUT_BYTES (RT09_OUTPUT_HEADER + RT08_PIXEL_BYTES)
#define RT08_WORK_LIMIT 4096
#define RT09_HISTORY_BYTES ((VkDeviceSize)RT09_PIXELS * 48)
#define RT09_DONOR_BYTES ((VkDeviceSize)RT08_WORK_LIMIT * 8 * 32)

static VkDeviceSize rt08_count_bytes(void) {
    return (vk_rt09_diffuse ? 9u : vk_rt10_water ? 4u : 2u) * sizeof(uint32_t);
}

static VkDeviceSize rt08_work_bytes(void) {
    return rt08_count_bytes() + RT08_WORK_LIMIT * (sizeof(uint32_t) + (vk_rt10_water ? 16u : 0u));
}

static const VkDescriptorType rt08_material_types[] = {
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};

int vk_rt09_prepare_pipelines(void) {
    if (sunlight.diffuse_filter.pipe) return 1;
    VkCtx *c = sunlight.scene.ctx = vk_ctx();
    // Diffuse reconstruction needs seven storage buffers in a compute stage.
    if (c->props.limits.maxPerStageDescriptorStorageBuffers < 7) return 0;
    const VkDescriptorType filter_types[] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    return sun_pipeline(&sunlight.material, rt08_material_types,
                        sizeof rt08_material_types / sizeof *rt08_material_types, sizeof(Rt08SceneParams),
                        rt09_diffuse_spv, sizeof rt09_diffuse_spv) &&
           sun_pipeline(&sunlight.diffuse_filter, filter_types, sizeof filter_types / sizeof *filter_types, 128,
                        rt09_reconstruct_spv, sizeof rt09_reconstruct_spv);
}

static int rt08_scene_prepare(RayProbe *p) {
    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const VmaAllocationCreateFlags readback = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    const unsigned count = sizeof rt08_material_types / sizeof *rt08_material_types - !vk_rt10_water;
    if (vk_rt09_diffuse && !vk_rt09_prepare_pipelines()) return 0;
    if (vk_rt10_water) {
        const VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
        if (!sun_pipeline(&sunlight.water_color, types, 4, sizeof(uint32_t), rt10_water_color_spv, sizeof rt10_water_color_spv))
            return 0;
    }
    if (vk_rt08_screen) {
        VkDeviceSize pixel_bytes = vk_rt09_diffuse ? RT09_PIXEL_BYTES : RT08_PIXEL_BYTES;
        uint32_t screen_pixels = vk_rt09_diffuse ? RT09_PIXELS : VK_RT08_PIXELS;
        const VmaAllocationCreateFlags output_flags = vk_rt03_timing ? 0 : readback;
        const VkDeviceSize status_bytes = vk_rt03_timing && !vk_rt09_diffuse ? 32 : pixel_bytes + 32;
        if (p->ctx->props.limits.maxStorageBufferRange < status_bytes ||
            p->ctx->props.limits.maxComputeWorkGroupCount[0] < (screen_pixels + 31) / 32)
            return 0;
        VkBufferUsageFlags output_usage = storage | (vk_rt10_water ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0);
        CHECK(ray_buffer(p, &sunlight.reflection_pixels, pixel_bytes, output_usage, output_flags, 0));
        CHECK(ray_buffer(p, &sunlight.reflection_status, status_bytes, output_usage, output_flags, 0));
        CHECK(ray_buffer(p, &sunlight.reflection_work, rt08_work_bytes(),
                         storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         output_flags, 0));
        if (vk_rt03_timing)
            CHECK(ray_buffer(p, &sunlight.reflection_readback, rt08_count_bytes(),
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT, readback, 0));
        if (!vk_rt09_diffuse) {
            const uint32_t *scan = vk_rt10_water ? rt10_water_scan_spv : rt08_reflection_scan_spv;
            size_t scan_bytes = vk_rt10_water ? sizeof rt10_water_scan_spv : sizeof rt08_reflection_scan_spv;
            if (!sun_pipeline(&sunlight.reflection_scan, rt08_material_types, count, sizeof(Rt08SceneParams),
                              scan, scan_bytes)) return 0;
        }
    } else {
        CHECK(ray_buffer(p, &sunlight.material_results, VK_RT08_MAX_MATERIAL_TRIANGLES * sizeof(Rt08Hit), storage, readback, 0));
    }
    if (!vk_rt09_diffuse) {
        const uint32_t *shader = vk_rt10_water ? rt10_water_spv : vk_rt08_screen ? rt08_reflection_spv : rt08_scene_spv;
        size_t bytes = vk_rt10_water ? sizeof rt10_water_spv :
                       vk_rt08_screen ? sizeof rt08_reflection_spv : sizeof rt08_scene_spv;
        if (!sun_pipeline(&sunlight.material, rt08_material_types, count, sizeof(Rt08SceneParams), shader, bytes))
            return 0;
    } else {
        if (p->ctx->props.limits.maxStorageBufferRange < RT09_OUTPUT_BYTES) return 0;
        CHECK(ray_buffer(p, &sunlight.diffuse_pixels, RT09_OUTPUT_BYTES, storage,
                         !vk_rt03_timing || vk_rt09_fragment_proof() ? readback : 0, 0));
        CHECK(ray_buffer(p, &sunlight.diffuse_donors, RT09_DONOR_BYTES, storage, 0, 0));
        for (unsigned i = 0; i < 2; ++i)
            CHECK(ray_buffer(p, &sunlight.history[i], RT09_HISTORY_BYTES, storage, vk_rt09_history_debug ? readback : 0, 0));
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 1};
        CREATE(sunlight.coverage, vkCreateQueryPool(p->ctx->device, &query, NULL, &sunlight.coverage));
    }
    scene_timestamps(p, vk_rt10_water ? 6 : vk_rt09_diffuse ? 5 : vk_rt08_screen ? 4 : 3);
    return 1;
}

enum { RT11_FOG_GRID_SIZE = 200, RT11_FOG_GRID_OFFSET = 32,
       RT11_FOG_BYTES = RT11_FOG_GRID_OFFSET + RT11_FOG_GRID_SIZE * RT11_FOG_GRID_SIZE * 16,
       RT11_FOG_PROOF_CAPACITY = 400 * 224, RT11_FOG_PROOF_STRIDE = 3 * 16,
       RT11_FOG_PROOF_BYTES = RT11_FOG_PROOF_CAPACITY * RT11_FOG_PROOF_STRIDE,
       RT11_FOG_AUDIT_BYTES = 2 * RT11_FOG_PROOF_CAPACITY * 16 };

static struct {
    VkQueryPool pool;
    uint64_t mask, frame;
    unsigned started, finished;
    int attempted;
} rt11_native_times;

void vk_rt11_native_times_prepare(void) {
    if (rt11_native_times.attempted) return;
    rt11_native_times.attempted = 1;
    RayProbe clock = {.ctx = vk_ctx()};
    scene_timestamps(&clock, 2 * VK_RT11_PASS_COUNT);
    rt11_native_times.pool = clock.timestamps;
    rt11_native_times.mask = clock.timestamp_mask;
}

void vk_rt11_native_times_begin_frame(VkExec *ex) {
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    if (!rt11_native_times.pool || rt11_native_times.frame == frame) return;
    rt11_native_times.frame = frame;
    rt11_native_times.started = rt11_native_times.finished = 0;
    rc_vkCmdResetQueryPool(ex->cb, rt11_native_times.pool, 0, 2 * VK_RT11_PASS_COUNT);
    ex->recorded++;
}

void vk_rt11_native_times_mark(VkExec *ex, unsigned pass, int end) {
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    if (!rt11_native_times.pool || rt11_native_times.frame != frame) return;
    unsigned bit = 1u << pass;
    if (end ? !(rt11_native_times.started & bit) || (rt11_native_times.finished & bit) :
               (rt11_native_times.started & bit))
        return;
    VkPipelineStageFlags2 stage = pass < VK_RT11_PASS_GRID_CLEAR ? VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT :
                                  VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    rc_vkCmdWriteTimestamp2(ex->cb, stage, rt11_native_times.pool, 2 * pass + (unsigned)(end != 0));
    if (end) rt11_native_times.finished |= bit;
    else rt11_native_times.started |= bit;
    ex->recorded++;
}

static void rt11_native_times_report(void) {
    if (!rt11_native_times.finished) return;
    VkCtx *ctx = vk_ctx();
    static const char *const names[VK_RT11_PASS_COUNT] = {
        "light grid", "fog fragment", "water composite", "sunlight writer",
        "fog grid clear", "fog header", "sunlight coverage clear"};
    for (unsigned pass = 0; pass < VK_RT11_PASS_COUNT; ++pass) {
        if (!(rt11_native_times.finished & (1u << pass))) continue;
        uint64_t ticks[2];
        if (vkGetQueryPoolResults(ctx->device, rt11_native_times.pool, 2 * pass, 2, sizeof ticks,
                                  ticks, sizeof *ticks, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double ms = ((ticks[1] - ticks[0]) & rt11_native_times.mask) * ctx->props.limits.timestampPeriod / 1e6;
            rt_log("rt11: GPU native %s %.3f ms at world %lld us", names[pass], ms, (long long)frame_step_world_us());
        }
    }
    rt11_native_times.finished = 0;
}

static VkDeviceSize rt11_fog_buffer_size(void) {
    return RT11_FOG_BYTES + (vk_rt11_fog_visual ? RT11_FOG_PROOF_BYTES : 0) +
          (vk_rt11_fog_audit ? RT11_FOG_AUDIT_BYTES : 0);
}

int vk_sun_shadow_prepare(void) {
    if (sunlight.ready) return 1;
    VkCtx *c = vk_ctx();
    RayProbe *p = &sunlight.scene;
    p->ctx = c;
    p->budget = (vk_rt08_screen ? 128u : 64u) << 20;
    if (vk_rt05_shadows && !c->has_fragment_stores) return 0;
    if (!vk_rt07_local && !vk_rt11_fog_geometry && !vk_sun_shadow_mode_prepare()) return 0;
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
    if (vk_rt11_fog_geometry) {
        scene_timestamps(p, 2);
        if (c->has_fragment_stores) {
            CHECK(ray_buffer(p, &sunlight.mode, rt11_fog_buffer_size(),
                             storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, upload, 0));
        }
        return sunlight.ready = 1;
    }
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
    if (vk_rt08_trace) return sunlight.ready = rt08_scene_prepare(p);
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
        rt_log(vk_rt09_diffuse ? "rt09: frame %llu GPU coverage %u of 1 composites" :
               vk_rt06_ambient ? "rt06: frame %llu GPU coverage %u of 1 composites" :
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

VkDescriptorBufferInfo vk_rt11_fog_binding(void) {
    if (!sunlight.ready || !vk_rt11_fog_geometry || !sunlight.mode.handle) return (VkDescriptorBufferInfo){0};
    return (VkDescriptorBufferInfo){sunlight.mode.handle, sunlight.mode.offset, rt11_fog_buffer_size()};
}

int vk_rt11_fog_clear_grid(VkExec *ex) {
    if (!vk_rt11_fog_binding().buffer) return 0;
    rec_drain();
    vk_rt11_native_times_mark(ex, VK_RT11_PASS_GRID_CLEAR, 0);
    vkCmdFillBuffer(ex->cb, sunlight.mode.handle, sunlight.mode.offset + RT11_FOG_GRID_OFFSET,
                    RT11_FOG_BYTES - RT11_FOG_GRID_OFFSET, 0);
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vk_rt11_native_times_mark(ex, VK_RT11_PASS_GRID_CLEAR, 1);
    ex->recorded += 2;
    return 1;
}

int vk_rt11_fog_publish(VkExec *ex, const float light[3], const float eye[3]) {
    RayProbe *p = &sunlight.scene;
    if (!sunlight.dispatched || !sunlight.mode.handle) return 0;
    VkAccelerationStructureDeviceAddressInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = p->tlas.handle};
    VkDeviceAddress address = p->address(p->ctx->device, &info);
    if (!address) return 0;
    const struct {
        VkDeviceAddress scene;
        uint32_t counters[2];
        float emitter[4];
    } header = {.scene = address, .emitter = {light[0] - eye[0], light[1] - eye[1], light[2] - eye[2], 0}};
    _Static_assert(sizeof header == RT11_FOG_GRID_OFFSET, "RT11 shader header layout");
    rec_drain();
    vk_rt11_native_times_mark(ex, VK_RT11_PASS_FOG_HEADER, 0);
    vkCmdUpdateBuffer(ex->cb, sunlight.mode.handle, sunlight.mode.offset, sizeof header, &header);
    if (vk_rt11_fog_visual) {
        vkCmdFillBuffer(ex->cb, sunlight.mode.handle, sunlight.mode.offset + RT11_FOG_BYTES,
                        rt11_fog_buffer_size() - RT11_FOG_BYTES, 0);
        ex->recorded++;
    }
    VkMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        (vk_rt11_fog_visual ? VK_PIPELINE_STAGE_2_CLEAR_BIT : 0),
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    VkDependencyInfo dependency = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    rc_vkCmdPipelineBarrier2(ex->cb, &dependency);
    vk_rt11_native_times_mark(ex, VK_RT11_PASS_FOG_HEADER, 1);
    ex->recorded += 2;
    return 1;
}

void vk_rt11_fog_finish(VkExec *ex) {
    VkMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo dependency = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    rc_vkCmdPipelineBarrier2(ex->cb, &dependency);
    sunlight.rt11_fog_counted = 1;
    ex->recorded++;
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

int vk_rt09_fragment_proof(void) {
    return vk_rt09_diffuse && (!vk_rt03_timing || vk_rt09_history_debug) && vk_ctx()->has_fragment_stores;
}

void vk_rt09_composite_end(VkExec *ex) {
    if (!sunlight.coverage_pending || sunlight.diffuse_proof_synced || !vk_rt09_fragment_proof()) return;
    VkMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo dependency = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    rc_vkCmdPipelineBarrier2(ex->cb, &dependency);
    sunlight.diffuse_proof_synced = 1;
    ex->recorded++;
}

static void rt08_copy_counts(VkCommandBuffer cb) {
    if (!sunlight.reflection_readback.handle) return;
    const VkBufferCopy copy = {.size = rt08_count_bytes()};
    ray_barrier(cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(cb, sunlight.reflection_work.handle, sunlight.reflection_readback.handle, 1, &copy);
    ray_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

static void rt08_scene_record(RayProbe *p, const VkRt08Material *material, const VkSunReceiverParams *params,
                              const VkDescriptorBufferInfo *vertices, const VkDescriptorBufferInfo *feedback) {
    Rt08SceneParams pc = {.mesh = {material->first, material->count, material->feedback_first,
                                    material->camera_only ? RT10_CAMERA_DONOR : 0}};
    memcpy(pc.world_from_view, params->world_from_view, sizeof pc.world_from_view);
    memcpy(pc.sun_color, material->lighting->sunlight, sizeof pc.sun_color);
    memcpy(pc.projection, params->projection, sizeof pc.projection);
    memcpy(pc.clip_depth, params->clip_depth, sizeof pc.clip_depth);
    for (unsigned i = 0; i < 3; i++)
        for (unsigned j = 0; j < 3; j++)
            pc.sun_direction[i] += params->world_from_view[i][j] * params->sun[j];
    float length = sqrtf(pc.sun_direction[0] * pc.sun_direction[0] + pc.sun_direction[1] * pc.sun_direction[1] +
                         pc.sun_direction[2] * pc.sun_direction[2]);
    if (!(length > .999f && length < 1.001f)) return;
    for (unsigned i = 0; i < 3; i++) pc.sun_direction[i] /= length;
    const VkWriteDescriptorSetAccelerationStructureKHR as = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &p->tlas.handle};
    const VkDeviceSize pixel_bytes = vk_rt09_diffuse ? RT09_PIXEL_BYTES : RT08_PIXEL_BYTES;
    const VkDescriptorBufferInfo results = vk_rt08_screen ?
        (VkDescriptorBufferInfo){sunlight.reflection_pixels.handle, 0, pixel_bytes} :
        (VkDescriptorBufferInfo){sunlight.material_results.handle, 0, material->count * sizeof(Rt08Hit)};
    const VkDescriptorBufferInfo diagnostic = {sunlight.reflection_status.handle, 0,
                                                vk_rt03_timing && !vk_rt09_diffuse ? 32 : pixel_bytes + 32};
    const VkDescriptorBufferInfo work = {sunlight.reflection_work.handle, 0, rt08_work_bytes()};
    const VkDescriptorBufferInfo donors = {sunlight.diffuse_donors.handle, 0, RT09_DONOR_BYTES};
    const VkDescriptorBufferInfo mode = {sunlight.mode.handle, 0, 4 * 16};
    const VkRt08Lighting *views = material->lighting;
    VkDescriptorBufferInfo last = donors;
    if (vk_rt10_water) {
        last = diagnostic;
        if (views->opaque_guide) {
            last = (VkDescriptorBufferInfo){views->opaque_guide, 0, RT10_OPAQUE_GUIDE_BYTES};
            pc.mesh[3] |= RT10_NATIVE_OPAQUE;
        }
    }
    const VkWriteDescriptorSet writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &as, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = vertices},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = feedback},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &material->base_color},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &material->normal},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &material->lighting->environment},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &results},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &mode},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &views->device_depth},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &views->linear_depth},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &views->classes},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 11, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &views->normals},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 12, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &diagnostic},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 13, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &work},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 14, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &material->parameters},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 15, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &last}};
    ray_barrier(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, COMPUTE,
                AS_READ | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    unsigned bindings = vk_rt08_screen ? sizeof writes / sizeof *writes - !(vk_rt09_diffuse || vk_rt10_water) : 8;
    if (vk_rt08_screen) {
        if (vk_rt03_timing && !vk_rt09_diffuse) pc.mesh[3] |= RT08_NO_DIAGNOSTICS;
        vkCmdFillBuffer(p->cb, work.buffer, 0, rt08_count_bytes(), 0);
        if (vk_rt10_water) {
            vkCmdFillBuffer(p->cb, results.buffer, 0, results.range, 0);
            if (diagnostic.range > 32) vkCmdFillBuffer(p->cb, diagnostic.buffer, 32, diagnostic.range - 32, 0);
        }
        const SunPipeline *scan = vk_rt09_diffuse ? &sunlight.material : &sunlight.reflection_scan;
        vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, scan->pipe);
        sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, scan->layout, 0, bindings, writes);
        pc.mesh[3] |= RT08_BUILD_BOUNDS;
        vkCmdPushConstants(p->cb, scan->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(p->cb, 1, 1, 1);
        ray_barrier(p->cb, COMPUTE | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, COMPUTE,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        pc.mesh[3] &= ~RT08_BUILD_BOUNDS;
        if (vk_rt09_diffuse) pc.mesh[3] |= RT_SCREEN_SCAN;
        vkCmdPushConstants(p->cb, scan->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        unsigned pixels = vk_rt09_diffuse ? RT09_PIXELS : VK_RT08_PIXELS;
        vkCmdDispatch(p->cb, (pixels + 31) / 32, 1, 1);
        pc.mesh[3] &= ~RT_SCREEN_SCAN;
        if (p->timestamps) vkCmdWriteTimestamp2(p->cb, COMPUTE, p->timestamps, 3);
        ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, COMPUTE,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.material.pipe);
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.material.layout, 0, bindings, writes);
    if (!vk_rt08_screen)
        sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, sunlight.material.layout, 0, 1, &writes[14]);
    vkCmdPushConstants(p->cb, sunlight.material.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    unsigned requests = vk_rt08_screen ? RT08_WORK_LIMIT : material->count;
    vkCmdDispatch(p->cb, (requests + 31) / 32, 1, 1);
    ray_barrier(p->cb, COMPUTE | (vk_rt10_water ? VK_PIPELINE_STAGE_2_CLEAR_BIT : 0),
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | (vk_rt10_water ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0),
                VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    if (vk_rt08_screen) {
        sunlight.reflection_recorded = 1;
        sunlight.rt10_camera_pending = vk_rt10_water && material->camera_only;
        if (!vk_rt09_diffuse && !sunlight.rt10_camera_pending) rt08_copy_counts(p->cb);
    } else sunlight.material_count = material->count;
}

static void rt09_reconstruct(RayProbe *p, const SunFrame *now, const VkRt08Lighting *views) {
    SunReprojection motion = sun_reprojection(&sunlight.previous, now, sunlight.sampled);
    // The spare components carry the exact same device-depth projection used by the trace.
    for (unsigned i = 0; i < 3; ++i) motion.world_from_view[i][3] = now->camera.clip_depth[i];
    motion.previous_projection[3] = now->camera.clip_depth[3];
    const VkDescriptorImageInfo *images[] = {&views->device_depth, &views->linear_depth, &views->classes, &views->normals};
    const VkDescriptorBufferInfo buffers[] = {
        {sunlight.reflection_pixels.handle, 0, RT09_PIXEL_BYTES},
        {sunlight.reflection_status.handle, 0, RT09_PIXEL_BYTES + 32},
        {sunlight.history[sunlight.next_history ^ 1].handle, 0, VK_WHOLE_SIZE},
        {sunlight.history[sunlight.next_history].handle, 0, VK_WHOLE_SIZE},
        {sunlight.diffuse_pixels.handle, 0, RT09_OUTPUT_BYTES},
        {sunlight.reflection_work.handle, 0, rt08_work_bytes()},
        {0},
        {sunlight.diffuse_donors.handle, 0, RT09_DONOR_BYTES},
    };
    const VkWriteDescriptorSetAccelerationStructureKHR as = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &p->tlas.handle};
    VkWriteDescriptorSet writes[12];
    for (unsigned i = 0; i < 12; ++i) {
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1};
        if (i < 4) {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = images[i];
        } else if (i == 10) {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            writes[i].pNext = &as;
        } else {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i - 4];
        }
    }
    const SunPipeline *pass = &sunlight.diffuse_filter;
    ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, COMPUTE,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->pipe);
    sunlight.push(p->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->layout, 0, sizeof writes / sizeof *writes, writes);
    if (vk_rt09_history_debug) motion.previous_projection[2] += 2;
    vkCmdPushConstants(p->cb, pass->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof motion, &motion);
    vkCmdDispatch(p->cb, VK_RT08_WIDTH / 8, VK_RT08_HEIGHT / 8, 1);
    ray_barrier(p->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |
                (vk_rt09_fragment_proof() ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : 0));
    rt_log("rt09: diffuse history %s at frame %llu world %lld us",
           ((int)motion.previous_projection[2] & 1) ? "continuous" : "reset",
           (unsigned long long)now->frame, (long long)now->world_us);
    sunlight.previous = *now;
    sunlight.sampled = 0;
    sunlight.next_history ^= 1;
}

int vk_rt10_transport_ready(void) { return sunlight.reflection_recorded; }
int vk_rt10_camera_pending(void) { return sunlight.rt10_camera_pending; }

void vk_rt10_resolve_color(VkExec *ex, VkImageView view, VkSampler sampler, uint32_t classes) {
    VkDescriptorBufferInfo pixels = {sunlight.reflection_pixels.handle, 0, RT08_PIXEL_BYTES};
    VkDescriptorBufferInfo work = {sunlight.reflection_work.handle, 0, rt08_work_bytes()};
    VkDescriptorImageInfo source = {sampler, view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo status = {sunlight.reflection_status.handle, 0, vk_rt03_timing ? 32 : RT08_PIXEL_BYTES + 32};
    const VkWriteDescriptorSet writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &pixels},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &work},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &source},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &status}};
    rec_drain();
    const SunPipeline *pass = &sunlight.water_color;
    VkQueryPool times = sunlight.scene.timestamps;
    if (times) vkCmdWriteTimestamp2(ex->cb, COMPUTE, times, 4);
    vkCmdBindPipeline(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->pipe);
    sunlight.push(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->layout, 0, 4, writes);
    vkCmdPushConstants(ex->cb, pass->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof classes, &classes);
    vkCmdDispatch(ex->cb, (RT08_WORK_LIMIT + 31) / 32, 1, 1);
    ray_barrier(ex->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    if (times) vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 5);
    sunlight.rt10_camera_pending = 0;
    sunlight.rt10_color_timed = times != VK_NULL_HANDLE;
    rt08_copy_counts(ex->cb);
    ex->recorded += 5 + 2 * sunlight.rt10_color_timed + 3 * (sunlight.reflection_readback.handle != VK_NULL_HANDLE);
    vk_exec_draw_new_cb(ex);
}

VkDescriptorBufferInfo vk_rt08_pixel_binding(void) {
    if (!sunlight.reflection_recorded || sunlight.rt10_camera_pending) return (VkDescriptorBufferInfo){0};
    VkBuffer image = vk_rt09_diffuse ? sunlight.diffuse_pixels.handle : sunlight.reflection_pixels.handle;
    return (VkDescriptorBufferInfo){image, 0, vk_rt09_diffuse ? RT09_OUTPUT_BYTES : RT08_PIXEL_BYTES};
}

static void rt08_write_reflection(const char *directory, const RayBuffer *buffer, size_t offset, size_t bytes, const char *name) {
    VmaAllocator vma = vk_ctx()->vma;
    void *mapped;
    if (vmaMapMemory(vma, buffer->allocation, &mapped) != VK_SUCCESS) {
        rt_log("rt08: could not map %s", name);
        return;
    }
    int ok = vmaInvalidateAllocation(vma, buffer->allocation, offset, bytes) == VK_SUCCESS;
    char path[600];
    snprintf(path, sizeof path, "%s/%s", directory, name);
    FILE *file = ok ? fopen(path, "wb") : NULL;
    if (file) {
        size_t written = fwrite((const char *)mapped + offset, 1, bytes, file);
        ok = fclose(file) == 0 && written == bytes;
    } else ok = 0;
    vmaUnmapMemory(vma, buffer->allocation);
    rt_log("rt08: %s %s", name, ok ? "written" : "failed");
}

void vk_rt11_fog_save(const char *directory, unsigned frame) {
    if (!sunlight.rt11_fog_counted) return;
    uint32_t blocked = 0;
    if (vmaCopyAllocationToMemory(vk_ctx()->vma, sunlight.mode.allocation, sunlight.mode.offset + 12,
                                  &blocked, sizeof blocked) == VK_SUCCESS && blocked) {
        char name[80];
        snprintf(name, sizeof name, "rt11-fog-sweep-%02u-shadow.raw", frame);
        size_t count = blocked < RT11_FOG_PROOF_CAPACITY ? blocked : RT11_FOG_PROOF_CAPACITY;
        rt08_write_reflection(directory, &sunlight.mode, sunlight.mode.offset + RT11_FOG_BYTES,
                              count * RT11_FOG_PROOF_STRIDE, name);
    }
    if (vk_rt11_fog_audit && !frame) {
        rt08_write_reflection(directory, &sunlight.mode, sunlight.mode.offset + RT11_FOG_BYTES + RT11_FOG_PROOF_BYTES,
                              RT11_FOG_AUDIT_BYTES, "rt11-fog-audit-rays.raw");
        rt08_write_reflection(directory, &sunlight.mode, sunlight.mode.offset,
                              RT11_FOG_BYTES, "rt11-fog-audit-grid.raw");
    }
}

enum { RT11_SOLAR_BYTES = 800 * 448 * 16, RT11_SUN_COVERAGE_BYTES = 800 * 448 * sizeof(uint32_t) };

int vk_rt11_solar_prepare(int mode) {
    if (sunlight.rt11_solar_tried)
        return sunlight.rt11_solar.pipe && sunlight.rt11_paths.handle && sunlight.rt11_solar_coverage.handle;
    sunlight.rt11_solar_tried = 1;
    int shade = mode == 2;
    sunlight.rt11_solar_bytes = shade ? RT08_PIXEL_BYTES : RT11_SOLAR_BYTES;
    const VkDescriptorType types[] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkDeviceSize bytes = sunlight.rt11_solar_bytes;
    if (shade) {
        usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bytes += 16;
    }
    VkCtx *ctx = vk_ctx();
    RayProbe *probe = &sunlight.scene;
    if (!sunlight.push || !probe->ctx || !ctx->has_fragment_stores ||
        !sun_pipeline(&sunlight.rt11_solar, types, sizeof types / sizeof *types, 112,
                      rt11_solar_spv, sizeof rt11_solar_spv) ||
        ray_buffer(probe, &sunlight.rt11_paths, bytes, usage,
                   vk_rt03_timing ? 0 : VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0) != VK_SUCCESS ||
        ray_buffer(probe, &sunlight.rt11_solar_coverage, RT11_SUN_COVERAGE_BYTES,
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   vk_rt03_timing ? 0 : VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0) != VK_SUCCESS) {
        rt_log("rt11: could not reserve solar resources");
        return 0;
    }
    if (shade) {
        if (ray_buffer(probe, &sunlight.rt11_solar_counts, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0) != VK_SUCCESS)
            rt_log("rt11: no host buffer for caustic coverage");
        RayProbe clock = {.ctx = ctx};
        scene_timestamps(&clock, 2);
        sunlight.rt11_solar_times = clock.timestamps;
        sunlight.rt11_solar_time_mask = clock.timestamp_mask;
    }
    return 1;
}

VkDescriptorBufferInfo vk_rt11_solar_coverage_binding(void) {
    return (VkDescriptorBufferInfo){sunlight.rt11_solar_coverage.handle, sunlight.rt11_solar_coverage.offset,
                                    RT11_SUN_COVERAGE_BYTES};
}

int vk_rt11_solar_has_coverage(const VkExec *ex) {
    return sunlight.rt11_solar_coverage_fence && sunlight.rt11_solar_coverage_fence == ex->fence;
}

int vk_rt11_solar_claim_coverage(const VkExec *ex) {
    if (!vk_rt11_solar_has_coverage(ex) || sunlight.rt11_solar_coverage_claimed) return 0;
    sunlight.rt11_solar_coverage_claimed = 1;
    return 1;
}

int vk_rt11_solar_clear_coverage(VkExec *ex, int mode) {
    if (!vk_rt11_solar_prepare(mode)) return 0;
    rec_drain();
    vk_rt11_native_times_mark(ex, VK_RT11_PASS_SUN_CLEAR, 0);
    ray_barrier(ex->cb, COMPUTE | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdFillBuffer(ex->cb, sunlight.rt11_solar_coverage.handle, sunlight.rt11_solar_coverage.offset,
                    RT11_SUN_COVERAGE_BYTES, 0);
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vk_rt11_native_times_mark(ex, VK_RT11_PASS_SUN_CLEAR, 1);
    ex->recorded += 3;
    sunlight.rt11_solar_coverage_fence = ex->fence;
    sunlight.rt11_solar_coverage_claimed = 0;
    return 1;
}

void vk_rt11_solar_record(VkExec *ex, const VkRt08Lighting *lighting,
                          VkImageView native_sun, const float camera[45 * 4], const float solar[3], int mode) {
    if (!lighting || !lighting->opaque_guide || !native_sun || !sunlight.push ||
        !vk_rt11_solar_has_coverage(ex) || sunlight.rt11_solar_recorded || !(lighting->sunlight[0] > 0 || lighting->sunlight[1] > 0 ||
                                          lighting->sunlight[2] > 0))
        return;
    if (!vk_rt11_solar_prepare(mode)) return;
    int shade = mode == 2;
    float pc[7][4] = {{camera[28], camera[33], camera[56], camera[57]},
                     {camera[38], camera[39], camera[42], camera[43]}};
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned col = 0; col < 3; ++col)
            pc[2 + row][col] = camera[4 * col + row];
    memcpy(pc[5], solar, 3 * sizeof(float));
    pc[5][3] = (float)mode;
    memcpy(pc[6], lighting->sunlight, 3 * sizeof(float));
    const VkDescriptorImageInfo inputs[] = {
        lighting->device_depth, lighting->linear_depth, lighting->classes, lighting->normals,
        {lighting->device_depth.sampler, native_sun, VK_IMAGE_LAYOUT_GENERAL}};
    const VkDescriptorBufferInfo outputs[] = {
        {sunlight.rt11_paths.handle, sunlight.rt11_paths.offset, sunlight.rt11_solar_bytes + (shade ? 16u : 0u)},
        {lighting->opaque_guide, 0, RT10_OPAQUE_GUIDE_BYTES}, vk_rt11_solar_coverage_binding()};
    VkWriteDescriptorSet writes[8];
    for (unsigned i = 0; i < sizeof writes / sizeof *writes; ++i) {
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER :
                                                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pImageInfo = i < 5 ? &inputs[i] : NULL, .pBufferInfo = i < 5 ? NULL : &outputs[i - 5]};
    }
    rec_drain();
    VkQueryPool times = sunlight.rt11_solar_times;
    if (times) {
        vkCmdResetQueryPool(ex->cb, times, 0, 2);
        vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, times, 0);
        ex->recorded += 2;
    }
    if (shade) {
        vkCmdFillBuffer(ex->cb, sunlight.rt11_paths.handle, sunlight.rt11_solar_bytes, 16, 0);
        ex->recorded++;
    }
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                COMPUTE, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    const SunPipeline *pipeline = &sunlight.rt11_solar;
    vkCmdBindPipeline(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipe);
    sunlight.push(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, sizeof writes / sizeof *writes, writes);
    vkCmdPushConstants(ex->cb, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(ex->cb, shade ? 200 : 100, shade ? 112 : 56, 1);
    ray_barrier(ex->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    ex->recorded += 6;
    if (times) {
        vkCmdWriteTimestamp2(ex->cb, COMPUTE, times, 1);
        ex->recorded++;
    }
    if (shade && sunlight.rt11_solar_counts.handle) {
        VkBufferCopy copy = {sunlight.rt11_solar_bytes, 0, 16};
        vkCmdCopyBuffer(ex->cb, sunlight.rt11_paths.handle, sunlight.rt11_solar_counts.handle, 1, &copy);
        ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        ex->recorded += 2;
    }
    if (!vk_rt03_timing) {
        ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        ex->recorded++;
    }
    sunlight.rt11_solar_recorded = 1;
    sunlight.rt11_caustic_fence = shade ? ex->fence : 0;
    vk_exec_draw_new_cb(ex);
}

void vk_rt11_solar_save(const char *directory) {
    if (!sunlight.rt11_solar_recorded) return;
    rt08_write_reflection(directory, &sunlight.rt11_paths, 0, sunlight.rt11_solar_bytes,
                          sunlight.rt11_caustic_fence ? "rt11-caustic.raw" : "rt11-solar-paths.raw");
    rt08_write_reflection(directory, &sunlight.rt11_solar_coverage, sunlight.rt11_solar_coverage.offset,
                          RT11_SUN_COVERAGE_BYTES, "rt11-sun-coverage.raw");
}

VkDescriptorBufferInfo vk_rt11_caustic_binding(const VkExec *ex) {
    if (!sunlight.rt11_caustic_fence || sunlight.rt11_caustic_fence != ex->fence)
        return (VkDescriptorBufferInfo){0};
    return (VkDescriptorBufferInfo){sunlight.rt11_paths.handle, sunlight.rt11_paths.offset, RT08_PIXEL_BYTES};
}

static struct {
    SunPipeline pipeline;
    RayBuffer depth, mask;
    VkSampler sampler, nearest;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkQueryPool timestamps;
    uint64_t timestamp_mask;
    int tried, ready, recorded, timed;
} rt10_glass;

#define RT10_GLASS_BYTES (VK_RT08_WIDTH * VK_RT08_HEIGHT * sizeof(uint32_t))
#define RT10_GLASS_PATH_BYTES (13 * RT10_GLASS_BYTES)

int vk_rt10_prepare_glass(void) {
    if (rt10_glass.tried) return rt10_glass.ready;
    VkCtx *ctx = vk_ctx();
    rt10_glass.tried = 1;
    VkPhysicalDeviceSubgroupProperties subgroup = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
    vkGetPhysicalDeviceProperties2(ctx->phys, &props);
    if (!(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        !(subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT))
        return 0;
    static const VkDescriptorType bindings[] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    };
    rt10_glass.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(ctx->device, "vkCmdPushDescriptorSetKHR");
    VkDeviceSize mask_bytes = vk_rt03_timing ? sizeof(uint32_t) : RT10_GLASS_BYTES + RT10_GLASS_PATH_BYTES;
    if (!rt10_glass.push || ctx->props.limits.maxStorageBufferRange < mask_bytes ||
        !sun_pipeline(&rt10_glass.pipeline, bindings, sizeof bindings / sizeof bindings[0], 48,
                      rt10_glass_spv, sizeof rt10_glass_spv))
        return 0;
    VkSamplerCreateInfo sampler = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    CREATE(rt10_glass.sampler, vkCreateSampler(ctx->device, &sampler, NULL, &rt10_glass.sampler));
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    CREATE(rt10_glass.nearest, vkCreateSampler(ctx->device, &sampler, NULL, &rt10_glass.nearest));
    RayProbe resources = {.ctx = ctx};
    CHECK(ray_buffer(&resources, &rt10_glass.depth, RT10_GLASS_BYTES,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, 0));
    CHECK(ray_buffer(&resources, &rt10_glass.mask, mask_bytes,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, 0));
    if (vk_rt03_timing) {
        scene_timestamps(&resources, 4);
        rt10_glass.timestamps = resources.timestamps;
        rt10_glass.timestamp_mask = resources.timestamp_mask;
    }
    return rt10_glass.ready = 1;
}

int vk_rt10_glass_snapshot(VkExec *ex, VkImage depth) {
    if (!vk_rt10_prepare_glass()) return 0;
    vk_exec_barrier(ex);
    rec_drain();
    const VkBufferImageCopy copy = {
        .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
        .imageExtent = {VK_RT08_WIDTH, VK_RT08_HEIGHT, 1}};
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkQueryPool times = rt10_glass.timestamps;
    if (times) {
        vkCmdResetQueryPool(ex->cb, times, 0, 4);
        vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 0);
    }
    vkCmdCopyImageToBuffer(ex->cb, depth, VK_IMAGE_LAYOUT_GENERAL, rt10_glass.depth.handle, 1, &copy);
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                COMPUTE, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    if (times) vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 1);
    ex->recorded += 3 + 3 * (times != VK_NULL_HANDLE);
    return 1;
}

void vk_rt10_glass_trace(VkExec *ex, const VkImageView views[9], const float params[12]) {
    VkDescriptorImageInfo images[9];
    VkDeviceSize mask_bytes = vk_rt03_timing ? sizeof(uint32_t) : RT10_GLASS_BYTES + RT10_GLASS_PATH_BYTES;
    const VkDescriptorBufferInfo buffers[] = {{rt10_glass.depth.handle, 0, RT10_GLASS_BYTES},
        {rt10_glass.mask.handle, 0, mask_bytes}};
    VkWriteDescriptorSet writes[11];
    for (unsigned i = 0; i < 11; i++) {
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
            .descriptorCount = 1};
        if (i < 9) {
            images[i] = (VkDescriptorImageInfo){i == 8 ? VK_NULL_HANDLE :
                                               i < 3 ? rt10_glass.sampler : rt10_glass.nearest,
                                               views[i], VK_IMAGE_LAYOUT_GENERAL};
            writes[i].descriptorType = i == 8 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &images[i];
        } else {
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i - 9];
        }
    }
    vk_exec_barrier(ex);
    rec_drain();
    const SunPipeline *pass = &rt10_glass.pipeline;
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                COMPUTE, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkQueryPool times = rt10_glass.timestamps;
    if (times) vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 2);
    vkCmdFillBuffer(ex->cb, rt10_glass.mask.handle, 0, mask_bytes, 0);
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, COMPUTE,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->pipe);
    rt10_glass.push(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->layout, 0, 11, writes);
    vkCmdPushConstants(ex->cb, pass->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, params);
    vkCmdDispatch(ex->cb, VK_RT08_WIDTH / 8, VK_RT08_HEIGHT / 8, 1);
    ray_barrier(ex->cb, COMPUTE, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
    if (times) vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 3);
    rt10_glass.recorded = !vk_rt03_timing;
    rt10_glass.timed = vk_rt03_timing;
    ex->recorded += 8 + 2 * (times != VK_NULL_HANDLE);
    vk_exec_draw_new_cb(ex);
}

void vk_rt10_glass_save(const char *directory) {
    if (!rt10_glass.recorded) return;
    rt08_write_reflection(directory, &rt10_glass.mask, 0, RT10_GLASS_BYTES, "rt10-glass-mask.raw");
    rt08_write_reflection(directory, &rt10_glass.mask, RT10_GLASS_BYTES, RT10_GLASS_PATH_BYTES, "rt10-glass-paths.raw");
    rt10_glass.recorded = 0;
}

VkBuffer vk_rt10_copy_opaque_guide(VkExec *ex, const VkImage images[4], VkImage depth) {
    RayBuffer *guide = &sunlight.wet_guide;
    if (!guide->handle) {
        if (!images) return VK_NULL_HANDLE;
        RayProbe resources = {.ctx = vk_ctx()};
        if (ray_buffer(&resources, guide, RT10_OPAQUE_GUIDE_BYTES,
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, 0) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        if (vk_rt03_timing) {
            scene_timestamps(&resources, 4);
            sunlight.wet_times = resources.timestamps;
            sunlight.wet_time_mask = resources.timestamp_mask;
        }
    }
    vk_exec_barrier(ex);
    rec_drain();
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkQueryPool times = sunlight.wet_times;
    unsigned begin = images ? 0 : 2;
    if (times) {
        vkCmdResetQueryPool(ex->cb, times, begin, 2);
        vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, begin);
    }
    if (images) {
        VkBufferImageCopy copy = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {800, 448, 1}};
        for (unsigned i = 0; i < 4; i++) {
            copy.bufferOffset = i * RT10_OPAQUE_GUIDE_PLANE;
            vkCmdCopyImageToBuffer(ex->cb, images[i], VK_IMAGE_LAYOUT_GENERAL, guide->handle, 1, &copy);
        }
    } else {
        const VkBufferImageCopy copy = {.bufferOffset = 4 * RT10_OPAQUE_GUIDE_PLANE,
            .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
            .imageExtent = {VK_RT08_WIDTH, VK_RT08_HEIGHT, 1}};
        vkCmdCopyImageToBuffer(ex->cb, depth, VK_IMAGE_LAYOUT_GENERAL, guide->handle, 1, &copy);
    }
    ray_barrier(ex->cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                COMPUTE, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    ex->recorded += images ? 6 : 3;
    if (times) {
        vkCmdWriteTimestamp2(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, begin + 1);
        sunlight.wet_timed = begin + 2;
        ex->recorded += 3;
    }
    return guide->handle;
}

static void rt08_coverage(const RayBuffer *buffer) {
    uint32_t count[9];
    if (vmaCopyAllocationToMemory(sunlight.scene.ctx->vma, buffer->allocation, 0,
                                  count, rt08_count_bytes()) != VK_SUCCESS) return;
    rt_log("%s: %u candidate pixels, %u covered pixels, limit %u%s",
           vk_rt10_water ? "rt10" : vk_rt09_diffuse ? "rt09" : "rt08", count[0], count[1], RT08_WORK_LIMIT,
           count[0] > RT08_WORK_LIMIT ? ", native fallback" : "");
    if (vk_rt10_water) rt_log("rt10: water transmitted %u pixels", count[2]);
    if (vk_rt09_diffuse)
        rt_log("rt09: rays diffuse %u, shadow %u, connections %u, blocked connections %u, history reused %u rejected %u, output pixels %u",
               count[2], count[3], count[4], count[8], count[5], count[6], count[7]);
}

void vk_rt09_save_history(const char *directory, unsigned step, uint64_t present) {
    if (!sunlight.reflection_recorded) {
        rt_log("rt09: history slot %u frame %llu world %lld us native fallback scene %llx", step,
               (unsigned long long)present, (long long)frame_step_world_us(), (unsigned long long)frame_step_scene());
        return;
    }
    char name[64];
    snprintf(name, sizeof name, "rt09-%02u-history.raw", step);
    const SunFrame *frame = &sunlight.previous;
    const float (*r)[4] = frame->camera.world_from_view;
    rt_log("rt09: history slot %u frame %llu world %lld us mode %d scene %llx camera %a %a %a %a %a %a %a %a %a %a %a %a %a %a",
           step, (unsigned long long)frame->frame, (long long)frame->world_us, frame->camera_mode,
           (unsigned long long)frame->level,
           frame->eye[0], frame->eye[1], frame->eye[2], frame->camera.projection[0], frame->camera.projection[1],
           r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]);
    rt08_write_reflection(directory, &sunlight.history[sunlight.next_history ^ 1], 0, RT09_HISTORY_BYTES, name);
}

void vk_rt08_save_hits(const char *directory) {
    if (sunlight.reflection_recorded) {
        rt08_coverage(&sunlight.reflection_work);
        VkDeviceSize bytes = vk_rt09_diffuse ? RT09_PIXEL_BYTES : RT08_PIXEL_BYTES;
        rt08_write_reflection(directory, &sunlight.reflection_pixels, 0, bytes,
                              vk_rt10_water ? (sunlight.rt10_camera_pending ? "rt10-camera-endpoints.raw" : "rt10-water.raw") :
                              vk_rt09_diffuse ? "rt09-diffuse.raw" : "rt08-reflection.raw");
        rt08_write_reflection(directory, &sunlight.reflection_status, 0, bytes + 32,
                              vk_rt10_water ? "rt10-water-status.raw" :
                              vk_rt09_diffuse ? "rt09-diffuse-status.raw" : "rt08-reflection-status.raw");
        if (vk_rt09_diffuse)
            rt08_write_reflection(directory, &sunlight.diffuse_pixels, RT09_OUTPUT_HEADER,
                                  RT08_PIXEL_BYTES, "rt09-diffuse-filtered.raw");
    }
    if (!sunlight.material_count) return;
    unsigned count = sunlight.material_count;
    Rt08Hit hits[VK_RT08_MAX_MATERIAL_TRIANGLES];
    if (vmaCopyAllocationToMemory(sunlight.scene.ctx->vma, sunlight.material_results.allocation, 0,
                                  hits, count * sizeof *hits) != VK_SUCCESS) {
        rt_log("rt08: could not read material results");
        return;
    }
    unsigned covered = 0;
    for (unsigned i = 0; i < count; ++i) covered += hits[i].status[0] == 0;
    char path[600];
    snprintf(path, sizeof path, "%s/rt08-material-hits.raw", directory);
    FILE *out = fopen(path, "wb");
    if (!out) return;
    size_t written = fwrite(hits, sizeof *hits, count, out);
    int closed = fclose(out);
    rt_log("rt08: %u material hits of %u requests, raw output %s", covered, count,
           written == count && !closed ? "written" : "failed");
}

// RT07 and RT08 use the built scene without replacing sunlight.
VkImageView vk_sun_shadow_record(VkExec *ex, const VkSunCaster *caster, uint32_t draws, uint32_t triangles,
                                uint32_t opaque, const VkDescriptorImageInfo *opacity, const VkSunRigid *rigid,
                                VkBuffer feedback, VkDeviceSize feedback_bytes, const float eye[4], const VkSunReceiverParams *params,
                                const VkTexImage *device, const VkTexImage *linear, const VkTexImage *light, VkImageView classes,
                                VkImage scene_image, const VkRt08Material *hit_material) {
    RayProbe *p = &sunlight.scene;
    int fragment_scene = vk_rt07_local || vk_rt11_fog_geometry;
    if (!sunlight.ready || (!fragment_scene && !sunlight.mode_copied) || sunlight.dispatched || !draws || draws > VK_SUN_MAX_DRAWS ||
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
    for (unsigned i = 0; !fragment_scene && !hit_material && i < 3; i++) {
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
    if (reconstruct || (vk_rt09_diffuse && hit_material)) vkCmdResetQueryPool(p->cb, sunlight.coverage, 0, 1);
    if (reconstruct && !vk_dump_rt05_class_mask_ready(ex)) {
        VkDescriptorBufferInfo mask = vk_sun_composite_mask();
        vkCmdFillBuffer(p->cb, mask.buffer, sizeof(uint32_t), mask.range - sizeof(uint32_t), VK_RT05_EMPTY_COVERAGE);
        vkCmdFillBuffer(p->cb, mask.buffer, 0, sizeof(uint32_t), 1);
        ray_barrier(p->cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | COMPUTE,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    if (p->timestamps) {
        vkCmdResetQueryPool(p->cb, p->timestamps, 0,
                            vk_rt11_fog_geometry ? 2 : vk_rt07_local || vk_rt10_water ? 6 :
                            vk_rt09_diffuse ? 5 : reconstruct || vk_rt08_screen ? 4 : 3);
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
    if (hit_material) {
        rt08_scene_record(p, hit_material, params, &buffers[2], &buffers[0]);
        if (p->timestamps) vkCmdWriteTimestamp2(p->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p->timestamps, 2);
        int copied_counts = sunlight.reflection_readback.handle && !sunlight.rt10_camera_pending;
        ex->recorded += vk_rt08_screen ? 28 + 3 * copied_counts : 17;
        if (vk_rt09_diffuse && sunlight.reflection_recorded) {
            const SunFrame now = {.camera = *params, .eye = {eye[0], eye[1], eye[2]},
                .target = {scene_image, device->image, linear->image, light->image},
                .frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1, .level = frame_step_scene(),
                .world_us = frame_step_world_us(), .config = cfg_version(), .camera_mode = input_camera_context()};
            rt09_reconstruct(p, &now, hit_material->lighting);
            if (p->timestamps) vkCmdWriteTimestamp2(p->cb, COMPUTE, p->timestamps, 4);
            rt08_copy_counts(p->cb);
            ex->recorded += 7;
        }
        vk_exec_draw_new_cb(ex);
        sunlight.dispatched = 1;
        return VK_NULL_HANDLE;
    }
    if (fragment_scene) {
        ray_barrier(p->cb, BUILD, AS_WRITE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, AS_READ);
        ex->recorded += 10;
        vk_exec_draw_new_cb(ex);
        sunlight.dispatched = 1;
        rt_log("%s: %u caster draws, %u triangle capacity, %llu bytes reserved",
               vk_rt11_fog_geometry ? "rt11" : "rt07", draws, triangles, (unsigned long long)p->bytes_used);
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
    rt11_native_times_report();
    if (sunlight.wet_timed) {
        VkCtx *ctx = vk_ctx();
        uint64_t tick[4];
        if (vkGetQueryPoolResults(ctx->device, sunlight.wet_times, 0, (uint32_t)sunlight.wet_timed,
                                  sizeof tick, tick, sizeof *tick, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            uint64_t duration = (tick[1] - tick[0]) & sunlight.wet_time_mask;
            if (sunlight.wet_timed == 4) duration += (tick[3] - tick[2]) & sunlight.wet_time_mask;
            rt_log("rt10: GPU opaque guide snapshot %.3f ms", duration * (ctx->props.limits.timestampPeriod / 1e6));
        }
        sunlight.wet_timed = 0;
    }
    if (rt10_glass.timed) {
        VkCtx *ctx = vk_ctx();
        uint64_t tick[4];
        if (rt10_glass.timestamps &&
            vkGetQueryPoolResults(ctx->device, rt10_glass.timestamps, 0, 4, sizeof tick, tick, sizeof *tick,
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double to_ms = ctx->props.limits.timestampPeriod / 1e6;
            rt_log("rt10: GPU glass depth snapshot %.3f ms, transport %.3f ms",
                   ((tick[1] - tick[0]) & rt10_glass.timestamp_mask) * to_ms,
                   ((tick[3] - tick[2]) & rt10_glass.timestamp_mask) * to_ms);
        }
        uint32_t covered;
        if (vmaCopyAllocationToMemory(ctx->vma, rt10_glass.mask.allocation, 0, &covered, sizeof covered) == VK_SUCCESS)
            rt_log("rt10: glass transmitted %u pixels", covered);
        rt10_glass.timed = 0;
    }
    RayProbe *p = &sunlight.scene;
    if (!p->ctx) return 0;
    VkDevice d = p->ctx->device;
    if (sunlight.rt11_solar_recorded && sunlight.rt11_caustic_fence) {
        uint64_t solar_ticks[2];
        if (sunlight.rt11_solar_times &&
            vkGetQueryPoolResults(d, sunlight.rt11_solar_times, 0, 2, sizeof solar_ticks,
                                  solar_ticks, sizeof *solar_ticks, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double elapsed = ((solar_ticks[1] - solar_ticks[0]) & sunlight.rt11_solar_time_mask) *
                             p->ctx->props.limits.timestampPeriod / 1e6;
            rt_log("rt11: GPU caustic transport %.3f ms at world %lld us", elapsed, (long long)frame_step_world_us());
        }
        uint32_t active;
        if (sunlight.rt11_solar_counts.handle &&
            vmaCopyAllocationToMemory(p->ctx->vma, sunlight.rt11_solar_counts.allocation,
                                      0, &active, sizeof active) == VK_SUCCESS)
            rt_log("rt11: focused or attenuated %u water pixels at world %lld us", active,
                   (long long)frame_step_world_us());
    }
    sunlight.rt11_solar_recorded = 0;
    sunlight.rt11_caustic_fence = sunlight.rt11_solar_coverage_fence = 0;
    sun_composite_results(d);
    if (sunlight.diffuse_proof_synced) {
        uint32_t applied;
        if (vmaCopyAllocationToMemory(sunlight.scene.ctx->vma, sunlight.diffuse_pixels.allocation,
                                      0, &applied, sizeof applied) == VK_SUCCESS)
            rt_log("rt09: frame %llu composite applied diffuse at %u fragments",
                   (unsigned long long)sunlight.previous.frame, applied);
    }
    sunlight.diffuse_proof_synced = 0;
    uint64_t tick[6];
    unsigned count = vk_rt11_fog_geometry ? 2 : vk_rt07_local ? 2 + 2 * sunlight.local_timed :
                     sunlight.rt10_color_timed ? 6 :
                     vk_rt09_diffuse ? 5 : sunlight.reconstruction.pipe || vk_rt08_screen ? 4 : 3;
    if (sunlight.dispatched && p->timestamps &&
        vkGetQueryPoolResults(d, p->timestamps, 0, count, sizeof tick, tick, sizeof *tick, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double to_ms = p->ctx->props.limits.timestampPeriod / 1e6;
        if (vk_rt11_fog_geometry)
            rt_log("rt11: GPU geometry decode and build %.3f ms at world %lld us",
                   ((tick[1] - tick[0]) & p->timestamp_mask) * to_ms, (long long)frame_step_world_us());
        else if (vk_rt07_local) {
            rt_log("rt07: GPU geometry decode and build %.3f ms", ((tick[1] - tick[0]) & p->timestamp_mask) * to_ms);
            for (unsigned i = 2; i + 1 < count; i += 2)
                rt_log("rt07: GPU point draw %.3f ms", ((tick[i+1] - tick[i]) & p->timestamp_mask) * to_ms);
        } else rt_log(vk_rt10_water ? "rt10: GPU geometry decode and build %.3f ms, water work %.3f ms" :
                      vk_rt09_diffuse ? "rt09: GPU geometry decode and build %.3f ms, diffuse work %.3f ms" :
                      vk_rt08_trace ? "rt08: GPU geometry decode and build %.3f ms, material query %.3f ms" :
                      vk_rt06_ambient ? "rt06: GPU geometry decode and build %.3f ms, ambient trace %.3f ms" :
                                 "rt03: GPU geometry decode and build %.3f ms, sun trace %.3f ms",
               ((tick[1] - tick[0]) & p->timestamp_mask) * to_ms, ((tick[2] - tick[1]) & p->timestamp_mask) * to_ms);
        if (vk_rt08_screen && sunlight.reflection_recorded)
            rt_log("%s: GPU scan %.3f ms, sparse trace %.3f ms", vk_rt10_water ? "rt10" :
                   vk_rt09_diffuse ? "rt09" : "rt08",
                   ((tick[3] - tick[1]) & p->timestamp_mask) * to_ms,
                   ((tick[2] - tick[3]) & p->timestamp_mask) * to_ms);
        if (sunlight.rt10_color_timed)
            rt_log("rt10: GPU opaque-color resolve %.3f ms", ((tick[5] - tick[4]) & p->timestamp_mask) * to_ms);
        if (vk_rt09_diffuse && sunlight.reflection_recorded)
            rt_log("rt09: GPU filter %.3f ms", ((tick[4] - tick[2]) & p->timestamp_mask) * to_ms);
        if (sunlight.reconstruction.pipe)
            rt_log("%s: GPU filter %.3f ms", vk_rt06_ambient ? "rt06" : "rt05",
                   ((tick[3] - tick[2]) & p->timestamp_mask) * to_ms);
    }
    if (sunlight.reflection_recorded && sunlight.reflection_readback.handle && !sunlight.rt10_camera_pending)
        rt08_coverage(&sunlight.reflection_readback);
    if (sunlight.rt11_fog_counted) {
        uint32_t counts[2];
        if (vmaCopyAllocationToMemory(p->ctx->vma, sunlight.mode.allocation, sunlight.mode.offset + 8,
                                      counts, sizeof counts) == VK_SUCCESS)
            rt_log("rt11: native fog traced %u segments, %u blocked at world %lld us",
                   counts[0], counts[1], (long long)frame_step_world_us());
        sunlight.rt11_fog_counted = 0;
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
    sunlight.local_timed = sunlight.material_count = 0;
    sunlight.reflection_recorded = sunlight.rt10_camera_pending = sunlight.rt10_color_timed = 0;
    return current;
}

void vk_sun_shadow_release(void) {
    RayProbe *p = &sunlight.scene;
    vk_sun_shadow_reset();
    if (rt11_native_times.pool) vkDestroyQueryPool(vk_ctx()->device, rt11_native_times.pool, NULL);
    memset(&rt11_native_times, 0, sizeof rt11_native_times);
    if (sunlight.wet_guide.handle) {
        VkCtx *ctx = vk_ctx();
        vkDestroyQueryPool(ctx->device, sunlight.wet_times, NULL);
        vmaDestroyBuffer(ctx->vma, sunlight.wet_guide.handle, sunlight.wet_guide.allocation);
        sunlight.wet_times = VK_NULL_HANDLE;
        sunlight.wet_guide = (RayBuffer){0};
    }
    if (rt10_glass.tried) {
        VkCtx *ctx = vk_ctx();
        vkDestroyQueryPool(ctx->device, rt10_glass.timestamps, NULL);
        vkDestroyPipeline(ctx->device, rt10_glass.pipeline.pipe, NULL);
        vkDestroyPipelineLayout(ctx->device, rt10_glass.pipeline.layout, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, rt10_glass.pipeline.set, NULL);
        vkDestroySampler(ctx->device, rt10_glass.sampler, NULL);
        vkDestroySampler(ctx->device, rt10_glass.nearest, NULL);
        if (rt10_glass.depth.handle) vmaDestroyBuffer(ctx->vma, rt10_glass.depth.handle, rt10_glass.depth.allocation);
        if (rt10_glass.mask.handle) vmaDestroyBuffer(ctx->vma, rt10_glass.mask.handle, rt10_glass.mask.allocation);
        memset(&rt10_glass, 0, sizeof rt10_glass);
    }
    if (!p->ctx) return;
    VkDevice d = p->ctx->device;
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
    if (sunlight.material_results.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.material_results.handle, sunlight.material_results.allocation);
    if (sunlight.reflection_pixels.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.reflection_pixels.handle, sunlight.reflection_pixels.allocation);
    if (sunlight.reflection_status.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.reflection_status.handle, sunlight.reflection_status.allocation);
    if (sunlight.reflection_work.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.reflection_work.handle, sunlight.reflection_work.allocation);
    if (sunlight.reflection_readback.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.reflection_readback.handle, sunlight.reflection_readback.allocation);
    if (sunlight.diffuse_pixels.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.diffuse_pixels.handle, sunlight.diffuse_pixels.allocation);
    if (sunlight.diffuse_donors.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.diffuse_donors.handle, sunlight.diffuse_donors.allocation);
    if (sunlight.rt11_paths.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.rt11_paths.handle, sunlight.rt11_paths.allocation);
    if (sunlight.rt11_solar_counts.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.rt11_solar_counts.handle, sunlight.rt11_solar_counts.allocation);
    if (sunlight.rt11_solar_coverage.handle)
        vmaDestroyBuffer(p->ctx->vma, sunlight.rt11_solar_coverage.handle, sunlight.rt11_solar_coverage.allocation);
    vkDestroyQueryPool(d, sunlight.rt11_solar_times, NULL);
    const SunPipeline *pipes[] = {&sunlight.visibility, &sunlight.casters, &sunlight.reconstruction,
                                 &sunlight.material, &sunlight.reflection_scan, &sunlight.diffuse_filter,
                                 &sunlight.water_color, &sunlight.rt11_solar};
    for (unsigned i = 0; i < sizeof pipes / sizeof *pipes; i++) {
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
