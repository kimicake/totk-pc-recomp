// Standalone RT01 fixture. No objects or submissions are shared with game replay.
#define VK_REC_IMPL
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "host.h"
#include "vk.h"
#include "ray_query_spv.h"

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
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkPipelineLayout layout;
    VkShaderModule shader;
    VkPipeline pipeline;
    RayBuffer vertices, instances, output;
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
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size + pad, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO, .flags = flags};
    RayBuffer buffer = {0};
    VkResult r = vmaCreateBuffer(p->ctx->vma, &bi, &ai, &buffer.handle, &buffer.allocation, NULL);
    if (r != VK_SUCCESS) return r;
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
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo si = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2, .pBindings = bindings};
    CREATE(p->set_layout, vkCreateDescriptorSetLayout(d, &si, NULL, &p->set_layout));
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p->set_layout};
    CREATE(p->layout, vkCreatePipelineLayout(d, &li, NULL, &p->layout));
    const VkDescriptorPoolSize counts[] = {{bindings[0].descriptorType, 1}, {bindings[1].descriptorType, 1}};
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
    VkWriteDescriptorSet writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &as, .dstSet = p->set,
         .descriptorCount = 1, .descriptorType = bindings[0].descriptorType},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = 1,
         .descriptorCount = 1, .descriptorType = bindings[1].descriptorType, .pBufferInfo = &output}};
    vkUpdateDescriptorSets(d, 2, writes, 0, NULL);
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof ray_query_spv, .pCode = ray_query_spv};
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

static int ray_scene(RayProbe *p) {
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

    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = p->ctx->gfx_family};
    CREATE(p->commands, vkCreateCommandPool(d, &pi, NULL, &p->commands));
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = p->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(d, &ai, &p->cb));
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CREATE(p->fence, vkCreateFence(d, &fi, NULL, &p->fence));

    return ray_trace(p, &blas, &tlas, 0) && ray_trace(p, NULL, NULL, 0) &&
           ray_trace(p, NULL, &tlas, 1) && ray_trace(p, NULL, NULL, 1) && ray_trace(p, NULL, &tlas, 0);
}

static void ray_release(RayProbe *p) {
    VkDevice d = p->ctx->device;
    vkDestroyCommandPool(d, p->commands, NULL);
    vkDestroyFence(d, p->fence, NULL);
    vkDestroyPipeline(d, p->pipeline, NULL);
    vkDestroyShaderModule(d, p->shader, NULL);
    vkDestroyDescriptorPool(d, p->descriptors, NULL);
    vkDestroyPipelineLayout(d, p->layout, NULL);
    vkDestroyDescriptorSetLayout(d, p->set_layout, NULL);
    if (p->tlas.handle) p->destroy(d, p->tlas.handle, NULL);
    if (p->blas.handle) p->destroy(d, p->blas.handle, NULL);
    const RayBuffer *buffers[] = {&p->vertices, &p->instances, &p->output,
        &p->blas.storage, &p->blas.scratch, &p->tlas.storage, &p->tlas.scratch};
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
