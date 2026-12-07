// Original synthetic inputs dispatched through the production RT05 reconstruction shader.
// Build with clang++ -std=c++17 tests/rt05_reconstruct_test.cpp -lvulkan-1 (or -lvulkan on Linux).
#include <vulkan/vulkan.hpp>
#include "../runtime/sun_reconstruct_spv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

constexpr int W = 41, H = 23, N = W * H;
using Pixel = std::array<uint8_t, 4>;
using Picture = std::array<Pixel, N>;
using Row = std::array<float, 4>;
struct Camera {
    Row proj{20, 20, .1f, 16};
    Row world[3] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    Row previous[3] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    Row mode{20, 20, 0, 1};
};
static_assert(sizeof(Camera) == 128);

struct Buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer handle;
};
struct Image {
    vk::UniqueDeviceMemory memory;
    vk::UniqueImage handle;
    vk::UniqueImageView view;
    vk::Extent3D extent;
    size_t offset;
};

struct Fixture {
    vk::UniqueInstance instance;
    vk::PhysicalDevice gpu;
    vk::UniqueDevice device;
    vk::Queue queue;
    std::array<Image, 6> images; // raw, depth, class, corrected light, filtered status, debug
    std::array<Buffer, 2> history;
    Buffer transfer, coverage;
    uint32_t *coverage_words;
    vk::UniqueSampler sampler;
    vk::UniqueDescriptorSetLayout bindings;
    vk::UniqueDescriptorPool descriptors;
    vk::DescriptorSet set;
    vk::UniquePipelineLayout layout;
    vk::UniquePipeline pipeline;
    vk::UniqueCommandPool pool;
    vk::CommandBuffer cmd;
    uint8_t *map;
    unsigned phase = 0;

    vk::UniqueDeviceMemory allocate(vk::MemoryRequirements req, vk::MemoryPropertyFlags flags) {
        const auto props = gpu.getMemoryProperties();
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags)
                return device->allocateMemoryUnique({req.size, i});
        throw std::runtime_error("no compatible Vulkan memory type");
    }

    Buffer buffer(size_t size, vk::BufferUsageFlags usage, vk::MemoryPropertyFlags flags = {}) {
        Buffer b;
        b.handle = device->createBufferUnique({{}, size, usage});
        b.memory = allocate(device->getBufferMemoryRequirements(*b.handle), flags);
        device->bindBufferMemory(*b.handle, *b.memory, 0);
        return b;
    }

    Fixture(const uint32_t *code = sun_reconstruct_spv, size_t code_bytes = sizeof sun_reconstruct_spv) {
        using I = vk::ImageUsageFlagBits;
        using B = vk::BufferUsageFlagBits;
        using T = vk::DescriptorType;
        const vk::ApplicationInfo app("RT05 synthetic frames", 1, nullptr, 0, VK_API_VERSION_1_1);
        instance = vk::createInstanceUnique({{}, &app});
        uint32_t family = 0;
        const char *requested = std::getenv("TOTK_GPU_NAME");
        for (auto phys : instance->enumeratePhysicalDevices()) {
            auto prop = phys.getProperties();
            if (requested && !std::strstr(prop.deviceName, requested)) continue;
            const auto families = phys.getQueueFamilyProperties();
            for (uint32_t i = 0; i < families.size(); ++i) {
                if (!(families[i].queueFlags & vk::QueueFlagBits::eCompute)) continue;
                if (!gpu || prop.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) { gpu = phys; family = i; }
                break;
            }
        }
        if (!gpu) throw std::runtime_error("no requested Vulkan compute device");
        auto prop = gpu.getProperties();
        std::printf("RT05 synthetic dispatch on %s, driver %u\n", prop.deviceName.data(), prop.driverVersion);
        float priority = 1;
        vk::DeviceQueueCreateInfo qi({}, family, 1, &priority);
        device = gpu.createDeviceUnique({{}, 1, &qi});
        queue = device->getQueue(family, 0);
        size_t bytes = 0;
        for (int i = 0; i < 6; ++i) {
            Image &im = images[i];
            unsigned scale = (i == 1 || i == 2) ? 2 : 1;
            im.extent = vk::Extent3D{W * scale, H * scale, 1};
            im.offset = bytes;
            bytes += im.extent.width * im.extent.height * 4;
            auto fmt = i == 1 ? vk::Format::eR32Sfloat : vk::Format::eR8G8B8A8Unorm;
            auto usage = i < 3 ? I::eSampled | I::eTransferDst : I::eStorage | I::eTransferSrc | I::eTransferDst;
            im.handle = device->createImageUnique({{}, vk::ImageType::e2D, fmt, im.extent, 1, 1,
                vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal, usage});
            im.memory = allocate(device->getImageMemoryRequirements(*im.handle), {});
            device->bindImageMemory(*im.handle, *im.memory, 0);
            im.view = device->createImageViewUnique({{}, *im.handle, vk::ImageViewType::e2D, fmt, {},
                                                     {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}});
        }
        for (auto &b : history) b = buffer(N * 16, B::eStorageBuffer);
        transfer = buffer(bytes, B::eTransferSrc | B::eTransferDst,
                          vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        map = static_cast<uint8_t *>(device->mapMemory(*transfer.memory, 0, bytes));
        coverage = buffer((1 + N * 4) * sizeof(uint32_t), B::eStorageBuffer,
                          vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        coverage_words = static_cast<uint32_t *>(device->mapMemory(*coverage.memory, 0, VK_WHOLE_SIZE));
        std::fill_n(coverage_words, 1 + N * 4, 0xfffffffcu);
        sampler = device->createSamplerUnique({});
        const T types[] = {T::eCombinedImageSampler, T::eCombinedImageSampler, T::eCombinedImageSampler,
                           T::eStorageBuffer, T::eStorageBuffer, T::eStorageImage, T::eStorageImage, T::eStorageImage,
                           T::eStorageBuffer, T::eCombinedImageSampler};
        std::vector<vk::DescriptorSetLayoutBinding> entries;
        for (unsigned i = 0; i < 10; ++i)
            entries.emplace_back(i, types[i], 1, vk::ShaderStageFlagBits::eCompute);
        bindings = device->createDescriptorSetLayoutUnique({{}, entries});
        const std::array<vk::DescriptorPoolSize, 3> sizes = {{{types[0], 4}, {types[3], 3}, {types[5], 3}}};
        descriptors = device->createDescriptorPoolUnique({{}, 1, sizes});
        set = device->allocateDescriptorSets({*descriptors, 1, &*bindings}).front();
        vk::PushConstantRange push(vk::ShaderStageFlagBits::eCompute, 0, sizeof(Camera));
        layout = device->createPipelineLayoutUnique({{}, 1, &*bindings, 1, &push});
        auto module = device->createShaderModuleUnique({{}, code_bytes, code});
        vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *module, "main");
        pipeline = device->createComputePipelineUnique(nullptr, {{}, stage, *layout}).value;
        pool = device->createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, family});
        cmd = device->allocateCommandBuffers({*pool, vk::CommandBufferLevel::ePrimary, 1}).front();
    }

    ~Fixture() {
        device->unmapMemory(*coverage.memory);
        device->unmapMemory(*transfer.memory);
    }

    void dispatch(const Picture &raw, const std::array<float, N * 4> &depth,
                  const std::array<Pixel, N * 4> &classes, const Camera &camera) {
        using A = vk::AccessFlagBits;
        using S = vk::PipelineStageFlagBits;
        vk::DescriptorImageInfo info[6];
        vk::DescriptorBufferInfo buffers[2];
        std::vector<vk::WriteDescriptorSet> writes;
        std::memcpy(map + images[0].offset, raw.data(), sizeof raw);
        std::memcpy(map + images[1].offset, depth.data(), sizeof depth);
        std::memcpy(map + images[2].offset, classes.data(), sizeof classes);
        for (int i = 0; i < N; ++i) {
            Pixel rgb{13, 27, 91, std::min(raw[i][1], raw[i][2])};
            if (camera.mode[3] >= 2) rgb = {raw[i][2], 27, 91, 159};
            std::memcpy(map + images[3].offset + 4 * i, rgb.data(), 4);
        }
        for (unsigned i = 0; i < 6; ++i) {
            info[i] = vk::DescriptorImageInfo{i < 3 ? *sampler : vk::Sampler{}, *images[i].view, vk::ImageLayout::eGeneral};
            writes.emplace_back(set, i < 3 ? i : i + 2, 0, 1, i < 3 ? vk::DescriptorType::eCombinedImageSampler :
                                vk::DescriptorType::eStorageImage, &info[i]);
        }
        for (unsigned i = 0; i < 2; ++i) {
            buffers[i] = vk::DescriptorBufferInfo{*history[(phase + i) % 2].handle, 0, N * 16};
            writes.emplace_back(set, 3 + i, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &buffers[i]);
        }
        vk::DescriptorBufferInfo mask{*coverage.handle, 0, VK_WHOLE_SIZE};
        writes.emplace_back(set, 8, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &mask);
        writes.emplace_back(set, 9, 0, 1, vk::DescriptorType::eCombinedImageSampler, &info[1]);
        device->updateDescriptorSets(writes, {});
        cmd.reset();
        cmd.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        std::vector<vk::ImageMemoryBarrier> transitions;
        for (auto &im : images)
            transitions.emplace_back(vk::AccessFlags{}, A::eTransferWrite | A::eShaderWrite,
                vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral, VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED, *im.handle, vk::ImageSubresourceRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});
        cmd.pipelineBarrier(S::eTopOfPipe, S::eTransfer | S::eComputeShader, {}, {}, {}, transitions);
        auto copy_region = [&](int i) {
            return vk::BufferImageCopy{images[i].offset, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                       {0, 0, 0}, images[i].extent};
        };
        for (int i = 0; i < 4; ++i)
            cmd.copyBufferToImage(*transfer.handle, *images[i].handle, vk::ImageLayout::eGeneral, copy_region(i));
        const vk::MemoryBarrier ready(A::eTransferWrite | A::eShaderWrite, A::eShaderRead | A::eShaderWrite);
        cmd.pipelineBarrier(S::eTransfer | S::eComputeShader, S::eComputeShader, {}, ready, {}, {});
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
        cmd.pushConstants(*layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof camera, &camera);
        cmd.dispatch((W + 7) / 8, (H + 7) / 8, 1);
        const vk::MemoryBarrier copied(A::eShaderWrite, A::eTransferRead);
        cmd.pipelineBarrier(S::eComputeShader, S::eTransfer, {}, copied, {}, {});
        for (int i = 3; i < 6; ++i)
            cmd.copyImageToBuffer(*images[i].handle, vk::ImageLayout::eGeneral, *transfer.handle, copy_region(i));
        const vk::MemoryBarrier visible(A::eTransferWrite, A::eHostRead);
        cmd.pipelineBarrier(S::eTransfer, S::eHost, {}, visible, {}, {});
        cmd.end();
        queue.submit(vk::SubmitInfo{0, nullptr, nullptr, 1, &cmd});
        queue.waitIdle();
        ++phase;
    }

    Picture result(int image) const {
        Picture out;
        std::memcpy(out.data(), map + images[image].offset, sizeof out);
        return out;
    }
};

static void require(bool passed, const char *reason) {
    if (!passed) throw std::runtime_error(reason);
}

constexpr float Z = 4, PIXEL_WIDTH = 2 * Z / (W * 20.0f);
static int disk_index(int x, int y, int frame) {
    uint32_t h = uint32_t(x) * 0x9e3779b9u + uint32_t(y) * 0x85ebca6bu;
    return ((h ^ (h >> 16)) + 37u * frame) & 63;
}

struct Scene {
    Camera camera;
    Picture raw{};
    std::array<float, 4 * N> depth{};
    std::array<Pixel, 4 * N> classes{};
    std::array<double, N> reference{};

    float pixel_width;
    explicit Scene(float receiver_z = Z, float far_z = 16) : pixel_width(2 * receiver_z / (W * camera.proj[0])) {
        camera.proj[3] = far_z;
        depth.fill((receiver_z - camera.proj[2]) / (camera.proj[3] - camera.proj[2]));
    }

    void samples(float camera_pixels, float blocker_pixels, int frame, float gap = 8) {
        // The height of the planar edge determines the penumbra under RT03's finite sun disk.
        std::array<double, 64> offset;
        for (int i = 0; i < 64; ++i) {
            double radius = std::sqrt((i + .5) / 64) * std::tan(.2666 * std::acos(-1.) / 180);
            offset[i] = -gap * radius * std::sin(i * std::acos(-1.) * (3 - std::sqrt(5.))) / pixel_width;
        }
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                double position = x + .75 - W * .5 + camera_pixels - blocker_pixels;
                int p = y * W + x;
                auto clear = [&](double dx) { return position + dx > 0; };
                reference[p] = std::count_if(offset.begin(), offset.end(), clear) / 64.;
                bool lit = clear(offset[disk_index(x, y, frame)]);
                auto distance = uint8_t(std::lround(255 * std::min(gap / 2, 1.f)));
                raw[p] = {255, uint8_t(lit ? 255 : 0), 223, uint8_t(lit ? 255 : distance)};
            }
    }

    Picture run(Fixture &gpu) {
        gpu.dispatch(raw, depth, classes, camera);
        auto light = gpu.result(3), status = gpu.result(4), debug = gpu.result(5);
        for (int i = 0; i < N; ++i) {
            require(debug[i][0] == raw[i][1], "debug lost the raw visibility");
            require(light[i] == Pixel{13, 27, 91, std::min(raw[i][2], debug[i][3])}, "composite exceeded raster bound");
            require(status[i] == Pixel{raw[i][0], debug[i][3], raw[i][2], raw[i][3]}, "contact lost current blocker");
        }
        return debug;
    }
};

static void sequence(Fixture &gpu, const char *name, float camera_step, float blocker_step, bool camera_cut = false) {
    Scene scene;
    Picture last{};
    std::array<double, N> last_ref{};
    double raw_error = 0, filtered_error = 0, raw_change = 0, filtered_change = 0;
    unsigned pixels = 0, pairs = 0, reused = 0;
    for (int f = 0; f < 48; ++f) {
        // Halfway through the cut sequence a different receiver plane fills the view.
        bool reset = f == 0 || (camera_cut && f == 24);
        scene.camera.mode[2] = !reset;
        scene.camera.previous[0][3] = camera_step * PIXEL_WIDTH;
        float offset = camera_cut && f >= 24 ? 8.0f : 0.0f;
        scene.samples(f * camera_step + offset, f * blocker_step, f);
        auto debug = scene.run(gpu);
        for (int i = 0; i < N; ++i) {
            if (reset) require(debug[i][1] == 0 && debug[i][2] == 255, "reset retained history");
            double r = scene.reference[i];
            if (f < 12 || !(r > 0 && r < 1)) continue;
            raw_error += std::abs(debug[i][0] / 255. - r);
            filtered_error += std::abs(debug[i][3] / 255. - r);
            ++pixels;
            if (debug[i][1] > 0) ++reused;
            if (reset || last_ref[i] <= 0 || last_ref[i] >= 1) continue;
            double expected = r - last_ref[i];
            raw_change += std::abs((int(debug[i][0]) - last[i][0]) / 255. - expected);
            filtered_change += std::abs((int(debug[i][3]) - last[i][3]) / 255. - expected);
            ++pairs;
        }
        last = debug;
        last_ref = scene.reference;
    }
    require(pixels && pairs && reused, "missing partial-shadow or history coverage");
    std::printf("%s: %u partial pixels, %u history reads, MAE %.5f raw %.5f reconstructed, "
                "temporal residual %.5f raw %.5f reconstructed\n", name, pixels, reused, raw_error / pixels,
                filtered_error / pixels, raw_change / pairs, filtered_change / pairs);
    require(filtered_error / pixels <= .25 && filtered_error <= .70 * raw_error, "reference error exceeded");
    require(filtered_change / pairs <= .20 && filtered_change <= .60 * raw_change, "temporal change exceeded");
}

static void moving_contact(Fixture &gpu, float receiver_z, float gap, int max_spatial_error) {
    Scene scene(receiver_z, 64);
    constexpr int p = (H / 2) * W + W / 2;
    for (int frame = 0; frame < 14; ++frame) {
        // After the edge stands still for twelve frames, it uncovers the centre and moves back.
        bool lit = frame == 12;
        scene.samples(0, lit ? -.25f : .75f, frame, gap);
        scene.camera.mode[2] = frame > 0;
        auto debug = scene.run(gpu)[p];
        require(scene.reference[p] == (lit ? 1 : 0), "fixture did not cross the complete solar disk");
        if (frame == 11) require(debug[1] > 0, "stationary contact never accumulated");
        if (frame >= 12) {
            require(debug[1] == 0, "moving contact edge retained old lighting");
            auto spatial = scene.camera;
            spatial.mode[2] = 0;
            gpu.dispatch(scene.raw, scene.depth, scene.classes, spatial);
            auto control = gpu.result(5)[p];
            std::printf("sharp contact %s at %.2f m gap: reference %u/64, filtered %u/255, current spatial %u/255, history %u/255\n",
                        lit ? "reveal" : "appearance", gap, lit ? 64u : 0u, unsigned(debug[3]),
                        unsigned(control[3]), unsigned(debug[1]));
            require(debug[3] == control[3] && std::abs(int(debug[3]) - (lit ? 255 : 0)) <= max_spatial_error,
                    "moving contact edge disagreed with spatial control or 64-ray visibility");
        }
    }
}

static void translated_witness(Fixture &gpu) {
    Scene scene;
    constexpr int old_x = 10, old_y = 8, dx = 3, dy = 2;
    scene.raw.fill({0, 255, 223, 255});
    // Exactly one previous texel has valid history. It moves three pixels right and two down.
    scene.raw[old_y * W + old_x] = {255, 0, 223, 64};
    scene.run(gpu);
    scene.raw.fill({255, 0, 223, 64});
    scene.camera.mode[2] = 1;
    scene.camera.previous[0][3] = -dx * PIXEL_WIDTH;
    scene.camera.previous[1][3] = dy * (2 * Z / (H * scene.camera.proj[1]));
    auto pan = scene.run(gpu);
    for (int i = 0; i < N; ++i)
        require((pan[i][1] > 0) == (i == (old_y + dy) * W + old_x + dx), "wrong reprojected texel");

    scene.camera.previous[0][3] = 0;
    scene.camera.previous[1][3] = 0;
    for (auto &r : scene.raw) r[3] = 192;
    auto new_blocker = scene.run(gpu);
    for (auto p : new_blocker) require(p[1] == 0, "history crossed a change in hit distance");
    // Translate the last column and row 1/8 texel outside the old viewport. Both still round inward.
    scene.camera.previous[0][3] = .375f * PIXEL_WIDTH;
    scene.camera.previous[1][3] = -.375f * (2 * Z / (H * scene.camera.proj[1]));
    auto border = scene.run(gpu);
    require(border[(H / 2) * W + W - 1][1] == 0, "right viewport boundary reused history");
    require(border[(H - 1) * W + W / 2][1] == 0, "bottom viewport boundary reused history");
    require(border[(H - 2) * W + W - 2][1] > 0, "inner viewport boundary lost valid history");
    scene.camera.previous[0][3] = scene.camera.previous[1][3] = 0;
    // Terrain at the centre shares one composite footprint with a character's corner.
    scene.classes[(2 * old_y - 1) * (2 * W) + 2 * old_x - 1][1] = 125;
    auto mixed = scene.run(gpu);
    require(mixed[old_y * W + old_x][1] == 0 && mixed[0][1] > 0, "mixed class footprint reused history");
}

static void resets(Fixture &gpu) {
    Scene scene;
    // Hold the first observation fixed so only the history reset and receiver class change below.
    scene.samples(0, 0, 1);
    scene.run(gpu);
    scene.camera.mode[2] = 1;
    scene.samples(0, 0, 1);
    auto baseline = scene.run(gpu);
    require(baseline[N / 2][1] > 0, "stationary terrain never accumulated");
    constexpr int centre = N / 2;
    constexpr int coverage_index = 1 + (2 * (centre / W) + 1) * (2 * W) + 2 * (centre % W) + 1;
    const float receiver_depth = scene.depth[0], hidden_depth = receiver_depth + .1f;
    uint32_t depth_bits;
    std::memcpy(&depth_bits, &hidden_depth, sizeof depth_bits);
    gpu.coverage_words[coverage_index] = depth_bits << 2;
    auto hidden = scene.run(gpu);
    require(hidden[centre][1] > 0, "an occluded depth fragment retired visible motion class");
    std::memcpy(&depth_bits, &receiver_depth, sizeof depth_bits);
    gpu.coverage_words[coverage_index] = depth_bits << 2;
    auto unverified = scene.run(gpu);
    require(unverified[N / 2][1] == 0 && unverified[0][1] > 0,
            "an unpaired depth fragment reused stale motion class");
    gpu.coverage_words[coverage_index] = 0xfffffffcu;
    auto paired_again = scene.run(gpu);
    require(paired_again[N / 2][1] == 0 && paired_again[0][1] > 0,
            "the unpaired receiver saved stale history");
    scene.camera.mode[2] = 0;
    auto cut = scene.run(gpu);
    scene.camera.mode[2] = 1;
    scene.camera.mode[3] = 0;
    auto missing_class = scene.run(gpu);
    require(cut == missing_class, "missing motion guides failed to use current spatial result");
    scene.camera.mode[3] = 1;
    auto return_to_terrain = scene.run(gpu);
    require(cut == return_to_terrain, "history survived missing motion guides");
    // Animate the receiver class, then reveal a background plane at every centre pixel.
    for (auto &c : scene.classes) c[1] = 125;
    auto animated = scene.run(gpu);
    require(cut == animated, "animated receivers reused camera-only history");
    for (auto &c : scene.classes) c[1] = 0;
    auto reveal = scene.run(gpu);
    require(cut == reveal, "new terrain borrowed animated history");
    scene.depth.fill((2.f - scene.camera.proj[2]) / (scene.camera.proj[3] - scene.camera.proj[2]));
    auto depth_change = scene.run(gpu);
    require(std::all_of(depth_change.begin(), depth_change.end(), [](Pixel p){ return p[1] == 0; }),
            "disoccluded depth retained history");
    scene.camera.previous[0][3] = 100;
    auto out_of_view = scene.run(gpu);
    require(depth_change == out_of_view, "off-screen history sampled a clamped edge");
    scene.camera.previous[0][3] = 0;
    scene.camera.world[0] = {0, 0, 1, 0};
    scene.camera.world[2] = {-1, 0, 0, 0};
    auto normal_change = scene.run(gpu);
    require(depth_change == normal_change, "incompatible world normal retained history");
    for (auto &r : scene.raw) r[1] = 255;
    auto clear = scene.run(gpu);
    require(std::all_of(clear.begin(), clear.end(), [](Pixel p){return p[3] == 255;}), "stale shadow on newly clear receiver");
    scene.samples(0, 0, 3);
    for (int i = 0; i < N; ++i) scene.raw[i][1] = uint8_t(std::lround(255 * scene.reference[i]));
    scene.camera.mode[2] = -1;
    auto reference = scene.run(gpu);
    for (auto p : reference)
        require(p[3] == p[0] && p[1] == 0, "64-sample reference was filtered");
    scene.camera.mode[2] = 1;
    auto after_reference = scene.run(gpu);
    require(std::all_of(after_reference.begin(), after_reference.end(), [](Pixel p){return p[1] == 0;}),
            "reference wrote temporal history");
    for (auto &r : scene.raw) r = {128, 255, 223, 255};
    auto invalid = scene.run(gpu);
    for (auto p : invalid)
        require(p == Pixel{255, 0, 255, 255}, "invalid rays received a shadow");
    std::puts("RT05 reset, spatial fallback, reveal, class, normal, bounds, reference and invalid-ray checks passed");
}

static void ambient(Fixture &gpu) {
    Scene scene;
    scene.camera.mode[3] = 3;
    scene.raw.fill({255, 64, 223, 70});
    auto step = [&] {
        gpu.dispatch(scene.raw, scene.depth, scene.classes, scene.camera);
        const auto light = gpu.result(3);
        const auto filtered = gpu.result(4);
        for (int i = 0; i < N; ++i) {
            const auto p = light[i];
            require(p[0] == (filtered[i][0] == 255 ? std::min(scene.raw[i][2], filtered[i][1]) : scene.raw[i][2]),
                    "RT06 did not preserve the ambient lower envelope");
            require(p[1] == 27 && p[2] == 91 && p[3] == 159, "RT06 changed a native non-ambient channel");
        }
        return gpu.result(5);
    };
    auto fixed = step();
    scene.camera.mode[2] = 1;
    scene.camera.previous[0][3] = PIXEL_WIDTH;
    auto panned = step();
    for (int y = 0; y < H; ++y) {
        require(panned[y * W + W - 2][1] > 0, "RT06 lost a stable contact during pan");
        require(!panned[y * W + W - 1][1], "RT06 reused out-of-view history");
        require(panned[y * W + W - 1][3] == fixed[y * W + W - 1][3], "RT06 lost contact at the screen edge");
    }
    scene.camera.previous[0][3] = 0;
    constexpr int centre = N / 2;
    scene.camera.mode[2] = 0;
    scene.raw.fill({255, 248, 255, 151});
    step();
    scene.camera.mode[2] = 1;
    scene.raw[centre][3] = 51;
    const auto tangent = step();
    std::printf("RT06 stable 248/255 visibility with nearest hit 151 to 51: history %u/255\n", tangent[centre][1]);

    scene.camera.mode[2] = 0;
    scene.raw.fill({255, 198, 255, 41});
    step();
    scene.camera.mode[2] = 1;
    for (int i = 0; i < 15; ++i) step();
    scene.raw[centre][1] = 222;
    const auto partial = step();
    scene.camera.mode[2] = 0;
    const auto current = step();
    std::printf("RT06 partial reveal with nearest hit 41: filtered %u, current spatial %u, history %u/255\n",
                partial[centre][3], current[centre][3], partial[centre][1]);
    require(tangent[centre][1] > 0 && tangent[centre][3] == 248, "distance-only change rejected stable ambient history");
    require(!partial[centre][1] && partial[centre][3] == current[centre][3],
            "a partial blocker reveal retained dark ambient history");

    // Neighboring blockers can clear while the center trace remains the same.
    scene.camera.mode[2] = 0;
    scene.raw.fill({255, 198, 255, 41});
    step();
    scene.camera.mode[2] = 1;
    for (int i = 0; i < 15; ++i) step();
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            if (x || y) scene.raw[centre + y * W + x][1] = 255;
    const auto adjacent = step();
    scene.camera.mode[2] = 0;
    const auto adjacent_current = step();
    std::printf("RT06 neighbor-only reveal at center 198/255: filtered %u, current spatial %u, history %u/255\n",
                adjacent[centre][3], adjacent_current[centre][3], adjacent[centre][1]);
    require(adjacent_current[centre][3] == 232 && adjacent[centre][1] == 0 &&
            adjacent[centre][3] == adjacent_current[centre][3],
            "a neighbor-only reveal retained dark ambient history");
    scene.camera.mode[2] = 1;
    require(step()[centre][1] > 0, "an unchanged ambient neighborhood rejected stable history");
    scene.raw.fill({255, 198, 255, 41});
    const auto adjacent_darkened = step();
    require(adjacent_darkened[centre][1] == 0 && adjacent_darkened[centre][3] == 198,
            "a neighbor-only blocker appearance retained light ambient history");

    scene.raw.fill({255, 255, 223, 255});
    const auto reveal = step();
    for (auto p : reveal)
        require(p[1] == 0 && p[3] == 255, "RT06 retained occlusion after a reveal");

    scene.raw.fill({255, 64, 223, 70});
    scene.camera.mode[3] = 2;
    step();
    for (auto p : gpu.result(3)) require(p[0] == 223, "RT06 changed ambient without provenance");
    scene.camera.mode[3] = 3;
    scene.classes.fill({0, 125, 0, 0});
    step();
    for (auto p : gpu.result(3)) require(p[0] == 223, "RT06 changed unclassified ambient");
    std::puts("RT06 ambient channel, pan, screen edge, reveal and raster fallback checks passed");
}

static void ambient_direction_probe(const char *file) {
    std::ifstream shader(file, std::ios::binary | std::ios::ate);
    const auto bytes = shader.tellg();
    require(bytes > 0 && bytes % sizeof(uint32_t) == 0, "invalid ambient probe shader size");
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / sizeof(uint32_t));
    shader.seekg(0);
    require(bool(shader.read(reinterpret_cast<char *>(words.data()), bytes)), "cannot read ambient probe shader");
    Fixture gpu(words.data(), static_cast<size_t>(bytes));
    Scene scene;
    scene.camera.world[0] = {1e-5f, 1, 2e-5f, 0};
    scene.camera.world[1] = {2e-5f, 1, 1e-5f, 0};
    constexpr float y = .5f / 8;
    const float lateral = std::sqrt(1 - y * y);
    scene.camera.world[2] = {-y - 1e-5f * lateral, lateral - 1e-5f * y, 0, 0};
    scene.camera.previous[0] = {-y + 1e-5f * lateral, lateral + 1e-5f * y, 0, 0};
    gpu.dispatch(scene.raw, scene.depth, scene.classes, scene.camera);
    const auto pixels = gpu.result(3);
    require(pixels[0][0] < 255 && pixels[0][1] != 0, "off-camera contact missing from pan fixture");
    require(pixels[0] == pixels[1], "ambient ray directions changed a stationary contact during pan");
    require(pixels[2][0] == pixels[3][0] && pixels[3][2] < pixels[2][2],
            "near-tangent blocker changed lighting or did not change the raw nearest hit");
    std::printf("RT06 production ray directions on the GPU: both pan normals give %u/255 visibility\n", pixels[0][0]);
    std::printf("RT06 GPU tangent crossing: visibility %u/255, nearest hit %u to %u/255\n",
                pixels[2][0], pixels[2][2], pixels[3][2]);
}

int main(int argc, char **argv) {
    try {
        if (argc == 2) {
            ambient_direction_probe(argv[1]);
            return 0;
        }
        Fixture gpu;
        sequence(gpu, "stationary", 0, 0);
        sequence(gpu, "camera pan", .125f, 0);
        sequence(gpu, "moving caster", 0, .125f);
        sequence(gpu, "camera cut", .125f, 0, true);
        moving_contact(gpu, Z, 4.f / 255, 1);
        moving_contact(gpu, 24, 2.1f, 16);
        translated_witness(gpu);
        resets(gpu);
        ambient(gpu);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "RT05 fixture failed: %s\n", e.what());
        return 1;
    }
}
