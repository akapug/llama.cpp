// Vulkan host driver for the dpw_mine kernel (dpw_mine.comp, compiled to SPIR-V at build time).
//
// The kernel is the one in the dark-pouw reference crate (crates/dark-pouw/shaders/dpw_mine.comp). One workgroup of
// 256 invocations owns a 128 x 128 output tile (i, j) of one plane; bindings 0..7 are A', P, the PTQ1_0 blocks, the
// int8 group scales, F_R, the header midstate (+ NH key, unused in full-ticket mode), C' and the per-tile bests.
// Weights stay resident in device memory; per-plane operands go through a host-visible staging buffer and are copied
// to device-local buffers in the same command buffer as the dispatch and the read-back. Two slots, each with its own
// buffers, descriptor set, command buffer, fence and timestamps, let the host prepare plane t + 1 while plane t mines
// (gpu_mine_plane_begin / gpu_mine_plane_end).
#include "dark-pouw-gpu.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dpw {

namespace {

// Row-tile variants TM = 16, 32, 64, 128 (dpw_mine.comp -DTM=...), each as an int8-dot4 and a scalar build.
const uint32_t SPV_16_DOT4[] = {
#include "dpw_mine_tm16_dot4.spv.inc"
};
const uint32_t SPV_16_SCALAR[] = {
#include "dpw_mine_tm16_scalar.spv.inc"
};
const uint32_t SPV_32_DOT4[] = {
#include "dpw_mine_tm32_dot4.spv.inc"
};
const uint32_t SPV_32_SCALAR[] = {
#include "dpw_mine_tm32_scalar.spv.inc"
};
const uint32_t SPV_64_DOT4[] = {
#include "dpw_mine_tm64_dot4.spv.inc"
};
const uint32_t SPV_64_SCALAR[] = {
#include "dpw_mine_tm64_scalar.spv.inc"
};
const uint32_t SPV_128_DOT4[] = {
#include "dpw_mine_tm128_dot4.spv.inc"
};
const uint32_t SPV_128_SCALAR[] = {
#include "dpw_mine_tm128_scalar.spv.inc"
};
struct spv_ref {
    const uint32_t * code;
    size_t bytes;
};
constexpr int N_TM = 4;
constexpr int TM_ROWS[N_TM] = {16, 32, 64, 128};
const spv_ref SPV[N_TM][2] = {
    {{SPV_16_SCALAR, sizeof(SPV_16_SCALAR)}, {SPV_16_DOT4, sizeof(SPV_16_DOT4)}},
    {{SPV_32_SCALAR, sizeof(SPV_32_SCALAR)}, {SPV_32_DOT4, sizeof(SPV_32_DOT4)}},
    {{SPV_64_SCALAR, sizeof(SPV_64_SCALAR)}, {SPV_64_DOT4, sizeof(SPV_64_DOT4)}},
    {{SPV_128_SCALAR, sizeof(SPV_128_SCALAR)}, {SPV_128_DOT4, sizeof(SPV_128_DOT4)}},
};

constexpr uint32_t N_BIND = 8;
constexpr uint32_t PUSH_BYTES = 48;
constexpr uint32_t F_Q = 4, F_WONLY = 16;
constexpr int NH_KEY_WORDS = 64 + 4 * 3;

std::string vkerr(const char * what, VkResult r) { return std::string(what) + " failed (VkResult " + std::to_string((int) r) + ")"; }

struct buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void * map = nullptr;
};

} // namespace

struct gpu_ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties memp{};
    VkShaderModule shader[4] = {};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VkPipeline pipe[4] = {}; // per row-tile variant TM_ROWS[v]
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    // weight uploads
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    buf up;
    double ts_period_ns = 1.0;
    bool dot4 = false;
    struct slot {
        // device-local per-plane buffers: a1, pl, fr, mid, c, best; host-visible staging (up) and read-back (down)
        buf d_a1, d_pl, d_fr, d_mid, d_c, d_best, up, down;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkQueryPool qpool = VK_NULL_HANDLE;
        bool pending = false;
        int64_t mt = 0, nt = 0;
        size_t c_bytes = 0, c_off_best = 0;
        double t0 = 0;
    } sl[2];
    buf dummy;
    std::string desc;
};

struct gpu_weight {
    int64_t n = 0, k = 0;
    buf blocks, q;
    bool has_q = false;
    gpu_ctx * ctx = nullptr;
};

namespace {

int find_mem(const gpu_ctx * c, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < c->memp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (c->memp.memoryTypes[i].propertyFlags & want) == want) {
            return (int) i;
        }
    }
    return -1;
}

void buf_free(gpu_ctx * c, buf & b) {
    if (b.map) vkUnmapMemory(c->dev, b.mem);
    if (b.b) vkDestroyBuffer(c->dev, b.b, nullptr);
    if (b.mem) vkFreeMemory(c->dev, b.mem, nullptr);
    b = buf();
}

// (Re)allocate b with at least `size` bytes; host = host-visible coherent and mapped, else device-local.
bool buf_ensure(gpu_ctx * c, buf & b, VkDeviceSize size, bool host, std::string & err) {
    size = std::max<VkDeviceSize>((size + 15) / 16 * 16, 16);
    if (b.b && b.size >= size) return true;
    buf_free(c, b);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(c->dev, &bi, nullptr, &b.b);
    if (r != VK_SUCCESS) { err = vkerr("vkCreateBuffer", r); return false; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->dev, b.b, &mr);
    const VkMemoryPropertyFlags want = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    int mt = -1;
    if (host) mt = find_mem(c, mr.memoryTypeBits, want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0) mt = find_mem(c, mr.memoryTypeBits, want);
    if (mt < 0) { err = "no suitable memory type"; return false; }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = (uint32_t) mt;
    r = vkAllocateMemory(c->dev, &ai, nullptr, &b.mem);
    if (r != VK_SUCCESS) { err = vkerr("vkAllocateMemory", r); vkDestroyBuffer(c->dev, b.b, nullptr); b = buf(); return false; }
    vkBindBufferMemory(c->dev, b.b, b.mem, 0);
    b.size = size;
    if (host) {
        r = vkMapMemory(c->dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map);
        if (r != VK_SUCCESS) { err = vkerr("vkMapMemory", r); return false; }
    }
    return true;
}

bool submit(gpu_ctx * c, VkCommandBuffer cb, VkFence f, std::string & err) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vkResetFences(c->dev, 1, &f);
    VkResult r = vkQueueSubmit(c->queue, 1, &si, f);
    if (r != VK_SUCCESS) { err = vkerr("vkQueueSubmit", r); return false; }
    return true;
}

bool wait_fence(gpu_ctx * c, VkFence f, std::string & err) {
    VkResult r = vkWaitForFences(c->dev, 1, &f, VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) { err = vkerr("vkWaitForFences", r); return false; }
    return true;
}

bool submit_wait(gpu_ctx * c, std::string & err) { return submit(c, c->cb, c->fence, err) && wait_fence(c, c->fence, err); }

void begin_cb(VkCommandBuffer cb) {
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
}

void barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = sa;
    mb.dstAccessMask = da;
    vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// Copy host bytes into a device-local buffer through the staging buffer (one submission).
bool upload_now(gpu_ctx * c, buf & dst, const void * data, size_t len, std::string & err) {
    if (!buf_ensure(c, dst, len, false, err)) return false;
    const size_t chunk = 64u << 20;
    if (!buf_ensure(c, c->up, std::min(len, chunk), true, err)) return false;
    for (size_t off = 0; off < len; off += chunk) {
        const size_t n = std::min(chunk, len - off);
        memcpy(c->up.map, (const uint8_t *) data + off, n);
        begin_cb(c->cb);
        VkBufferCopy cp{0, off, (n + 3) / 4 * 4};
        cp.size = std::min<VkDeviceSize>(cp.size, c->up.size);
        vkCmdCopyBuffer(c->cb, c->up.b, dst.b, 1, &cp);
        vkEndCommandBuffer(c->cb);
        if (!submit_wait(c, err)) return false;
    }
    return true;
}

} // namespace

gpu_ctx * gpu_init(std::string & err) {
    gpu_ctx * c = new gpu_ctx();
    auto fail = [&](const std::string & e) -> gpu_ctx * {
        err = e;
        gpu_free(c);
        return nullptr;
    };
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "dark-pouw";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkResult r = vkCreateInstance(&ici, nullptr, &c->inst);
    if (r != VK_SUCCESS) return fail(vkerr("vkCreateInstance", r));
    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(c->inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd);
    vkEnumeratePhysicalDevices(c->inst, &nd, devs.data());
    // DPW_VK_DEVICE=i picks a device by index; otherwise the first discrete GPU, else the first device.
    int pick = -1;
    if (const char * v = getenv("DPW_VK_DEVICE")) pick = atoi(v);
    VkPhysicalDeviceProperties props{};
    for (uint32_t i = 0; i < nd && pick < 0; ++i) {
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pick = (int) i;
    }
    if (pick < 0) pick = 0;
    if (nd == 0 || pick >= (int) nd) return fail("no Vulkan device");
    c->phys = devs[(size_t) pick];
    vkGetPhysicalDeviceProperties(c->phys, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) return fail(std::string(props.deviceName) + ": Vulkan 1.3 required");
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->memp);
    c->ts_period_ns = props.limits.timestampPeriod;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    if (!f2.features.shaderInt64) return fail(std::string(props.deviceName) + ": shaderInt64 not supported");
    c->dot4 = f13.shaderIntegerDotProduct && getenv("DPW_VK_SCALAR") == nullptr;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qf.data());
    int qi = -1;
    for (uint32_t i = 0; i < nq; ++i) {
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0) { qi = (int) i; break; }
    }
    if (qi < 0) return fail("no compute queue with timestamps");
    c->qfam = (uint32_t) qi;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c->qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e13.shaderIntegerDotProduct = c->dot4 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    e2.pNext = &e13;
    e2.features.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    r = vkCreateDevice(c->phys, &dci, nullptr, &c->dev);
    if (r != VK_SUCCESS) return fail(vkerr("vkCreateDevice", r));
    vkGetDeviceQueue(c->dev, c->qfam, 0, &c->queue);


    VkDescriptorSetLayoutBinding lb[N_BIND];
    for (uint32_t i = 0; i < N_BIND; ++i) {
        lb[i] = VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = N_BIND;
    dli.pBindings = lb;
    vkCreateDescriptorSetLayout(c->dev, &dli, nullptr, &c->dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &c->dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    vkCreatePipelineLayout(c->dev, &pli, nullptr, &c->playout);
    for (int v = 0; v < N_TM; ++v) {
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = SPV[v][c->dot4].bytes;
        smi.pCode = SPV[v][c->dot4].code;
        r = vkCreateShaderModule(c->dev, &smi, nullptr, &c->shader[v]);
        if (r != VK_SUCCESS) return fail(vkerr("vkCreateShaderModule", r));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = c->shader[v];
        cpi.stage.pName = "main";
        cpi.layout = c->playout;
        r = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &c->pipe[v]);
        if (r != VK_SUCCESS) return fail(vkerr("vkCreateComputePipelines", r));
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * N_BIND};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 2;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    vkCreateDescriptorPool(c->dev, &dpi, nullptr, &c->dpool);
    for (auto & sl : c->sl) {
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = c->dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &c->dsl;
        r = vkAllocateDescriptorSets(c->dev, &dai, &sl.dset);
        if (r != VK_SUCCESS) return fail(vkerr("vkAllocateDescriptorSets", r));
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;
    vkCreateCommandPool(c->dev, &cpci, nullptr, &c->cpool);
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = c->cpool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    vkAllocateCommandBuffers(c->dev, &cbi, &c->cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(c->dev, &fci, nullptr, &c->fence);
    for (auto & sl : c->sl) {
        vkAllocateCommandBuffers(c->dev, &cbi, &sl.cb);
        vkCreateFence(c->dev, &fci, nullptr, &sl.fence);
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = 2;
        vkCreateQueryPool(c->dev, &qpi, nullptr, &sl.qpool);
    }
    if (!buf_ensure(c, c->dummy, 16, false, err)) return fail(err);

    c->desc = std::string(props.deviceName) + ", Vulkan " + std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." +
              std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_PATCH(props.apiVersion)) +
              ", dpw_mine 256 invocations/workgroup, row tiles 16/32/64/128, " + (c->dot4 ? "int8 dot4" : "scalar int8");
    return c;
}

void gpu_free(gpu_ctx * c) {
    if (!c) return;
    if (c->dev) {
        vkDeviceWaitIdle(c->dev);
        for (auto & sl : c->sl) {
            for (buf * b : {&sl.d_a1, &sl.d_pl, &sl.d_fr, &sl.d_mid, &sl.d_c, &sl.d_best, &sl.up, &sl.down}) buf_free(c, *b);
            if (sl.qpool) vkDestroyQueryPool(c->dev, sl.qpool, nullptr);
            if (sl.fence) vkDestroyFence(c->dev, sl.fence, nullptr);
        }
        for (buf * b : {&c->up, &c->dummy}) buf_free(c, *b);
        if (c->fence) vkDestroyFence(c->dev, c->fence, nullptr);
        if (c->cpool) vkDestroyCommandPool(c->dev, c->cpool, nullptr);
        if (c->dpool) vkDestroyDescriptorPool(c->dev, c->dpool, nullptr);
        for (int v = 0; v < N_TM; ++v) {
            if (c->pipe[v]) vkDestroyPipeline(c->dev, c->pipe[v], nullptr);
            if (c->shader[v]) vkDestroyShaderModule(c->dev, c->shader[v], nullptr);
        }
        if (c->playout) vkDestroyPipelineLayout(c->dev, c->playout, nullptr);
        if (c->dsl) vkDestroyDescriptorSetLayout(c->dev, c->dsl, nullptr);
        vkDestroyDevice(c->dev, nullptr);
    }
    if (c->inst) vkDestroyInstance(c->inst, nullptr);
    delete c;
}

std::string gpu_desc(const gpu_ctx * c) { return c ? c->desc : "none"; }

int gpu_row_multiple(const gpu_ctx *) { return SUB; }

gpu_weight * gpu_weight_upload(gpu_ctx * c, const tern_weight & w) {
    gpu_weight * gw = new gpu_weight();
    gw->ctx = c;
    gw->n = w.n;
    gw->k = w.k;
    const size_t nb = (size_t) w.n * (size_t) (w.k / R);
    std::string err;
    bool ok = upload_now(c, gw->blocks, w.blocks, nb * PTQ1_BLOCK_BYTES, err);
    gw->has_q = !w.q.empty();
    if (ok && gw->has_q) ok = upload_now(c, gw->q, w.q.data(), nb, err);
    if (!ok) {
        fprintf(stderr, "dark-pouw: Vulkan weight upload failed: %s\n", err.c_str());
        gpu_weight_free(gw);
        return nullptr;
    }
    return gw;
}

void gpu_weight_free(gpu_weight * gw) {
    if (!gw) return;
    if (gw->ctx) {
        buf_free(gw->ctx, gw->blocks);
        buf_free(gw->ctx, gw->q);
    }
    delete gw;
}

bool gpu_async(const gpu_ctx *) { return true; }

bool gpu_mine_plane_begin(gpu_ctx * c, int slot_idx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                          const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out, std::string & err) {
    if (slot_idx < 0 || slot_idx > 1 || c->sl[slot_idx].pending) {
        err = "slot busy or out of range";
        return false;
    }
    auto & S = c->sl[slot_idx];
    S.t0 = now_ms();
    if (m <= 0 || m % SUB || k % R || n % R || (gw && (gw->n != n || gw->k != k)) || n_out > m) {
        err = "bad shape";
        return false;
    }
    if (flags & GPU_NOWEIGHT) {
        err = "GPU_NOWEIGHT (stacked-H cheater) has no Vulkan kernel variant";
        return false;
    }
    if (!gw) {
        err = "no weight";
        return false;
    }
    const int64_t mt = row_tiles(m), nt = n / R, kt = k / R;
    if (mt > 65535 || nt > 65535 || kt > 65535) {
        err = "grid exceeds the 16-bit tile indices of the ticket";
        return false;
    }
    // A job of at most 64 rows is one short row tile: run the smallest variant that holds it.
    int var = N_TM - 1;
    if (mt == 1) {
        for (int v = 0; v < N_TM; ++v) {
            if (m <= TM_ROWS[v]) { var = v; break; }
        }
    }
    const size_t mk = (size_t) (m * k), rn = (size_t) R * (size_t) n;
    const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
    const size_t c_bytes = (size_t) n_out_buf * (size_t) n, best_bytes = (size_t) (mt * nt) * 24;
    std::vector<uint8_t> mid((size_t) 200 + 4 * NH_KEY_WORDS, 0);
    uint64_t ms[25];
    h.ticket_midstate(ms);
    memcpy(mid.data(), ms, sizeof(ms));
    auto al = [](size_t x) { return (x + 15) / 16 * 16; };
    // Staging layout: a1 | pl | fr | mid, each 16-byte aligned.
    const size_t o_a1 = 0, o_pl = al(mk), o_fr = o_pl + al(mk), o_mid = o_fr + al(rn), up_bytes = o_mid + al(mid.size());
    if (!buf_ensure(c, S.d_a1, mk, false, err) || !buf_ensure(c, S.d_pl, mk, false, err) || !buf_ensure(c, S.d_fr, rn, false, err) ||
        !buf_ensure(c, S.d_mid, mid.size(), false, err) || !buf_ensure(c, S.d_c, c_bytes, false, err) || !buf_ensure(c, S.d_best, best_bytes, false, err) ||
        !buf_ensure(c, S.up, up_bytes, true, err) || !buf_ensure(c, S.down, al(c_bytes) + best_bytes, true, err)) {
        return false;
    }
    uint8_t * up = (uint8_t *) S.up.map;
    const bool w_only = (flags & GPU_WONLY) != 0;
    memcpy(up + o_a1, a1, mk);
    if (!w_only) {
        memcpy(up + o_pl, pl, mk);
        memcpy(up + o_fr, fr, rn);
    }
    memcpy(up + o_mid, mid.data(), mid.size());

    const buf * bind[N_BIND] = {&S.d_a1, &S.d_pl, &gw->blocks, gw->has_q ? &gw->q : &c->dummy, &S.d_fr, &S.d_mid, &S.d_c, &S.d_best};
    VkDescriptorBufferInfo dbi[N_BIND];
    VkWriteDescriptorSet wr[N_BIND];
    for (uint32_t i = 0; i < N_BIND; ++i) {
        dbi[i] = VkDescriptorBufferInfo{bind[i]->b, 0, VK_WHOLE_SIZE};
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = S.dset;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, N_BIND, wr, 0, nullptr);
    const uint32_t push[12] = {(uint32_t) m, (uint32_t) k, (uint32_t) n, (uint32_t) n_out, PRIMES[t], (uint32_t) t,
                               (uint32_t) ((flags & (GPU_HASH | GPU_RUNSUM)) | (gw->has_q ? F_Q : 0) | ((flags & GPU_WONLY) ? F_WONLY : 0)),
                               (uint32_t) kt, (uint32_t) target, (uint32_t) (target >> 32), 0, 0};

    VkCommandBuffer cb = S.cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, S.qpool, 0, 2);
    VkBufferCopy cps[4] = {{o_a1, 0, (VkDeviceSize) al(mk)}, {o_pl, 0, (VkDeviceSize) al(mk)}, {o_fr, 0, (VkDeviceSize) al(rn)}, {o_mid, 0, (VkDeviceSize) al(mid.size())}};
    vkCmdCopyBuffer(cb, S.up.b, S.d_a1.b, 1, &cps[0]);
    if (!w_only) {
        vkCmdCopyBuffer(cb, S.up.b, S.d_pl.b, 1, &cps[1]);
        vkCmdCopyBuffer(cb, S.up.b, S.d_fr.b, 1, &cps[2]);
    }
    vkCmdCopyBuffer(cb, S.up.b, S.d_mid.b, 1, &cps[3]);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe[var]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout, 0, 1, &S.dset, 0, nullptr);
    vkCmdPushConstants(cb, c->playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, S.qpool, 0);
    vkCmdDispatch(cb, (uint32_t) nt, (uint32_t) mt, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, S.qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy dc{0, 0, std::min<VkDeviceSize>((VkDeviceSize) al(c_bytes), S.d_c.size)};
    vkCmdCopyBuffer(cb, S.d_c.b, S.down.b, 1, &dc);
    VkBufferCopy db{0, (VkDeviceSize) al(c_bytes), (VkDeviceSize) best_bytes};
    vkCmdCopyBuffer(cb, S.d_best.b, S.down.b, 1, &db);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);
    if (!submit(c, cb, S.fence, err)) return false;
    S.pending = true;
    S.mt = mt;
    S.nt = nt;
    S.c_bytes = c_bytes;
    S.c_off_best = al(c_bytes);
    return true;
}

bool gpu_mine_plane_end(gpu_ctx * c, int slot_idx, std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    if (slot_idx < 0 || slot_idx > 1 || !c->sl[slot_idx].pending) {
        err = "no plane in flight on this slot";
        return false;
    }
    auto & S = c->sl[slot_idx];
    S.pending = false;
    if (!wait_fence(c, S.fence, err)) return false;
    uint64_t tsv[2] = {0, 0};
    if (vkGetQueryPoolResults(c->dev, S.qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        run.gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
    }
    const uint8_t * down = (const uint8_t *) S.down.map;
    c_prime.assign(down, down + S.c_bytes);
    const uint32_t * gb = (const uint32_t *) (down + S.c_off_best);
    const int64_t mt = S.mt, nt = S.nt;
    st = mine_stats();
    if (per_tile) per_tile->assign((size_t) (mt * nt), mine_stats());
    for (int64_t q = 0; q < mt * nt; ++q) {
        const uint32_t * o = gb + 6 * q;
        mine_stats s;
        s.best = (uint64_t) o[0] | ((uint64_t) o[1] << 32);
        s.winners = o[2];
        s.subtiles = o[5];
        s.bi = (uint16_t) (q / nt);
        s.bj = (uint16_t) (q % nt);
        s.bl = (uint16_t) o[3];
        s.su = (uint8_t) (o[4] / 8);
        s.sv = (uint8_t) (o[4] % 8);
        st.merge(s);
        if (per_tile) (*per_tile)[(size_t) q] = s;
    }
    run.wall_ms = now_ms() - S.t0;
    return true;
}

bool gpu_mine_plane(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    return gpu_mine_plane_begin(c, 0, gw, m, k, n, t, h, a1, pl, fr, target, flags, n_out, err) && gpu_mine_plane_end(c, 0, c_prime, st, per_tile, run, err);
}

} // namespace dpw
