#pragma once
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>

#define VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); exit(1); } } while (0)

struct GpuBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    float* mapped = nullptr;
};

struct Pipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    int setIdx = 0;
    uint32_t nBindings = 0;
    uint32_t pcSize = 0;
};

class VkCtx {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};

    void init() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_1;
        ai.pApplicationName = "GrA-Vulkan";
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

        uint32_t n = 0;
        vkEnumeratePhysicalDevices(instance, &n, nullptr);
        if (n == 0) throw std::runtime_error("no Vulkan physical device");
        std::vector<VkPhysicalDevice> pds(n);
        vkEnumeratePhysicalDevices(instance, &n, pds.data());
        phys = pds[0];
        for (auto pd : pds) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pd, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = pd; break; }
        }
        VkPhysicalDeviceProperties prop;
        vkGetPhysicalDeviceProperties(phys, &prop);
        printf("[vk] device: %s (api %u.%u.%u)\n", prop.deviceName,
               VK_VERSION_MAJOR(prop.apiVersion), VK_VERSION_MINOR(prop.apiVersion),
               VK_VERSION_PATCH(prop.apiVersion));
        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qps.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < qn; i++) {
            if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        }
        if (qfam == UINT32_MAX) throw std::runtime_error("no compute queue");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 512;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));
    }

    uint32_t findMemType(uint32_t typeBits, VkMemoryPropertyFlags props) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
            if ((typeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & props) == props) return i;
        }
        throw std::runtime_error("no suitable memory type");
    }

    GpuBuffer createBuffer(VkDeviceSize bytes) {
        GpuBuffer b;
        b.size = bytes < 4 ? 4 : bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = b.size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &b.buf));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(device, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = findMemType(mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        VK_CHECK(vkMapMemory(device, b.mem, 0, b.size, 0, (void**)&b.mapped));
        return b;
    }

    void destroyBuffer(GpuBuffer& b) {
        if (b.mem) { vkUnmapMemory(device, b.mem); vkFreeMemory(device, b.mem, nullptr); }
        if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
        b = GpuBuffer{};
    }

    void upload(GpuBuffer& b, const void* data, VkDeviceSize bytes) {
        if (bytes > b.size) throw std::runtime_error("upload exceeds buffer");
        memcpy(b.mapped, data, (size_t)bytes);
    }

    void download(GpuBuffer& b, void* dst, VkDeviceSize bytes) {
        if (bytes > b.size) throw std::runtime_error("download exceeds buffer");
        memcpy(dst, b.mapped, (size_t)bytes);
    }

    std::vector<uint32_t> loadSpirv(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open shader: " + path);
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint32_t> code(sz / 4);
        f.read((char*)code.data(), (std::streamsize)sz);
        return code;
    }

    Pipeline createPipeline(const std::string& spvPath, uint32_t nBindings, uint32_t pcSize) {
        Pipeline p;
        p.nBindings = nBindings;
        p.pcSize = pcSize;
        std::vector<VkDescriptorSetLayoutBinding> binds(nBindings);
        for (uint32_t i = 0; i < nBindings; i++) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = nBindings;
        dci.pBindings = binds.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pcSize ? 1 : 0;
        plci.pPushConstantRanges = pcSize ? &pcr : nullptr;
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &p.layout));

        auto code = loadSpirv(spvPath);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule mod;
        VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &mod));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = p.layout;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe));
        vkDestroyShaderModule(device, mod, nullptr);

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descPool;
        const uint32_t kSets = 16;
        dsai.descriptorSetCount = kSets;
        std::vector<VkDescriptorSetLayout> layouts(kSets, p.dsl);
        dsai.pSetLayouts = layouts.data();
        p.sets.resize(kSets);
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, p.sets.data()));
        p.setIdx = 0;
        return p;
    }

    VkCommandBuffer curCmd = VK_NULL_HANDLE;
    bool recording = false;
    bool debugSync = false;
    std::vector<Pipeline*> allPipes;

    void registerPipeline(Pipeline* p) { allPipes.push_back(p); }

    void beginFrame() {
        if (recording) return;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &curCmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(curCmd, &bi));
        recording = true;
    }

    void record(Pipeline& p, const std::vector<GpuBuffer*>& bufs, const void* pc,
                uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        beginFrame();
        VkDescriptorSet set = p.sets[p.setIdx % p.sets.size()];
        p.setIdx++;
        std::vector<VkDescriptorBufferInfo> infos(p.nBindings);
        std::vector<VkWriteDescriptorSet> writes(p.nBindings);
        for (uint32_t i = 0; i < p.nBindings; i++) {
            infos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, p.nBindings, writes.data(), 0, nullptr);
        vkCmdBindPipeline(curCmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(curCmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
        if (p.pcSize) vkCmdPushConstants(curCmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.pcSize, pc);
        vkCmdDispatch(curCmd, gx, gy, gz);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(curCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
        if (debugSync) flush();
    }

    void flush() {
        if (!recording) return;
        VK_CHECK(vkEndCommandBuffer(curCmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &curCmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(device, cmdPool, 1, &curCmd);
        curCmd = VK_NULL_HANDLE;
        recording = false;
        for (auto* p : allPipes) p->setIdx = 0;
    }

    void dispatch(Pipeline& p, const std::vector<GpuBuffer*>& bufs, const void* pc,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        record(p, bufs, pc, gx, gy, gz);
        flush();
    }
};
