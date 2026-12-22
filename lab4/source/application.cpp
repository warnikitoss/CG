#include "application.hpp"

#include <imgui.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace application {

    namespace {

        constexpr uint32_t SHADOW_MAP_SIZE = 2048;
        constexpr VkFormat SHADOW_MAP_FORMAT = VK_FORMAT_D32_SFLOAT;

        struct Vertex {
            glm::vec3 pos;
            glm::vec3 normal;
            glm::vec2 uv;
        };

        struct UniformBufferObject {
            glm::mat4 view;
            glm::mat4 proj;
            glm::mat4 lightSpaceMatrix;
            glm::vec4 cameraPos;
            glm::vec4 lightDirection;
            glm::vec4 lightColor;
            glm::vec4 materialSpecular;
            glm::vec4 ambient;
        };

        struct Texture {
            VkImage image = VK_NULL_HANDLE;
            VmaAllocation alloc = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            std::string name;
        };

        VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        VkDescriptorSet floor_descriptor_set = VK_NULL_HANDLE;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipeline shadow_pipeline = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkSampler shadow_sampler = VK_NULL_HANDLE;

        VkBuffer vertex_buffer = VK_NULL_HANDLE;
        VmaAllocation vertex_buffer_alloc = VK_NULL_HANDLE;
        VkBuffer index_buffer = VK_NULL_HANDLE;
        VmaAllocation index_buffer_alloc = VK_NULL_HANDLE;
        uint32_t object_index_count = 0;
        uint32_t floor_index_count = 0;

        VkBuffer uniform_buffer = VK_NULL_HANDLE;
        VmaAllocation uniform_buffer_alloc = VK_NULL_HANDLE;
        void* uniform_buffer_mapped = nullptr;

        VkCommandPool one_time_pool = VK_NULL_HANDLE;

        Texture texture;
        Texture floor_texture;

        VkImage shadow_map_image = VK_NULL_HANDLE;
        VmaAllocation shadow_map_alloc = VK_NULL_HANDLE;
        VkImageView shadow_map_view = VK_NULL_HANDLE;

        glm::vec3 cam_position{ 0.0f, 0.0f, 6.0f };
        float cam_yaw = -90.0f;
        float cam_pitch = 0.0f;
        float cam_fov = 45.0f;

        glm::vec3 obj_position{ 0.0f };
        glm::vec3 obj_rotation{ 0.0f };
        glm::vec3 obj_scale{ 1.0f };

        bool animating = false;
        bool anim_rotate = true;
        float anim_speed = 1.0f;
        float anim_time = 0.0f;

        glm::vec3 light_direction{ -0.5f, -1.0f, -0.5f };
        glm::vec3 light_color{ 1.0f, 1.0f, 1.0f };
        float light_intensity = 1.0f;

        glm::vec3 mat_specular{ 1.0f, 1.0f, 1.0f };
        float mat_shininess = 16.0f;

        glm::vec3 ambient_color{ 0.15f, 0.15f, 0.18f };

        float shadow_ortho_size = 5.0f;
        float depth_bias_constant = 1.25f;
        float depth_bias_slope = 1.75f;

        bool show_demo = false;
        double last_time = 0.0;

        std::vector<char> readFile(const std::string& path) {
            std::ifstream f(path, std::ios::ate | std::ios::binary);
            if (!f.is_open()) return {};
            size_t size = (size_t)f.tellg();
            std::vector<char> buf(size);
            f.seekg(0);
            f.read(buf.data(), size);
            return buf;
        }

        VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
            VkShaderModuleCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            info.codeSize = code.size();
            info.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule mod = VK_NULL_HANDLE;
            vkCreateShaderModule(device, &info, nullptr, &mod);
            return mod;
        }

        bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
            VkBuffer& out_buffer, VmaAllocation& out_alloc,
            void** out_mapped) {
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = size;
            bi.usage = usage;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO;
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                VMA_ALLOCATION_CREATE_MAPPED_BIT;

            VmaAllocationInfo alloc_info{};
            if (vmaCreateBuffer(graphics::internal::context.allocator, &bi, &ai,
                &out_buffer, &out_alloc, &alloc_info) != VK_SUCCESS) {
                return false;
            }
            if (out_mapped) *out_mapped = alloc_info.pMappedData;
            return true;
        }

        VkCommandBuffer beginSingleTime() {
            auto& ctx = graphics::internal::context;
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = one_time_pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;

            VkCommandBuffer cmd = VK_NULL_HANDLE;
            vkAllocateCommandBuffers(ctx.device, &ai, &cmd);

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            return cmd;
        }

        void endSingleTime(VkCommandBuffer cmd) {
            auto& ctx = graphics::internal::context;
            vkEndCommandBuffer(cmd);

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkQueueSubmit(ctx.graphics_queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(ctx.graphics_queue);

            vkFreeCommandBuffers(ctx.device, one_time_pool, 1, &cmd);
        }

        bool createDeviceLocalBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
            const void* data,
            VkBuffer& out_buffer, VmaAllocation& out_alloc) {
            auto& ctx = graphics::internal::context;

            VkBuffer staging = VK_NULL_HANDLE;
            VmaAllocation staging_alloc = VK_NULL_HANDLE;
            void* mapped = nullptr;
            if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                staging, staging_alloc, &mapped)) {
                return false;
            }
            memcpy(mapped, data, size);

            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = size;
            bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

            if (vmaCreateBuffer(ctx.allocator, &bi, &ai, &out_buffer, &out_alloc, nullptr) != VK_SUCCESS) {
                vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);
                return false;
            }

            VkCommandBuffer cmd = beginSingleTime();
            VkBufferCopy region{ 0, 0, size };
            vkCmdCopyBuffer(cmd, staging, out_buffer, 1, &region);
            endSingleTime(cmd);

            vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);
            return true;
        }

        Texture createTextureFromPixels(int w, int h, const void* pixels, VkFormat format) {
            auto& ctx = graphics::internal::context;
            Texture tex;
            VkDeviceSize size = (VkDeviceSize)w * h * 4;

            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = format;
            ci.extent = { (uint32_t)w, (uint32_t)h, 1 };
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

            if (vmaCreateImage(ctx.allocator, &ci, &ai, &tex.image, &tex.alloc, nullptr) != VK_SUCCESS)
                return {};

            VkBuffer staging = VK_NULL_HANDLE;
            VmaAllocation staging_alloc = VK_NULL_HANDLE;
            void* mapped = nullptr;
            if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                staging, staging_alloc, &mapped)) {
                vmaDestroyImage(ctx.allocator, tex.image, tex.alloc);
                return {};
            }
            memcpy(mapped, pixels, size);

            VkCommandBuffer cmd = beginSingleTime();
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = tex.image;
            b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);

            VkBufferImageCopy region{};
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            region.imageExtent = { (uint32_t)w, (uint32_t)h, 1 };
            vkCmdCopyBufferToImage(cmd, staging, tex.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);

            endSingleTime(cmd);
            vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);

            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = tex.image;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = format;
            ivci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            vkCreateImageView(ctx.device, &ivci, nullptr, &tex.view);

            return tex;
        }

        Texture loadTexture(const std::string& path, const std::string& name) {
            int w = 0, h = 0, ch = 0;
            stbi_uc* data = stbi_load(path.c_str(), &w, &h, &ch, 4);
            if (!data) {
                std::cerr << "Failed to load texture: " << path << "\n";
                return {};
            }
            Texture t = createTextureFromPixels(w, h, data, VK_FORMAT_R8G8B8A8_UNORM);
            stbi_image_free(data);
            t.name = name;
            return t;
        }

        Texture createCheckerTexture(uint8_t r, uint8_t g, uint8_t b, const std::string& name) {
            const int S = 64;
            std::vector<uint8_t> data(S * S * 4);
            for (int y = 0; y < S; ++y) {
                for (int x = 0; x < S; ++x) {
                    bool light = (((x / 8) + (y / 8)) & 1) != 0;
                    size_t i = (size_t)(y * S + x) * 4;
                    data[i + 0] = light ? r : (uint8_t)(r / 3);
                    data[i + 1] = light ? g : (uint8_t)(g / 3);
                    data[i + 2] = light ? b : (uint8_t)(b / 3);
                    data[i + 3] = 255;
                }
            }
            Texture t = createTextureFromPixels(S, S, data.data(), VK_FORMAT_R8G8B8A8_UNORM);
            t.name = name;
            return t;
        }

        void buildParallelepiped(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
            const float hx = 1.0f, hy = 0.6f, hz = 0.4f;
            auto addFace = [&](glm::vec3 p0, glm::vec3 p1, glm::vec3 p2, glm::vec3 p3, glm::vec3 n) {
                uint16_t base = (uint16_t)vertices.size();
                vertices.push_back({ p0, n, {0.0f, 0.0f} });
                vertices.push_back({ p1, n, {1.0f, 0.0f} });
                vertices.push_back({ p2, n, {1.0f, 1.0f} });
                vertices.push_back({ p3, n, {0.0f, 1.0f} });
                indices.insert(indices.end(), {
                    base, (uint16_t)(base + 1), (uint16_t)(base + 2),
                    base, (uint16_t)(base + 2), (uint16_t)(base + 3)
                });
            };
            addFace({ hx,-hy,-hz }, { hx,-hy,hz }, { hx,hy,hz }, { hx,hy,-hz }, { 1,0,0 });
            addFace({ -hx,-hy,hz }, { -hx,-hy,-hz }, { -hx,hy,-hz }, { -hx,hy,hz }, { -1,0,0 });
            addFace({ -hx,hy,-hz }, { hx,hy,-hz }, { hx,hy,hz }, { -hx,hy,hz }, { 0,1,0 });
            addFace({ -hx,-hy,hz }, { hx,-hy,hz }, { hx,-hy,-hz }, { -hx,-hy,-hz }, { 0,-1,0 });
            addFace({ -hx,-hy,hz }, { hx,-hy,hz }, { hx,hy,hz }, { -hx,hy,hz }, { 0,0,1 });
            addFace({ hx,-hy,-hz }, { -hx,-hy,-hz }, { -hx,hy,-hz }, { hx,hy,-hz }, { 0,0,-1 });
        }

        void buildFloor(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
            const float s = 8.0f;
            uint16_t base = (uint16_t)vertices.size();
            vertices.push_back({ {-s, 0, -s}, {0,1,0}, {0,0} });
            vertices.push_back({ { s, 0, -s}, {0,1,0}, {4,0} });
            vertices.push_back({ { s, 0,  s}, {0,1,0}, {4,4} });
            vertices.push_back({ {-s, 0,  s}, {0,1,0}, {0,4} });
            indices.insert(indices.end(), {
                base, (uint16_t)(base + 1), (uint16_t)(base + 2),
                base, (uint16_t)(base + 2), (uint16_t)(base + 3)
            });
        }

        glm::mat4 getObjectModel() {
            glm::mat4 m(1.0f);
            m = glm::translate(m, obj_position);
            m = glm::rotate(m, glm::radians(obj_rotation.x), glm::vec3(1, 0, 0));
            m = glm::rotate(m, glm::radians(obj_rotation.y), glm::vec3(0, 1, 0));
            m = glm::rotate(m, glm::radians(obj_rotation.z), glm::vec3(0, 0, 1));
            m = glm::scale(m, obj_scale);
            return m;
        }

        glm::mat4 getFloorModel() {
            return glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.6f, 0.0f));
        }

    }

    bool initialize() {
        auto& ctx = graphics::internal::context;
        VkDevice device = ctx.device;

        VkCommandPoolCreateInfo one_time_ci{};
        one_time_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        one_time_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        one_time_ci.queueFamilyIndex = ctx.graphics_queue_index;
        if (vkCreateCommandPool(device, &one_time_ci, nullptr, &one_time_pool) != VK_SUCCESS) {
            std::cerr << "Failed to create one-time command pool\n";
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[3]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo dsl{};
        dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl.bindingCount = 3;
        dsl.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device, &dsl, nullptr, &descriptor_set_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor set layout\n";
            return false;
        }

        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        push_range.offset = 0;
        push_range.size = sizeof(glm::mat4);

        VkPipelineLayoutCreateInfo pl{};
        pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &descriptor_set_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &push_range;
        if (vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create pipeline layout\n";
            return false;
        }

        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[3]{};
        attrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos) };
        attrs[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal) };
        attrs[2] = { 2, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(Vertex, uv) };

        VkPipelineVertexInputStateCreateInfo vertex_input{};
        vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertex_input.vertexBindingDescriptionCount = 1;
        vertex_input.pVertexBindingDescriptions = &binding;
        vertex_input.vertexAttributeDescriptionCount = 3;
        vertex_input.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        {
            auto vert_code = readFile("shaders/shader.vert.spv");
            auto frag_code = readFile("shaders/shader.frag.spv");
            if (vert_code.empty() || frag_code.empty()) {
                std::cerr << "Failed to read main shader SPIR-V files\n";
                return false;
            }
            VkShaderModule vert_mod = createShaderModule(device, vert_code);
            VkShaderModule frag_mod = createShaderModule(device, frag_code);

            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vert_mod;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = frag_mod;
            stages[1].pName = "main";

            VkPipelineRasterizationStateCreateInfo raster{};
            raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode = VK_CULL_MODE_NONE;
            raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth = 1.0f;

            VkPipelineDepthStencilStateCreateInfo ds{};
            ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            ds.depthTestEnable = VK_TRUE;
            ds.depthWriteEnable = VK_TRUE;
            ds.depthCompareOp = VK_COMPARE_OP_LESS;

            VkPipelineColorBlendAttachmentState cba{};
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            cba.blendEnable = VK_FALSE;

            VkPipelineColorBlendStateCreateInfo cb{};
            cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cb.attachmentCount = 1;
            cb.pAttachments = &cba;

            VkDynamicState dyn_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
            VkPipelineDynamicStateCreateInfo dyn{};
            dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dyn.dynamicStateCount = 2;
            dyn.pDynamicStates = dyn_states;

            VkGraphicsPipelineCreateInfo gp{};
            gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &vertex_input;
            gp.pInputAssemblyState = &ia;
            gp.pViewportState = &vp;
            gp.pRasterizationState = &raster;
            gp.pMultisampleState = &ms;
            gp.pDepthStencilState = &ds;
            gp.pColorBlendState = &cb;
            gp.pDynamicState = &dyn;
            gp.layout = pipeline_layout;
            gp.renderPass = ctx.render_pass;
            gp.subpass = 0;

            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipeline) != VK_SUCCESS) {
                std::cerr << "Failed to create main graphics pipeline\n";
                return false;
            }

            vkDestroyShaderModule(device, vert_mod, nullptr);
            vkDestroyShaderModule(device, frag_mod, nullptr);
        }

        {
            auto vert_code = readFile("shaders/shadow.vert.spv");
            auto frag_code = readFile("shaders/shadow.frag.spv");
            if (vert_code.empty() || frag_code.empty()) {
                std::cerr << "Failed to read shadow shader SPIR-V files\n";
                return false;
            }
            VkShaderModule vert_mod = createShaderModule(device, vert_code);
            VkShaderModule frag_mod = createShaderModule(device, frag_code);

            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vert_mod;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = frag_mod;
            stages[1].pName = "main";

            VkPipelineRasterizationStateCreateInfo raster{};
            raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode = VK_CULL_MODE_NONE;
            raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth = 1.0f;
            raster.depthBiasEnable = VK_TRUE;

            VkPipelineDepthStencilStateCreateInfo ds{};
            ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            ds.depthTestEnable = VK_TRUE;
            ds.depthWriteEnable = VK_TRUE;
            ds.depthCompareOp = VK_COMPARE_OP_LESS;

            VkPipelineColorBlendStateCreateInfo cb{};
            cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cb.attachmentCount = 0;
            cb.pAttachments = nullptr;

            VkDynamicState dyn_states[] = {
                VK_DYNAMIC_STATE_VIEWPORT,
                VK_DYNAMIC_STATE_SCISSOR,
                VK_DYNAMIC_STATE_DEPTH_BIAS,
            };
            VkPipelineDynamicStateCreateInfo dyn{};
            dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dyn.dynamicStateCount = 3;
            dyn.pDynamicStates = dyn_states;

            VkPipelineRenderingCreateInfo rendering_info{};
            rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rendering_info.colorAttachmentCount = 0;
            rendering_info.depthAttachmentFormat = SHADOW_MAP_FORMAT;

            VkGraphicsPipelineCreateInfo gp{};
            gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.pNext = &rendering_info;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &vertex_input;
            gp.pInputAssemblyState = &ia;
            gp.pViewportState = &vp;
            gp.pRasterizationState = &raster;
            gp.pMultisampleState = &ms;
            gp.pDepthStencilState = &ds;
            gp.pColorBlendState = &cb;
            gp.pDynamicState = &dyn;
            gp.layout = pipeline_layout;
            gp.renderPass = VK_NULL_HANDLE;
            gp.subpass = 0;

            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &shadow_pipeline) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow graphics pipeline\n";
                return false;
            }

            vkDestroyShaderModule(device, vert_mod, nullptr);
            vkDestroyShaderModule(device, frag_mod, nullptr);
        }

        {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = VK_FILTER_LINEAR;
            si.minFilter = VK_FILTER_LINEAR;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            si.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            si.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            si.minLod = 0.0f;
            si.maxLod = 0.0f;
            if (vkCreateSampler(device, &si, nullptr, &sampler) != VK_SUCCESS) {
                std::cerr << "Failed to create albedo sampler\n";
                return false;
            }

            VkSamplerCreateInfo ssi{};
            ssi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            ssi.magFilter = VK_FILTER_LINEAR;
            ssi.minFilter = VK_FILTER_LINEAR;
            ssi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            ssi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            ssi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            ssi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            ssi.compareEnable = VK_TRUE;
            ssi.compareOp = VK_COMPARE_OP_LESS;
            ssi.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
            if (vkCreateSampler(device, &ssi, nullptr, &shadow_sampler) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow sampler\n";
                return false;
            }
        }

        {
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = SHADOW_MAP_FORMAT;
            ci.extent = { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1 };
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            if (vmaCreateImage(ctx.allocator, &ci, &ai, &shadow_map_image, &shadow_map_alloc, nullptr) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow map image\n";
                return false;
            }

            VkImageViewCreateInfo shadow_view_ci{};
            shadow_view_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            shadow_view_ci.image = shadow_map_image;
            shadow_view_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            shadow_view_ci.format = SHADOW_MAP_FORMAT;
            shadow_view_ci.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            if (vkCreateImageView(device, &shadow_view_ci, nullptr, &shadow_map_view) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow map view\n";
                return false;
            }

            VkCommandBuffer cmd = beginSingleTime();
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = shadow_map_image;
            b.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);
            endSingleTime(cmd);
        }

        {
            std::vector<Vertex> vertices;
            std::vector<uint16_t> indices;
            buildParallelepiped(vertices, indices);
            object_index_count = (uint32_t)indices.size();
            buildFloor(vertices, indices);
            floor_index_count = (uint32_t)indices.size() - object_index_count;

            if (!createDeviceLocalBuffer(sizeof(Vertex) * vertices.size(),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                vertices.data(), vertex_buffer, vertex_buffer_alloc)) {
                std::cerr << "Failed to create vertex buffer\n";
                return false;
            }
            if (!createDeviceLocalBuffer(sizeof(uint16_t) * indices.size(),
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                indices.data(), index_buffer, index_buffer_alloc)) {
                std::cerr << "Failed to create index buffer\n";
                return false;
            }
        }

        if (!createHostBuffer(sizeof(UniformBufferObject),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            uniform_buffer, uniform_buffer_alloc, &uniform_buffer_mapped)) {
            std::cerr << "Failed to create uniform buffer\n";
            return false;
        }

        texture = loadTexture("textures/my.png", "My Texture");
        if (texture.image == VK_NULL_HANDLE) {
            std::cerr << "Using generated checker texture for object\n";
            texture = createCheckerTexture(200, 200, 200, "Object Checker");
        }

        floor_texture = createCheckerTexture(150, 110, 70, "Floor Checker");
        if (floor_texture.image == VK_NULL_HANDLE) {
            std::cerr << "Failed to create floor texture\n";
            return false;
        }

        VkDescriptorPoolSize pool_sizes[2]{};
        pool_sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        pool_sizes[0].descriptorCount = 2;
        pool_sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        pool_sizes[1].descriptorCount = 4;

        VkDescriptorPoolCreateInfo dp{};
        dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets = 2;
        dp.poolSizeCount = 2;
        dp.pPoolSizes = pool_sizes;
        if (vkCreateDescriptorPool(device, &dp, nullptr, &descriptor_pool) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor pool\n";
            return false;
        }

        VkDescriptorSet sets[2]{};
        VkDescriptorSetLayout set_layouts[2] = { descriptor_set_layout, descriptor_set_layout };

        VkDescriptorSetAllocateInfo ds_alloc{};
        ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_alloc.descriptorPool = descriptor_pool;
        ds_alloc.descriptorSetCount = 2;
        ds_alloc.pSetLayouts = set_layouts;
        if (vkAllocateDescriptorSets(device, &ds_alloc, sets) != VK_SUCCESS) {
            std::cerr << "Failed to allocate descriptor sets\n";
            return false;
        }
        descriptor_set = sets[0];
        floor_descriptor_set = sets[1];

        VkDescriptorBufferInfo bi{};
        bi.buffer = uniform_buffer;
        bi.offset = 0;
        bi.range = sizeof(UniformBufferObject);

        VkDescriptorImageInfo obj_albedo{};
        obj_albedo.sampler = sampler;
        obj_albedo.imageView = texture.view;
        obj_albedo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkDescriptorImageInfo floor_albedo{};
        floor_albedo.sampler = sampler;
        floor_albedo.imageView = floor_texture.view;
        floor_albedo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkDescriptorImageInfo shadow_info{};
        shadow_info.sampler = shadow_sampler;
        shadow_info.imageView = shadow_map_view;
        shadow_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet w[6]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = descriptor_set; w[0].dstBinding = 0; w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[0].pBufferInfo = &bi;

        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = descriptor_set; w[1].dstBinding = 1; w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[1].pImageInfo = &obj_albedo;

        w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[2].dstSet = descriptor_set; w[2].dstBinding = 2; w[2].descriptorCount = 1;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[2].pImageInfo = &shadow_info;

        w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[3].dstSet = floor_descriptor_set; w[3].dstBinding = 0; w[3].descriptorCount = 1;
        w[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[3].pBufferInfo = &bi;

        w[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[4].dstSet = floor_descriptor_set; w[4].dstBinding = 1; w[4].descriptorCount = 1;
        w[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[4].pImageInfo = &floor_albedo;

        w[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[5].dstSet = floor_descriptor_set; w[5].dstBinding = 2; w[5].descriptorCount = 1;
        w[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[5].pImageInfo = &shadow_info;

        vkUpdateDescriptorSets(device, 6, w, 0, nullptr);

        return true;
    }

    void shutdown() {
        auto& ctx = graphics::internal::context;
        VkDevice device = ctx.device;
        vkQueueWaitIdle(ctx.graphics_queue);

        if (shadow_map_view != VK_NULL_HANDLE) vkDestroyImageView(device, shadow_map_view, nullptr);
        if (shadow_map_image != VK_NULL_HANDLE) vmaDestroyImage(ctx.allocator, shadow_map_image, shadow_map_alloc);
        if (shadow_sampler != VK_NULL_HANDLE) vkDestroySampler(device, shadow_sampler, nullptr);
        if (shadow_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, shadow_pipeline, nullptr);

        if (floor_texture.view != VK_NULL_HANDLE) vkDestroyImageView(device, floor_texture.view, nullptr);
        if (floor_texture.image != VK_NULL_HANDLE) vmaDestroyImage(ctx.allocator, floor_texture.image, floor_texture.alloc);

        if (texture.view != VK_NULL_HANDLE) vkDestroyImageView(device, texture.view, nullptr);
        if (texture.image != VK_NULL_HANDLE) vmaDestroyImage(ctx.allocator, texture.image, texture.alloc);

        if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
        if (uniform_buffer != VK_NULL_HANDLE) vmaDestroyBuffer(ctx.allocator, uniform_buffer, uniform_buffer_alloc);
        if (index_buffer != VK_NULL_HANDLE) vmaDestroyBuffer(ctx.allocator, index_buffer, index_buffer_alloc);
        if (vertex_buffer != VK_NULL_HANDLE) vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_buffer_alloc);
        if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
        if (pipeline_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        if (descriptor_set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, descriptor_set_layout, nullptr);
        if (one_time_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, one_time_pool, nullptr);
    }

    void update(double time) {
        auto& ctx = graphics::internal::context;

        double dt = time - last_time;
        last_time = time;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;

        if (show_demo) ImGui::ShowDemoWindow(&show_demo);

        ImGui::Begin("Lab 4 - Shadow Mapping");

        ImGui::SeparatorText("Camera");
        ImGui::DragFloat3("Camera position", &cam_position.x, 0.1f);
        ImGui::SliderFloat("Camera yaw", &cam_yaw, -180.0f, 180.0f, "%.1f deg");
        ImGui::SliderFloat("Camera pitch", &cam_pitch, -89.0f, 89.0f, "%.1f deg");
        ImGui::SliderFloat("Camera FOV", &cam_fov, 20.0f, 120.0f, "%.1f deg");

        ImGui::SeparatorText("Object");
        ImGui::DragFloat3("Position", &obj_position.x, 0.05f);
        ImGui::DragFloat3("Rotation (deg)", &obj_rotation.x, 1.0f);
        ImGui::DragFloat3("Scale", &obj_scale.x, 0.05f, 0.01f, 10.0f);
        ImGui::Checkbox("Animate", &animating);
        if (animating) {
            ImGui::Checkbox("Auto-rotate", &anim_rotate);
            ImGui::SliderFloat("Anim speed", &anim_speed, 0.0f, 5.0f);
        }

        ImGui::SeparatorText("Material");
        ImGui::Text("Albedo texture: %s", texture.name.c_str());
        ImGui::ColorEdit3("Specular color", &mat_specular.x);
        ImGui::SliderFloat("Shininess", &mat_shininess, 1.0f, 256.0f);

        ImGui::SeparatorText("Directional Light");
        ImGui::DragFloat3("Light direction", &light_direction.x, 0.05f, -1.0f, 1.0f);
        ImGui::ColorEdit3("Light color", &light_color.x);
        ImGui::SliderFloat("Light intensity", &light_intensity, 0.0f, 5.0f);

        ImGui::SeparatorText("Shadow");
        ImGui::SliderFloat("Ortho area (half-size)", &shadow_ortho_size, 1.0f, 20.0f);
        ImGui::SliderFloat("Depth bias constant", &depth_bias_constant, 0.0f, 10.0f);
        ImGui::SliderFloat("Depth bias slope", &depth_bias_slope, 0.0f, 10.0f);

        ImGui::SeparatorText("Ambient");
        ImGui::ColorEdit3("Ambient color", &ambient_color.x);

        ImGui::Separator();
        ImGui::Checkbox("Show ImGui demo", &show_demo);
        ImGui::End();

        if (animating) {
            anim_time += (float)dt * anim_speed;
            obj_position.x = 0.0f;
            obj_position.z = 0.0f;
            if (anim_rotate) obj_rotation.y = glm::degrees(anim_time);
        }

        glm::vec3 forward;
        forward.x = std::cos(glm::radians(cam_yaw)) * std::cos(glm::radians(cam_pitch));
        forward.y = std::sin(glm::radians(cam_pitch));
        forward.z = std::sin(glm::radians(cam_yaw)) * std::cos(glm::radians(cam_pitch));
        forward = glm::normalize(forward);
        glm::vec3 target = cam_position + forward;

        glm::mat4 view = glm::lookAt(cam_position, target, glm::vec3(0, 1, 0));
        float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;
        if (aspect <= 0.0f) aspect = 1.0f;
        glm::mat4 proj = glm::perspectiveZO(glm::radians(cam_fov), aspect, 0.1f, 100.0f);
        proj[1][1] *= -1.0f;

        glm::vec3 dir = light_direction;
        if (glm::length(dir) < 1e-4f) dir = glm::vec3(0.0f, -1.0f, 0.0f);
        dir = glm::normalize(dir);

        glm::vec3 light_pos = -dir * 10.0f;
        glm::mat4 light_view = glm::lookAt(light_pos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 light_proj = glm::orthoZO(
            -shadow_ortho_size, shadow_ortho_size,
            -shadow_ortho_size, shadow_ortho_size,
            0.1f, 30.0f);
        light_proj[1][1] *= -1.0f;
        glm::mat4 light_space = light_proj * light_view;

        UniformBufferObject ubo{};
        ubo.view = view;
        ubo.proj = proj;
        ubo.lightSpaceMatrix = light_space;
        ubo.cameraPos = glm::vec4(cam_position, 1.0f);
        ubo.lightDirection = glm::vec4(dir, 0.0f);
        ubo.lightColor = glm::vec4(light_color * light_intensity, 1.0f);
        ubo.materialSpecular = glm::vec4(mat_specular, mat_shininess);
        ubo.ambient = glm::vec4(ambient_color, 1.0f);

        memcpy(uniform_buffer_mapped, &ubo, sizeof(ubo));
    }

    void render(const graphics::internal::FrameData& fd) {
        auto& ctx = graphics::internal::context;
        VkCommandBuffer cmd = fd.command_buffer;

        glm::mat4 obj_model = getObjectModel();
        glm::mat4 floor_model = getFloorModel();

        vkResetCommandBuffer(cmd, 0);

        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &begin);

        {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = shadow_map_image;
            b.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);
        }

        {
            VkRenderingAttachmentInfo depth_att{};
            depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView = shadow_map_view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth_att.clearValue.depthStencil = { 1.0f, 0 };

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = { {0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE} };
            ri.layerCount = 1;
            ri.colorAttachmentCount = 0;
            ri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &ri);

            VkViewport vp{ 0, 0, (float)SHADOW_MAP_SIZE, (float)SHADOW_MAP_SIZE, 0.0f, 1.0f };
            vkCmdSetViewport(cmd, 0, 1, &vp);
            VkRect2D sc{ {0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE} };
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdSetDepthBias(cmd, depth_bias_constant, 0.0f, depth_bias_slope);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

            VkDeviceSize offsets[] = { 0 };
            vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, offsets);
            vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT16);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
            vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                0, sizeof(glm::mat4), &obj_model);
            vkCmdDrawIndexed(cmd, object_index_count, 1, 0, 0, 0);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipeline_layout, 0, 1, &floor_descriptor_set, 0, nullptr);
            vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                0, sizeof(glm::mat4), &floor_model);
            vkCmdDrawIndexed(cmd, floor_index_count, 1, object_index_count, 0, 0);

            vkCmdEndRendering(cmd);
        }

        {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = shadow_map_image;
            b.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);
        }


        VkClearValue clear_values[2]{};
        clear_values[0].color = { {0.05f, 0.05f, 0.08f, 1.0f} };
        clear_values[1].depthStencil = { 1.0f, 0 };

        VkRenderPassBeginInfo rp{};
        rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp.renderPass = ctx.render_pass;
        rp.framebuffer = fd.framebuffer;
        rp.renderArea.offset = { 0, 0 };
        rp.renderArea.extent = ctx.swapchain_extent;
        rp.clearValueCount = 2;
        rp.pClearValues = clear_values;

        vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{};
        viewport.width = (float)ctx.swapchain_extent.width;
        viewport.height = (float)ctx.swapchain_extent.height;
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.extent = ctx.swapchain_extent;
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, offsets);
        vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT16);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
            0, sizeof(glm::mat4), &obj_model);
        vkCmdDrawIndexed(cmd, object_index_count, 1, 0, 0, 0);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 0, 1, &floor_descriptor_set, 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
            0, sizeof(glm::mat4), &floor_model);
        vkCmdDrawIndexed(cmd, floor_index_count, 1, object_index_count, 0, 0);

        vkCmdEndRenderPass(cmd);
        vkEndCommandBuffer(cmd);
    }

}