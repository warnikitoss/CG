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

namespace application {

    namespace {

        // Вершина: позиция и нормаль (в локальной системе модели).
        struct Vertex {
            glm::vec3 pos;
            glm::vec3 normal;
        };

        // Всё, что уходит в шейдер каждый кадр. Раскладка должна совпадать с GLSL std140.
        struct UniformBufferObject {
            glm::mat4 model;
            glm::mat4 view;
            glm::mat4 proj;
            glm::vec4 cameraPos;         // xyz = позиция камеры в мире
            glm::vec4 lightDirection;    // xyz = направление света (куда светит)
            glm::vec4 lightColor;        // rgb = цвет * интенсивность
            glm::vec4 materialAlbedo;    // rgb = albedo, a = shininess
            glm::vec4 materialSpecular;  // rgb = цвет блика
            glm::vec4 ambient;           // rgb = цвет ambient
        };

        VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;

        VkBuffer vertex_buffer = VK_NULL_HANDLE;
        VmaAllocation vertex_buffer_alloc = VK_NULL_HANDLE;
        uint32_t index_count = 0;

        VkBuffer index_buffer = VK_NULL_HANDLE;
        VmaAllocation index_buffer_alloc = VK_NULL_HANDLE;

        VkBuffer uniform_buffer = VK_NULL_HANDLE;
        VmaAllocation uniform_buffer_alloc = VK_NULL_HANDLE;
        void* uniform_buffer_mapped = nullptr;

        // --- Состояние камеры ---
        glm::vec3 cam_position{ 0.0f, 0.0f, 6.0f };
        float cam_yaw = -90.0f;     // градусы, -90 = смотрим вдоль -Z
        float cam_pitch = 0.0f;     // градусы, 0 = горизонтально
        float cam_fov = 45.0f;      // градусы, вертикальный угол обзора

        // --- Состояние объекта ---
        glm::vec3 obj_position{ 0.0f };
        glm::vec3 obj_rotation{ 0.0f };
        glm::vec3 obj_scale{ 1.0f };

        bool animating = false;     // по умолчанию статично — легче демонстрировать свет
        bool anim_rotate = true;
        float anim_speed = 1.0f;
        float anim_time = 0.0f;

        // --- Направленный свет ---
        glm::vec3 light_direction{ -0.5f, -1.0f, -0.5f };  // куда светит
        glm::vec3 light_color{ 1.0f, 1.0f, 1.0f };
        float light_intensity = 1.0f;

        // --- Материал ---
        glm::vec3 mat_albedo{ 0.8f, 0.6f, 0.4f };
        glm::vec3 mat_specular{ 1.0f, 1.0f, 1.0f };
        float mat_shininess = 32.0f;

        // --- Ambient ---
        glm::vec3 ambient_color{ 0.15f, 0.15f, 0.18f };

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

        bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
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

        // Параллелепипед из 24 вершин (4 на грань) — чтобы у каждой грани была СВОЯ нормаль.
        // Если бы было 8 вершин, пришлось бы усреднять три нормали в углу,
        // и грани выглядели бы скруглёнными. Для параллелепипеда нужна плоская заливка.
        void buildParallelepiped(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
            const float hx = 1.0f, hy = 0.6f, hz = 0.4f;

            auto addFace = [&](glm::vec3 p0, glm::vec3 p1, glm::vec3 p2, glm::vec3 p3, glm::vec3 n) {
                uint16_t base = (uint16_t)vertices.size();
                vertices.push_back({ p0, n });
                vertices.push_back({ p1, n });
                vertices.push_back({ p2, n });
                vertices.push_back({ p3, n });
                indices.insert(indices.end(), {
                    base, (uint16_t)(base + 1), (uint16_t)(base + 2),
                    base, (uint16_t)(base + 2), (uint16_t)(base + 3)
                });
            };

            // +X (правая грань, нормаль (1,0,0))
            addFace({hx,-hy,-hz}, {hx,-hy,hz}, {hx,hy,hz}, {hx,hy,-hz}, {1,0,0});
            // -X (левая, (-1,0,0))
            addFace({-hx,-hy,hz}, {-hx,-hy,-hz}, {-hx,hy,-hz}, {-hx,hy,hz}, {-1,0,0});
            // +Y (верхняя, (0,1,0))
            addFace({-hx,hy,-hz}, {hx,hy,-hz}, {hx,hy,hz}, {-hx,hy,hz}, {0,1,0});
            // -Y (нижняя, (0,-1,0))
            addFace({-hx,-hy,hz}, {hx,-hy,hz}, {hx,-hy,-hz}, {-hx,-hy,-hz}, {0,-1,0});
            // +Z (передняя, (0,0,1))
            addFace({-hx,-hy,hz}, {hx,-hy,hz}, {hx,hy,hz}, {-hx,hy,hz}, {0,0,1});
            // -Z (задняя, (0,0,-1))
            addFace({hx,-hy,-hz}, {-hx,-hy,-hz}, {-hx,hy,-hz}, {hx,hy,-hz}, {0,0,-1});
        }

    }

    bool initialize() {
        auto& ctx = graphics::internal::context;
        VkDevice device = ctx.device;

        // --- Descriptor set layout: один UBO на binding 0 ---
        VkDescriptorSetLayoutBinding ubo_binding{};
        ubo_binding.binding = 0;
        ubo_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        ubo_binding.descriptorCount = 1;
        ubo_binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo dsl{};
        dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl.bindingCount = 1;
        dsl.pBindings = &ubo_binding;
        if (vkCreateDescriptorSetLayout(device, &dsl, nullptr, &descriptor_set_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor set layout\n";
            return false;
        }

        // --- Шейдеры ---
        auto vert_code = readFile("shaders/shader.vert.spv");
        auto frag_code = readFile("shaders/shader.frag.spv");
        if (vert_code.empty() || frag_code.empty()) {
            std::cerr << "Failed to read shader SPIR-V files\n";
            return false;
        }
        VkShaderModule vert_mod = createShaderModule(device, vert_code);
        VkShaderModule frag_mod = createShaderModule(device, frag_code);
        if (!vert_mod || !frag_mod) {
            std::cerr << "Failed to create shader modules\n";
            return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert_mod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = frag_mod;
        stages[1].pName = "main";

        // --- Vertex input: теперь location=0 pos, location=1 normal ---
        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[2]{};
        attrs[0].location = 0;
        attrs[0].binding = 0;
        attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        attrs[0].offset = offsetof(Vertex, pos);
        attrs[1].location = 1;
        attrs[1].binding = 0;
        attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        attrs[1].offset = offsetof(Vertex, normal);

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &binding;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;   // чтобы не возиться с порядком обхода
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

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

        VkPipelineLayoutCreateInfo pl{};
        pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &descriptor_set_layout;
        if (vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create pipeline layout\n";
            return false;
        }

        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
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
            std::cerr << "Failed to create graphics pipeline\n";
            return false;
        }

        vkDestroyShaderModule(device, vert_mod, nullptr);
        vkDestroyShaderModule(device, frag_mod, nullptr);

        // --- Геометрия ---
        std::vector<Vertex> vertices;
        std::vector<uint16_t> indices;
        buildParallelepiped(vertices, indices);
        index_count = (uint32_t)indices.size();

        void* vb_data = nullptr;
        if (!createBuffer(sizeof(Vertex) * vertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertex_buffer, vertex_buffer_alloc, &vb_data)) {
            std::cerr << "Failed to create vertex buffer\n";
            return false;
        }
        memcpy(vb_data, vertices.data(), sizeof(Vertex) * vertices.size());

        void* ib_data = nullptr;
        if (!createBuffer(sizeof(uint16_t) * indices.size(),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            index_buffer, index_buffer_alloc, &ib_data)) {
            std::cerr << "Failed to create index buffer\n";
            return false;
        }
        memcpy(ib_data, indices.data(), sizeof(uint16_t) * indices.size());

        // --- Uniform buffer ---
        if (!createBuffer(sizeof(UniformBufferObject),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            uniform_buffer, uniform_buffer_alloc,
            &uniform_buffer_mapped)) {
            std::cerr << "Failed to create uniform buffer\n";
            return false;
        }

        // --- Descriptor pool ---
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        pool_size.descriptorCount = 1;

        VkDescriptorPoolCreateInfo dp{};
        dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &pool_size;
        if (vkCreateDescriptorPool(device, &dp, nullptr, &descriptor_pool) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor pool\n";
            return false;
        }

        // --- Descriptor set ---
        VkDescriptorSetAllocateInfo ds_alloc{};
        ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_alloc.descriptorPool = descriptor_pool;
        ds_alloc.descriptorSetCount = 1;
        ds_alloc.pSetLayouts = &descriptor_set_layout;
        if (vkAllocateDescriptorSets(device, &ds_alloc, &descriptor_set) != VK_SUCCESS) {
            std::cerr << "Failed to allocate descriptor set\n";
            return false;
        }

        VkDescriptorBufferInfo bi{};
        bi.buffer = uniform_buffer;
        bi.offset = 0;
        bi.range = sizeof(UniformBufferObject);

        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = descriptor_set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);

        return true;
    }

    void shutdown() {
        auto& ctx = graphics::internal::context;
        VkDevice device = ctx.device;

        vkQueueWaitIdle(ctx.graphics_queue);

        if (uniform_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(ctx.allocator, uniform_buffer, uniform_buffer_alloc);
            uniform_buffer = VK_NULL_HANDLE;
        }
        if (index_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(ctx.allocator, index_buffer, index_buffer_alloc);
            index_buffer = VK_NULL_HANDLE;
        }
        if (vertex_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_buffer_alloc);
            vertex_buffer = VK_NULL_HANDLE;
        }
        if (descriptor_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            descriptor_pool = VK_NULL_HANDLE;
        }
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            pipeline_layout = VK_NULL_HANDLE;
        }
        if (descriptor_set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, descriptor_set_layout, nullptr);
            descriptor_set_layout = VK_NULL_HANDLE;
        }
    }

    void update(double time) {
        auto& ctx = graphics::internal::context;

        double dt = time - last_time;
        last_time = time;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;

        if (show_demo) ImGui::ShowDemoWindow(&show_demo);

        ImGui::Begin("Lab 2 - Camera & Lighting");

        // ===== КАМЕРА =====
        ImGui::SeparatorText("Camera");
        ImGui::DragFloat3("Camera position", &cam_position.x, 0.1f);
        ImGui::SliderFloat("Camera yaw", &cam_yaw, -180.0f, 180.0f, "%.1f deg");
        ImGui::SliderFloat("Camera pitch", &cam_pitch, -89.0f, 89.0f, "%.1f deg");
        ImGui::SliderFloat("Camera FOV", &cam_fov, 20.0f, 120.0f, "%.1f deg");

        // ===== ОБЪЕКТ =====
        ImGui::SeparatorText("Object");
        ImGui::DragFloat3("Position", &obj_position.x, 0.05f);
        ImGui::DragFloat3("Rotation (deg)", &obj_rotation.x, 1.0f);
        ImGui::DragFloat3("Scale", &obj_scale.x, 0.05f, 0.01f, 10.0f);
        ImGui::Checkbox("Animate", &animating);
        if (animating) {
            ImGui::Checkbox("Auto-rotate", &anim_rotate);
            ImGui::SliderFloat("Anim speed", &anim_speed, 0.0f, 5.0f);
        }

        // ===== СВЕТ =====
        ImGui::SeparatorText("Directional Light");
        ImGui::DragFloat3("Light direction", &light_direction.x, 0.05f, -1.0f, 1.0f);
        ImGui::ColorEdit3("Light color", &light_color.x);
        ImGui::SliderFloat("Light intensity", &light_intensity, 0.0f, 5.0f);

        // ===== МАТЕРИАЛ =====
        ImGui::SeparatorText("Material");
        ImGui::ColorEdit3("Albedo", &mat_albedo.x);
        ImGui::ColorEdit3("Specular color", &mat_specular.x);
        ImGui::SliderFloat("Shininess", &mat_shininess, 1.0f, 256.0f);

        // ===== AMBIENT =====
        ImGui::SeparatorText("Ambient");
        ImGui::ColorEdit3("Ambient color", &ambient_color.x);

        ImGui::Separator();
        ImGui::Checkbox("Show ImGui demo", &show_demo);

        ImGui::End();

        // Анимация объекта (по желанию, по умолчанию выключена)
        if (animating) {
            anim_time += (float)dt * anim_speed;
            obj_position.x = 0.0f;
            obj_position.z = 0.0f;
            if (anim_rotate) {
                obj_rotation.y = glm::degrees(anim_time);
            }
        }

        // ===== Матрица модели =====
        UniformBufferObject ubo{};
        ubo.model = glm::mat4(1.0f);
        ubo.model = glm::translate(ubo.model, obj_position);
        ubo.model = glm::rotate(ubo.model, glm::radians(obj_rotation.x), glm::vec3(1, 0, 0));
        ubo.model = glm::rotate(ubo.model, glm::radians(obj_rotation.y), glm::vec3(0, 1, 0));
        ubo.model = glm::rotate(ubo.model, glm::radians(obj_rotation.z), glm::vec3(0, 0, 1));
        ubo.model = glm::scale(ubo.model, obj_scale);

        // ===== Матрица вида из yaw/pitch камеры =====
        glm::vec3 forward;
        forward.x = std::cos(glm::radians(cam_yaw)) * std::cos(glm::radians(cam_pitch));
        forward.y = std::sin(glm::radians(cam_pitch));
        forward.z = std::sin(glm::radians(cam_yaw)) * std::cos(glm::radians(cam_pitch));
        forward = glm::normalize(forward);
        glm::vec3 target = cam_position + forward;
        ubo.view = glm::lookAt(cam_position, target, glm::vec3(0, 1, 0));

        // ===== Матрица проекции =====
        float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;
        if (aspect <= 0.0f) aspect = 1.0f;
        ubo.proj = glm::perspective(glm::radians(cam_fov), aspect, 0.1f, 100.0f);
        ubo.proj[1][1] *= -1.0f;    // Vulkan Y-flip

        // ===== Данные для шейдера =====
        ubo.cameraPos = glm::vec4(cam_position, 1.0f);

        // Защита от нулевого вектора направления
        glm::vec3 dir = light_direction;
        if (glm::length(dir) < 1e-4f) dir = glm::vec3(0.0f, -1.0f, 0.0f);
        ubo.lightDirection = glm::vec4(glm::normalize(dir), 0.0f);

        ubo.lightColor = glm::vec4(light_color * light_intensity, 1.0f);
        ubo.materialAlbedo = glm::vec4(mat_albedo, mat_shininess);
        ubo.materialSpecular = glm::vec4(mat_specular, 1.0f);
        ubo.ambient = glm::vec4(ambient_color, 1.0f);

        memcpy(uniform_buffer_mapped, &ubo, sizeof(ubo));
    }

    void render(const graphics::internal::FrameData& fd) {
        auto& ctx = graphics::internal::context;

        vkResetCommandBuffer(fd.command_buffer, 0);

        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(fd.command_buffer, &begin);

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

        vkCmdBeginRenderPass(fd.command_buffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = (float)ctx.swapchain_extent.width;
        viewport.height = (float)ctx.swapchain_extent.height;
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = { 0, 0 };
        scissor.extent = ctx.swapchain_extent;
        vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);

        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, offsets);
        vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);

        vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);
    }

}