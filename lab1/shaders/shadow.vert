#version 450

layout(location = 0) in vec3 inPosition;

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 lightSpaceMatrix;
    vec4 cameraPos;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 materialSpecular;
    vec4 ambient;
} ubo;

layout(push_constant) uniform PushConstants {
    mat4 model;
} pc;

void main() {
    gl_Position = ubo.lightSpaceMatrix * pc.model * vec4(inPosition, 1.0);
}