#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragWorldNormal;

layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 materialAlbedo;
    vec4 materialSpecular;
    vec4 ambient;
} ubo;

void main() {
    vec4 worldPos = ubo.model * vec4(inPosition, 1.0);
    fragWorldPos = worldPos.xyz;

    // Нормали нельзя трансформировать как позиции при неоднородном масштабе.
    // Правильное преобразование — обратная транспонированная матрица верхнего левого 3x3.
    mat3 normalMatrix = transpose(inverse(mat3(ubo.model)));
    fragWorldNormal = normalMatrix * inNormal;

    gl_Position = ubo.proj * ubo.view * worldPos;
}