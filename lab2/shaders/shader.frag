#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragWorldNormal;

layout(location = 0) out vec4 outColor;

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
    vec3 N = normalize(fragWorldNormal);
    vec3 V = normalize(ubo.cameraPos.xyz - fragWorldPos);

    // Направленный свет: lightDirection — куда светит источник.
    // Вектор L — ОТ поверхности К источнику (то есть -direction).
    vec3 L = normalize(-ubo.lightDirection.xyz);
    vec3 H = normalize(L + V);

    // Ambient
    vec3 ambientPart = ubo.ambient.rgb * ubo.materialAlbedo.rgb;

    // Diffuse (Lambert)
    float diff = max(dot(N, L), 0.0);
    vec3 diffusePart = diff * ubo.lightColor.rgb * ubo.materialAlbedo.rgb;

    // Specular (Blinn-Phong): N·H в степени shininess
    float shininess = max(ubo.materialAlbedo.a, 1.0); // защита от 0
    float spec = pow(max(dot(N, H), 0.0), shininess);
    vec3 specularPart = spec * ubo.lightColor.rgb * ubo.materialSpecular.rgb;

    vec3 result = ambientPart + diffusePart + specularPart;
    outColor = vec4(result, 1.0);
}