#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragWorldNormal;
layout(location = 2) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 materialSpecular;
    vec4 ambient;
} ubo;

layout(binding = 1) uniform sampler2D albedoTexture;

void main() {
    vec3 albedo = texture(albedoTexture, fragUV).rgb;

    vec3 N = normalize(fragWorldNormal);
    vec3 V = normalize(ubo.cameraPos.xyz - fragWorldPos);
    vec3 L = normalize(-ubo.lightDirection.xyz);
    vec3 H = normalize(L + V);

    vec3 ambientPart = ubo.ambient.rgb * albedo;

    float diff = max(dot(N, L), 0.0);
    vec3 diffusePart = diff * ubo.lightColor.rgb * albedo;

    float shininess = max(ubo.materialSpecular.a, 1.0);
    float spec = (diff > 0.0) ? pow(max(dot(N, H), 0.0), shininess) : 0.0;
    vec3 specularPart = spec * ubo.lightColor.rgb * ubo.materialSpecular.rgb;

    outColor = vec4(ambientPart + diffusePart + specularPart, 1.0);
}