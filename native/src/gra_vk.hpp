#pragma once
#include "vk_ctx.hpp"
#include <unordered_map>
#include <string>
#include <vector>

// Pure gravitational-field inference on Vulkan: N-body rollout + analytic rendering.
// No neural network: only physical body parameters and colours are loaded.
class GraVk {
public:
    VkCtx ctx;
    std::unordered_map<std::string, std::vector<float>> W;
    std::unordered_map<std::string, std::vector<int>> S;
    std::unordered_map<std::string, GpuBuffer> wbuf;

    int size = 64, K = 48, M = 32, T_phys = 8;
    float dt = 0.15f;
    bool debug = false;
    std::vector<std::string> tags;  // tag names matching the M columns of the multi-hot condition

    Pipeline pNbody, pRender;

    std::vector<float> traj;   // [(T_phys+1) * K * 2] rollout positions after prepareWorld
    std::vector<float> mus;    // [K * 2] final positions
    std::vector<float> bodyA;  // [K * 4] (mass, radius, aniso.x, aniso.y)
    std::vector<float> bodyB;  // [K * 4] (colour.rgb, rotation theta)
    std::vector<float> bodyC;  // [K * 4] (gamma, 0, 0, 0)
    float rdec = 2.0f, bgr = 0.0f, bgg = 0.0f, bgb = 0.0f;

    void init(const std::string& weightsDir, const std::string& shaderDir);
    void loadWeights(const std::string& dir);
    void createPipelines(const std::string& shaderDir);
    // Multi-tag conditioning: cond is a length-M multi-hot vector.
    void prepareWorld(const std::vector<float>& cond);
    void render(const std::vector<float>& cond, std::vector<float>& img);
    void shutdown();
};
