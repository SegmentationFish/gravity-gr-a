#include "gra_vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static float softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

void GraVk::loadWeights(const std::string& dir) {
    {
        std::ifstream cf(dir + "/config.txt");
        std::string key;
        while (cf >> key) {
            if (key == "size") cf >> size;
            else if (key == "K") cf >> K;
            else if (key == "M") cf >> M;
            else if (key == "T_phys") cf >> T_phys;
            else if (key == "dt") cf >> dt;
        }
    }
    std::ifstream bf(dir + "/weights.bin", std::ios::binary | std::ios::ate);
    if (!bf) throw std::runtime_error("cannot open weights.bin");
    size_t total = (size_t)bf.tellg();
    bf.seekg(0);
    std::vector<float> raw(total / 4);
    bf.read((char*)raw.data(), (std::streamsize)total);

    std::ifstream mf(dir + "/manifest.txt");
    if (!mf) throw std::runtime_error("cannot open manifest.txt");
    std::string name;
    int ndim;
    while (mf >> name >> ndim) {
        std::vector<int> shape(ndim);
        for (int i = 0; i < ndim; i++) mf >> shape[i];
        size_t off = 0, nbytes = 0;
        mf >> off >> nbytes;
        size_t n = nbytes / 4;
        W[name] = std::vector<float>(raw.begin() + (long)(off / 4), raw.begin() + (long)(off / 4 + n));
        S[name] = shape;
    }
    std::ifstream tf(dir + "/tags.txt");
    if (tf) {
        std::string line;
        while (std::getline(tf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) tags.push_back(line);
        }
    }
    printf("[vk] loaded %zu tensors, cfg: size=%d K=%d M=%d T_phys=%d tags=%zu (no neural network)\n",
           W.size(), size, K, M, T_phys, tags.size());
}

void GraVk::createPipelines(const std::string& d) {
    pNbody = ctx.createPipeline(d + "/nbody.spv", 7, 28);
    pRender = ctx.createPipeline(d + "/render.spv", 5, 32);
    ctx.registerPipeline(&pNbody);
    ctx.registerPipeline(&pRender);
}

void GraVk::init(const std::string& weightsDir, const std::string& shaderDir) {
    ctx.init();
    loadWeights(weightsDir);
    createPipelines(shaderDir);
    for (auto& kv : W) {
        GpuBuffer b = ctx.createBuffer(kv.second.size() * 4);
        ctx.upload(b, kv.second.data(), kv.second.size() * 4);
        wbuf.emplace(kv.first, b);
    }
}

void GraVk::prepareWorld(const std::vector<float>& cond) {
    std::vector<float> w(M, 0.0f);
    double sw = 0.0;
    for (int t = 0; t < M; t++) {
        if (t < (int)cond.size()) { w[t] = cond[t]; sw += w[t]; }
    }
    if (sw <= 1e-6) { w.assign(M, 0.0f); w[0] = 1.0f; sw = 1.0; }
    for (auto& v : w) v = (float)(v / sw);

    const auto& mu0 = W.at("world.mu0");
    const auto& v0 = W.at("world.v0");
    const auto& push = W.at("world.push");
    const auto& logm = W.at("world.log_m");
    const auto& logr = W.at("world.log_r");
    const auto& anisoRaw = W.at("world.aniso");
    const auto& coupRaw = W.at("world.coupling");
    const auto& bg = W.at("world.bg");
    const auto& colorRaw = W.at("world.color");
    const auto& bgRgb = W.at("world.bg_rgb");
    const auto& thetaRaw = W.at("world.theta");
    const auto& logPkRaw = W.at("world.log_pk");
    float dec = softplus(W.at("world.log_p")[0]) + 1.0f;
    float gravG = softplus(W.at("world.log_g")[0]);

    auto blend1 = [&](const std::vector<float>& src, int i) {
        float a = 0.0f;
        for (int t = 0; t < M; t++) a += w[t] * src[(size_t)t * K + i];
        return a;
    };
    auto blend2 = [&](const std::vector<float>& src, int i, float& a, float& b) {
        a = 0.0f; b = 0.0f;
        for (int t = 0; t < M; t++) {
            a += w[t] * src[((size_t)t * K + i) * 2];
            b += w[t] * src[((size_t)t * K + i) * 2 + 1];
        }
    };
    auto blend3 = [&](const std::vector<float>& src, int i, float c[3]) {
        c[0] = c[1] = c[2] = 0.0f;
        for (int t = 0; t < M; t++)
            for (int j = 0; j < 3; j++)
                c[j] += w[t] * src[((size_t)t * K + i) * 3 + j];
    };

    std::vector<float> mu(K * 2), vel(K * 2), m(K), r(K), pushM(K * 2), coup(K * K), aniso(K * 2);
    bodyA.assign(K * 4, 0.0f);
    bodyB.assign(K * 4, 0.0f);
    bodyC.assign(K * 4, 0.0f);
    for (int i = 0; i < K; i++) {
        blend2(mu0, i, mu[i * 2], mu[i * 2 + 1]);
        blend2(v0, i, vel[i * 2], vel[i * 2 + 1]);
        blend2(push, i, pushM[i * 2], pushM[i * 2 + 1]);
        float ax, ay;
        blend2(anisoRaw, i, ax, ay);
        aniso[i * 2] = expf(ax);
        aniso[i * 2 + 1] = expf(ay);
        m[i] = softplus(blend1(logm, i)) + 0.2f;
        r[i] = softplus(blend1(logr, i)) + 0.15f;
        float col[3];
        blend3(colorRaw, i, col);
        float theta = blend1(thetaRaw, i);
        float gamma = softplus(blend1(logPkRaw, i)) + 1.0f;
        bodyA[i * 4 + 0] = m[i];
        bodyA[i * 4 + 1] = r[i];
        bodyA[i * 4 + 2] = aniso[i * 2];
        bodyA[i * 4 + 3] = aniso[i * 2 + 1];
        bodyB[i * 4 + 0] = std::max(-1.0f, std::min(1.0f, col[0]));
        bodyB[i * 4 + 1] = std::max(-1.0f, std::min(1.0f, col[1]));
        bodyB[i * 4 + 2] = std::max(-1.0f, std::min(1.0f, col[2]));
        bodyB[i * 4 + 3] = theta;
        bodyC[i * 4 + 0] = gamma;
    }
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
            coup[i * K + j] = 1.0f + 0.2f * tanhf(coupRaw[i * K + j]);
    rdec = dec;
    bgr = std::max(-1.0f, std::min(1.0f, bgRgb[0]));
    bgg = std::max(-1.0f, std::min(1.0f, bgRgb[1]));
    bgb = std::max(-1.0f, std::min(1.0f, bgRgb[2]));

    GpuBuffer bMu = ctx.createBuffer(K * 2 * 4), bVel = ctx.createBuffer(K * 2 * 4);
    GpuBuffer bM = ctx.createBuffer(K * 4), bR = ctx.createBuffer(K * 4);
    GpuBuffer bPush = ctx.createBuffer(K * 2 * 4), bCoup = ctx.createBuffer(K * K * 4);
    GpuBuffer bTraj = ctx.createBuffer((size_t)(T_phys + 1) * K * 2 * 4);
    ctx.upload(bMu, mu.data(), mu.size() * 4);
    ctx.upload(bVel, vel.data(), vel.size() * 4);
    ctx.upload(bM, m.data(), m.size() * 4);
    ctx.upload(bR, r.data(), r.size() * 4);
    ctx.upload(bPush, pushM.data(), pushM.size() * 4);
    ctx.upload(bCoup, coup.data(), coup.size() * 4);

    struct NBodyPC { uint32_t K, T; float dt, dec, bgx, bgy, g; };
    NBodyPC npc{(uint32_t)K, (uint32_t)T_phys, dt, dec, bg[0], bg[1], gravG};
    ctx.dispatch(pNbody, {&bMu, &bVel, &bM, &bR, &bPush, &bCoup, &bTraj}, &npc, 1);

    traj.resize((size_t)(T_phys + 1) * K * 2);
    ctx.download(bTraj, traj.data(), traj.size() * 4);
    mus.assign(traj.end() - K * 2, traj.end());

    ctx.destroyBuffer(bMu); ctx.destroyBuffer(bVel); ctx.destroyBuffer(bM);
    ctx.destroyBuffer(bR); ctx.destroyBuffer(bPush); ctx.destroyBuffer(bCoup);
    ctx.destroyBuffer(bTraj);
}

void GraVk::render(const std::vector<float>& cond, std::vector<float>& img) {
    prepareWorld(cond);
    GpuBuffer bMus = ctx.createBuffer(K * 2 * 4);
    GpuBuffer bBA = ctx.createBuffer(K * 4 * 4);
    GpuBuffer bBB = ctx.createBuffer(K * 4 * 4);
    GpuBuffer bBC = ctx.createBuffer(K * 4 * 4);
    GpuBuffer bImg = ctx.createBuffer((size_t)size * size * 3 * 4);
    ctx.upload(bMus, mus.data(), mus.size() * 4);
    ctx.upload(bBA, bodyA.data(), bodyA.size() * 4);
    ctx.upload(bBB, bodyB.data(), bodyB.size() * 4);
    ctx.upload(bBC, bodyC.data(), bodyC.size() * 4);

    struct RenderPC { int K; int S; float bgr; float bgg; float bgb; float p0; float p1; float p2; };
    RenderPC rpc{K, size, bgr, bgg, bgb, 0.0f, 0.0f, 0.0f};
    ctx.dispatch(pRender, {&bMus, &bBA, &bBB, &bBC, &bImg}, &rpc,
                 (uint32_t)((size + 7) / 8), (uint32_t)((size + 7) / 8));
    img.resize((size_t)size * size * 3);
    ctx.download(bImg, img.data(), img.size() * 4);
    ctx.destroyBuffer(bMus); ctx.destroyBuffer(bBA); ctx.destroyBuffer(bBB);
    ctx.destroyBuffer(bBC); ctx.destroyBuffer(bImg);
}

void GraVk::shutdown() {
    for (auto& kv : wbuf) ctx.destroyBuffer(kv.second);
}
