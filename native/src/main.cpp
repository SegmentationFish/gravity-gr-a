#include "gra_vk.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void writePPM(const std::string& path, const std::vector<float>& img, int S) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << S << " " << S << "\n255\n";
    for (int i = 0; i < S * S; i++) {
        for (int c = 0; c < 3; c++) {
            float v = (img[(size_t)i * 3 + c] + 1.0f) * 0.5f;
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            unsigned char b = (unsigned char)(v * 255.0f + 0.5f);
            f.write((char*)&b, 1);
        }
    }
}

static std::vector<std::string> splitTags(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == ',' || ch == '+' || ch == ' ' || ch == '\t') {
            if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        } else {
            cur.push_back(ch);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static std::vector<float> makeCond(const GraVk& g, const std::vector<std::string>& names) {
    std::vector<float> cond(g.M, 0.0f);
    for (const auto& n : names) {
        auto it = std::find(g.tags.begin(), g.tags.end(), n);
        if (it == g.tags.end()) {
            fprintf(stderr, "[vk] unknown tag '%s'. available:", n.c_str());
            for (const auto& t : g.tags) fprintf(stderr, " %s", t.c_str());
            fprintf(stderr, "\n");
            exit(2);
        }
        cond[it - g.tags.begin()] = 1.0f;
    }
    return cond;
}

int main(int argc, char** argv) {
    std::string weights = "checkpoints/native";
    std::string shaders = "native/build/shaders";
    std::string outPath = "out.ppm";
    std::string instr = "InferX";
    std::string tagsArg;
    int mode = 0;  // 0 render image, 1 world dump, 2 verify
    bool listTags = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--shaders" && i + 1 < argc) shaders = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--instr" && i + 1 < argc) instr = argv[++i];
        else if (a == "--tags" && i + 1 < argc) tagsArg = argv[++i];
        else if (a == "--world") mode = 1;
        else if (a == "--verify") mode = 2;
        else if (a == "--list-tags") listTags = true;
    }
    GraVk g;
    g.init(weights, shaders);
    int S = g.size;

    if (listTags) {
        for (const auto& t : g.tags) printf("%s\n", t.c_str());
        g.shutdown();
        return 0;
    }

    // Default tag sets mirror config.INSTRUCTION_TAGS; --tags overrides with any combination.
    std::vector<std::string> names;
    if (!tagsArg.empty()) {
        names = splitTags(tagsArg);
    } else if (instr == "InferX") {
        names = {"InferX"};
    } else if (instr == "meme") {
        names = {"meme", "cat_ears", "cat_girl"};
    } else if (instr == "mc") {
        names = {"mc", "minecraft", "scenery", "cherry_blossoms"};
    } else {
        names = {instr};
    }
    std::vector<float> cond = makeCond(g, names);
    printf("[vk] cond tags:");
    for (const auto& n : names) printf(" %s", n.c_str());
    printf(" (K=%d, M=%d)\n", g.K, g.M);

    if (mode == 1) {
        g.prepareWorld(cond);
        double s = 0.0;
        for (float v : g.traj) s += v;
        printf("[world] traj sum=%.6f mus[0..3]=%.6f %.6f %.6f %.6f\n",
               s, g.mus[0], g.mus[1], g.mus[2], g.mus[3]);
        g.shutdown();
        return 0;
    }
    std::vector<float> img;
    g.render(cond, img);
    if (mode == 2) {
        double s = 0.0;
        for (float v : img) s += v;
        printf("[verify] img sum=%.6f img[0..5]=%.6f %.6f %.6f %.6f %.6f %.6f\n",
               s, img[0], img[1], img[2], img[3], img[4], img[5]);
        g.shutdown();
        return 0;
    }
    writePPM(outPath, img, S);
    printf("[vk] wrote %s\n", outPath.c_str());
    g.shutdown();
    return 0;
}
