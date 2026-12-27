# GrA — 纯引力场生成模型

[English](README.md) | **简体中文**

GrA 用可微的 N 体引力世界生成图像，**完全不含神经网络**：没有 UNet、没有 MLP 堆叠、没有卷积权重、也没有扩散过程。每个 tag 拥有一组天体；图像由这些天体对每个像素的引力影响解析渲染得到。

![mc](samples/mc_final.png) ![meme](samples/meme_final.png) ![InferX](samples/InferX_final.png)

> 64×64 渲染结果；`samples/*_process.png` 展示天体全部 `T_phys+1` 步演化帧。

## 模型

`GrAWorld` 就是整个模型。每个 tag 拥有 `K` 个天体，参数如下：

| 参数 | 形状 | 含义 |
| --- | --- | --- |
| `mu0` | (M, K, 2) | 初始位置 |
| `v0` | (M, K, 2) | 初始速度 |
| `push` | (M, K, 2) | 恒定推力 |
| `log_m`, `log_r` | (M, K) | 质量与半径（softplus） |
| `aniso` | (M, K, 2) | 势场的各向异性缩放 |
| `color` | (M, K, 3) | 发光颜色（RGB，`tanh` 压缩） |
| `log_p` | 标量 | 衰减指数 |
| `coupling` | (K, K) | 天体两两引力耦合 |
| `bg` | (2) | 背景力 |
| `bg_rgb` | (3) | 背景颜色 |
| `log_g` | 标量 | 引力常数（`softplus`） |
| `theta` | (M, K) | 每个天体的椭圆旋转角 |
| `log_pk` | (M, K) | 每个天体的势场陡度（`γ_k = softplus + 1`） |

取 `M = 64` 个 tag、`K = 128` 个天体时共 **139,271 个物理参数**——完整权重文件约 545 KB float32。

### 生成

1. **tag 混合**——多热条件向量 `cond`（长度 M）按权重混合各 tag 的参数行：`θ = Σ_t ŵ_t θ_t`，`ŵ = cond / Σ cond`。
2. **N 体演化**——在引力作用下显式演化 `T_phys = 8` 步（`G = softplus(log_g)`）：
   `a_i = (push_i + G · Σ_{j≠i} coup_ij · m_j · (μ_i − μ_j) / (|μ_i − μ_j|² + r_i² + r_j² + 0.1)^((γ+1)/2) − 0.25·v_i + bg) / m_i`。
3. **自定义几何的解析渲染**——每个像素 `p` 得到各天体的引力权重
   `w_k(p) = m_k · (1 + |R(−θ_k)(p − μ_k) ⊙ a_k|² / s_k²)^(−γ_k/2)`，`s_k = 0.25·r_k + 0.03`，`γ_k = softplus(log_pk_k) + 1`，
   其中 `R(−θ_k)` 按天体自身的旋转角旋转像素偏移，`a_k` 按轴拉伸椭圆。再与权重为 `0.3` 的背景伪天体一起归一化：
   `I(p) = Σ_k (w_k / denom) · clamp(c_k, −1, 1) + 0.3/denom · clamp(c_bg, −1, 1)`，`denom = 0.3 + Σ_k w_k`。

`render(cond, frames=True)` 返回全部 `T_phys + 1` 个演化帧，可以直接看到图像随天体运动逐步形成。

### 训练

训练直接用梯度下降拟合这些物理参数：`render(cond)` 与目标图像的像素 MSE，加物理正则（天体互斥、推力/速度/质量/半径/颜色/旋转/陡度有界）。天体初始铺在覆盖整幅图的 16×8 密集网格上，颜色用目标图像在各天体网格位置处采样得到的平均色热启动，因此第一次渲染就带有粗略的颜色布局。颜色 clamp 到 `[-1, 1]` 并使用 4 倍学习率；使用参数 EMA、cosine 学习率衰减与可续训状态。全过程不涉及任何神经网络。

```bash
python train.py --steps 4000 --batch 16 --lr 2e-3
python train.py --resume --steps 4000
```

数据布局：`data/selected.json`（按指令的图片清单）、`data/raw/<instruction>/*.jpg` + `tags.json`（逐图 tag 列表）、可选多 tag 语料缓存 `data/corpus_train/{images.npy (N,64,64,3 uint8), tags.npy (N,32 uint8), meta.json}`。`gra/data.py` 将带权重的指令锚点图与语料缓存混合；每个样本的条件就是它的多热 tag 向量。

## 多 tag 条件

`config.TAGS` 定义 64 个 tag：`InferX`、`meme`、`mc` 三个主指令 tag，以及 61 个内容 tag——`cat_ears`、`cat_tail`、`cat_girl`、`animal_ears`、`tail`、`1girl`、`1boy`、`solo`、`multiple_girls`、`long_hair`、`short_hair`、`blush`、`smile`、`open_mouth`、`closed_mouth`、`closed_eyes`、`looking_at_viewer`、`blue_eyes`、`red_eyes`、`green_eyes`、`purple_eyes`、`yellow_eyes`、`black_hair`、`blonde_hair`、`brown_hair`、`pink_hair`、`grey_hair`、`shirt`、`long_sleeves`、`dress`、`skirt`、`jacket`、`gloves`、`hat`、`ribbon`、`bow`、`hair_ornament`、`frills`、`bed`、`phone`、`pillow`、`indoors`、`window`、`holding`、`food`、`simple_background`、`white_background`、`minecraft`、`scenery`、`landscape`、`outdoors`、`sky`、`cherry_blossoms`、`flower`、`tree`、`sunset`、`night`、`water`、`mountain`、`building`、`illustration`。

```bash
python generate.py --all                          # InferX / meme / mc 的默认 tag 集
python generate.py --tags mc cherry_blossoms      # 任意组合
python generate.py --tags cat_ears cat_girl bed
```

## GRAW v1 权重格式

`checkpoints/universe.graw` 是权威权重文件（小端序、单文件）：

| 偏移 | 大小 | 字段 | 说明 |
| --- | --- | --- | --- |
| 0 | 8 | `magic` | `GRAWv001` |
| 8 | 4 | `version` | `u32 = 1` |
| 12 | 4 | `flags` | bit0 = 末尾 32 字节 SHA-256 |
| 16 | 4 | `meta_len` | JSON 元数据长度 |
| 20 | 4 | `meta_crc` | 元数据 CRC32 |
| 24 | 8 | `data_offset` | 数据区绝对偏移（64 字节对齐） |
| 32 | `meta_len` | `meta` JSON | `format / version / created_utc / config / tags / tensors[] / data_bytes` |
| `data_offset` | `data_bytes` | 张量数据 | 每张量 64 字节对齐，`f32/f16/i64/u8`，名称 `world.*` |
| EOF-32 | 32 | `sha256` | `[0, EOF-32)` 的 SHA-256 |

```bash
python -m gra.weights inspect checkpoints/universe.graw
python -m gra.weights verify  checkpoints/universe.graw
python -m gra.weights export  checkpoints/universe.gra checkpoints/universe.graw
python -m gra.weights to-native checkpoints/universe.graw checkpoints/native
```

## Vulkan 原生后端

`native/` 用 C++/Vulkan 实现完整推理路径，只有两个 compute shader：

- `nbody.comp` —— K 个天体的 `T_phys` 步 N 体演化；
- `render.comp` —— 逐像素计算引力权重（含每体半径、各向异性椭圆、旋转角与势场陡度）、混合颜色并叠加背景色（5 个存储缓冲）。

多 tag 条件在 host 端混合各 tag 的天体参数与颜色后下发。后端中不存在任何神经网络 shader（conv / GroupNorm / FiLM 已全部移除）。

```bash
python export_native.py     # .graw -> checkpoints/native/{weights.bin,manifest.txt,config.txt,tags.txt}
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders --list-tags
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders \
    --tags "mc cherry_blossoms" --out samples/vk_out.ppm
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders --world --tags "cat_ears bed"
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders --verify --tags "mc cherry_blossoms"
```

- `--tags "a b"`：任意 tag 组合；`--instr InferX|meme|mc`：默认 tag 集；`--list-tags`：打印词表。
- 数值对齐：`--verify` 的图像 sum 与前若干像素在同输入下与 PyTorch `world.render(cond)` 一致（float 误差约 1e-4）。
- 编译（MinGW g++ 15 + Vulkan SDK 1.4）：
  `g++ -O2 -std=c++17 -I native/src -I <VULKAN_SDK>/Include native/src/main.cpp native/src/gra_vk.cpp -o native/build/gra_vk_cli.exe -L <VULKAN_SDK>/Lib -lvulkan-1 -static-libgcc -static-libstdc++`
- Shader：`glslc -O --target-env=vulkan1.1 native/shaders/<name>.comp -o native/build/shaders/<name>.spv`。

## 项目结构

| 模块 | 作用 |
| --- | --- |
| `config.py` | tag 词表、天体数量、训练超参、路径 |
| `gra/world.py` | `GrAWorld`：可微 N 体动力学与解析渲染 |
| `gra/data.py` | 多热 tag 数据集（指令锚点 + 语料缓存） |
| `gra/weights.py` | GRAW v1 读写、校验与导出 CLI |
| `train.py` | 参数拟合循环、EMA、可续训状态、`.graw` 同步 |
| `generate.py` | 渲染：单 tag、多 tag、`--all` |
| `bench.py` | 世界/势场/渲染基准 |
| `server.py` + `static/index.html` | 实时世界查看器 + 回调机器人 |
| `export_native.py` + `native/` | 导出 `weights.bin`/`manifest.txt`/`config.txt`/`tags.txt` 与 C++/Vulkan 实现 |

## 快速开始

```bash
pip install -r requirements.txt

# 使用仓库自带 GRAW 权重渲染
python generate.py --all
python generate.py --tags mc cherry_blossoms

# Web 查看器 / 回调机器人
uvicorn server:app --port 8000

# 原生导出 + Vulkan 渲染
python export_native.py
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders \
    --tags "mc cherry_blossoms" --out out.ppm

# 参数拟合
python train.py --steps 4000 --batch 16 --lr 2e-3
```

## 样例

| InferX | meme | mc |
| --- | --- | --- |
| ![InferX](samples/InferX_final.png) | ![meme](samples/meme_final.png) | ![mc](samples/mc_final.png) |
| ![InferX process](samples/InferX_process.png) | ![meme process](samples/meme_process.png) | ![mc process](samples/mc_process.png) |

## 已知限制

- 64×64 分辨率；每张图是 `K=128` 个引力颜色椭圆的混合，细节表达能力仍然有限。
- 多 tag 组合依赖各 tag 天体参数的线性混合，未见组合只能通过该混合泛化。
- Vulkan 后端实现渲染；参数拟合在 Python/PyTorch 自动微分侧完成。

## 许可证

MIT
