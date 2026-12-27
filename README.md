# GrA — Gravity-only Generative Model

**English** | [简体中文](README.zh-CN.md)

GrA generates images with a differentiable N-body gravitational world and **no neural network**: no UNet, no MLP stack, no convolution weights, no diffusion process. Every tag owns a set of bodies; an image is rendered analytically from the gravitational influence of those bodies on each pixel.

![mc](samples/mc_final.png) ![meme](samples/meme_final.png) ![InferX](samples/InferX_final.png)

> 64×64 renders; `samples/*_process.png` shows all `T_phys+1` rollout frames of the bodies.

## Model

`GrAWorld` is the whole model. Each tag owns `K` bodies with physical parameters:

| Parameter | Shape | Meaning |
| --- | --- | --- |
| `mu0` | (M, K, 2) | initial position |
| `v0` | (M, K, 2) | initial velocity |
| `push` | (M, K, 2) | constant thrust |
| `log_m`, `log_r` | (M, K) | mass and radius (softplus) |
| `aniso` | (M, K, 2) | anisotropic scaling of the potential |
| `color` | (M, K, 3) | emission colour (RGB, `tanh`-squashed) |
| `log_p` | scalar | decay exponent |
| `coupling` | (K, K) | pairwise gravitational coupling |
| `bg` | (2) | background force |
| `bg_rgb` | (3) | background colour |
| `log_g` | scalar | gravitational constant (`softplus`) |
| `theta` | (M, K) | per-body ellipse rotation angle |
| `log_pk` | (M, K) | per-body potential steepness (`γ_k = softplus + 1`) |

With `M = 64` tags and `K = 128` bodies this is **139,271 physical parameters** in total — the complete weight file is ~545 KB of float32.

### Generation

1. **Tag blending** — a multi-hot condition vector `cond` (length M) blends the per-tag parameter rows: `θ = Σ_t ŵ_t θ_t`, `ŵ = cond / Σ cond`.
2. **N-body rollout** — `T_phys = 8` explicit steps under the gravitational force (`G = softplus(log_g)`):
   `a_i = (push_i + G · Σ_{j≠i} coup_ij · m_j · (μ_i − μ_j) / (|μ_i − μ_j|² + r_i² + r_j² + 0.1)^((γ+1)/2) − 0.25·v_i + bg) / m_i`.
3. **Analytic rendering with custom per-body geometry** — every pixel `p` receives each body's gravitational weight
   `w_k(p) = m_k · (1 + |R(−θ_k)(p − μ_k) ⊙ a_k|² / s_k²)^(−γ_k/2)`, `s_k = 0.25·r_k + 0.03`, `γ_k = softplus(log_pk_k) + 1`,
   where `R(−θ_k)` rotates the pixel offset by the body's own angle and `a_k` stretches the ellipse per axis. Weights are normalised against a background pseudo-body of weight `0.3`:
   `I(p) = Σ_k (w_k / denom) · clamp(c_k, −1, 1) + 0.3/denom · clamp(c_bg, −1, 1)`, `denom = 0.3 + Σ_k w_k`.

`render(cond, frames=True)` returns all `T_phys + 1` rollout frames, so the formation of the image is directly visible.

### Training

Training fits the physical parameters directly by gradient descent: pixel MSE between `render(cond)` and the target image, plus a physical regulariser (body repulsion, bounded thrust/velocity/mass/radius/colour/rotation/steepness). Bodies start on a dense 16×8 grid covering the image, and their colours are warm-started from the mean target image sampled at each body's grid position, so the very first render already carries the coarse colour layout. Colours are clamped to `[-1, 1]` and optimised with a 4× learning rate; EMA of parameters, cosine learning-rate decay and resumable state are used. No neural network is involved at any stage.

```bash
python train.py --steps 4000 --batch 16 --lr 2e-3
python train.py --resume --steps 4000
```

Dataset layout: `data/selected.json` (per-instruction manifest), `data/raw/<instruction>/*.jpg` + `tags.json` (per-image tag lists), optional multi-tag corpus cache `data/corpus_train/{images.npy (N,64,64,3 uint8), tags.npy (N,32 uint8), meta.json}`. `gra/data.py` mixes weighted instruction anchors with the corpus cache; each sample's condition is its multi-hot tag vector.

## Multi-tag conditioning

`config.TAGS` defines 64 tags: `InferX`, `meme`, `mc` plus 61 content tags — `cat_ears`, `cat_tail`, `cat_girl`, `animal_ears`, `tail`, `1girl`, `1boy`, `solo`, `multiple_girls`, `long_hair`, `short_hair`, `blush`, `smile`, `open_mouth`, `closed_mouth`, `closed_eyes`, `looking_at_viewer`, `blue_eyes`, `red_eyes`, `green_eyes`, `purple_eyes`, `yellow_eyes`, `black_hair`, `blonde_hair`, `brown_hair`, `pink_hair`, `grey_hair`, `shirt`, `long_sleeves`, `dress`, `skirt`, `jacket`, `gloves`, `hat`, `ribbon`, `bow`, `hair_ornament`, `frills`, `bed`, `phone`, `pillow`, `indoors`, `window`, `holding`, `food`, `simple_background`, `white_background`, `minecraft`, `scenery`, `landscape`, `outdoors`, `sky`, `cherry_blossoms`, `flower`, `tree`, `sunset`, `night`, `water`, `mountain`, `building`, `illustration`.

```bash
python generate.py --all                          # default tag sets for InferX / meme / mc
python generate.py --tags mc cherry_blossoms      # arbitrary combination
python generate.py --tags cat_ears cat_girl bed
```

## GRAW v1 weight format

`checkpoints/universe.graw` is the authoritative weight file (little-endian, single file):

| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| 0 | 8 | `magic` | `GRAWv001` |
| 8 | 4 | `version` | `u32 = 1` |
| 12 | 4 | `flags` | bit0 = trailing 32-byte SHA-256 |
| 16 | 4 | `meta_len` | JSON metadata length |
| 20 | 4 | `meta_crc` | metadata CRC32 |
| 24 | 8 | `data_offset` | absolute payload offset (64-byte aligned) |
| 32 | `meta_len` | `meta` JSON | `format / version / created_utc / config / tags / tensors[] / data_bytes` |
| `data_offset` | `data_bytes` | tensor payload | 64-byte aligned per tensor, `f32/f16/i64/u8`, names `world.*` |
| EOF-32 | 32 | `sha256` | SHA-256 over `[0, EOF-32)` |

```bash
python -m gra.weights inspect checkpoints/universe.graw
python -m gra.weights verify  checkpoints/universe.graw
python -m gra.weights export  checkpoints/universe.gra checkpoints/universe.graw
python -m gra.weights to-native checkpoints/universe.graw checkpoints/native
```

## Vulkan native backend

`native/` implements the complete inference path in C++/Vulkan with two compute shaders:

- `nbody.comp` — the `T_phys`-step N-body rollout of the K bodies;
- `render.comp` — per-pixel gravitational weights with per-body radius, anisotropic ellipse, rotation and potential steepness, colour blending and background colour (5 storage buffers).

Multi-tag conditioning blends the per-tag body parameters and colours on the host before dispatch. No neural shader (conv/GroupNorm/FiLM) exists in the backend.

```bash
python export_native.py     # .graw -> checkpoints/native/{weights.bin,manifest.txt,config.txt,tags.txt}
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders --list-tags
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders \
    --tags "mc cherry_blossoms" --out samples/vk_out.ppm
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders --world --tags "cat_ears bed"
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders --verify --tags "mc cherry_blossoms"
```

- `--tags "a b"`: any tag combination; `--instr InferX|meme|mc`: default tag sets; `--list-tags`: print vocabulary.
- Numeric parity: `--verify` image sum and leading pixels match PyTorch `world.render(cond)` for the same input (float error ~1e-4).
- Build (MinGW g++ 15 + Vulkan SDK 1.4):
  `g++ -O2 -std=c++17 -I native/src -I <VULKAN_SDK>/Include native/src/main.cpp native/src/gra_vk.cpp -o native/build/gra_vk_cli.exe -L <VULKAN_SDK>/Lib -lvulkan-1 -static-libgcc -static-libstdc++`
- Shaders: `glslc -O --target-env=vulkan1.1 native/shaders/<name>.comp -o native/build/shaders/<name>.spv`.

## Project layout

| Module | Role |
| --- | --- |
| `config.py` | tag vocabulary, body count, training hyper-parameters, paths |
| `gra/world.py` | `GrAWorld`: differentiable N-body dynamics and analytic rendering |
| `gra/data.py` | multi-hot tag dataset (instruction anchors + corpus cache) |
| `gra/weights.py` | GRAW v1 reader/writer, verification and export CLI |
| `train.py` | parameter fitting loop, EMA, resumable state, `.graw` sync |
| `generate.py` | rendering: single tag, multi-tag, `--all` |
| `bench.py` | world/field/rendering benchmarks |
| `server.py` + `static/index.html` | realtime world viewer + callback bot |
| `export_native.py` + `native/` | export `weights.bin`/`manifest.txt`/`config.txt`/`tags.txt` and the C++/Vulkan implementation |

## Quick start

```bash
pip install -r requirements.txt

# render with the bundled GRAW weights
python generate.py --all
python generate.py --tags mc cherry_blossoms

# web viewer / callback bot
uvicorn server:app --port 8000

# native export + Vulkan rendering
python export_native.py
native/build/gra_vk_cli.exe --weights checkpoints/native --shaders native/build/shaders \
    --tags "mc cherry_blossoms" --out out.ppm

# parameter fitting
python train.py --steps 4000 --batch 16 --lr 2e-3
```

## Samples

| InferX | meme | mc |
| --- | --- | --- |
| ![InferX](samples/InferX_final.png) | ![meme](samples/meme_final.png) | ![mc](samples/mc_final.png) |
| ![InferX process](samples/InferX_process.png) | ![meme process](samples/meme_process.png) | ![mc process](samples/mc_process.png) |

## Known limitations

- 64×64 resolution; each image is a blend of `K=128` gravitational colour ellipses, so fine detail is still limited.
- Multi-tag combinations rely on linear blending of per-tag body parameters; unseen combinations generalise through that blend only.
- The Vulkan backend implements rendering; parameter fitting runs in Python/PyTorch autograd.

## License

MIT
