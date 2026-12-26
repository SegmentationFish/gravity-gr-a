import argparse

import torch
from PIL import Image, ImageDraw

from config import (
    INSTRUCTIONS, INSTRUCTION_TAGS, SAMPLES, TAG_TO_ID, TAGS,
)
from gra.weights import load_checkpoint
from gra.world import GrAWorld


def tensor_to_pil(x):
    if x.dim() == 4:
        x = x[0]
    arr = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    arr = arr.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def make_grid(frames, cols=4, thumb=128):
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + 18)), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for i, (t, img) in enumerate(frames):
        p = tensor_to_pil(img).resize((thumb, thumb), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        x, y = c * thumb, r * (thumb + 18)
        canvas.paste(p, (x, y))
        draw.text((x + 4, y + thumb + 2), f"step={t}", fill=(220, 220, 220))
    return canvas


def tags_to_cond(names):
    vec = torch.zeros(len(TAGS))
    for name in names:
        if name not in TAG_TO_ID:
            raise SystemExit(f"unknown tag '{name}'; available: {', '.join(TAGS)}")
        vec[TAG_TO_ID[name]] = 1.0
    if vec.sum() == 0:
        raise SystemExit("at least one tag is required")
    return vec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction", type=str, default="InferX", choices=INSTRUCTIONS)
    parser.add_argument("--tags", nargs="+", default=None,
                        help="multi-tag combination, e.g. --tags mc cherry_blossoms")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    SAMPLES.mkdir(parents=True, exist_ok=True)
    ckpt = load_checkpoint()
    cfg = ckpt["config"]
    world = GrAWorld(size=cfg["size"], K=cfg["K"], M=cfg.get("M") or len(TAGS),
                     T_phys=cfg["T_phys"], dt=cfg["dt"])
    world.load_state_dict(ckpt["world"]["objects"])
    world.eval()

    if args.tags:
        jobs = [("+".join(args.tags), args.tags)]
    elif args.all:
        jobs = [(name, INSTRUCTION_TAGS[name]) for name in INSTRUCTIONS]
    else:
        jobs = [(args.instruction, INSTRUCTION_TAGS[args.instruction])]

    for label, names in jobs:
        cond = tags_to_cond(names)
        with torch.no_grad():
            frames = world.render(cond, frames=True)  # [T_phys+1, 1, 3, H, W]
        final = frames[-1]
        final_path = SAMPLES / f"{label}_final.png"
        process_path = SAMPLES / f"{label}_process.png"
        tensor_to_pil(final[0]).resize((256, 256), Image.Resampling.LANCZOS).save(final_path)
        make_grid([(i, frames[i][0]) for i in range(frames.shape[0])]).save(process_path)
        print(f"{label} [{','.join(names)}]: -> {final_path}; process={process_path}; "
              f"frames={frames.shape[0]}")


if __name__ == "__main__":
    main()
