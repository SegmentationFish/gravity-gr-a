"""Benchmark: gravitational field / rendering speed of the pure-physics model."""
import time

import torch

from config import INSTRUCTION_TAGS, TAG_TO_ID, TAGS
from gra.weights import load_checkpoint
from gra.world import GrAWorld


def load():
    ckpt = load_checkpoint()
    cfg = ckpt["config"]
    world = GrAWorld(size=cfg["size"], K=cfg["K"], M=cfg.get("M") or len(TAGS),
                     T_phys=cfg["T_phys"], dt=cfg["dt"])
    world.load_state_dict(ckpt["world"]["objects"])
    world.eval()
    return world, cfg


def main():
    world, cfg = load()
    cond = torch.zeros(1, len(TAGS))
    for tag in INSTRUCTION_TAGS["InferX"]:
        cond[0, TAG_TO_ID[tag]] = 1.0

    with torch.no_grad():
        t0 = time.time()
        for _ in range(50):
            world.field(cond, 0.5)
        field_ms = (time.time() - t0) / 50 * 1000

        world.render(cond)  # warmup
        t0 = time.time()
        for _ in range(50):
            world.render(cond)
        render_ms = (time.time() - t0) / 50 * 1000

        t0 = time.time()
        world.render(cond, frames=True)
        frames_ms = (time.time() - t0) * 1000

    print(f"world.field per call:        {field_ms:.2f} ms")
    print(f"world.render (image):        {render_ms:.2f} ms")
    print(f"world.render (all frames):   {frames_ms:.2f} ms")
    print(f"physical parameters:         {sum(p.numel() for p in world.parameters()):,} "
          f"(no neural network)")


if __name__ == "__main__":
    main()
