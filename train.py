"""Train GrA — pure gravitational-field fitting, no neural network.

The model is a single GrAWorld: per-tag body parameters (position, velocity, mass,
radius, anisotropy, colour) plus background colour. Training minimises the pixel MSE
between the analytically rendered image and the target image, with a small physical
regulariser; there is no UNet, no diffusion process and no neural layer stack.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from config import (
    BATCH_SIZE, CHECKPOINTS, DT_PHYS, GRAW_FILE, IMAGE_SIZE, INSTRUCTIONS,
    LEARNING_RATE, N_BODIES, REG_WEIGHT, T_PHYS, TAGS, TRAIN_STEPS, WORLD_FILE,
)
from gra.data import build_dataset
from gra.weights import export_native_from_graw, save_payload_graw
from gra.world import GrAWorld

STATE_FILE = CHECKPOINTS / "train_state.pt"
DONE_FILE = CHECKPOINTS / "train_done.json"


def _setup_log():
    """When launched by a supervisor, write stdout/stderr to GRA_LOG directly."""
    path = os.environ.get("GRA_LOG")
    if not path:
        return
    try:
        f = open(path, "a", encoding="utf-8", buffering=1)
        sys.stdout = f
        sys.stderr = f
    except OSError:
        pass


def build_config(args):
    return {
        "size": args.size, "K": N_BODIES, "M": len(TAGS), "T_phys": T_PHYS,
        "dt": DT_PHYS, "tags": TAGS, "instructions": INSTRUCTIONS,
    }


def ema_payload(ema, world, args):
    """Legacy-layout payload (world + config) from EMA parameters; no neural weights."""
    objs = {k: v.detach().cpu().clone() for k, v in ema.items()}
    return {"world": {**world.snapshot(), "objects": objs},
            "diffusion": {}, "config": build_config(args)}


def save_state(step, trained_seconds, world, opt, ema, args, last_loss):
    """Atomic save of the resumable state and a refresh of the .graw weight file."""
    payload = {
        "step": step,
        "trained_seconds": trained_seconds,
        "last_loss": last_loss,
        "world": world.state_dict(),
        "optimizer": opt.state_dict(),
        "ema": ema,
        "config": build_config(args),
        "rng": torch.get_rng_state(),
        "saved_at": time.time(),
    }
    tmp = STATE_FILE.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, STATE_FILE)
    save_payload_graw(GRAW_FILE, ema_payload(ema, world, args), extra={
        "train": {"steps": step, "trained_seconds": round(trained_seconds, 1),
                  "hours": args.hours, "last_loss": last_loss, "partial": True},
        "tags": TAGS,
    })


def _dataset_samples(dataset, max_pool=3000):
    """Sample (image [3,H,W] in [-1,1], multi-hot cond [M]) pairs from a dataset."""
    import numpy as np
    samples = []
    imgs = getattr(dataset, "imgs", None)
    tags = getattr(dataset, "tags", None)
    if imgs is not None and tags is not None:
        n = int(imgs.shape[0])
        step = max(1, n // max_pool)
        for i in range(0, n, step):
            arr = np.array(imgs[i])
            img = torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0
            samples.append((img, torch.from_numpy(tags[i].astype(np.float32))))
    anchors = getattr(dataset, "anchor_items", None)
    if anchors is None:
        anchors = getattr(dataset, "items", [])
    for img, cond in anchors:
        samples.append((img.clone(), cond.clone()))
    return samples


def warm_start(world, dataset):
    """Initialise body colours from the target images at each body's grid position.

    For every tag, the mean target image of its samples is sampled at the initial
    body positions, so the first render already carries the coarse colour layout.
    """
    samples = _dataset_samples(dataset)
    if not samples:
        return False
    S, M, K = world.size, world.M, world.K
    mu = world.mu0.detach()
    conds = torch.stack([c for _, c in samples])
    imgs = torch.stack([im for im, _ in samples])
    bg = imgs.mean(dim=(0, 2, 3)).clamp(-1.0, 1.0)
    colors = world.color.detach().clone()
    for t in range(M):
        sel = conds[:, t] > 0.5
        if not bool(sel.any()):
            continue
        target = imgs[sel].mean(0)  # (3, S, S)
        xs = ((mu[t, :, 0] + 1.0) * 0.5 * (S - 1)).round().long().clamp(1, S - 2)
        ys = ((mu[t, :, 1] + 1.0) * 0.5 * (S - 1)).round().long().clamp(1, S - 2)
        for k in range(K):
            patch = target[:, ys[k] - 1:ys[k] + 2, xs[k] - 1:xs[k] + 2]
            colors[t, k] = patch.mean(dim=(1, 2)).clamp(-1.0, 1.0)
    with torch.no_grad():
        world.color.copy_(colors)
        world.bg_rgb.copy_(bg)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hours", type=float, default=0.0,
                        help="time budget in hours (cumulative across restarts); "
                             "0 = fixed --steps mode")
    parser.add_argument("--save-every", type=float, default=300.0,
                        help="seconds between resumable state checkpoints")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(size=args.size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=True, drop_last=True
    )
    extra = ""
    if hasattr(dataset, "corpus_len"):
        extra = f" anchors={dataset.anchor_len} corpus={dataset.corpus_len}"
    print(f"dataset={type(dataset).__name__} len={len(dataset)}{extra} "
          f"batch={args.batch} steps/epoch={len(loader)}", flush=True)

    world = GrAWorld(size=args.size, K=N_BODIES, M=len(TAGS),
                     T_phys=T_PHYS, dt=DT_PHYS)
    n_params = sum(p.numel() for p in world.parameters())
    # Colours are linear in the rendered pixels, so they get a higher learning rate.
    color_params = [world.color, world.bg_rgb]
    other_params = [p for n, p in world.named_parameters() if n not in ("color", "bg_rgb")]
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr},
        {"params": color_params, "lr": args.lr * 4.0},
    ])
    ema = {k: v.detach().clone() for k, v in world.state_dict().items()}

    step, trained = 0, 0.0
    resumed = False
    if args.resume and STATE_FILE.exists():
        st = torch.load(STATE_FILE, map_location="cpu", weights_only=False)
        cfg = st.get("config", {})
        if (cfg.get("tags") != TAGS or cfg.get("K") != N_BODIES
                or "color" not in st.get("world", {}) or "log_g" not in st.get("world", {})
                or "theta" not in st.get("world", {}) or "log_pk" not in st.get("world", {})):
            print("train_state.pt uses an older architecture; ignoring it", flush=True)
        else:
            world.load_state_dict(st["world"])
            opt.load_state_dict(st["optimizer"])
            ema = {k: v.clone() for k, v in st["ema"].items()}
            step = int(st["step"])
            trained = float(st["trained_seconds"])
            if st.get("rng") is not None:
                torch.set_rng_state(st["rng"])
            resumed = True
            print(f"resumed state: step={step} trained={trained:.0f}s "
                  f"({trained / 3600:.2f}h) loss={st.get('last_loss')}", flush=True)
    if args.resume and not resumed and WORLD_FILE.exists():
        # Fallback when train_state.pt is missing: resume from the last saved weights.
        ckpt = torch.load(WORLD_FILE, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        objs = (ckpt.get("world") or {}).get("objects") or {}
        if (cfg.get("tags") == TAGS and cfg.get("K") == N_BODIES
                and "color" in objs and "log_g" in objs
                and "theta" in objs and "log_pk" in objs):
            world.load_state_dict(objs)
            ema = {k: v.detach().clone() for k, v in world.state_dict().items()}
            try:
                from gra.weights import read_graw
                _, meta = read_graw(GRAW_FILE, verify=False)
                trained = float((meta.get("train") or {}).get("trained_seconds", 0.0))
            except Exception:
                trained = 0.0
            resumed = True
            print(f"resumed weights from {WORLD_FILE} (no train_state.pt), "
                  f"trained_so_far={trained:.0f}s", flush=True)
    if not resumed:
        if warm_start(world, dataset):
            ema = {k: v.detach().clone() for k, v in world.state_dict().items()}
            print("warm start: body colours initialised from target images", flush=True)
        print(f"fresh gravitational world: {n_params:,} physical parameters "
              f"({len(TAGS)} tags x {N_BODIES} bodies), no neural network", flush=True)

    target_seconds = args.hours * 3600.0 if args.hours > 0 else None
    step_limit = args.steps if target_seconds is None else 10 ** 9
    if target_seconds is not None:
        print(f"time budget: {args.hours}h total, already trained {trained / 3600:.2f}h, "
              f"save every {args.save_every:.0f}s", flush=True)

    def lr_at(progress):
        progress = min(1.0, max(0.0, progress))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    t0 = time.time()
    last_save = t0
    last_loss = None
    stop_reason = "steps"
    while step < step_limit:
        for x0, cond in loader:
            now = time.time()
            elapsed_total = trained + (now - t0)
            if target_seconds is not None and elapsed_total >= target_seconds:
                stop_reason = "hours"
                break
            if target_seconds is not None:
                lr = lr_at(elapsed_total / target_seconds)
                opt.param_groups[0]["lr"] = lr
                opt.param_groups[1]["lr"] = lr * 4.0
            pred = world.render(cond, frac=1.0)
            loss = F.mse_loss(pred, x0) + REG_WEIGHT * world.regularize(cond)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for k, v in world.state_dict().items():
                    ema[k].mul_(0.999).add_(v, alpha=0.001)
            step += 1
            last_loss = float(loss.item())
            if step == 1 or step % 100 == 0:
                elapsed = trained + (time.time() - t0)
                print(f"step {step} loss={last_loss:.5f} "
                      f"trained={elapsed:.0f}s ({elapsed / 3600:.2f}h) "
                      f"lr={opt.param_groups[0]['lr']:.2e}", flush=True)
            if time.time() - last_save >= args.save_every:
                trained_now = trained + (time.time() - t0)
                save_state(step, trained_now, world, opt, ema, args, last_loss)
                trained, t0, last_save = trained_now, time.time(), time.time()
                print(f"[ckpt] step={step} trained={trained:.0f}s state saved", flush=True)
        else:
            continue
        break
    if step >= step_limit:
        stop_reason = "steps"

    trained_total = trained + (time.time() - t0)
    world.load_state_dict(ema)
    payload = {"world": world.snapshot(), "diffusion": {}, "config": build_config(args)}
    tmp = WORLD_FILE.with_suffix(".gra.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, WORLD_FILE)
    save_payload_graw(GRAW_FILE, payload, extra={
        "train": {"steps": step, "trained_seconds": round(trained_total, 1),
                  "hours": args.hours, "last_loss": last_loss,
                  "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "tags": TAGS,
    })
    save_state(step, trained_total, world, opt, ema, args, last_loss)
    try:
        n_native = export_native_from_graw(GRAW_FILE, CHECKPOINTS / "native")
        print(f"exported native weights: {n_native} tensors -> {CHECKPOINTS / 'native'}",
              flush=True)
    except Exception as exc:
        print("native export skipped:", exc, flush=True)
    print(f"saved: {WORLD_FILE} + {GRAW_FILE}", flush=True)
    print(f"stop_reason={stop_reason} steps={step} trained={trained_total:.0f}s "
          f"({trained_total / 3600:.2f}h) last_loss={last_loss}", flush=True)

    if target_seconds is not None and trained_total >= target_seconds:
        done = {
            "completed": True,
            "hours": args.hours,
            "steps": step,
            "trained_seconds": round(trained_total, 1),
            "last_loss": last_loss,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "world_file": str(WORLD_FILE),
            "graw_file": str(GRAW_FILE),
        }
        tmp_done = DONE_FILE.with_suffix(".json.tmp")
        tmp_done.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_done, DONE_FILE)
        print("marked training complete:", DONE_FILE, flush=True)


if __name__ == "__main__":
    _setup_log()
    main()
