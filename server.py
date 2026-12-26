"""GrA World backend: realtime world-evolution WebUI + VK Callback API bot."""
import asyncio
import base64
import io
import json
import os
import queue
import threading
import time
from pathlib import Path

import httpx
import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from config import (
    CHECKPOINTS, INSTRUCTIONS, INSTRUCTION_TAGS, SAMPLES, TAG_TO_ID, TAGS,
)
from gra.weights import load_checkpoint
from gra.world import GrAWorld

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"

VK_TOKEN = os.environ.get("VK_TOKEN", "")
VK_CONFIRMATION = os.environ.get("VK_CONFIRMATION", "gra-confirmation")
VK_API_VERSION = os.environ.get("VK_API_VERSION", "5.199")
VK_API = "https://api.vk.com/method"

app = FastAPI(title="GrA World")
state = {}


def load_model():
    if state.get("model") is not None:
        return
    ckpt = load_checkpoint()
    cfg = ckpt["config"]
    world = GrAWorld(size=cfg["size"], K=cfg["K"], M=cfg.get("M") or len(TAGS),
                     T_phys=cfg["T_phys"], dt=cfg["dt"])
    world.load_state_dict(ckpt["world"]["objects"])
    world.eval()
    state.update(world=world, model=world, cfg=cfg)
    print(f"[GrA] loaded world: {sum(p.numel() for p in world.parameters()):,} "
          f"physical params (no neural network)", flush=True)


def tensor_to_png_bytes(x, scale=4):
    if x.dim() == 4:
        x = x[0]
    arr = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    img = Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def b64(data):
    return base64.b64encode(data).decode("ascii")


def cond_for(names):
    vec = torch.zeros(1, len(TAGS))
    for name in names:
        if name not in TAG_TO_ID:
            raise ValueError(f"unknown tag: {name}")
        vec[0, TAG_TO_ID[name]] = 1.0
    return vec


def resolve_tags(text):
    """Find tag names in free text: 'mc+cherry_blossoms', 'meme cat_ears', 'InferX'."""
    low = " " + (text or "").lower().replace("+", " ").replace(",", " ") + " "
    names = []
    if "inferx" in low:
        names.append("InferX")
    for tag in TAGS:
        if tag == "InferX":
            continue
        t = tag.lower()
        if t == "mc":
            if " mc " in low and "mc" not in names:
                names.append("mc")
        elif f" {t} " in low or f" {t.replace('_', ' ')} " in low:
            if tag not in names:
                names.append(tag)
    return names or None


def match_instruction(text):
    names = resolve_tags(text)
    return "+".join(names) if names else None


@app.get("/")
def index():
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/world")
def api_world():
    load_model()
    world, cfg = state["world"], state["cfg"]
    with torch.no_grad():
        traj = {}
        for name in INSTRUCTIONS:
            t = world.evolve(cond_for(INSTRUCTION_TAGS[name]))
            traj[name] = t[:, 0].tolist()
        fmap, _ = world.field(cond_for(INSTRUCTION_TAGS["InferX"]), 0.0)
        small = fmap[0, 0].view(32, 2, 32, 2).mean((1, 3))
        return {
            "instructions": INSTRUCTIONS,
            "tags": TAGS,
            "instruction_tags": INSTRUCTION_TAGS,
            "traj": traj,
            "field": [[round(float(v), 4) for v in row] for row in small.tolist()],
            "params": {
                "K": world.K, "T_phys": world.T_phys, "dt": world.dt,
                "masses": [[round(float(v), 3) for v in row] for row in world.masses().detach().tolist()],
                "radii": [[round(float(v), 3) for v in row] for row in world.radii().detach().tolist()],
                "decay": round(float(world.decay()), 3),
            },
            "config": cfg,
            "n_params": int(sum(p.numel() for p in state["model"].parameters())),
        }


@app.get("/api/generate")
def api_generate(instruction: str = "InferX", cfg_scale: float = 3.0, strength: float = 0.0):
    load_model()
    names = resolve_tags(instruction)
    if not names:
        return {"error": f"unknown tags: {instruction}; available: {', '.join(TAGS)}"}
    world = state["world"]
    cond = cond_for(names)
    with torch.no_grad():
        frames = world.render(cond, frames=True)  # [T_phys+1, 1, 3, H, W]
    SAMPLES.mkdir(parents=True, exist_ok=True)
    label = "_".join(names)
    png = tensor_to_png_bytes(frames[-1], 4)
    (SAMPLES / f"web_{label}_final.png").write_bytes(png)
    return {
        "instruction": "+".join(names),
        "tags": names,
        "final": b64(png),
        "frames": [{"t": i, "img": b64(tensor_to_png_bytes(frames[i], 4))}
                   for i in range(frames.shape[0])],
    }


async def _stream(instruction, cfg_scale, strength):
    load_model()
    world = state["world"]
    names = resolve_tags(instruction) or INSTRUCTION_TAGS["InferX"]
    cond = cond_for(names)
    with torch.no_grad():
        frames = world.render(cond, frames=True)
        traj = world.evolve(cond)[:, 0].tolist()
    q: queue.Queue = queue.Queue()
    n_frames = int(frames.shape[0])

    def worker():
        try:
            for step in range(n_frames):
                frac = step / max(1, n_frames - 1)
                q.put(("frame", {
                    "t": step, "frac": round(frac, 4),
                    "stars": [[round(v, 4) for v in s] for s in traj[step]],
                    "img": b64(tensor_to_png_bytes(frames[step], 4)),
                }))
            q.put(("done", {"t": n_frames - 1,
                            "stars": [[round(v, 4) for v in s] for s in traj[-1]]}))
        except Exception as exc:
            q.put(("error", {"message": str(exc)}))

    threading.Thread(target=worker, daemon=True).start()
    while True:
        kind, payload = await asyncio.to_thread(q.get)
        yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
        if kind in ("done", "error"):
            break


@app.get("/api/stream")
async def api_stream(instruction: str = "InferX", cfg_scale: float = 3.0, strength: float = 0.0):
    if not resolve_tags(instruction):
        return {"error": f"unknown tags: {instruction}; available: {', '.join(TAGS)}"}
    return StreamingResponse(_stream(instruction, cfg_scale, strength),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def vk_api_call(client, method, data):
    data = dict(data)
    data.update({"access_token": VK_TOKEN, "v": VK_API_VERSION})
    resp = await client.post(f"{VK_API}/{method}", data=data)
    return resp.json()


async def vk_send_message(peer_id, text):
    if not VK_TOKEN:
        print(f"[VK mock] peer={peer_id} text={text}", flush=True)
        return
    async with httpx.AsyncClient(timeout=30) as client:
        await vk_api_call(client, "messages.send", {
            "peer_id": peer_id, "message": text,
            "random_id": int(time.time() * 1000) % 2147483647,
        })


async def vk_generate_and_reply(peer_id, names):
    load_model()
    world = state["world"]
    cond = cond_for(names)
    label = "+".join(names)
    with torch.no_grad():
        img = world.render(cond)[0]
    png = tensor_to_png_bytes(img, 4)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    (SAMPLES / f"vk_{'_'.join(names)}.png").write_bytes(png)
    if not VK_TOKEN:
        print(f"[VK mock] generated {label} for peer={peer_id} -> samples/vk_{'_'.join(names)}.png", flush=True)
        return
    async with httpx.AsyncClient(timeout=60) as client:
        srv = await vk_api_call(client, "photos.getMessagesUploadServer", {"peer_id": peer_id})
        upload_url = srv["response"]["upload_url"]
        up = await client.post(upload_url, files={"photo": ("gra.png", png, "image/png")})
        up_data = up.json()
        saved = await vk_api_call(client, "photos.saveMessagesPhoto", {
            "photo": up_data["photo"], "server": up_data["server"], "hash": up_data["hash"],
        })
        photo = saved["response"][0]
        attachment = f"photo{photo['owner_id']}_{photo['id']}"
        await vk_api_call(client, "messages.send", {
            "peer_id": peer_id, "message": f"GrA 已生成: {label}",
            "attachment": attachment, "random_id": int(time.time() * 1000) % 2147483647,
        })


@app.post("/vk/callback")
async def vk_callback(request: Request):
    data = await request.json()
    kind = data.get("type")
    if kind == "confirmation":
        return PlainTextResponse(VK_CONFIRMATION)
    if kind == "message_new":
        obj = data.get("object", {})
        msg = obj.get("message", obj)
        text = (msg.get("text") or "").strip()
        peer_id = msg.get("peer_id") or msg.get("from_id")
        names = resolve_tags(text)
        if peer_id and names:
            asyncio.create_task(vk_generate_and_reply(peer_id, names))
        elif peer_id:
            asyncio.create_task(vk_send_message(
                peer_id, "可用 tag: " + " / ".join(TAGS) + "，可用 + 组合，如 mc+cherry_blossoms"))
    return PlainTextResponse("ok")


@app.get("/api/health")
def health():
    return {"status": "ok", "loaded": state.get("model") is not None, "vk_token": bool(VK_TOKEN)}


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
