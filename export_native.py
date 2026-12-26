"""Export the checkpoint (.graw preferred, .gra fallback) into raw float32 tensors
for the C++/Vulkan backend: weights.bin + manifest.txt + config.txt."""
import numpy as np

from config import CHECKPOINTS, GRAW_FILE, WORLD_FILE
from gra.weights import export_native_from_graw, load_checkpoint, payload_to_tensors

OUT = CHECKPOINTS / "native"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if GRAW_FILE.exists():
        n = export_native_from_graw(GRAW_FILE, OUT)
        print(f"exported {n} tensors from {GRAW_FILE.name} -> {OUT}")
        return
    ckpt = load_checkpoint(WORLD_FILE)
    cfg = ckpt["config"]
    tensors = payload_to_tensors(ckpt)

    lines = []
    offset = 0
    with open(OUT / "weights.bin", "wb") as f:
        for name in sorted(tensors):
            arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
            f.write(arr.tobytes())
            shape = " ".join(str(d) for d in arr.shape)
            lines.append(f"{name} {arr.ndim} {shape} {offset} {arr.nbytes}")
            offset += arr.nbytes
    (OUT / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tags = cfg.get("tags") or cfg.get("instructions") or []
    cfg_lines = [f"{k} {cfg[k]}" for k in ("size", "T", "base", "K", "T_phys", "dt") if k in cfg]
    cfg_lines.append(f"M {len(tags) if tags else cfg.get('M', 0)}")
    (OUT / "config.txt").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
    (OUT / "tags.txt").write_text("\n".join(tags) + "\n", encoding="utf-8")
    print(f"exported {len(tensors)} tensors, {offset / 1024**2:.2f} MB -> {OUT}")


if __name__ == "__main__":
    main()
