"""GRAW v1: GrA's native binary weight format (single file, framework-independent).

Layout (little-endian):
    [0:8]    magic        b"GRAWv001"
    [8:12]   version      u32 = 1
    [12:16]  flags        u32  (bit0 = trailing sha256 of bytes [0:trailer))
    [16:20]  meta_len     u32  (JSON meta byte length)
    [20:24]  meta_crc     u32  (zlib.crc32 of meta JSON bytes)
    [24:32]  data_offset  u64  (absolute, 64-byte aligned)
    [32:32+meta_len]      meta JSON (UTF-8):
        {"format": "graw", "version": 1, "created_utc": "...", "config": {...},
         "tensors": [{"name", "dtype", "shape", "offset", "nbytes", "crc32"}, ...],
         "data_bytes": int}
    [data_offset : data_offset+data_bytes]  tensor payloads, each 64-byte aligned
    [trailer]  32-byte sha256 over bytes [0:trailer) when flags bit0 is set

Tensor names use the same convention as the native exporter:
    "world.<param>"  -> checkpoint["world"]["objects"][param]
    "unet.<param>"   -> checkpoint["diffusion"][param]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"GRAWv001"
VERSION = 1
HEADER = struct.Struct("<8sIIIIQ")  # magic, version, flags, meta_len, meta_crc, data_offset
ALIGN = 64
FLAG_SHA256 = 1

DTYPES = {
    "f32": (np.dtype("<f4"), 4),
    "f16": (np.dtype("<f2"), 2),
    "i64": (np.dtype("<i8"), 8),
    "u8": (np.dtype("u1"), 1),
}


def _pad(n: int) -> int:
    return (-n) % ALIGN


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.dtype == np.float64:
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def _dtype_name(dtype: np.dtype) -> str:
    if dtype == np.dtype("<f4") or dtype == np.dtype("float32"):
        return "f32"
    if dtype == np.dtype("<f2") or dtype == np.dtype("float16"):
        return "f16"
    if dtype == np.dtype("<i8") or dtype == np.dtype("int64"):
        return "i64"
    if dtype == np.dtype("u1") or dtype == np.dtype("uint8"):
        return "u8"
    raise ValueError(f"unsupported dtype: {dtype}")


def write_graw(path, tensors: dict, config: dict, extra: dict | None = None) -> dict:
    """Write tensors to a single .graw file atomically. Returns the header meta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    entries, blobs, offset = [], [], 0
    for name in names:
        arr = _to_numpy(tensors[name])
        dtype = _dtype_name(arr.dtype)
        raw = arr.astype(DTYPES[dtype][0], copy=False).tobytes()
        entries.append({
            "name": name,
            "dtype": dtype,
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": len(raw),
            "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
        })
        blobs.append(raw)
        offset += len(raw) + _pad(offset + len(raw))
    data_bytes = offset
    meta = {
        "format": "graw",
        "version": VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": config or {},
        "tensors": entries,
        "data_bytes": data_bytes,
    }
    if extra:
        meta.update(extra)
    meta_bytes = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
    data_offset = HEADER.size + len(meta_bytes)
    data_offset += _pad(data_offset)
    header = HEADER.pack(MAGIC, VERSION, FLAG_SHA256, len(meta_bytes),
                         zlib.crc32(meta_bytes) & 0xFFFFFFFF, data_offset)

    tmp = path.with_suffix(path.suffix + ".tmp")
    hasher = hashlib.sha256()
    with open(tmp, "wb") as f:
        head = header + meta_bytes + b"\x00" * (data_offset - HEADER.size - len(meta_bytes))
        f.write(head)
        hasher.update(head)
        for raw, entry in zip(blobs, entries):
            pad = entry["offset"] + entry["nbytes"] - (entry["offset"] + len(raw))
            # pad is relative to the padded offset bookkeeping; write raw then align cursor
            f.write(raw)
            cur = entry["offset"] + len(raw)
            fill = _pad(cur)
            if fill:
                f.write(b"\x00" * fill)
            hasher.update(raw)
            hasher.update(b"\x00" * fill)
        f.write(hasher.digest())
    tmp.replace(path)
    return meta


def read_graw(path, verify: bool = True) -> tuple[dict, dict]:
    """Read a .graw file. Returns (tensors: dict[name, np.ndarray], meta)."""
    path = Path(path)
    blob = path.read_bytes()
    if len(blob) < HEADER.size:
        raise ValueError(f"{path}: truncated graw file")
    magic, version, flags, meta_len, meta_crc, data_offset = HEADER.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version != VERSION:
        raise ValueError(f"{path}: unsupported graw version {version}")
    meta_bytes = blob[HEADER.size:HEADER.size + meta_len]
    if (zlib.crc32(meta_bytes) & 0xFFFFFFFF) != meta_crc:
        raise ValueError(f"{path}: meta crc mismatch")
    meta = json.loads(meta_bytes.decode("utf-8"))
    if data_offset < HEADER.size + meta_len or data_offset > len(blob):
        raise ValueError(f"{path}: bad data_offset")
    if flags & FLAG_SHA256:
        trailer = len(blob) - 32
        if trailer < data_offset:
            raise ValueError(f"{path}: missing sha256 trailer")
        if hashlib.sha256(blob[:trailer]).digest() != blob[trailer:]:
            raise ValueError(f"{path}: sha256 mismatch")
    tensors = {}
    for entry in meta["tensors"]:
        start = data_offset + entry["offset"]
        end = start + entry["nbytes"]
        if end > len(blob):
            raise ValueError(f"{path}: tensor {entry['name']} out of range")
        raw = blob[start:end]
        if verify and (zlib.crc32(raw) & 0xFFFFFFFF) != entry["crc32"]:
            raise ValueError(f"{path}: tensor {entry['name']} crc mismatch")
        dtype = DTYPES[entry["dtype"]][0]
        arr = np.frombuffer(raw, dtype=dtype).reshape(entry["shape"]).copy()
        tensors[entry["name"]] = arr
    return tensors, meta


def payload_to_tensors(payload: dict) -> dict:
    """Convert a train.py/universe.gra payload into flat named numpy tensors."""
    tensors = {}
    world = payload.get("world") or {}
    for k, v in (world.get("objects") or {}).items():
        tensors["world." + k] = _to_numpy(v)
    diffusion = payload.get("diffusion") or {}
    for k, v in diffusion.items():
        tensors["unet." + k] = _to_numpy(v)
    return tensors


def tensors_to_payload(tensors: dict, meta: dict) -> dict:
    """Rebuild the legacy checkpoint dict layout from flat graw tensors."""
    cfg = dict(meta.get("config") or {})
    world_objs, diffusion = {}, {}
    for name, arr in tensors.items():
        if name.startswith("world."):
            world_objs[name[len("world."):]] = arr
        elif name.startswith("unet."):
            diffusion[name[len("unet."):]] = arr
    payload = {
        "world": {
            "arch": "GrAWorld",
            "size": cfg.get("size"),
            "K": cfg.get("K"),
            "M": cfg.get("M") or len(cfg.get("tags") or cfg.get("instructions", [])),
            "T_phys": cfg.get("T_phys"),
            "dt": cfg.get("dt"),
            "objects": world_objs,
        },
        "diffusion": diffusion,
        "config": cfg,
        "meta": {k: v for k, v in meta.items() if k not in ("tensors",)},
    }
    return payload


def save_payload_graw(path, payload: dict, extra: dict | None = None) -> dict:
    """Save a train.py payload (world + diffusion + config) as .graw."""
    return write_graw(path, payload_to_tensors(payload), payload.get("config", {}), extra)


def load_graw_payload(path, as_torch: bool = True) -> dict:
    """Load a .graw file into the legacy checkpoint layout (torch tensors by default)."""
    tensors, meta = read_graw(path)
    payload = tensors_to_payload(tensors, meta)
    if as_torch:
        import torch
        for k, v in payload["world"]["objects"].items():
            payload["world"]["objects"][k] = torch.from_numpy(v)
        for k, v in payload["diffusion"].items():
            payload["diffusion"][k] = torch.from_numpy(v)
    return payload


def load_checkpoint(path=None, prefer_graw: bool = True) -> dict:
    """Load weights in legacy checkpoint layout; prefers .graw, falls back to .gra."""
    import torch
    from config import GRAW_FILE, WORLD_FILE

    candidates = []
    if path is not None:
        candidates.append(Path(path))
    else:
        if prefer_graw:
            candidates.append(GRAW_FILE)
        candidates.append(WORLD_FILE)
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".graw":
            return load_graw_payload(p, as_torch=True)
        return torch.load(p, map_location="cpu", weights_only=False)
    raise FileNotFoundError(f"no checkpoint found: {[str(c) for c in candidates]}")


def export_native_from_graw(graw_path, out_dir) -> int:
    """Write weights.bin / manifest.txt / config.txt / tags.txt for the C++/Vulkan backend."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors, meta = read_graw(graw_path)
    cfg = meta.get("config") or {}
    tags = meta.get("tags") or cfg.get("tags") or cfg.get("instructions") or []
    lines, offset = [], 0
    with open(out / "weights.bin", "wb") as f:
        for name in sorted(tensors):
            arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
            f.write(arr.tobytes())
            shape = " ".join(str(d) for d in arr.shape)
            lines.append(f"{name} {arr.ndim} {shape} {offset} {arr.nbytes}")
            offset += arr.nbytes
    (out / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg_lines = [f"{k} {cfg[k]}" for k in ("size", "T", "base", "K", "T_phys", "dt") if k in cfg]
    cfg_lines.append(f"M {len(tags) if tags else cfg.get('M', 0)}")
    (out / "config.txt").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
    (out / "tags.txt").write_text("\n".join(tags) + "\n", encoding="utf-8")
    return len(tensors)


def inspect(path) -> dict:
    tensors, meta = read_graw(path, verify=False)
    params = sum(int(np.prod(t.shape)) for t in tensors.values())
    return {
        "path": str(path),
        "format": meta.get("format"),
        "version": meta.get("version"),
        "created_utc": meta.get("created_utc"),
        "config": meta.get("config"),
        "num_tensors": len(tensors),
        "num_params": params,
        "data_bytes": meta.get("data_bytes"),
        "file_bytes": Path(path).stat().st_size,
        "extra": {k: v for k, v in meta.items()
                  if k not in ("format", "version", "created_utc", "config", "tensors", "data_bytes")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="GRAW v1 weight format tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect"); p.add_argument("path")
    p = sub.add_parser("verify"); p.add_argument("path")
    p = sub.add_parser("export"); p.add_argument("src"); p.add_argument("dst")
    p = sub.add_parser("to-native"); p.add_argument("src"); p.add_argument("out_dir")
    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        print(json.dumps(inspect(args.path), ensure_ascii=False, indent=2))
    elif args.cmd == "verify":
        tensors, meta = read_graw(args.path, verify=True)
        print(f"OK: {args.path}: {len(tensors)} tensors, sha256+crc verified")
    elif args.cmd == "export":
        src = Path(args.src)
        if src.suffix == ".graw":
            payload = load_graw_payload(src, as_torch=False)
            meta = write_graw(args.dst, payload_to_tensors(payload), payload["config"])
        else:
            import torch
            payload = torch.load(src, map_location="cpu", weights_only=False)
            meta = save_payload_graw(args.dst, payload)
        print(f"wrote {args.dst}: {len(meta['tensors'])} tensors, "
              f"{meta['data_bytes'] / 1024**2:.2f} MB data")
    elif args.cmd == "to-native":
        n = export_native_from_graw(args.src, args.out_dir)
        print(f"exported {n} tensors -> {args.out_dir}")


if __name__ == "__main__":
    main()
