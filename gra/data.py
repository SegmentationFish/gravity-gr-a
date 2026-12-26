import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import (
    IMAGE_SIZE, INSTRUCTIONS, INSTRUCTION_TAGS, REFERENCE_IMAGES, ROOT,
    TAG_TO_ID, TAGS,
)


def load_square(path, size):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class InstructionDataset(Dataset):
    """Anchor reference image (weighted) plus curated Danbooru images per instruction.

    Each sample carries a multi-hot tag vector over config.TAGS: the instruction's
    default tags union the per-image tags recorded by fetch_data.py (tags.json).
    """

    def __init__(self, size=IMAGE_SIZE, augment=True, repeats=48, anchor_weight=8):
        self.size, self.augment, self.repeats = size, augment, repeats
        self.n_tags = len(TAGS)
        self.inferx_id = TAG_TO_ID["InferX"]
        manifest_path = ROOT / "data" / "selected.json"
        manifest = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.items = []
        for name in INSTRUCTIONS:
            anchor_cond = self._cond(name, None)
            anchor = self._load(REFERENCE_IMAGES[name], size)
            for _ in range(anchor_weight):
                self.items.append((anchor, anchor_cond))
            tags_map = self._load_tags(name)
            for fname in manifest.get(name, []):
                path = ROOT / "data" / "raw" / name / fname
                if path.exists():
                    cond = self._cond(name, tags_map.get(path.stem))
                    self.items.append((self._load(str(path), size), cond))

    @staticmethod
    def _load_tags(name):
        path = ROOT / "data" / "raw" / name / "tags.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _cond(self, instruction, image_tags):
        vec = torch.zeros(self.n_tags)
        for tag in INSTRUCTION_TAGS.get(instruction, [instruction]):
            if tag in TAG_TO_ID:
                vec[TAG_TO_ID[tag]] = 1.0
        for tag in (image_tags or []):
            if tag in TAG_TO_ID:
                vec[TAG_TO_ID[tag]] = 1.0
        return vec

    @staticmethod
    def _load(path, size):
        arr = np.asarray(load_square(path, size), dtype=np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1) / 127.5 - 1.0

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, index):
        img, cond = self.items[index % len(self.items)]
        img = img.clone()
        if self.augment:
            if cond[self.inferx_id] < 0.5 and torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            gain = 1.0 + (torch.rand(3, 1, 1) - 0.5) * 0.04
            bias = (torch.rand(3, 1, 1) - 0.5) * 0.015
            img = (img * gain + bias).clamp(-1.0, 1.0)
        return img, cond.clone()


class MultiTagDataset(Dataset):
    """Weighted instruction anchors + multi-tag corpus cache (data/corpus_train).

    Cache layout: images.npy (N, 64, 64, 3) uint8, tags.npy (N, len(TAGS)) uint8.
    Each corpus image is conditioned on its real Danbooru tag multi-hot vector.
    """

    def __init__(self, size=IMAGE_SIZE, augment=True, anchor_weight=8, cache_dir=None):
        self.size, self.augment = size, augment
        self.inferx_id = TAG_TO_ID["InferX"]
        cache = Path(cache_dir) if cache_dir else (ROOT / "data" / "corpus_train")
        self.cache = cache
        self.imgs = np.load(cache / "images.npy", mmap_mode="r")
        self.tags = np.load(cache / "tags.npy")
        self.corpus_len = int(self.imgs.shape[0])
        anchors = InstructionDataset(size=size, augment=False, repeats=1, anchor_weight=1)
        self.anchor_items = []
        for img, cond in anchors.items:
            for _ in range(anchor_weight):
                self.anchor_items.append((img, cond))
        self.anchor_len = len(self.anchor_items)

    def __len__(self):
        return self.anchor_len + self.corpus_len

    def __getitem__(self, index):
        if index < self.anchor_len:
            img, cond = self.anchor_items[index]
            img, cond = img.clone(), cond.clone()
        else:
            i = index - self.anchor_len
            arr = np.array(self.imgs[i])
            img = torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0
            cond = torch.from_numpy(self.tags[i].astype(np.float32))
        if self.augment:
            if cond[self.inferx_id] < 0.5 and torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            gain = 1.0 + (torch.rand(3, 1, 1) - 0.5) * 0.04
            bias = (torch.rand(3, 1, 1) - 0.5) * 0.015
            img = (img * gain + bias).clamp(-1.0, 1.0)
        return img, cond


def build_dataset(size=IMAGE_SIZE, **kwargs):
    """Use the multi-tag corpus cache when present, otherwise the instruction dataset."""
    if (ROOT / "data" / "corpus_train" / "meta.json").exists():
        return MultiTagDataset(size=size, **kwargs)
    return InstructionDataset(size=size, **kwargs)
