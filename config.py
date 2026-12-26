from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
CHECKPOINTS = ROOT / "checkpoints"

INSTRUCTIONS = ["InferX", "meme", "mc"]
INSTRUCTION_TO_ID = {name: i for i, name in enumerate(INSTRUCTIONS)}
ID_TO_INSTRUCTION = {i: name for name, i in INSTRUCTION_TO_ID.items()}

# Multi-tag conditioning: every sample is a multi-hot vector over TAGS.
# First three entries are the primary instruction tags; the rest are content tags
# covering the Danbooru corpus vocabulary.
TAGS = [
    "InferX", "meme", "mc",                                    # 0-2 primary instruction tags
    "cat_ears", "cat_tail", "cat_girl", "animal_ears",         # cat / kemonomimi
    "1girl", "solo", "long_hair", "smile", "blush",            # character
    "bed", "phone", "pillow", "indoors", "window",             # indoor / objects
    "minecraft", "scenery", "landscape", "outdoors", "sky",    # scene
    "cherry_blossoms", "flower", "tree", "sunset", "night",    # nature
    "water", "mountain", "building", "food", "illustration",   # misc
]
CONTENT_TAGS = [t for t in TAGS if t not in ("InferX", "meme", "mc")]
TAG_TO_ID = {tag: i for i, tag in enumerate(TAGS)}
# Default tag set for each instruction (anchor images + fallback for images without metadata).
INSTRUCTION_TAGS = {
    "InferX": ["InferX"],
    "meme": ["meme", "cat_ears", "cat_girl"],
    "mc": ["mc", "minecraft", "scenery", "cherry_blossoms"],
}
# Which legacy instruction row a tag inherits from when migrating old checkpoints.
_MEME_TAGS = {"cat_ears", "cat_tail", "cat_girl", "animal_ears", "1girl", "solo",
              "long_hair", "smile", "blush", "bed", "phone", "pillow", "indoors",
              "window", "food", "illustration"}
_MC_TAGS = {"minecraft", "scenery", "landscape", "outdoors", "sky", "cherry_blossoms",
            "flower", "tree", "sunset", "night", "water", "mountain", "building"}
TAG_PARENT = {"InferX": "InferX", "meme": "meme", "mc": "mc"}
TAG_PARENT.update({t: "meme" for t in _MEME_TAGS})
TAG_PARENT.update({t: "mc" for t in _MC_TAGS})

REFERENCE_DIR = ROOT / "data" / "reference"
REFERENCE_IMAGES = {
    "InferX": str(REFERENCE_DIR / "InferX.png"),
    "meme": str(REFERENCE_DIR / "meme.png"),
    "mc": str(REFERENCE_DIR / "mc.png"),
}

IMAGE_SIZE = 64
N_BODIES = 48
T_PHYS = 8
DT_PHYS = 0.15

BATCH_SIZE = 16
TRAIN_STEPS = 4000
LEARNING_RATE = 2e-3
REG_WEIGHT = 0.002

WORLD_FILE = CHECKPOINTS / "universe.gra"
GRAW_FILE = CHECKPOINTS / "universe.graw"
