from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
CHECKPOINTS = ROOT / "checkpoints"

INSTRUCTIONS = ["InferX", "meme", "mc"]
INSTRUCTION_TO_ID = {name: i for i, name in enumerate(INSTRUCTIONS)}
ID_TO_INSTRUCTION = {i: name for name, i in INSTRUCTION_TO_ID.items()}

# Multi-tag conditioning: every sample is a multi-hot vector over TAGS.
# First three entries are the primary instruction tags; the rest are content tags
# covering the Danbooru corpus vocabulary (64 tags in total).
TAGS = [
    "InferX", "meme", "mc",                                    # 0-2 primary instruction tags
    "cat_ears", "cat_tail", "cat_girl", "animal_ears", "tail",  # cat / kemonomimi
    "1girl", "1boy", "solo", "multiple_girls",                 # character
    "long_hair", "short_hair", "blush", "smile", "open_mouth", "closed_mouth",
    "closed_eyes", "looking_at_viewer",
    "blue_eyes", "red_eyes", "green_eyes", "purple_eyes", "yellow_eyes",
    "black_hair", "blonde_hair", "brown_hair", "pink_hair", "grey_hair",
    "shirt", "long_sleeves", "dress", "skirt", "jacket", "gloves", "hat",
    "ribbon", "bow", "hair_ornament", "frills",                # outfit / objects
    "bed", "phone", "pillow", "indoors", "window", "holding", "food",
    "simple_background", "white_background", "minecraft",     # scene / background
    "scenery", "landscape", "outdoors", "sky", "cherry_blossoms", "flower",
    "tree", "sunset", "night", "water", "mountain", "building", "illustration",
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
_MC_TAGS = {"minecraft", "scenery", "landscape", "outdoors", "sky", "cherry_blossoms",
            "flower", "tree", "sunset", "night", "water", "mountain", "building",
            "simple_background", "white_background", "illustration"}
_MEME_TAGS = set(CONTENT_TAGS) - _MC_TAGS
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
N_BODIES = 128
T_PHYS = 8
DT_PHYS = 0.15

BATCH_SIZE = 16
TRAIN_STEPS = 4000
LEARNING_RATE = 1e-2
REG_WEIGHT = 0.002

WORLD_FILE = CHECKPOINTS / "universe.gra"
GRAW_FILE = CHECKPOINTS / "universe.graw"
