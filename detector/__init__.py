"""Weight-only checkpoint detection. No model dependencies for replay."""

MODELS = {
    "llama": ("RedHatAI/Llama-3.1-8B-Instruct", "models/Llama-3.1-8B-Instruct"),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "models/Qwen2.5-7B-Instruct"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "models/detector/mistral"),
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "models/detector/olmo"),
    "granite": ("ibm-granite/granite-3.3-8b-instruct", "models/detector/granite"),
}
REVISIONS = {
    "llama": "83c927477af31b2c66de4c0210ae5fa04b28289b",
    "qwen": "a09a35458c702b33eeacc393d103063234e8bc28",
    "mistral": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "olmo": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
    "granite": "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
}


FAMILIES = tuple(MODELS)
MODEL_DIRS = {f: entry[1] for f, entry in MODELS.items()}
D1_KEYS = (
    "rms_embed",
    "rms_o",
    "rms_down",
    "zero_frac",
    "stable_rank_norm",
    "spectral_entropy_norm",
    "spectral_concentration",
    "neighbor_alignment",
)
D2_KEYS = ("zhao", "norm")
