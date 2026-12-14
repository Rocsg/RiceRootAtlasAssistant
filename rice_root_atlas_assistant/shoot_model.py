"""Pretrained MiT-B1 and a multiscale binary score head."""
import os
import json
from pathlib import Path

from .shared_model import library_folder
from .model_selection import newest, official_library


BACKBONE = "nvidia/mit-b1"
CHECKPOINT = "active.safetensors"


def checkpoint_folder():
    override = os.getenv("RICE_ATLAS_SHOOT_MODEL")
    if override:
        return Path(override).expanduser().resolve()
    return library_folder()/"shoot-transition-b1"


def inference_folder():
    local = checkpoint_folder()
    official = official_library()
    if official is None or os.getenv("RICE_ATLAS_SHOOT_MODEL"):
        return local

    def weights(folder):
        return folder/CHECKPOINT if (folder/CHECKPOINT).is_file() else folder/"model.safetensors"

    selected = newest(weights(local), weights(official/"shoot-transition-b1"), _load_model)
    return selected.parent if selected else local


def backend():
    try:
        import torch
        from transformers import SegformerConfig, SegformerModel
    except ImportError as exc:
        raise ValueError("MiT-B1 requires the optional [stake-neural] dependencies.") from exc
    return torch, SegformerConfig, SegformerModel


def build(encoder):
    torch, _, _ = backend()
    nn = torch.nn

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.projections = nn.ModuleList(nn.Linear(c, 64) for c in encoder.config.hidden_sizes)
            self.head = nn.Sequential(nn.LayerNorm(64*len(self.projections)),
                                      nn.Linear(64*len(self.projections), 64), nn.GELU(),
                                      nn.Dropout(.15), nn.Linear(64, 1))
            self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
            self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

        def forward(self, images):
            stages = self.encoder((images-self.mean)/self.std, output_hidden_states=True).hidden_states
            pooled = [projection(stage.mean(dim=(-2, -1)).float())
                      for projection, stage in zip(self.projections, stages)]
            return self.head(torch.cat(pooled, dim=1)).squeeze(1)

    return Scorer()


def pretrained():
    _, _, encoder = backend()
    return build(encoder.from_pretrained(BACKBONE))


def encoder_stage(model, index):
    encoder = model.encoder.encoder
    return encoder.patch_embeddings[index], encoder.block[index], encoder.layer_norm[index]


def unfreeze(model, count):
    stages = len(model.projections)
    if not 0 <= count <= stages:
        raise ValueError("Invalid number of MiT stages to unfreeze.")
    model.encoder.requires_grad_(False).eval()
    for index in range(stages-count, stages):
        for module in encoder_stage(model, index):
            module.requires_grad_(True).train()


def save(model, folder, *, context, packed=False):
    from safetensors.torch import save_model
    config = model.encoder.config
    config.shoot_context = context
    if packed:
        save_model(model, folder/CHECKPOINT, metadata={"config": config.to_json_string(use_diff=False)})
        return
    config.save_pretrained(folder)
    save_model(model, folder/"model.safetensors")


def _load_model(weights):
    torch, config, encoder = backend()
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import load_model

    folder = weights.parent
    packed = weights.name == CHECKPOINT
    if not weights.is_file():
        raise ValueError(f"No shoot model weights in {folder}.")
    if packed:
        try:
            with safe_open(weights, framework="pt") as reader:
                config = config.from_dict(json.loads((reader.metadata() or {})["config"]))
        except (SafetensorError, KeyError, ValueError) as exc:
            raise ValueError(f"Cannot read shoot model configuration: {exc}") from exc
    else:
        config = config.from_pretrained(folder, local_files_only=True)
    if type(getattr(config, "shoot_context", None)) is not bool:
        raise ValueError("Incompatible shoot transition checkpoint.")
    model = build(encoder(config))
    try:
        load_model(model, weights)
    except SafetensorError as exc:
        raise ValueError(f"Cannot read shoot model weights: {exc}") from exc
    return model, config.shoot_context


def load_predictor(folder):
    torch, _, _ = backend()
    folder = Path(folder)
    weights = folder/CHECKPOINT
    model, context = _load_model(weights if weights.is_file() else folder/"model.safetensors")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    def predict(images):
        with torch.inference_mode():
            return model(torch.as_tensor(images, device=device, dtype=torch.float32)).sigmoid().cpu().numpy()

    return predict, context
