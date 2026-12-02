"""SegFormer2D for local stake reacquisition, not full-slice detection."""
import numpy as np
from scipy import ndimage as ndi

from .training_events import TrainingDetail, scalars


BACKBONE = "nvidia/segformer-b0-finetuned-ade-512-512"
REVISION = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"
IMAGE_SIZE = 96
EPOCHS = 8
WARMUP = 2
THRESHOLD = .6


def backend():
    try:
        import torch
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
    except ImportError as exc:
        raise ValueError("SegFormer2D requires the optional stake-neural dependencies "
                         "(install the project with .[stake-neural]).") from exc
    return torch, SegformerConfig, SegformerForSemanticSegmentation


def add_head(model, torch):
    channels = model.decode_head.classifier.in_channels
    nn = torch.nn
    model.decode_head.classifier = nn.Sequential(
        nn.Conv2d(channels, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))


def logits(torch, model, batch, device):
    images = torch.as_tensor(np.asarray(batch), dtype=torch.float32, device=device)
    images = ((images[:, None]-.5)/.25).expand(-1, 3, -1, -1)
    f = torch.nn.functional
    images = f.interpolate(images, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return f.interpolate(model(images).logits, batch[0].shape,
                         mode="bilinear", align_corners=False)[:, 0]


def ready_example(example, scale, rng=None):
    valid = example.valid if example.valid is not None else np.ones_like(example.mask, dtype=bool)
    image = scale(example.patch, valid)
    target = example.mask
    if rng is not None:
        rotation = int(rng.integers(4))
        shift = rng.uniform(-5., 5., 2)
        image = ndi.shift(np.rot90(image, rotation), shift, order=1, mode="nearest")
        target = ndi.shift(np.rot90(target, rotation), shift, order=0)
        valid = ndi.shift(np.rot90(valid, rotation), shift, order=0)
        image = np.clip(image*rng.uniform(.8, 1.2)+rng.uniform(-.12, .12), 0, 1)
    return image, target, valid


def segmentation_error(torch, scores, target, valid, device):
    y = torch.as_tensor(np.stack(target), device=device, dtype=torch.float32)
    weight = torch.as_tensor(np.stack(valid), device=device)
    error = torch.nn.functional.binary_cross_entropy_with_logits(scores, y, reduction="none")
    return (error*weight*(1+3*y)).sum(), weight.sum()


def evaluate(torch, model, held, scale, device, check):
    model.eval()
    total = mass = 0.
    dice = {}
    with torch.inference_mode():
        for start in range(0, len(held), 16):
            check()
            examples = held[start:start+16]
            images, targets, valid = zip(*(ready_example(e, scale) for e in examples))
            scores = logits(torch, model, images, device)
            error, weight = segmentation_error(torch, scores, targets, valid, device)
            total += error.item()
            mass += weight.item()
            masks = scores.sigmoid().cpu().numpy() >= THRESHOLD
            for e, found, expected, keep in zip(examples, masks, targets, valid):
                a, b = found & keep, expected & keep
                dice.setdefault(e.plant, []).append(2*(a & b).sum()/max(1, a.sum()+b.sum()))
    if not mass:
        raise ValueError("No valid pixels in the held-out stake patches.")
    return total/mass, {plant: float(np.mean(values)) for plant, values in dice.items()}


def train(train_examples, held, scale, check, report):
    torch, _, architecture = backend()
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report(f"Loading SegFormer-B0 pretrained weights ({device.upper()}).")
    check()
    model = architecture.from_pretrained(BACKBONE, revision=REVISION, num_labels=1,
                                         ignore_mismatched_sizes=True, use_safetensors=True)
    add_head(model, torch)
    model.to(device)
    model.segformer.requires_grad_(False)
    tail = model.segformer.encoder.block[-1][-1]
    norm = model.segformer.encoder.layer_norm[-1]
    optimizer = torch.optim.AdamW([
        {"params": model.decode_head.parameters(), "lr": 5e-4},
        {"params": [*tail.parameters(), *norm.parameters()], "lr": 5e-5},
    ])
    for epoch in range(EPOCHS):
        model.train()
        model.segformer.eval()
        if epoch == WARMUP:
            tail.requires_grad_(True)
            norm.requires_grad_(True)
            report("Unfrozen last encoder block and final normalization (10x lower learning rate).")
        order = rng.permutation(len(train_examples))
        loss_sum = 0.
        for start in range(0, len(order), 16):
            check()
            images, target, valid = zip(*(ready_example(train_examples[i], scale, rng)
                                         for i in order[start:start+16]))
            optimizer.zero_grad(set_to_none=True)
            error, weight = segmentation_error(torch, logits(torch, model, images, device),
                                               target, valid, device)
            loss = error/weight.clamp_min(1)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(images)
            done = start+len(images)
            if done % 512 == 0 or done == len(order):
                report(TrainingDetail(
                    f"Epoch {epoch+1}/{EPOCHS}: {done}/{len(order)} patches; loss {loss_sum/done:.4f}"))
        val, scores = evaluate(torch, model, held, scale, device, check)
        dice = float(np.mean(list(scores.values())))
        report(f"Epoch {epoch+1}/{EPOCHS} · training loss: {loss_sum/len(order):.5f} · "
               f"validation loss: {val:.5f} · validation Dice: {dice:.1%}")
        scalars(epoch+1, training_loss=loss_sum/len(order), training_patches=len(order),
                validation_loss=val, validation_dice=dice)
    for (population, plant), value in scores.items():
        scalars(EPOCHS, **{f"validation_dice/{population}/{plant}": value})
    return model, dice


def save(model, folder):
    from safetensors.torch import save_model
    folder.mkdir()
    model.config.save_pretrained(folder)
    save_model(model, folder/"model.safetensors")


def predictor(folder, scale):
    torch, config, architecture = backend()
    from safetensors.torch import load_model
    model = architecture(config.from_pretrained(folder, local_files_only=True))
    add_head(model, torch)
    load_model(model, folder/"model.safetensors")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    def predict(patch, valid=None):
        with torch.inference_mode():
            return logits(torch, model, [scale(patch, valid)], device)[0].sigmoid().cpu().numpy()

    return predict
