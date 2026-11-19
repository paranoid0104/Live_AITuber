"""Benchmark BiRefNet variants for realtime background matting.

Measures per-frame inference latency (p50/p95) and pack+JPEG encode cost
for candidate models/devices, and saves masks + dark-bg composites for
visual quality inspection (hair / highlight cutout check).

Usage:
    python tools/bench_birefnet.py
    python tools/bench_birefnet.py --devices cuda:0 --iters 30
"""

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Pass your own portraits with --images. Include one with thin gaps between loose hair
# strands and the jaw/neck: lite@512 can leave those gaps opaque while looking identical
# on simpler images.
DEFAULT_IMAGES: list[str] = []

# (model_id, input_size) pairs. BiRefNet_512x512 is trained at 512,
# BiRefNet_lite at 1024 (also probed at 512 to see quality/speed tradeoff).
# Quality note: BiRefNet_lite@512 is fastest but fails to cut thin gaps
# (e.g. the avatar's twin-tails) -- check the *_comp.png for the avatar
# specifically, not just the avatar, before picking a variant for speed.
DEFAULT_CANDIDATES = [
    ("ZhengPeng7/BiRefNet_512x512", 512),
    ("ZhengPeng7/BiRefNet_lite", 1024),
    ("ZhengPeng7/BiRefNet_lite", 512),
]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(model_id: str, device: str, fp16: bool):
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(
        model_id, trust_remote_code=True
    )
    model.eval()
    if fp16:
        model.half()
    model.to(device)
    return model


def preprocess(image_rgb: np.ndarray, size: int, device: str, fp16: bool) -> torch.Tensor:
    pil = Image.fromarray(image_rgb)
    if pil.size != (size, size):
        pil = pil.resize((size, size), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    t = (t - IMAGENET_MEAN) / IMAGENET_STD
    if fp16:
        t = t.half()
    return t.to(device)


@torch.inference_mode()
def infer_mask(model, tensor: torch.Tensor, out_size: int) -> np.ndarray:
    preds = model(tensor)
    if isinstance(preds, (list, tuple)):
        pred = preds[-1]
    else:
        pred = preds
    if isinstance(pred, (list, tuple)):
        pred = pred[-1]
    mask = pred.sigmoid().float()
    if mask.shape[-1] != out_size:
        mask = torch.nn.functional.interpolate(
            mask, size=(out_size, out_size), mode="bilinear", align_corners=False
        )
    return (mask[0, 0].clamp(0, 1) * 255.0).round().byte().cpu().numpy()


def encode_packed_jpeg(image_rgb: np.ndarray, mask: np.ndarray, quality: int = 85) -> bytes:
    packed = np.concatenate([image_rgb, np.repeat(mask[..., None], 3, axis=2)], axis=1)
    buf = io.BytesIO()
    Image.fromarray(packed).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def composite_dark(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = mask.astype(np.float32)[..., None] / 255.0
    bg = np.full_like(image_rgb, (24, 26, 40), dtype=np.uint8)
    return (image_rgb.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)).astype(np.uint8)


def bench_one(model_id, size, device, images, iters, warmup, fp16, out_dir):
    tag = f"{model_id.split('/')[-1]}_{size}_{device.replace(':', '')}_{'fp16' if fp16 else 'fp32'}"
    print(f"--- {tag} ---")
    try:
        model = load_model(model_id, device, fp16)
    except Exception as exc:
        print(f"  LOAD FAILED: {exc}")
        return None

    frames = []
    for path in images:
        img = np.asarray(Image.open(path).convert("RGB"))
        if img.shape[:2] != (512, 512):
            img = np.asarray(Image.fromarray(img).resize((512, 512), Image.BILINEAR))
        frames.append((Path(path).stem, img))

    # warmup
    for _ in range(warmup):
        t = preprocess(frames[0][1], size, device, fp16)
        infer_mask(model, t, 512)
    torch.cuda.synchronize(device)

    lat = []
    for i in range(iters):
        name, img = frames[i % len(frames)]
        t0 = time.perf_counter()
        tensor = preprocess(img, size, device, fp16)
        mask = infer_mask(model, tensor, 512)
        torch.cuda.synchronize(device)
        lat.append((time.perf_counter() - t0) * 1000.0)

    # pack + encode timing (CPU only)
    enc = []
    for i in range(20):
        name, img = frames[i % len(frames)]
        t0 = time.perf_counter()
        encode_packed_jpeg(img, mask)
        enc.append((time.perf_counter() - t0) * 1000.0)

    # save visual outputs
    for name, img in frames:
        tensor = preprocess(img, size, device, fp16)
        m = infer_mask(model, tensor, 512)
        Image.fromarray(m).save(out_dir / f"{tag}_{name}_mask.png")
        Image.fromarray(composite_dark(img, m)).save(out_dir / f"{tag}_{name}_comp.png")

    lat_sorted = sorted(lat)
    result = {
        "tag": tag,
        "model": model_id,
        "input_size": size,
        "device": device,
        "fp16": fp16,
        "p50_ms": round(lat_sorted[len(lat) // 2], 2),
        "p95_ms": round(lat_sorted[int(len(lat) * 0.95)], 2),
        "mean_ms": round(sum(lat) / len(lat), 2),
        "fps": round(1000.0 / (sum(lat) / len(lat)), 1),
        "pack_encode_ms": round(sum(enc) / len(enc), 2),
    }
    print(
        f"  p50={result['p50_ms']}ms p95={result['p95_ms']}ms"
        f" mean={result['mean_ms']}ms ({result['fps']} fps)"
        f" pack+jpeg={result['pack_encode_ms']}ms"
    )
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default=None, help="comma separated, e.g. cuda:0,cuda:1")
    parser.add_argument("--models", default=None, help="comma separated model_id:size pairs")
    parser.add_argument("--images", nargs="*", default=DEFAULT_IMAGES)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--fp32", action="store_true", help="also run fp32 variants")
    parser.add_argument("--out", default=str(Path(__file__).parent / "bench_birefnet_out"))
    args = parser.parse_args()

    if args.devices:
        devices = args.devices.split(",")
    else:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if args.models:
        candidates = []
        for item in args.models.split(","):
            model_id, _, size = item.rpartition(":")
            candidates.append((model_id, int(size)))
    else:
        candidates = DEFAULT_CANDIDATES

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(torch.cuda.device_count()):
        print(f"cuda:{i} = {torch.cuda.get_device_name(i)}")

    results = []
    for device in devices:
        for model_id, size in candidates:
            r = bench_one(model_id, size, device, args.images, args.iters, args.warmup, True, out_dir)
            if r:
                results.append(r)
            if args.fp32:
                r = bench_one(model_id, size, device, args.images, args.iters, args.warmup, False, out_dir)
                if r:
                    results.append(r)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nresults written to {out_dir / 'results.json'}")
    print("check *_comp.png composites for hair/highlight quality")


if __name__ == "__main__":
    sys.exit(main())
