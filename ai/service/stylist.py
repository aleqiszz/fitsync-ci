"""Segment clothing in a photo for Wardrobe tag suggestions."""
from functools import lru_cache

import numpy as np
from PIL import Image

SEG_MODEL = 'mattmdjaga/segformer_b2_clothes'      # labels each pixel: hat, upper-clothes, pants, shoes...

# model label -> (our category, accessory type)
LABELS = {
    'Upper-clothes': ('top', None), 'Pants': ('bottom', None), 'Skirt': ('bottom', None), 'Dress': ('dress', None),
    'Left-shoe': ('shoes', None), 'Right-shoe': ('shoes', None),
    'Hat': ('accessory', 'hat'), 'Sunglasses': ('accessory', 'eyewear'), 'Bag': ('accessory', 'bag'),
    'Belt': ('accessory', 'belt'), 'Scarf': ('accessory', 'neckwear'),
}
MIN_FRACTION = {'top': 0.02, 'bottom': 0.02, 'dress': 0.03, 'shoes': 0.002, 'accessory': 0.002}   # share of the photo
MAX_SIDE = 768


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
    proc = SegformerImageProcessor.from_pretrained(SEG_MODEL)
    model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).eval()
    return torch, proc, model


def segment(img):
    """Returns (class id per pixel, id -> label name)."""
    torch, proc, model = _load()
    inputs = proc(images=img, return_tensors='pt')
    with torch.no_grad():
        logits = model(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=img.size[::-1], mode='bilinear', align_corners=False)
    return up.argmax(dim=1)[0].numpy(), model.config.id2label


def _to_garment(img, mask, category, subtype):
    """Cut the masked area out of the photo, on a white background, and find its main color."""
    ys, xs = np.where(mask)
    arr = np.asarray(img.convert('RGB'))
    pixels = arr[mask]
    color = '#%02x%02x%02x' % tuple(int(v) for v in np.median(pixels, axis=0))
    out = np.full_like(arr, 255)
    out[mask] = arr[mask]
    crop = Image.fromarray(out).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return {'category': category, 'subtype': subtype, 'color': color, 'crop': crop, 'fraction': float(mask.mean())}


def detect_garments(img):
    """Photo -> list of garment and accessory masks detected by SegFormer."""
    img = img.convert('RGB')
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    seg, names = segment(img)
    groups = {}                                        # (category, subtype) -> mask, so left and right shoes join
    for cid, name in names.items():
        if name in LABELS or name.title() in LABELS:             # tolerate small spelling differences in label names
            key = LABELS.get(name) or LABELS[name.title()]
            groups[key] = groups.get(key, np.zeros(seg.shape, bool)) | (seg == int(cid))
    found = []
    for (category, subtype), mask in groups.items():
        if mask.mean() >= MIN_FRACTION[category]:
            found.append(_to_garment(img, mask, category, subtype))
    return found
