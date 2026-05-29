#!/usr/bin/env python3
import os
import sys
import random
import argparse
from pathlib import Path
from collections import Counter

from PIL import Image, ImageEnhance, ImageOps
import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif', '.webp'}

AUGMENTATIONS = [
    "flip",
    "rotate",
    "shear",
    "crop",
    "distort",
    "skew",
]

random.seed(42)


def is_image(filepath: str) -> bool:
    return Path(filepath).suffix.lower() in IMAGE_EXTENSIONS


# ---------- Augmentation helpers ----------

def augment_flip(img: Image.Image) -> Image.Image:
    return ImageOps.mirror(img)


def augment_rotate(img: Image.Image) -> Image.Image:
    angle = random.uniform(-30, 30)
    return img.rotate(angle, expand=True, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


def augment_shear(img: Image.Image) -> Image.Image:
    w, h = img.size
    shear_factor = random.uniform(-0.3, 0.3)
    return img.transform(
        (w, h), Image.AFFINE,
        (1, shear_factor, 0, 0, 1, 0),
        resample=Image.BILINEAR, fillcolor=(0, 0, 0),
    )


def augment_crop(img: Image.Image) -> Image.Image:
    w, h = img.size
    crop_pct = random.uniform(0.7, 0.9)
    cw, ch = int(w * crop_pct), int(h * crop_pct)
    left = random.randint(0, w - cw)
    top = random.randint(0, h - ch)
    cropped = img.crop((left, top, left + cw, top + ch))
    return cropped.resize((w, h), Image.BILINEAR)


def augment_distort(img: Image.Image) -> Image.Image:
    enhancer = random.choice([ImageEnhance.Brightness, ImageEnhance.Contrast])
    factor = random.uniform(0.5, 1.5)
    return enhancer(img).enhance(factor)


def augment_skew(img: Image.Image) -> Image.Image:
    w, h = img.size
    dx = random.randint(1, int(w * 0.15))
    dy = random.randint(1, int(h * 0.15))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [
        (dx, dy),
        (w - dx, dy),
        (w - dx, h - dy),
        (dx, h - dy),
    ]
    coeffs = find_coeffs(src, dst)
    return img.transform((w, h), Image.PERSPECTIVE, coeffs, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


def find_coeffs(p1, p2):
    import numpy as np
    matrix = []
    for (x, y), (xp, yp) in zip(p1, p2):
        matrix.append([x, y, 1, 0, 0, 0, -x * xp, -y * xp])
        matrix.append([0, 0, 0, x, y, 1, -x * yp, -y * yp])
    A = np.array(matrix, dtype=float)
    B = np.array([p for pt in p2 for p in pt], dtype=float)
    res = np.linalg.solve(A, B)
    return res.tolist()


AUGMENT_FN = {
    "flip": augment_flip,
    "rotate": augment_rotate,
    "shear": augment_shear,
    "crop": augment_crop,
    "distort": augment_distort,
    "skew": augment_skew,
}


def augment_image(img: Image.Image, aug_name: str) -> Image.Image:
    return AUGMENT_FN[aug_name](img)


# ---------- Single-image mode ----------

def process_single_image(image_path: str):
    img = Image.open(image_path).convert("RGB")
    stem = Path(image_path).stem
    ext = Path(image_path).suffix
    parent = Path(image_path).parent

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle(f"Augmentations: {Path(image_path).name}", fontsize=14)

    for idx, aug_name in enumerate(AUGMENTATIONS):
        aug_img = augment_image(img, aug_name)
        out_name = f"{stem}_{aug_name}{ext}"
        out_path = parent / out_name
        aug_img.save(out_path, quality=95)
        print(f"  Saved: {out_path}")

        row, col = idx // 3, idx % 3
        axes[row, col].imshow(aug_img)
        axes[row, col].set_title(aug_name)
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()


# ---------- Rebalance mode ----------

def collect_images(root_dir: str) -> Counter:
    counter = Counter()
    root = Path(root_dir)
    for entry in root.rglob("*"):
        if entry.is_file() and is_image(str(entry)):
            counter[entry.parent.name] += 1
    return counter


def collect_images_by_class(root_dir: str):
    """Return dict: class_name -> list of Path objects."""
    classes = {}
    root = Path(root_dir)
    for entry in root.rglob("*"):
        if entry.is_file() and is_image(str(entry)):
            cls = entry.parent.name
            classes.setdefault(cls, []).append(entry)
    return classes


def rebalance_and_export(root_dir: str, output_dir: str = "augmented_directory"):
    out_root = Path(output_dir)
    if out_root.exists():
        import shutil
        shutil.rmtree(out_root)

    classes = collect_images_by_class(root_dir)
    if not classes:
        print("No images found.", file=sys.stderr)
        return

    counts = {cls: len(imgs) for cls, imgs in classes.items()}
    max_count = max(counts.values())
    target = max_count

    print(f"Rebalancing dataset in '{root_dir}'")
    print(f"  Target count per class: {target}")
    print("-" * 50)
    for cls, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:25s}: {cnt:4d} -> {target:4d}  (+{target - cnt})")
    print("-" * 50)

    for cls, img_list in classes.items():
        cls_dir = out_root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)

        # Copy originals
        for img_path in img_list:
            dest = cls_dir / img_path.name
            im = Image.open(img_path).convert("RGB")
            im.save(dest, quality=95)

        # Generate augmented images if needed
        needed = target - len(img_list)
        if needed > 0:
            generated = 0
            while generated < needed:
                src = random.choice(img_list)
                aug_name = random.choice(AUGMENTATIONS)
                im = Image.open(src).convert("RGB")
                aug_img = augment_image(im, aug_name)
                stem = src.stem
                ext = src.suffix
                out_name = f"{stem}_{aug_name}_{generated}{ext}"
                dest = cls_dir / out_name
                aug_img.save(dest, quality=95)
                generated += 1

    print(f"\nBalanced dataset exported to: '{out_root.resolve()}'")
    print(f"Total images: {sum(counts.values())} -> {target * len(classes)}")


def main():
    parser = argparse.ArgumentParser(
        description="Augment a single image or rebalance an image dataset."
    )
    parser.add_argument("path", nargs="?", help="Path to an image file or dataset directory")
    parser.add_argument("--rebalance", action="store_true",
                        help="Rebalance dataset and export to augmented_directory")
    parser.add_argument("--output", "-o", default="augmented_directory",
                        help="Output directory for rebalanced dataset (default: augmented_directory)")
    args = parser.parse_args()

    if args.rebalance:
        if not args.path:
            print("Error: --rebalance requires a dataset directory path.", file=sys.stderr)
            sys.exit(1)
        rebalance_and_export(args.path, args.output)
    elif args.path and os.path.isfile(args.path):
        process_single_image(args.path)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
