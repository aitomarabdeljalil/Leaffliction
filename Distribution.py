#!/usr/bin/env python3
import os
import sys
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif', '.webp'}

def is_image(filepath: str) -> bool:
    return Path(filepath).suffix.lower() in IMAGE_EXTENSIONS


def collect_images(root_dir: str) -> Counter:
    counter = Counter()
    root = Path(root_dir)
    if not root.is_dir():
        print(f"Error: '{root_dir}' is not a valid directory.", file=sys.stderr)
        sys.exit(1)
    for entry in root.rglob("*"):
        if entry.is_file() and is_image(str(entry)):
            category = entry.parent.name
            counter[category] += 1
    return counter


def plot_distribution(counter: Counter, root_dir: str) -> None:
    if not counter:
        print("No image files found.", file=sys.stderr)
        return

    sorted_items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
    labels, counts = zip(*sorted_items)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Image Distribution in '{root_dir}'", fontsize=14)

    # Bar chart
    colors = plt.cm.tab20(range(len(labels)))
    ax1.bar(range(len(counts)), counts, color=colors)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax1.set_ylabel("Count")
    ax1.set_title("Bar Chart")
    for i, v in enumerate(counts):
        ax1.text(i, v + 0.3, str(v), ha='center', fontsize=9)

    # Pie chart
    explode = [0.05] * len(labels)
    wedges, texts, autotexts = ax2.pie(
        counts, labels=labels, autopct='%1.1f%%',
        startangle=90, pctdistance=0.85, explode=explode,
        colors=colors
    )
    for t in texts:
        t.set_fontsize(8)
    for t in autotexts:
        t.set_fontsize(8)
    ax2.set_title("Pie Chart")

    plt.tight_layout()
    plt.show()


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <directory_path>", file=sys.stderr)
        sys.exit(1)

    root_dir = sys.argv[1]
    counter = collect_images(root_dir)

    print(f"\nDistribution of images in '{root_dir}':")
    print("-" * 40)
    for category, count in sorted(counter.items(), key=lambda x: x[1], reverse=True):
        print(f"  {category:25s} : {count}")
    print("-" * 40)
    print(f"  {'TOTAL':25s} : {sum(counter.values())}")

    plot_distribution(counter, root_dir)


if __name__ == "__main__":
    main()
