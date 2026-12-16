"""
Fallback dataset: the public "flower_photos" set (daisy, dandelion, roses,
sunflowers, tulips; roughly 630-900 photos per class).

    python get_flowers.py                 # 120 random images per class -> data/
    python get_flowers.py --per-class 200 --root data

Use it when web crawling does not work, or give each student a DIFFERENT random
subset (different --seed) so that results are not identical across the group.
"""
import argparse
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    archive = Path("flower_photos.tgz")
    if not archive.exists():
        print("Downloading (about 220 MB)...")
        urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tf:
        tf.extractall("_flowers_tmp")

    rng = random.Random(args.seed)
    for cls_dir in sorted(Path("_flowers_tmp/flower_photos").iterdir()):
        if not cls_dir.is_dir():
            continue
        files = sorted(cls_dir.glob("*.jpg"))
        chosen = rng.sample(files, min(args.per_class, len(files)))
        out = Path(args.root) / cls_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for f in chosen:
            shutil.copy(f, out / f.name)
        print(f"{cls_dir.name:12s} {len(chosen)} images -> {out}")
    shutil.rmtree("_flowers_tmp")


if __name__ == "__main__":
    main()