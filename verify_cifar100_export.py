#!/usr/bin/env python3
"""Check a CIFAR-100 PNG export against checksum-verified reference pickles.

Train verification is optional; the default only authenticates test pixels.
Reference pickles are deserialized only after matching torchvision's published
MD5 checksums. MD5 is an integrity check, not modern cryptographic authentication;
use trusted inputs and sources. Matching multisets does not prove sample order.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

OFFICIAL_TEST_MD5 = "f0ef6b0ae62326f3e7ffdfab6717acfc"
OFFICIAL_TRAIN_MD5 = "16019d7e3df5f24257cddd939b257f8d"


def reference_multisets(path, expected_md5, expected_count):
    """Validate checksum before unpickling and return per-label pixel multisets."""
    raw = Path(path).read_bytes()
    if hashlib.md5(raw).hexdigest() != expected_md5:
        raise ValueError(f"reference pickle {path} does not match expected MD5")
    data = pickle.loads(raw, encoding="latin1")
    array, labels = data["data"], data["fine_labels"]
    if not isinstance(array, np.ndarray) or array.dtype != np.uint8 or array.shape != (expected_count, 3072):
        raise ValueError(f"reference pickle {path} has an invalid data array")
    if len(labels) != expected_count or any(not isinstance(x, (int, np.integer)) or not 0 <= x < 100 for x in labels):
        raise ValueError(f"reference pickle {path} has invalid fine labels")
    expected = [collections.Counter() for _ in range(100)]
    images = array.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    for image, label in zip(images, labels):
        expected[label][hashlib.sha256(image.tobytes()).digest()] += 1
    return expected


def require_matching_multisets(expected, actual, classes, split):
    unmatched = [classes[i] for i in range(len(classes)) if expected[i] != actual[i]]
    if unmatched:
        raise ValueError(f"export {split} pixels or labels differ in {len(unmatched)} classes: {unmatched[:5]}")


def verify(root, reference, train_reference=None):
    root, reference = Path(root), Path(reference)
    expected = reference_multisets(reference, OFFICIAL_TEST_MD5, 10000)
    expected_train = (reference_multisets(train_reference, OFFICIAL_TRAIN_MD5, 50000)
                      if train_reference is not None else None)
    classes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    test_classes = sorted(p.name for p in (root / "test").iterdir() if p.is_dir())
    if len(classes) != 100 or classes != test_classes:
        raise ValueError("expected matching 100 class directories")
    digests, test_sets, train_sets, counts = {}, {}, {}, {}
    for split, destination in (("train", train_sets), ("test", test_sets)):
        h = hashlib.sha256()
        all_counts = []
        for label, name in enumerate(classes):
            files = sorted((root / split / name).glob("*.png"))
            if len(files) != (500 if split == "train" else 100):
                raise ValueError(f"unexpected {split} count for {name}: {len(files)}")
            fingerprints = collections.Counter()
            for path in files:
                with Image.open(path) as image:
                    array = np.asarray(image.convert("RGB"))
                if array.shape != (32, 32, 3):
                    raise ValueError(f"unexpected image shape: {path}")
                pixel_hash = hashlib.sha256(array.tobytes()).digest()
                fingerprints[pixel_hash] += 1
                h.update(f"{label}/{name}/{path.name}\0".encode())
                h.update(pixel_hash)
            destination[label] = fingerprints
            all_counts.append(len(files))
        digests[split] = h.hexdigest()
        counts[split] = sum(all_counts)
    require_matching_multisets(expected, test_sets, classes, "test")
    if expected_train is not None:
        require_matching_multisets(expected_train, train_sets, classes, "train")
    overlap = sum(sum((train_sets[i] & test_sets[i]).values()) for i in range(100))
    train_duplicates = sum(sum(n - 1 for n in frequencies.values()) for frequencies in train_sets.values())
    seen_labels = {}
    cross_class_duplicates = 0
    for label, frequencies in train_sets.items():
        for digest, count in frequencies.items():
            if digest in seen_labels and seen_labels[digest] != label:
                cross_class_duplicates += count
            else:
                seen_labels[digest] = label
    result = {"source": str(root), "official_test_md5": OFFICIAL_TEST_MD5,
            "class_names": classes, "counts": counts,
            "test_classes_matching_official_pixel_multisets": 100,
            "same_class_train_test_pixel_overlap_count": overlap,
            "train_same_class_duplicate_images": train_duplicates,
            "train_cross_class_duplicate_images": cross_class_duplicates,
            "pixel_manifest_sha256": digests,
            "limitations": ["Training export is not verified against official training archive.",
                            "Pixel match to the official test does not establish original sample order.",
                            "Manifest hashes class, path and decoded RGB pixels, not PNG file bytes."]}
    if expected_train is not None:
        result["official_train_md5"] = OFFICIAL_TRAIN_MD5
        result["train_classes_matching_official_pixel_multisets"] = 100
        result["limitations"][0] = "Train pixel multiset matched checksum-verified reference; sample order is not established."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("official_test")
    parser.add_argument("--official-train", help="optional trusted official train pickle, MD5-checked before reading")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = verify(args.root, args.official_test, args.official_train)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "class_names"}, indent=2))


if __name__ == "__main__":
    main()
