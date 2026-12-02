"""CIFAR-100 labels and reproducible client training/validation split."""

import hashlib
import random
from collections import defaultdict
from collections.abc import Sequence
from numbers import Integral


CIFAR100_LABELS = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "cra", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
)

def validate_labels(partition):
    if tuple(partition.features["label"].names) != CIFAR100_LABELS:
        raise ValueError("Partition label mapping does not match the CIFAR-100 experiment")


def split_indices(labels: Sequence[int], fingerprint: str) -> tuple[list[int], list[int]]:
    """Reserve 10% per client/class, retaining at least one training sample."""
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("Partition fingerprint must be a non-empty string")
    by_label = defaultdict(list)
    for index, label in enumerate(labels):
        if not isinstance(label, Integral) or not 0 <= label < len(CIFAR100_LABELS):
            raise ValueError(f"Invalid CIFAR-100 label: {label}")
        by_label[label].append(index)
    digest = hashlib.sha256(f"m4ml-validation-v1:{fingerprint}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    train, validation = [], []
    for label in sorted(by_label):
        indices = by_label[label]
        rng.shuffle(indices)
        count = min(len(indices) - 1, max(1, len(indices) // 10))
        validation.extend(indices[:count])
        train.extend(indices[count:])
    if not train or not validation:
        raise ValueError("Partition must contain training and validation samples")
    return sorted(train), sorted(validation)
