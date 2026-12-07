"""Paired breed and foreground panels for the Oxford-IIIT Pet experiment."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


_SPLIT_SHA256 = {
    "trainval": "408f3f609481b939c94634169e6413414b733a3faeba440cbdcc5c02142eebdc",
    "test": "a5454003774ffe01f4f322756d3ba5495bae21cb30bb217ab285dbfa2bef245c",
}
_PANEL_SHA256 = {
    "source": "5fdcb9bb49083d24892d8aa5bae0e68b66338d2bf82e741794d9185a187c375b",
    "adapt": "d4b2cf34fc96aed411be9ae2a14668d8ac8f420e3a59d306fd50d3052108fbbc",
    "cal": "d9f8ca31ca9475509f5b512af2608647e5d036175053c9e399f2fbf6d4c5afc7",
    "val": "e9f3faf474e7002407a3b2db6dce5d1ab841b87c4a3936a466c120d2287f5ea5",
    "test": "f6e425a476c1048e7facf3c373f3544af23b0658e6d44652b83b85249b1cb2ab",
}

# The official split files include these 14 images whose trimaps contain no
# foreground at 224 x 224. Exclude before drawing any breed-balanced panels.
_EMPTY_TRIMAPS = {
    "saint_bernard_108", "Egyptian_Mau_162", "Egyptian_Mau_165", "Egyptian_Mau_196",
    "leonberger_18", "miniature_pinscher_14", "saint_bernard_15", "Egyptian_Mau_20",
    "japanese_chin_199", "keeshond_7", "Persian_259", "saint_bernard_60",
    "saint_bernard_78", "wheaten_terrier_195",
}


class PetPanel(torch.utils.data.Dataset):
    """Each row yields normalized RGB, zero-based breed, uint8 mask and official row."""

    def __init__(self, dataset, ids, names, labels):
        self.dataset = dataset
        self.ids = ids
        self.image_names = names[ids]
        self.breeds = labels[ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        official_row = int(self.ids[index])
        image, (breed, trimap) = self.dataset[official_row]
        image = F.resize(image, [224, 224], InterpolationMode.BICUBIC, antialias=True)
        x = F.normalize(F.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        trimap = F.resize(trimap, [224, 224], InterpolationMode.NEAREST)
        raw = F.pil_to_tensor(trimap).squeeze(0)
        mask = torch.full_like(raw, 255)
        mask[raw == 1] = 1
        mask[raw == 2] = 0
        return x, breed, mask, official_row


def make_pet_panels(root="data", download=False):
    """Build disjoint roles on trainval and an independent panel on official test."""
    root = Path(root)
    panels = {}
    for split, seed, counts in [
        ("trainval", 9121, {"source": 24, "adapt": 24, "cal": 8, "val": 8}),
        ("test", 9122, {"test": 20}),
    ]:
        dataset = OxfordIIITPet(root, split, target_types=["category", "segmentation"],
                                download=download)
        listing = root / "oxford-iiit-pet" / "annotations" / f"{split}.txt"
        contents = listing.read_bytes()
        assert sha256(contents).hexdigest() == _SPLIT_SHA256[split]
        rows = [line.split() for line in contents.decode("ascii").splitlines()]
        names = np.array([row[0] for row in rows])
        labels = np.array([int(row[1]) - 1 for row in rows])
        eligible = ~np.isin(names, list(_EMPTY_TRIMAPS))
        rng = np.random.default_rng(seed)
        by_breed = [rng.permutation(np.flatnonzero((labels == b) & eligible)) for b in range(37)]
        start = 0
        for role, count in counts.items():
            ids = rng.permutation(np.concatenate([p[start:start + count] for p in by_breed]))
            start += count
            np.testing.assert_array_equal(np.bincount(labels[ids]), [count] * 37)
            assert sha256(ids.astype("<i8").tobytes()).hexdigest() == _PANEL_SHA256[role]
            panels[role] = PetPanel(dataset, ids, names, labels)
    all_names = np.concatenate([panel.image_names for panel in panels.values()])
    assert len(np.unique(all_names)) == len(all_names)
    return panels
