"""
Dataset classes for UCM, AID, and DFC15 multi-label remote sensing datasets.
Each class loads from a flat image folder + CSV annotations.
"""
from .base_dataset import MultiLabelDataset, get_train_transform, get_val_transform

# ── Label maps: CSV column name → shared canonical label ────────────────────
# Column names are lowercased automatically in base_dataset.

UCM_LABEL_MAP = {
    "buildings": "building",
    "cars":      "car",
    "trees":     "tree",
    "water":     "water",
    "pavement":  "pavement",
    "ship":      "ship",
    # Alternate spellings sometimes seen in UCM CSVs
    "building":  "building",
    "car":       "car",
    "tree":      "tree",
}

AID_LABEL_MAP = {
    "buildings": "building",
    "cars":      "car",
    "trees":     "tree",
    "water":     "water",
    "pavement":  "pavement",
    "ship":      "ship",
    "building":  "building",
    "car":       "car",
    "tree":      "tree",
    "boat":      "ship",
}

DFC_LABEL_MAP = {
    "building":    "building",
    "car":         "car",
    "tree":        "tree",
    "water":       "water",
    "impervious":  "pavement",
    "boat":        "ship",
    # Some DFC15 CSVs use full "impervious surface"
    "impervious surface": "pavement",
    # Alternative column names
    "buildings":   "building",
    "cars":        "car",
    "trees":       "tree",
    "ship":        "ship",
    "low vegetation": None,   # not in shared set
    "high vegetation": None,  # not in shared set
    "clutter": None,          # not in shared set
}


class UCMDataset(MultiLabelDataset):
    DOMAIN_ID = 0
    NAME = "UCM"

    def __init__(self, image_dir, csv_path, transform=None, split_indices=None):
        super().__init__(image_dir, csv_path, UCM_LABEL_MAP,
                         transform=transform, domain_id=self.DOMAIN_ID,
                         split_indices=split_indices)
    def ext(self):
        return".tif"


class AIDDataset(MultiLabelDataset):
    DOMAIN_ID = 1
    NAME = "AID"

    def __init__(self, image_dir, csv_path, transform=None, split_indices=None):
        super().__init__(image_dir, csv_path, AID_LABEL_MAP,
                         transform=transform, domain_id=self.DOMAIN_ID,
                         split_indices=split_indices)
    def ext(self):
        return".jpg"


class DFC15Dataset(MultiLabelDataset):
    DOMAIN_ID = 2
    NAME = "DFC15"

    def __init__(self, image_dir, csv_path, transform=None, split_indices=None):
        # Filter None-valued entries so base class ignores them
        label_map = {k: v for k, v in DFC_LABEL_MAP.items() if v is not None}
        super().__init__(image_dir, csv_path, label_map,
                         transform=transform, domain_id=self.DOMAIN_ID,
                         split_indices=split_indices)
    def ext(self):
        return".png"
