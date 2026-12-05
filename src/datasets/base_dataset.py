"""
Base dataset class for multi-label remote sensing scene classification.
Handles CSV loading, label mapping, and shared-label extraction.
"""
import os
import json
import numpy as np
import random
import pandas as pd
import io
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# ── Canonical label order ────────────────────────────────────────────────────
SHARED_LABELS = ["building", "car", "tree", "water", "pavement", "ship"]
NUM_LABELS = len(SHARED_LABELS)
LABEL_TO_IDX = {l: i for i, l in enumerate(SHARED_LABELS)}


def get_train_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


FLIP_BASE = 1 << 20     # sample_indices = idx + FLIP_BASE * flip_code (only when flip recording is on)


class _RecordedFlip:
    """Drop-in for RandomHorizontalFlip / RandomVerticalFlip (p=0.5) that remembers whether it flipped.

    It draws `torch.rand(1) < 0.5`, exactly as torchvision does, so the random stream (and therefore every
    augmentation of every run) is identical to the standard pipeline; the only addition is `self.last`.
    """
    def __init__(self, horizontal: bool):
        self.horizontal = horizontal
        self.last = False

    def __call__(self, img):
        self.last = bool(torch.rand(1) < 0.5)
        if not self.last:
            return img
        return transforms.functional.hflip(img) if self.horizontal else transforms.functional.vflip(img)


def enable_flip_recording(ds):
    """Make `ds[i]` return `i + FLIP_BASE * (2*h + v)` as sample index (h/v = horizontal/vertical flip happened).

    Used only by the flip-aligned Grad-CAM bank (cfg gc_flip_aligned); off for every other run.
    """
    tfs = ds.transform.transforms
    rec = {}
    for k, t in enumerate(tfs):
        if isinstance(t, transforms.RandomHorizontalFlip):
            tfs[k] = rec['h'] = _RecordedFlip(True)
        elif isinstance(t, transforms.RandomVerticalFlip):
            tfs[k] = rec['v'] = _RecordedFlip(False)
    if set(rec) != {'h', 'v'}:
        raise RuntimeError("enable_flip_recording: train transform has no horizontal+vertical flip to record")
    ds._flip_recorders = (rec['h'], rec['v'])


class _RandomGamma:
    """Randomly perturb image gamma to simulate sensor radiometric response."""
    def __init__(self, gamma_range=(0.5, 2.0)):
        self.lo, self.hi = gamma_range

    def __call__(self, img):
        gamma = random.uniform(self.lo, self.hi)
        return transforms.functional.adjust_gamma(img, gamma)


class _ChannelScale:
    """
    Independently scale each RGB channel by a random factor.
    Simulates sensor-specific spectral response curve differences —
    e.g. a Pleiades sensor weights bands differently from an aerial camera.
    """
    def __init__(self, scale_range=(0.7, 1.3)):
        self.lo, self.hi = scale_range

    def __call__(self, img):
        import torchvision.transforms.functional as TF
        t = TF.to_tensor(img)              # (3, H, W), float [0, 1]
        scales = torch.empty(3).uniform_(self.lo, self.hi)
        t = (t * scales[:, None, None]).clamp(0.0, 1.0)
        return TF.to_pil_image(t)


def get_heavy_augment_transform(img_size=224):
    """
    Aggressively augmented transform for the augmented pseudo-domain used
    during LOSO HPO when only one source domain is available.

    Augmentations are chosen to simulate sensor-to-sensor appearance variation
    in remote sensing specifically:

      _ChannelScale         — per-band sensitivity / spectral response weighting
      _RandomGamma          — radiometric response curve (linear vs. gamma-corrected)
      ColorJitter (large)   — colour calibration / white balance differences
      RandomAutocontrast    — global contrast normalisation pipeline differences
      RandomEqualize        — histogram equalisation applied by some providers
      GaussianBlur          — optical PSF / GSD blur (lower-resolution sensors)
      RandomAdjustSharpness — deconvolution sharpening applied by some providers
      RandomGrayscale       — partial pan-sharpening / desaturation effect

    These augmentations operate entirely on appearance statistics (colour,
    contrast, sharpness) while leaving semantic content unchanged — mirroring
    the actual effect of sensor change on feature statistics.

    The augmented copy does NOT simulate a specific real sensor; it only needs
    to differ enough in appearance statistics that mixing-based DG methods have
    meaningful cross-domain pairs. HPO eval is still on a real held-out domain.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        # ── Sensor spectral / radiometric variation ──────────────────────────
        _ChannelScale(scale_range=(0.6, 1.4)),
        _RandomGamma(gamma_range=(0.45, 2.2)),
        transforms.ColorJitter(brightness=0.5, contrast=0.5,
                               saturation=0.5, hue=0.15),
        transforms.RandomAutocontrast(p=0.4),
        transforms.RandomEqualize(p=0.2),
        # ── Sensor optical / GSD variation ───────────────────────────────────
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=5, sigma=(0.5, 3.0))], p=0.4),
        transforms.RandomAdjustSharpness(sharpness_factor=2.5, p=0.3),
        # ── Mild panchromatic / desaturation effect ───────────────────────────
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class MultiLabelDataset(Dataset):
    """
    Generic multi-label dataset.
    
    CSV format expected: first column = filename, subsequent columns = binary labels.
    The `label_map` dict maps CSV column names → SHARED_LABELS canonical names.
    Images are in a flat folder (all images in one directory, no subfolders).
    """
    _flip_recorders = None      # set by enable_flip_recording(); None = unchanged behaviour

    def __init__(self, image_dir, csv_path, label_map, transform=None,
                 domain_id=0, split_indices=None):
        """
        Args:
            image_dir: path to flat image folder
            csv_path: path to CSV with columns [filename, label1, label2, ...]
            label_map: dict mapping CSV column names to SHARED_LABELS
            transform: torchvision transform
            domain_id: integer domain identifier
            split_indices: if not None, only use these row indices
        """
        self.image_dir = image_dir
        self.transform = transform
        self.domain_id = domain_id

        df = pd.read_csv(csv_path)
        # Normalise column names
        df.columns = [c.strip().lower() for c in df.columns]

        if split_indices is not None:
            df = df.iloc[split_indices].reset_index(drop=True)

        # First column is filename
        self.filenames = df.iloc[:, 0].tolist()

        # Build label matrix L x N_samples in canonical label order
        self.labels = np.zeros((len(df), NUM_LABELS), dtype=np.float32)
        col_names = [c.strip().lower() for c in df.columns[1:]]
        
        for csv_col, canonical in label_map.items():
            csv_col_lower = csv_col.strip().lower()
            if csv_col_lower in col_names:
                col_data = df[csv_col_lower].values.astype(np.float32)
                idx = LABEL_TO_IDX[canonical]
                # OR-merge in case multiple CSV columns map to same canonical label
                self.labels[:, idx] = np.maximum(self.labels[:, idx], col_data)

        # Build per-label inverted index for label-matched pairing (used by LD-MixStyle)
        self.label_index = {l: [] for l in range(NUM_LABELS)}
        for i, lv in enumerate(self.labels):
            for l in range(NUM_LABELS):
                if lv[l] > 0.5:
                    self.label_index[l].append(i)

    def __len__(self):
        return len(self.filenames)

    def ext(self):
        return""

    def __getitem__(self, idx, _retry_depth=0):
        fname = self.filenames[idx]
        img_path = os.path.join(self.image_dir, str(fname) + self.ext())
        try:
            # Step 1: Read the entire file into RAM using Python's core I/O.
            # This is process-safe and highly resistant to disk stuttering.
            with open(img_path, 'rb') as f:
                img_bytes = f.read()

            # Step 2: Tell Pillow to decode the image from RAM, not from the disk.
            # Pillow is completely disconnected from file descriptors here.
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

            if self.transform:
                img = self.transform(img)
            label = torch.tensor(self.labels[idx], dtype=torch.float32)
            if self._flip_recorders is not None:        # flip-aligned Grad-CAM bank only (see enable_flip_recording)
                h, v = self._flip_recorders
                return img, label, self.domain_id, idx + FLIP_BASE * (2 * int(h.last) + int(v.last))
            return img, label, self.domain_id, idx

        except (KeyboardInterrupt, SystemExit):
            # Always let interrupt/exit propagate — these aren't decode errors.
            raise
        except Exception as e:
            # Transient I/O hiccup, malformed JPEG segment, libjpeg state hiccup
            # in a long-lived persistent worker, or NFS short read.
            # The old behavior here was `raise` — that killed the worker, which
            # in turn caused the main process to either raise a confusing
            # RuntimeError or (occasionally, with persistent_workers + spawn)
            # to segfault outright when reading from the closed worker pipe.
            #
            # New behavior: log, then return a different sample.  Bounded retry
            # depth ensures that if something is *systemically* broken (e.g. the
            # whole image directory disappeared), we still fail loudly instead
            # of recursing forever.
            print(f"[WARN] decode failed for {img_path}: {type(e).__name__}: {e} "
                  f"(retry_depth={_retry_depth}) — substituting random sample",
                  flush=True)
            if _retry_depth >= 5:
                # Five failures in a row from this worker is no longer transient.
                raise RuntimeError(
                    f"5 consecutive decode failures starting at {img_path}; "
                    f"check the dataset, not the loader.") from e
            fallback_idx = int(np.random.randint(0, len(self.filenames)))
            if fallback_idx == idx:
                fallback_idx = (idx + 1) % len(self.filenames)
            return self.__getitem__(fallback_idx, _retry_depth=_retry_depth + 1)

    def get_label_vector(self, idx):
        return self.labels[idx]

    def sample_matched_partner(self, idx, rng=None):
        """Return index of a sample sharing at least one label with idx.
        Used by LD-MixStyle label-matched pairing."""
        present = [l for l in range(NUM_LABELS) if self.labels[idx][l] > 0.5]
        if not present:
            return np.random.randint(0, len(self)) if rng is None else rng.integers(0, len(self))
        lbl = present[np.random.randint(0, len(present))] if rng is None else \
              present[rng.integers(0, len(present))]
        candidates = self.label_index[lbl]
        if not candidates:
            return np.random.randint(0, len(self)) if rng is None else rng.integers(0, len(self))
        return candidates[np.random.randint(0, len(candidates))] if rng is None else \
               candidates[rng.integers(0, len(candidates))]
