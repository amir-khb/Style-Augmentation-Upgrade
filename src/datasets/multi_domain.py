"""
Multi-domain dataset wrapper for domain generalization training.
Handles seed-based train/val/test splits and domain-balanced batch construction.

Protocols (= splits) 1–3: leave-one-domain-out over UCM / AID / DFC15 (6 shared labels, 2 source domains).
"""
import json
import os
import io
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from .domain_datasets import UCMDataset, AIDDataset, DFC15Dataset
from .base_dataset import (get_train_transform, get_val_transform,
                            NUM_LABELS, SHARED_LABELS, get_heavy_augment_transform)


DATASET_CLASSES = {
    "ucm":   UCMDataset,
    "aid":   AIDDataset,
    "dfc15": DFC15Dataset,
}

DOMAIN_IDS   = {"ucm": 0, "aid": 1, "dfc15": 2}
DOMAIN_NAMES = {0: "UCM", 1: "AID", 2: "DFC15"}

def make_splits(n_total, train_frac=0.80, val_frac=0.10, seed=42):
    """
    Returns train, val, test index arrays.
    train: 80%, val: 10%, test: 10% by default.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_total)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def build_dataset(domain_name, image_dir, csv_path, split, img_size=224, seed=42):
    """
    Build a single-domain dataset for a given split ('train','val','test').
    """
    cls = DATASET_CLASSES[domain_name]
    transform = get_train_transform(img_size) if split == 'train' else get_val_transform(img_size)

    # Count total rows to determine split sizes
    import pandas as pd
    df = pd.read_csv(csv_path)
    n_total = len(df)
    train_idx, val_idx, test_idx = make_splits(n_total, seed=seed)

    split_map = {'train': train_idx, 'val': val_idx, 'test': test_idx}

    return cls(image_dir, csv_path,
               transform=transform,
               split_indices=split_map[split])


def build_protocol(protocol, cfg, split='train', img_size=224, seed=42):
    """
    Build datasets for a leave-one-out protocol.
    Returns: (source_datasets_list, target_dataset)

    Protocols 1–3: UCM/AID/DFC15 (2 source domains, 6 labels)
      1 → target=UCM,   sources=[AID, DFC15]
      2 → target=AID,   sources=[UCM, DFC15]
      3 → target=DFC15, sources=[UCM, AID]
    The target dataset is always the held-out 'test' split of the target domain.
    """
    return _build_original_protocol(protocol, cfg, split, img_size, seed)


def _build_original_protocol(protocol, cfg, split, img_size, seed):
    """Protocols 1–3: UCM / AID / DFC15."""
    all_domains = ['ucm', 'aid', 'dfc15']
    target_map  = {1: 'ucm', 2: 'aid', 3: 'dfc15'}
    target_domain  = target_map[protocol]
    source_domains = [d for d in all_domains if d != target_domain]

    source_datasets = []
    for dom in source_domains:
        ds = build_dataset(dom, cfg[f'{dom}_image_dir'], cfg[f'{dom}_csv'],
                           split=split, img_size=img_size, seed=seed)
        source_datasets.append(ds)

    target_dataset = build_dataset(
        target_domain,
        cfg[f'{target_domain}_image_dir'],
        cfg[f'{target_domain}_csv'],
        split='test', img_size=img_size, seed=seed,
    )
    return source_datasets, target_dataset


class DomainBalancedSampler:
    """
    Yields batches with equal samples from each source domain.
    batch_size must be divisible by num_domains.
    """
    def __init__(self, datasets, batch_size, drop_last=True):
        self.datasets = datasets
        self.n_domains = len(datasets)
        assert batch_size % self.n_domains == 0, \
            f"batch_size {batch_size} must be divisible by n_domains {self.n_domains}"
        self.per_domain = batch_size // self.n_domains
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.lengths = [len(d) for d in datasets]
        self.n_batches = min(self.lengths) // self.per_domain

    def __iter__(self):
        # Shuffle each domain independently
        perms = [torch.randperm(n).tolist() for n in self.lengths]
        ptrs = [0] * self.n_domains
        for _ in range(self.n_batches):
            batch = []
            for d in range(self.n_domains):
                for j in range(self.per_domain):
                    global_idx = sum(self.lengths[:d]) + perms[d][ptrs[d]]
                    batch.append(global_idx)
                    ptrs[d] += 1
            yield batch

    def __len__(self):
        return self.n_batches

class LabelMatchedDomainBalancedSampler:
    """
    Yields batches with equal samples from each source domain.
    Additionally aligns samples across domains upfront so that items in the
    same batch share similar multi-hot labels.
    """
    def __init__(self, datasets, batch_size, drop_last=True):
        self.datasets = datasets
        self.n_domains = len(datasets)
        assert batch_size % self.n_domains == 0, \
            f"batch_size {batch_size} must be divisible by n_domains {self.n_domains}"
            
        self.per_domain = batch_size // self.n_domains
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.lengths = [len(d) for d in datasets]
        self.n_batches = min(self.lengths) // self.per_domain
        
        # Pre-compute cross-domain partners using the datasets' native .labels
        self.aligned_indices = self._align_domains()

    def _align_domains(self):
        # 1. Find the smallest domain to act as the anchor/reference
        ref_idx = self.lengths.index(min(self.lengths))
        min_len = self.lengths[ref_idx]
        
        aligned_indices = [None] * self.n_domains
        aligned_indices[ref_idx] = torch.arange(min_len)
        
        # Grab native labels directly from the dataset (shape: N x NUM_LABELS)
        ref_labels = torch.tensor(self.datasets[ref_idx].labels[:min_len]).float()
        
        for d in range(self.n_domains):
            if d == ref_idx:
                continue
                
            target_labels = torch.tensor(self.datasets[d].labels).float()
            matched_idx = []
            
            # Boolean mask to track which target samples have already been paired
            available = torch.ones(len(target_labels), dtype=torch.bool)
            
            # 2. Greedy matching without replacement
            for i in range(min_len):
                diff = target_labels - ref_labels[i]
                dist = torch.sum(diff ** 2, dim=1)
                
                # Mask out indices that have already been assigned
                dist[~available] = float('inf')
                
                best_idx = torch.argmin(dist).item()
                matched_idx.append(best_idx)
                available[best_idx] = False
                
            aligned_indices[d] = torch.tensor(matched_idx)
            
        return aligned_indices

    def __iter__(self):
        # perm represents the randomly shuffled indices of our aligned partner tuples
        perm = torch.randperm(min(self.lengths)).tolist()
        
        for batch_idx in range(self.n_batches):
            batch = []
            # Select the aligned tuple indices for this specific batch
            tuple_indices = perm[batch_idx * self.per_domain : (batch_idx + 1) * self.per_domain]
            
            # Gather the corresponding global indices for each domain
            for d in range(self.n_domains):
                # MultiDomainDataset expects global indices (offset by cumsum of lengths)
                offset = sum(self.lengths[:d])
                
                for t_idx in tuple_indices:
                    local_idx = self.aligned_indices[d][t_idx].item()
                    batch.append(offset + local_idx)
                    
            yield batch

    def __len__(self):
        return self.n_batches

class MultiDomainDataset(Dataset):
    """Concatenation of multiple domain datasets for DataLoader compatibility."""

    def __init__(self, datasets):
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.offsets = [0] + list(np.cumsum(self.lengths[:-1]))
        self._len = sum(self.lengths)

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        for d, (offset, length) in enumerate(zip(self.offsets, self.lengths)):
            if idx < offset + length:
                return self.datasets[d][idx - offset]
        raise IndexError(f"Index {idx} out of range for MultiDomainDataset")

    def get_domain_dataset(self, domain_idx):
        return self.datasets[domain_idx]


# ── Augmented pseudo-domain ───────────────────────────────────────────────────

# Pseudo-domain IDs start far above real IDs (0/1/2) to avoid collisions.
PSEUDO_DOMAIN_ID_OFFSET = 10


class AugmentedPseudoDomain(Dataset):
    """
    Wraps an existing MultiLabelDataset and replaces its transform with the
    heavy augmentation transform, producing an augmented pseudo-domain.

    Used during LOSO HPO when only one real source domain is available for
    training (because the other is held out for evaluation).  The wrapper
    produces a second "domain" with identical images but heavily augmented
    appearance statistics, giving MixStyle / LD-MixStyle / EFDMix / CSU a
    meaningful cross-domain pair to mix from.

    Key properties:
      - Same images and labels as the wrapped dataset — no data leakage.
      - Different domain_id (offset by PSEUDO_DOMAIN_ID_OFFSET) so the
        domain-balanced sampler treats it as a separate domain.
      - Heavy photometric augmentation (channel scale, gamma, strong colour
        jitter, blur/sharpen) simulates sensor appearance shift.
      - Spatial structure and semantic content are unchanged, so labels
        remain valid and the label-matched pairing in LD-MixStyle still works.

    This approach is preferable to a 50/50 train-split because:
      (a) Both pseudo-domains see the full training set → no sample starvation.
      (b) The appearance gap between original and augmented is deliberately
          larger than the gap within a random 50/50 split of the same domain.
    """

    def __init__(self, source_dataset, img_size=224):
        """
        Args:
            source_dataset: a MultiLabelDataset (or subclass) instance whose
                            split_indices and labels are already set.
            img_size:       resize target (should match source_dataset's size).
        """
        self.source        = source_dataset
        self.transform     = get_heavy_augment_transform(img_size)
        self.domain_id     = source_dataset.domain_id + PSEUDO_DOMAIN_ID_OFFSET
        # Expose the same label bookkeeping so LD-MixStyle pairing works
        self.labels        = source_dataset.labels
        self.label_index   = source_dataset.label_index

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx, _retry_depth=0):
        # Load raw PIL image from the source dataset (bypass source transform)
        fname    = self.source.filenames[idx]
        img_path = os.path.join(self.source.image_dir, str(fname)+ self.source.ext())
        try:
            # Step 1: Read the entire file into RAM using Python's core I/O.
            # This is process-safe and highly resistant to disk stuttering.
            with open(img_path, 'rb') as f:
                img_bytes = f.read()

            # Step 2: Tell Pillow to decode the image from RAM, not from the disk.
            # Pillow is completely disconnected from file descriptors here.
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

            img      = self.transform(img)
            label    = torch.tensor(self.source.labels[idx], dtype=torch.float32)
            return img, label, self.domain_id, idx

        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:
            # See base_dataset.MultiLabelDataset.__getitem__ for rationale.
            # Note: the heavy augment transform stack here (ChannelScale,
            # RandomGamma, RandomEqualize, GaussianBlur, RandomAdjustSharpness)
            # is the most likely place to trip a libjpeg/PIL state bug, so
            # this branch matters more here than for the plain dataset.
            print(f"[WARN] decode failed for {img_path}: {type(e).__name__}: {e} "
                  f"(retry_depth={_retry_depth}) — substituting random sample",
                  flush=True)
            if _retry_depth >= 5:
                raise RuntimeError(
                    f"5 consecutive decode failures starting at {img_path}; "
                    f"check the dataset, not the loader.") from e
            fallback_idx = int(np.random.randint(0, len(self.source.filenames)))
            if fallback_idx == idx:
                fallback_idx = (idx + 1) % len(self.source.filenames)
            return self.__getitem__(fallback_idx, _retry_depth=_retry_depth + 1)

    def get_label_vector(self, idx):
        return self.source.get_label_vector(idx)

    def sample_matched_partner(self, idx, rng=None):
        return self.source.sample_matched_partner(idx, rng)
