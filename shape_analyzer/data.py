from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as Tv2
from tqdm.auto import tqdm

from .config import cfg, rng
from .split import partition
from .helpers import generate_batch, load_npz, _qd_array


def build_synthetic_dataset(force: bool = False):
    if cfg.DATA_PATH.exists() and not force:
        return
    imgs, cls, reg = [], [], []
    for cid, name in tqdm(enumerate(cfg.CLASSES), total=len(cfg.CLASSES)):
        for b in tqdm(range(cfg.N_BINS), total=cfg.N_BINS, leave=False):
            tgt = rng.uniform(b * 10, (b + 1) * 10, cfg.N_PER_SHAPE // cfg.N_BINS)
            imgs.append(generate_batch(name, tgt))
            cls.append(np.full_like(tgt, cid, np.int8))
            reg.append(tgt / 100.0)
    imgs = np.concatenate(imgs, axis=0)
    cls = np.concatenate(cls, dtype=np.int8)
    reg = np.concatenate(reg).astype(np.float32)
    np.savez_compressed(cfg.DATA_PATH, imgs=imgs, cls=cls, reg=reg)
    print(f"✅ Wrote {cfg.DATA_PATH}  ({imgs.shape[0]:,} samples)")


def _build_partition(path, holdout, force):
    # One permutation per class, regardless of which cache was built first.
    labels, images, ids = [], [], []
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as cached:
            expected = (cfg.RNG_SEED, cfg.N_PER_SHAPE, cfg.HOLD_QD_PER_SHAPE, int(holdout))
            if ("source_ids" not in cached or "split_config" not in cached or "classes" not in cached
                    or not np.array_equal(cached["split_config"], expected)
                    or not np.array_equal(cached["classes"], cfg.CLASSES)):
                raise ValueError(f"Outdated QuickDraw split in {path}. Rebuild both caches with force=True.")
        return
    for idx, shape in enumerate(tqdm(cfg.CLASSES)):
        source = _qd_array(shape)
        selected = partition(source, idx, cfg.RNG_SEED)[int(holdout)]
        ids.append(selected)
        # Preserve native pixels in the cache. Resize individual images on demand.
        images.append(source[selected].reshape(-1, 28, 28))
        labels.append(np.full(len(selected), idx, np.int8))
    cls = np.concatenate(labels)
    np.savez_compressed(
        path, imgs=np.concatenate(images), cls=cls, reg=np.full(len(cls), -1, np.float32),
        source_ids=np.concatenate(ids), classes=cfg.CLASSES,
        split_config=(cfg.RNG_SEED, cfg.N_PER_SHAPE, cfg.HOLD_QD_PER_SHAPE, int(holdout)),
    )


def build_qd_dataset(force: bool = False):
    _build_partition(cfg.DATA_PATH, False, force)


def build_qd_holdout(force: bool = False):
    _build_partition(cfg.HOLD_PATH, True, force)


class NPShapes(Dataset):
    def __init__(self, npz: Path = cfg.DATA_PATH, indices=None, tfm=None):
        with load_npz(npz) as z:
            self.imgs, self.cls, self.reg = z["imgs"], z["cls"], z["reg"]
        self.idxs = np.arange(len(self.imgs)) if indices is None else indices
        self.tfm = tfm

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        j = self.idxs[i]
        img = Image.fromarray(self.imgs[j])
        if img.size != (cfg.OUT_RES, cfg.OUT_RES):
            img = img.resize((cfg.OUT_RES, cfg.OUT_RES), Image.Resampling.NEAREST)
        if self.tfm:
            img = self.tfm(img)
        return img, torch.tensor(int(self.cls[j])), torch.tensor(float(self.reg[j]))


def _noise(x):
    return x + (torch.rand_like(x) < 0.02).to(x.dtype) * (2 * torch.rand_like(x) - 1)


train_tfm = Tv2.Compose([
    Tv2.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.8, 1.2), fill=0),
    Tv2.GaussianBlur(3, (0.2, 1.2)),
    Tv2.ColorJitter(0.4, 0.4),
    Tv2.ToImage(),
    Tv2.ToDtype(torch.float32, scale=True),
    Tv2.RandomErasing(p=0.3, scale=(0.002, 0.01), ratio=(0.2, 5.0), value=0),
    # Add random salt-and-pepper noise using torch operations to avoid dtype
    # issues when mixing NumPy with torch tensors.
    Tv2.Lambda(_noise),
    Tv2.Normalize((0.5,), (0.5,)),
])

val_tfm = Tv2.Compose([
    Tv2.ToImage(),
    Tv2.ToDtype(torch.float32, scale=True),
    Tv2.Normalize((0.5,), (0.5,)),
])


def make_loaders():
    with load_npz(cfg.DATA_PATH) as development, load_npz(cfg.HOLD_PATH) as holdout:
        labels = development["cls"]
        N = len(labels)
        if "source_ids" in development:
            a, b = development["source_ids"], holdout["source_ids"]
            test_labels = holdout["cls"]
            for index, name in enumerate(cfg.CLASSES):
                if np.intersect1d(a[labels == index], b[test_labels == index]).size:
                    raise ValueError(f"Overlapping QuickDraw rows for {name}")
    perm = np.random.default_rng(cfg.RNG_SEED).permutation(N)
    split = int(N * cfg.TRAIN_FRAC)
    tr_idx, va_idx = perm[:split], perm[split:]
    ds_tr = NPShapes(npz=cfg.DATA_PATH, indices=tr_idx, tfm=train_tfm)
    ds_va = NPShapes(npz=cfg.DATA_PATH, indices=va_idx, tfm=val_tfm)
    ds_ho = NPShapes(npz=cfg.HOLD_PATH, tfm=val_tfm)

    def loader(ds, shuf):
        return DataLoader(
            ds,
            batch_size=cfg.BATCH_SIZE,
            shuffle=shuf,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
        )

    return loader(ds_tr, True), loader(ds_va, False), loader(ds_ho, False)
