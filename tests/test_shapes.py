import numpy as np
from PIL import Image
from pathlib import Path
import sys, pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from shape_analyzer.config import cfg
from shape_analyzer.helpers import _unit_vertices, generate_batch
from shape_analyzer.data import NPShapes


def test_unit_vertices_square():
    verts = _unit_vertices(4)
    assert verts.shape == (4, 2)


def test_generate_batch_circle(tmp_path):
    arr = generate_batch("circle", np.array([0, 50, 100], dtype=np.float32))
    assert arr.shape == (3, cfg.OUT_RES, cfg.OUT_RES)
    assert arr.dtype == np.uint8


def test_npshapes_dataset(tmp_path):
    imgs = np.zeros((2, cfg.OUT_RES, cfg.OUT_RES), dtype=np.uint8)
    cls = np.array([0, 1], dtype=np.int8)
    reg = np.array([0.1, 0.2], dtype=np.float32)
    npz_path = tmp_path / "test.npz"
    np.savez_compressed(npz_path, imgs=imgs, cls=cls, reg=reg)

    ds = NPShapes(npz=npz_path)
    assert len(ds) == 2
    img, y_cls, y_reg = ds[0]
    assert isinstance(img, Image.Image)
    assert int(y_cls) == 0
    from pytest import approx
    assert float(y_reg) == approx(0.1, rel=1e-5)


def test_held_out_rows_are_disjoint_even_when_cached_first(tmp_path, monkeypatch):
    from shape_analyzer import data
    import pytest

    monkeypatch.setattr(cfg, "N_PER_SHAPE", 12)
    monkeypatch.setattr(cfg, "HOLD_QD_PER_SHAPE", 5)
    monkeypatch.setattr(cfg, "DATA_PATH", tmp_path / "development.npz")
    monkeypatch.setattr(cfg, "HOLD_PATH", tmp_path / "test.npz")
    monkeypatch.setattr(data, "_qd_array", lambda _: np.arange(20 * 784, dtype=np.uint8).reshape(20, 784))
    data.build_qd_holdout()
    data.build_qd_dataset()
    data.build_qd_dataset(force=True)
    train, valid, test = data.make_loaders()
    assert len(train.dataset) + len(valid.dataset) == 60
    assert set(train.dataset.idxs).isdisjoint(valid.dataset.idxs)
    assert len(test.dataset) == 25
    assert train.dataset[0][0].shape == test.dataset[0][0].shape == (1, 256, 256)
    with np.load(cfg.DATA_PATH) as dev, np.load(cfg.HOLD_PATH) as hold:
        for i in range(len(cfg.CLASSES)):
            assert set(dev["source_ids"][dev["cls"] == i]).isdisjoint(
                hold["source_ids"][hold["cls"] == i])
        incorrect = {k: hold[k] for k in hold.files}
        incorrect["source_ids"][0] = dev["source_ids"][0]
    np.savez(cfg.HOLD_PATH, **incorrect)
    with pytest.raises(ValueError, match="Overlapping"):
        data.make_loaders()
    np.savez(cfg.DATA_PATH, cls=np.zeros(1))
    with pytest.raises(ValueError, match="Outdated"):
        data.build_qd_dataset()


def test_confusion_count_orientation():
    from shape_analyzer.benchmark import summarize

    matrix = np.eye(5, dtype=int) * 2
    matrix[3, 4] = 3
    result = summarize(matrix)
    assert result["correct"] == 10 and result["total"] == 13
    assert result["recall"]["hexagon"] == 0.4
    assert result["recall"]["octagon"] == 1
