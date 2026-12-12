"""The face loader on a tiny made-up shard: balanced classes, right files, same result twice."""
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from deepfake_detector import dataset


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    rng, rows = np.random.default_rng(0), []
    with (tmp_path / "tiny.bin").open("wb") as fh:
        for gen in ("real", "swap"):
            for media in range(3):
                for _ in range(2):
                    crop = cv2.resize(rng.integers(0, 255, (16, 16, 3), np.uint8), (256, 256))
                    buf = cv2.imencode(".jpg", crop)[1].tobytes()
                    rows.append({"offset": fh.tell(), "length": len(buf), "label": int(gen != "real"), "domain": "celebv",
                                 "generator": gen, "split": "train", "media": f"{gen}/{media}"})
                    fh.write(buf)
    pd.DataFrame(rows).to_parquet(tmp_path / "tiny.parquet")
    monkeypatch.setattr(dataset.Shards.__init__, "__defaults__", (tmp_path,))
    return dataset.load_manifest(["train"], tmp_path)


def test_groups_frames_by_media(manifest):
    tree = dataset.TrainFaces(manifest).tree["celebv"]
    for gen, media in tree.items():
        assert len(media) == 3
        for frames in media:
            part = manifest.loc[frames]
            assert len(part) == 2 and part["media"].nunique() == 1 and (part["generator"] == gen).all()


def test_balanced_and_repeatable(manifest):
    faces = dataset.TrainFaces(manifest)
    first = [faces[i] for i in range(8)]
    assert sum(y for _, y in first) == 4
    assert first[0][0].shape == (3, dataset.INPUT_SIZE, dataset.INPUT_SIZE)
    assert all(torch.equal(x, faces[i][0]) for i, (x, _) in enumerate(first))
