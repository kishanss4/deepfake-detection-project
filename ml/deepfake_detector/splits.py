"""Assign every item to train / val / test / unseen without leaking people.

* A person, a YouTube video, or a real/fake pair never spans two splits.
* TalkingHeadBench's published test identities stay in test.
* HELD_OUT generators never reach training or validation. They form the
  "unseen" split, which measures what happens on fakes the model was not
  built for: the number that matters once the app is public.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

HELD_OUT = {"emoportrait", "magi1", "hallo3", "sd_inpaint", "xswap"}

_PRIORITY = {"test": 0, "val": 1, "train": 2}


def hash_split(key: str, val: float = 0.08, test: float = 0.12) -> str:
    u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
    return "test" if u < test else "val" if u < test + val else "train"


def youtube_id(name: str) -> str:
    """'ptAdtShJa_0_1' or 'ptAdtShJa_0_1_seg0' -> 'ptAdtShJa_0' (ids are 11 chars)."""
    return re.sub(r"_seg\d+$", "", Path(name).stem)[:11]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def celebv_splits(raw: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(split, person) for each YouTube id used by CelebV-HQ reals or THB fakes.

    THB fakes are driven by CelebV-HQ clips, so a fake and a real video can show
    the same head motion. Videos are joined through shared speakers, and a whole
    connected group goes to the strictest split any of its members has.
    """
    uf = UnionFind()
    meta = raw / "celebvhq" / "train" / "metadata.jsonl"
    with meta.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            for key in ("target_file_name", "reference_file_name"):
                uf.union("spk:" + row["speaker_cluster_id"], "yt:" + youtube_id(row[key]))

    demand: dict[str, set[str]] = defaultdict(set)
    published = json.loads((raw / "thb" / "real" / "real_dataset_split.json").read_text(encoding="utf-8"))
    for split, sources in published.items():
        for name in sources["CelebV-HQ"]:
            demand["yt:" + youtube_id(name)].add(split.lower())
    for path in (raw / "thb" / "fake").glob("*/*/*.mp4"):
        if path.parent.name in _PRIORITY and "--" in path.stem:
            demand["yt:" + youtube_id(path.stem.split("--")[1])].add(path.parent.name)

    groups: dict[str, set[str]] = defaultdict(set)
    for yt, wanted in demand.items():
        groups[uf.find(yt)] |= wanted
    split_of: dict[str, str] = {}
    person_of: dict[str, str] = {}
    for key in list(uf.parent):
        if key.startswith("yt:"):
            root = uf.find(key)
            wanted = groups.get(root)
            split_of[key[3:]] = min(wanted, key=_PRIORITY.get) if wanted else hash_split(root)
            person_of[key[3:]] = root
    return split_of, person_of
