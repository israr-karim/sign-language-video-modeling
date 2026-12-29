"""Read the official splits and refuse to run if they overlap."""

import gzip
import hashlib
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "dev", "test")
SIZES = {"train": 7096, "dev": 519, "test": 642}


@dataclass(frozen=True)
class Clip:
    name: str
    split: str
    signer: str
    glosses: tuple[str, ...]
    path: Path


class PlainUnpickler(pickle.Unpickler):
    """The annotation files hold only lists, dicts and text. Refuse anything that could run code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"unexpected object {module}.{name}")


def find_one(root: Path, pattern: str) -> Path:
    found = sorted(root.rglob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected one {pattern} under {root}, found {len(found)}"
        )
    return found[0]


def read_split(root: Path, split: str, videos: dict[str, list[Path]]) -> list[Clip]:
    with gzip.open(find_one(root, f"*{split}*annotations*.gz*"), "rb") as f:
        rows = PlainUnpickler(f).load()
    clips = []
    for row in rows:
        name = row["name"].split("/")[-1]
        matches = [p for p in videos.get(name, []) if split in p.parts] or videos.get(
            name, []
        )
        if len(matches) != 1:
            raise FileNotFoundError(f"{split} clip {name}: {len(matches)} videos found")
        glosses = tuple(row["gloss"].split())
        if not glosses:
            raise ValueError(f"{split} clip {name} has no glosses")
        clips.append(Clip(name, split, row["signer"], glosses, matches[0]))
    return clips


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_splits(splits: dict[str, list[Clip]], sizes=SIZES) -> dict:
    """Stop on wrong sizes, repeated clips or files shared between splits. Return the counts."""
    seen, hashes = {}, defaultdict(set)
    for split, clips in splits.items():
        if sizes and len(clips) != sizes[split]:
            raise ValueError(f"{split} has {len(clips)} clips, expected {sizes[split]}")
        for c in clips:
            if c.name in seen:
                raise ValueError(f"clip {c.name} is in {seen[c.name]} and {split}")
            seen[c.name] = split
            hashes[file_hash(c.path)].add(split)
    shared = sum(len(s) > 1 for s in hashes.values())
    if shared:
        raise ValueError(
            f"{shared} identical video files appear in more than one split"
        )
    known = {g for c in splits["train"] for g in c.glosses}
    signers = {c.signer for c in splits["train"]}
    report = {"training_glosses": len(known)}
    for split, clips in splits.items():
        words = [g for c in clips for g in c.glosses]
        report[split] = {
            "clips": len(clips),
            "glosses": len(words),
            "glosses_never_in_training": sum(g not in known for g in words),
            "signers_never_in_training": len({c.signer for c in clips} - signers),
        }
    return report


def load(root, sizes=SIZES) -> tuple[dict[str, list[Clip]], dict]:
    root = Path(root)
    videos = defaultdict(list)
    for p in root.rglob("*.mp4"):
        videos[p.stem].append(p)
    splits = {s: read_split(root, s, videos) for s in SPLITS}
    return splits, check_splits(splits, sizes)
