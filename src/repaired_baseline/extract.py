"""Step 1: run the frozen video model once over every clip and save the features.

  python -m repaired_baseline.extract --data /path/to/dataset --out features
  python -m repaired_baseline.extract ... --part 0 --parts 2   # one of two GPUs
  python -m repaired_baseline.extract ... --time-check         # 64 clips, saves nothing

Safe to stop and start again: finished files are kept. Any unreadable clip stops the run.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .data import SIZES, load
from .features import CHECKPOINT, check_scaling, clip_features

SHARD = 64
CHECK = 64  # clips in the time check


def read_video(path) -> np.ndarray:
    """Every frame, resized to 224 x 224 like the original notebooks. Nothing is drawn on them."""
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_type = "AUTO"
        frames = [
            f.to_ndarray(width=224, height=224, format="rgb24")
            for f in video.decode(stream)
        ]
    if not frames:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(frames)


def shards(splits):
    for split, clips in splits.items():
        for i in range(0, len(clips), SHARD):
            yield f"{split}-{i // SHARD:03d}", clips[i : i + SHARD]


def load_model(name, device, dtype):
    from transformers import VivitImageProcessor, VivitModel

    check_scaling(VivitImageProcessor.from_pretrained(name))
    return (
        VivitModel.from_pretrained(name, add_pooling_layer=False)
        .to(device, dtype)
        .eval()
    )


def features_of(clips, model, device, dtype):
    """Clips in order, with a few videos decoded ahead."""
    with ThreadPoolExecutor(3) as pool:
        waiting, clips = [], iter(clips)
        for clip in clips:
            waiting.append((clip, pool.submit(read_video, clip.path)))
            if len(waiting) > 4:
                clip, job = waiting.pop(0)
                yield clip, clip_features(model, job.result(), device, dtype)
        for clip, job in waiting:
            yield clip, clip_features(model, job.result(), device, dtype)


def save(path: Path, items) -> None:
    arrays = {"names": np.array([c.name for c, _ in items])}
    for kind in ("fixed", "original", "original_last"):
        arrays[kind] = np.concatenate([f[kind] for _, f in items])
        arrays[f"{kind}_steps"] = np.array([len(f[kind]) for _, f in items])
    part = path.with_suffix(f".{os.getpid()}.tmp")
    with open(part, "wb") as f:
        np.savez(f, **arrays)
    part.replace(path)  # a half-written file never looks finished


def main(argv=None, model=None, sizes=SIZES):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, default=Path("features"))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--time-check", action="store_true")
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    splits, report = load(a.data, sizes)
    print(json.dumps(report, indent=2), flush=True)
    model = model or load_model(CHECKPOINT, device, dtype)
    if a.time_check:
        some = splits["train"][:: max(1, len(splits["train"]) // CHECK)][:CHECK]
        start = time.time()
        for _ in features_of(some, model, device, dtype):
            pass
        each = (time.time() - start) / len(some)
        hours = each * sum(map(len, splits.values())) / 3600
        print(
            f"{each:.2f} s per clip. Full run: {hours:.1f} h on one GPU, {hours / 2:.1f} h on two."
        )
        return
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "splits.json").write_text(json.dumps(report, indent=2) + "\n")
    todo = [s for i, s in enumerate(shards(splits)) if i % a.parts == a.part]
    for i, (name, clips) in enumerate(todo, 1):
        path = a.out / f"{name}.npz"
        if not path.exists():
            start = time.time()
            save(path, list(features_of(clips, model, device, dtype)))
            print(f"[{i}/{len(todo)}] {name} {time.time() - start:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
