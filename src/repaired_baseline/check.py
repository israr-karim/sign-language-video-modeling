"""The memorising check on its own, so a broken model is found before the long feature step.

  python -m repaired_baseline.check --data /path/to/dataset --updates 400 4000

Uses the first training clips only. It never reads a development or test clip."""

import argparse
import time

import torch

from .data import SIZES, load
from .extract import features_of, load_model
from .features import CHECKPOINT
from .recogniser import too_short
from .train import fit

CLIPS, LIMIT = 32, 0.10


def main(argv=None, model=None, sizes=SIZES):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--updates", type=int, nargs="+", default=[4000])
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    train = load(a.data, sizes)[0]["train"]
    names = ["<blank>"] + sorted({g for c in train for g in c.glosses})
    model = model or load_model(CHECKPOINT, device, dtype)
    xs, ys = [], []
    for clip, f in features_of(train[: 2 * CLIPS], model, device, dtype):
        x, y = torch.from_numpy(f["fixed"]).flatten(1).half(), list(clip.glosses)
        if len(xs) < CLIPS and not too_short(len(x), y):
            xs.append(x)
            ys.append(y)
    print(
        f"{len(xs)} clips, {sum(map(len, xs))} steps, {sum(map(len, ys))} glosses",
        flush=True,
    )
    best = {}
    for updates in a.updates:
        start = time.time()
        history = fit(
            xs, ys, xs, ys, names, 0, device, updates, lambda *a, **k: None, LIMIT
        )[2]
        best[updates] = min(h["dev_wer"] for h in history)
        print(
            f"{updates} updates planned: best error {best[updates]:.3f}, "
            f"stopped after {len(history)}, {time.time() - start:.0f} s",
            flush=True,
        )
        for h in history[:: max(1, len(history) // 12)] + history[-1:]:
            print(f"  {h['epoch']}: loss {h['loss']:.2f}, error {h['dev_wer']:.3f}")
    if min(best.values()) >= LIMIT:
        raise SystemExit(
            "the model cannot memorise 32 clips; do not start the full run"
        )
    return best


if __name__ == "__main__":
    main()
