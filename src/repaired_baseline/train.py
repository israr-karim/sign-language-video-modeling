"""Step 2: train every version with every seed, score the test split once, write the results.

  python -m repaired_baseline.train --data /path/to/dataset --features features --out results

Settings are fixed in docs/repair_plan.md."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import SIZES, load
from .recogniser import BLANK, Recogniser, greedy, too_short
from .scoring import best_constant, clip_errors, interval, summary

EPOCHS, BATCH, RATE, DECAY, CLIP = 40, 32, 1e-3, 1e-4, 1.0
SEEDS = (0, 1, 2)
VERSIONS = {  # name: (saved features, how to use the 2 x 2 grid)
    "original": ("original_last", None),
    "whole_clip": ("original", None),
    "tokens_fixed": ("fixed", "mean"),
    "repaired": ("fixed", "grid"),
}


def read_features(folder: Path, split: str, clips, version: str) -> list[torch.Tensor]:
    kind, grid = VERSIONS[version]
    found = {}
    for path in sorted(folder.glob(f"{split}-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            ends = np.cumsum(z[f"{kind}_steps"])[:-1]
            for name, x in zip(z["names"], np.split(z[kind], ends), strict=True):
                if grid:
                    x = x.astype(np.float32)
                    x = x.mean(1) if grid == "mean" else x.reshape(len(x), -1)
                found[str(name)] = torch.from_numpy(x.astype(np.float16))
    missing = [c.name for c in clips if c.name not in found]
    if missing or len(found) != len(clips):
        raise RuntimeError(
            f"{split}: {len(missing)} clips have no features; run step 1 again"
        )
    return [found[c.name] for c in clips]


def batches(xs, order, size, device):
    for i in range(0, len(order), size):
        pick = order[i : i + size]
        x = nn.utils.rnn.pad_sequence([xs[j].float() for j in pick], batch_first=True)
        yield pick, x.to(device), torch.tensor([len(xs[j]) for j in pick])


@torch.no_grad()
def predict(model, xs, names, device):
    model.eval()
    out = []
    for _, x, n in batches(xs, list(range(len(xs))), 64, device):
        out += [[names[g] for g in path] for path in greedy(model(x, n), n)]
    return out


def fit(
    train_x,
    train_y,
    dev_x,
    dev_y,
    names,
    seed,
    device,
    epochs=EPOCHS,
    log=print,
    enough=None,
):
    """Train one model. Returns it as it was at the epoch with the lowest dev error.

    `enough` stops early once the error is below it. Only the memorising check uses it.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    codes = {g: i for i, g in enumerate(names) if i != BLANK}
    targets = [torch.tensor([codes[g] for g in y]) for y in train_y]
    model = Recogniser(train_x[0].shape[1], len(names) - 1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=DECAY)
    steps = epochs * -(-len(train_x) // BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    best, history = (float("inf"), None, None), []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for pick, x, n in batches(
            train_x, rng.permutation(len(train_x)).tolist(), BATCH, device
        ):
            y = [targets[j] for j in pick]
            scores = model(x, n).transpose(0, 1)
            loss = ctc(
                scores, torch.cat(y).to(device), n, torch.tensor([len(t) for t in y])
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite in epoch {epoch}")
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
        wer = summary(dev_y, predict(model, dev_x, names, device))["wer"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_wer": wer})
        if wer < best[0]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = (wer, epoch, state)
        if enough is not None and wer < enough:
            break
        if epoch % 5 == 0 or epoch == 1:
            log(
                f"  epoch {epoch}: loss {np.mean(losses):.3f}, dev error {wer:.3f}",
                flush=True,
            )
    model.load_state_dict(best[2])
    return model, best[1], history


def memorise(xs, ys, names, device, limit=0.10, updates=4000):
    """The model must be able to learn 32 clips by heart. If not, something is broken.

    32 clips fill one batch, so one epoch is one update."""
    few = [i for i, x in enumerate(xs) if not too_short(len(x), ys[i])][:32]
    x, y = [xs[i] for i in few], [ys[i] for i in few]

    def quiet(*a, **k):
        pass

    _, _, history = fit(x, y, x, y, names, 0, device, updates, quiet, enough=limit)
    wer = min(h["dev_wer"] for h in history)
    print(f"Memorising 32 training clips: error {wer:.3f}", flush=True)
    if wer >= limit:
        raise RuntimeError(
            "the model cannot memorise 32 clips, so the full run would mean nothing"
        )
    return wer


def main(argv=None, sizes=SIZES, epochs=EPOCHS):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--features", type=Path, default=Path("features"))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits, report = load(a.data, sizes)
    y = {s: [list(c.glosses) for c in clips] for s, clips in splits.items()}
    names = ["<blank>"] + sorted({g for s in y["train"] for g in s})
    words = [len(s) for s in y["test"]]
    constant = best_constant(y["train"], y["dev"])
    fixed_guess = [list(constant)] * len(y["test"])
    result = {
        "data": report,
        "settings": {
            "epochs": epochs,
            "batch": BATCH,
            "rate": RATE,
            "weight_decay": DECAY,
            "gradient_clip": CLIP,
            "seeds": SEEDS,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        },
        "baselines": {
            "nothing": summary(y["test"], [[]] * len(y["test"])),
            "one_fixed_sentence": {
                **summary(y["test"], fixed_guess),
                "glosses_in_sentence": len(constant),
            },
        },
        "versions": {},
    }
    wrong = {}
    for version in ("repaired", "original", "tokens_fixed", "whole_clip"):
        x = {s: read_features(a.features, s, splits[s], version) for s in splits}
        if version == "repaired":
            result["memorise_32_clips"] = memorise(
                x["train"], y["train"], names, device
            )
        runs, counts = [], []
        for seed in SEEDS:
            saved = a.out / f"{version}-{seed}.json"
            if saved.exists():
                run = json.loads(saved.read_text())
            else:
                print(f"{version}, seed {seed}", flush=True)
                start = time.time()
                model, epoch, history = fit(
                    x["train"],
                    y["train"],
                    x["dev"],
                    y["dev"],
                    names,
                    seed,
                    device,
                    epochs,
                )
                guesses = predict(model, x["test"], names, device)
                run = {
                    "seed": seed,
                    "best_epoch": epoch,
                    "minutes": (time.time() - start) / 60,
                    "dev_wer": history[epoch - 1]["dev_wer"],
                    "test": summary(y["test"], guesses),
                    "clip_errors": clip_errors(y["test"], guesses).tolist(),
                    "history": history,
                }
                part = saved.with_suffix(".tmp")
                part.write_text(json.dumps(run))
                part.replace(saved)
            print(
                f"  {version} seed {seed}: test error {run['test']['wer']:.3f}",
                flush=True,
            )
            counts.append(run.pop("clip_errors"))
            runs.append({k: v for k, v in run.items() if k != "history"})
        wrong[version] = np.mean(counts, 0)
        result["versions"][version] = {
            "test_wer": float(wrong[version].sum() / sum(words)),
            "interval": interval(wrong[version], words),
            "training_clips_too_short_for_ctc": sum(
                too_short(len(f), t)
                for f, t in zip(x["train"], y["train"], strict=True)
            ),
            "runs": runs,
        }
    result["repaired_minus_original"] = {
        "difference": float((wrong["repaired"] - wrong["original"]).sum() / sum(words)),
        "interval": interval(wrong["repaired"], words, wrong["original"]),
    }
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table(result))


def table(r) -> str:
    rows = ["", "| Test split | Word error rate | 95% interval |", "|---|---:|---:|"]
    rows.append(f"| Predict nothing | {r['baselines']['nothing']['wer']:.3f} | |")
    rows.append(
        f"| One fixed sentence | {r['baselines']['one_fixed_sentence']['wer']:.3f} | |"
    )
    for name in VERSIONS:
        v = r["versions"][name]
        rows.append(
            f"| `{name}` | {v['test_wer']:.3f} | {v['interval'][0]:.3f} to {v['interval'][1]:.3f} |"
        )
    d = r["repaired_minus_original"]
    rows.append("")
    rows.append(
        f"Repaired minus original: {d['difference']:+.3f} ({d['interval'][0]:+.3f} to {d['interval'][1]:+.3f})"
    )
    return "\n".join(rows)


if __name__ == "__main__":
    main()
