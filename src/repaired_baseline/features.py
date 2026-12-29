"""Turn a clip into features with the frozen video model, reading its tokens correctly."""

import numpy as np
import torch

from .sampling import WINDOW, padded_length, window_starts

CHECKPOINT = "google/vivit-b-16x2-kinetics400"
SIDE = 14  # 224 pixels / 16 pixels per patch
STEPS = WINDOW // 2  # the model reads frames in pairs
GRID = 2


def scale(frames: torch.Tensor) -> torch.Tensor:
    """Pixel values as the checkpoint's own processor makes them (see `check_scaling`)."""
    return (frames.float() / 127.5 - 1.0 - 0.5) / 0.5


def check_scaling(processor) -> None:
    """Stop if `scale` differs from the processor published with the checkpoint."""
    frames = np.random.default_rng(0).integers(0, 256, (WINDOW, 224, 224, 3), np.uint8)
    official = processor(list(frames), return_tensors="pt")["pixel_values"][0]
    ours = scale(torch.from_numpy(frames)).permute(0, 3, 1, 2)
    if official.shape != ours.shape or (official.float() - ours).abs().max() > 1e-3:
        raise RuntimeError("pixel scaling does not match the checkpoint's processor")


def fixed_tokens(hidden: torch.Tensor) -> torch.Tensor:
    """(windows, 3137, d) -> (windows, 16, 4, d): time steps, then a 2 x 2 picture grid."""
    windows, tokens, d = hidden.shape
    if tokens != 1 + STEPS * SIDE * SIDE:
        raise ValueError(f"unexpected token count {tokens}")
    patches = hidden[:, 1:].reshape(windows, STEPS, SIDE, SIDE, d)
    half = SIDE // GRID
    cells = patches.reshape(windows, STEPS, GRID, half, GRID, half, d)
    return cells.mean(dim=(3, 5)).reshape(windows, STEPS, GRID * GRID, d)


def original_tokens(hidden: torch.Tensor) -> torch.Tensor:
    """The thesis reading: 32 groups of 98, class token kept, last patch dropped. For comparison."""
    windows, tokens, d = hidden.shape
    per_frame = tokens // WINDOW
    kept = hidden[:, : WINDOW * per_frame].reshape(windows, WINDOW, per_frame, d)
    return kept.mean(dim=2)


def join(parts: torch.Tensor, starts: list[int], length: int) -> torch.Tensor:
    """Place each window at its own time and average where windows overlap."""
    total = torch.zeros(
        length, *parts.shape[2:], dtype=torch.float32, device=parts.device
    )
    count = torch.zeros(length, device=parts.device)
    for part, start in zip(parts, starts, strict=True):
        total[start : start + len(part)] += part.float()
        count[start : start + len(part)] += 1
    if (count == 0).any():
        raise RuntimeError("part of the clip was not covered")
    return total / count.reshape(-1, *[1] * (total.dim() - 1))


@torch.no_grad()
def clip_features(
    model, frames: np.ndarray, device, dtype, batch=8
) -> dict[str, np.ndarray]:
    """Features for one clip of (frames, 224, 224, 3) uint8 pictures.

    fixed:         (frames / 2, 4, d), whole clip, tokens read correctly
    original:      (frames, d), whole clip, tokens read as in the thesis
    original_last: (32, d), the last window only, tokens read as in the thesis"""
    length, starts = padded_length(len(frames)), window_starts(len(frames))
    if length > len(frames):
        frames = np.concatenate(
            [frames, np.repeat(frames[-1:], length - len(frames), 0)]
        )
    clip = torch.from_numpy(frames)
    fixed, original = [], []
    for i in range(0, len(starts), batch):
        block = torch.stack([clip[s : s + WINDOW] for s in starts[i : i + batch]]).to(
            device
        )
        pixels = scale(block).permute(0, 1, 4, 2, 3).to(dtype)
        hidden = model(pixel_values=pixels).last_hidden_state
        fixed.append(fixed_tokens(hidden))
        original.append(original_tokens(hidden))
    fixed, original = torch.cat(fixed), torch.cat(original)
    out = {
        "fixed": join(fixed, [s // 2 for s in starts], length // 2),
        "original": join(original, starts, length),
        "original_last": original[-1],
    }
    arrays = {k: v.float().cpu().numpy().astype(np.float16) for k, v in out.items()}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise RuntimeError("the video model returned values that are not finite")
    return arrays
