"""The small trained part: a bidirectional LSTM with CTC loss."""

import torch
from torch import nn

BLANK = 0


class Recogniser(nn.Module):
    def __init__(self, inputs: int, glosses: int, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        self.enter = nn.Sequential(
            nn.LayerNorm(inputs),
            nn.Linear(inputs, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.leave = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * hidden, glosses + 1)
        )

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.enter(x), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = nn.utils.rnn.pad_packed_sequence(
            self.lstm(packed)[0], batch_first=True
        )
        return self.leave(out).log_softmax(-1)


def greedy(log_probs, lengths) -> list[list[int]]:
    """Best label at every step, then drop repeats and blanks."""
    out = []
    for path, n in zip(log_probs.argmax(-1).cpu(), lengths.tolist(), strict=True):
        path = torch.unique_consecutive(path[:n]).tolist()
        out.append([p for p in path if p != BLANK])
    return out


def too_short(steps: int, target) -> bool:
    """CTC needs one step per gloss and one more between equal neighbours."""
    return steps < len(target) + sum(a == b for a, b in zip(target, target[1:]))
