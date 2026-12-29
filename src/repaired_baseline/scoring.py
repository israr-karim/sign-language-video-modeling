"""Word error rate with its parts, simple baselines and bootstrap intervals."""

from collections import Counter

import numpy as np


def errors(reference, guess) -> tuple[int, int, int]:
    """Fewest (substitutions, deletions, insertions) that turn the reference into the guess."""
    row = [(j, 0, 0, j) for j in range(len(guess) + 1)]
    for i, word in enumerate(reference, 1):
        new = [(i, 0, i, 0)]
        for j, other in enumerate(guess, 1):
            t, s, d, n = row[j - 1]
            options = [(t + (word != other), s + (word != other), d, n)]
            t, s, d, n = row[j]
            options.append((t + 1, s, d + 1, n))
            t, s, d, n = new[j - 1]
            options.append((t + 1, s, d, n + 1))
            new.append(min(options))
        row = new
    return row[-1][1:]


def summary(references, guesses) -> dict:
    parts = np.array([errors(r, g) for r, g in zip(references, guesses, strict=True)])
    words = sum(map(len, references))
    s, d, n = (int(v) for v in parts.sum(0))
    return {
        "wer": (s + d + n) / words,
        "substitutions": s,
        "deletions": d,
        "insertions": n,
        "words": words,
        "clips": len(references),
    }


def clip_errors(references, guesses) -> np.ndarray:
    return np.array(
        [sum(errors(r, g)) for r, g in zip(references, guesses, strict=True)], float
    )


def interval(wrong, words, other=None, samples=2000, seed=0) -> list[float]:
    """95% bootstrap interval over clips, for one error rate or for `wrong` minus `other`."""
    wrong, words = np.asarray(wrong, float), np.asarray(words, float)
    diff = wrong if other is None else wrong - np.asarray(other, float)
    pick = np.random.default_rng(seed).integers(0, len(words), (samples, len(words)))
    return [
        float(v)
        for v in np.percentile(diff[pick].sum(1) / words[pick].sum(1), [2.5, 97.5])
    ]


def best_constant(train, dev, tries=300) -> tuple[str, ...]:
    """The training sentence that scores best on dev when given for every clip.

    Tries the most common sentences and the most common single glosses."""
    sentences = [s for s, _ in Counter(map(tuple, train)).most_common(tries)]
    singles = [(g,) for g, _ in Counter(g for s in train for g in s).most_common(20)]
    return min(
        sentences + singles, key=lambda s: clip_errors(dev, [s] * len(dev)).sum()
    )
