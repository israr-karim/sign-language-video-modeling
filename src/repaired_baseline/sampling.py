"""Choose which frames the video model sees, so that the whole clip is covered."""

WINDOW = 32
STRIDE = 16


def padded_length(frames: int) -> int:
    """Length after repeating the last frame: at least one window, and even.

    ViViT reads frames in pairs, so an odd clip would split a pair between windows."""
    if frames < 1:
        raise ValueError("a clip needs at least one frame")
    return max(WINDOW, frames + frames % 2)


def window_starts(frames: int) -> list[int]:
    """First frame of every window. The last window always ends on the last frame."""
    length = padded_length(frames)
    starts = list(range(0, length - WINDOW + 1, STRIDE))
    if starts[-1] != length - WINDOW:
        starts.append(length - WINDOW)
    return starts
