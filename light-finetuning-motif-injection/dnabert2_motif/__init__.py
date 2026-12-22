"""One-epoch DNABERT-2 fine-tuning and paired motif injection."""

__version__ = "0.3.0"

# The 0.2.0 package used the same splits, training settings and saved weights.
COMPATIBLE_RUNS = frozenset({"0.2.0", __version__})
