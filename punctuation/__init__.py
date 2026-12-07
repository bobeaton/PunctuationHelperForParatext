"""Learn a Paratext project's punctuation and suggest it where it is missing or inconsistent."""
import os

# Set before transformers is imported (python -m punctuation imports this file first).
# transformers 5.2x installs the `kernels` package and by default swaps in optimized layers downloaded
# from the Hugging Face Hub at every model.train(): several unauthenticated API calls per cross-validation
# fold, which hit the Hub's rate limit (HTTP 429) and crashed a run. These models don't need them.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# Windows without Developer Mode can't make symlinks; the Hub cache works anyway, so don't warn about it.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
