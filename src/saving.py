# Safe saving. Google Drive can run out of space without a clear error, so after every model save we check
# that the file is really there and not empty. If not, the script stops with a clear message, so a failed
# save is never reported as done.
# Research project only, not a diagnostic tool.

import shutil
from pathlib import Path

FULL = "Drive is full or the file was not saved"


def saved_ok(path):
    """True if the file exists and is not empty."""
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def check_saved(path):
    """Stop the script if the file is missing or empty."""
    if not saved_ok(path):
        raise SystemExit(f"SAVE FAILED: {path} is missing or empty. {FULL}.")


def save_checked(state, path):
    """torch.save, then check the file. A write error also stops the script, with the same message."""
    import torch                                               # imported here: run_all.py does not need torch
    try:
        torch.save(state, path)
    except (OSError, RuntimeError) as error:                   # e.g. "No space left on device"
        raise SystemExit(f"SAVE FAILED: {path}: {error}. {FULL}.")
    check_saved(path)


def free_gb(folder):
    """Free space (GB) on the disk that holds this folder (on Colab: the Google Drive quota)."""
    return shutil.disk_usage(folder).free / 1e9
