"""Apply the reviewed VAE cache patch to the local Wan source.

Run with: uv run --frozen python scripts/setup_wan.py
Clone the documented source first. Python dependencies remain managed by uv.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

COMMIT = "1ea34ff48f87168174e12956e200b1d908b1c5ff"
VAE_FILE = "wan/modules/vae2_2.py"


def setup() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "third_party" / "Wan2.2"
    patch = (root / "patches" / "wan2.2_vae_zero3_cache.patch").read_bytes()
    if not source.is_dir():
        raise FileNotFoundError(f"Place the documented Wan source at {source} before applying the patch; see README.md")

    def git(*args: str, **kwargs):
        return subprocess.check_output(["git", "-C", str(source), *args], **kwargs)

    if git("rev-parse", "HEAD", text=True).strip() != COMMIT:
        raise RuntimeError("Existing Wan checkout has a different commit; inspect it before changing it")
    status = git("status", "--porcelain", "--untracked-files=all", text=True)
    if not status:
        subprocess.run(["git", "-C", str(source), "apply", "--check", "-"], input=patch, check=True)
        subprocess.run(["git", "-C", str(source), "apply", "-"], input=patch, check=True)
    elif (
        status != f" M {VAE_FILE}\n"
        or subprocess.run(
            ["git", "-C", str(source), "apply", "--reverse", "--check", "-"],
            input=patch,
            capture_output=True,
        ).returncode
        != 0
    ):
        raise RuntimeError("Existing Wan checkout has other changes; preserve and inspect them")
    print(f"Wan source ready: {COMMIT}; VAE cache patch applied")


if __name__ == "__main__":
    setup()
