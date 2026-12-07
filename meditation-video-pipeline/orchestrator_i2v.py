"""
orchestrator_i2v.py  (free open-source image-to-video for @RadhaaRaam)
Runs on GitHub Actions (CPU only, no GPU needed). Talks to the Kaggle API to:
  1. Push a kernel (meditation-video-pipeline/wan_i2v_kaggle.py) with the
     user's prompt, duration and input image baked in.
  2. Poll until the Kaggle GPU kernel finishes running.
  3. Download the kernel's clip.mp4 back into the repo/workflow artifact.

Adapted from video-pipeline/orchestrator.py (Hindi taxi reel). Same Kaggle
API usage and error handling; the only new piece is the input image, which
is base64-embedded into the kernel script (Kaggle's push API uploads only
the code file, so there is no other way to ship an image file to the
kernel without creating a dataset).

Requires:
  pip install kaggle
  Kaggle API token as env vars: KAGGLE_USERNAME, KAGGLE_KEY
  (Store these as GitHub Actions secrets, never commit them.)

Usage (from the repo root):
  python meditation-video-pipeline/orchestrator_i2v.py \
    --image meditation-video-pipeline/inputs/krishna-walking-beside.webp \
    --prompt "Cinematic film shot. Krishna in blue and gold walks beside a tired man on a road at dawn." \
    --duration 5 \
    --kaggle-user your_kaggle_username \
    --slug sanju-meditation-clip

Important: The Kaggle CLI does NOT inherit the accelerator you pick in the web UI
when pushing headlessly. The "machine_shape": "NvidiaTeslaT4" field below is what
actually forces a T4 GPU instead of Kaggle's default P100 assignment. This must be
present in kernel-metadata.json on every single push, not just set once in the UI.
(Kaggle retired the P100 on 15 Sep 2026; "NvidiaTeslaT4" is the value that means
GPU T4 x2 in the kernels API.)
"""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

KERNEL_SCRIPT = "meditation-video-pipeline/wan_i2v_kaggle.py"
POLL_INTERVAL_SECONDS = 60
MAX_WAIT_SECONDS = 3 * 60 * 60  # 3 hours safety cap

DEFAULT_PROMPT = (
    "Cinematic film shot. Krishna in blue and gold with a peacock feather "
    "walks beside a tired man in simple clothes on a quiet road at dawn, "
    "golden light ahead, soft mist, trees lining the road. Both walk "
    "forward steadily together in natural realtime, robes and clothes "
    "moving with each step, golden light growing warmer. Camera: smooth "
    "steady push-in, then a controlled tracking shot alongside them at "
    "eye level, 50mm lens, shallow depth of field, film grain, warm "
    "golden-hour grade, 24fps film look. No text, no captions, no watermark."
)
DEFAULT_DURATION = 5


def build_kernel_folder(work_dir: Path, kaggle_user: str, slug: str,
                        prompt: str, duration: int, image_path: str):
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(KERNEL_SCRIPT, work_dir / Path(KERNEL_SCRIPT).name)

    metadata = {
        "id": f"{kaggle_user}/{slug}",
        "title": slug,
        "code_file": Path(KERNEL_SCRIPT).name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(work_dir / "kernel-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Embed the prompt, duration and image directly into the script since
    # Kaggle kernels don't accept custom runtime env vars via the push API,
    # and the push uploads only the code file (no extra image file).
    script_path = work_dir / Path(KERNEL_SCRIPT).name
    content = script_path.read_text()

    # PROMPT is a multi-line os.environ.get(...) block; replace the whole
    # assignment (non-greedy up to the closing paren on its own line).
    new_content, n = re.subn(
        r"^PROMPT = os\.environ\.get\(.*?^\)",
        f"PROMPT = {json.dumps(prompt)}",
        content, count=1, flags=re.MULTILINE | re.DOTALL,
    )
    if n != 1:
        raise RuntimeError("Could not find the PROMPT block to replace in the kernel script.")
    content = new_content

    old_duration = 'DURATION_SECONDS = int(os.environ.get("DURATION_SECONDS", "5"))'
    if old_duration not in content:
        raise RuntimeError("Could not find the DURATION_SECONDS line to replace in the kernel script.")
    content = content.replace(old_duration, f"DURATION_SECONDS = {int(duration)}")

    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    image_b64 = base64.b64encode(image_file.read_bytes()).decode("ascii")
    print(f"Embedded input image: {image_path} ({image_file.stat().st_size} bytes, "
          f"{len(image_b64)} base64 chars)")

    old_image = 'IMAGE_B64 = os.environ.get("IMAGE_B64", "")'
    if old_image not in content:
        raise RuntimeError("Could not find the IMAGE_B64 line to replace in the kernel script.")
    content = content.replace(old_image, f"IMAGE_B64 = {json.dumps(image_b64)}")

    script_path.write_text(content)


def push_kernel(work_dir: Path):
    subprocess.run(["kaggle", "kernels", "push", "-p", str(work_dir)], check=True)


def wait_for_completion(kaggle_user: str, slug: str):
    kernel_ref = f"{kaggle_user}/{slug}"
    elapsed = 0
    while elapsed < MAX_WAIT_SECONDS:
        result = subprocess.run(
            ["kaggle", "kernels", "status", kernel_ref],
            capture_output=True, text=True
        )
        status_line = result.stdout.strip()
        print(f"[{elapsed}s] {status_line}")
        if '"complete"' in status_line or 'has status "complete"' in status_line:
            return True
        if "error" in status_line.lower():
            raise RuntimeError(f"Kaggle kernel failed: {status_line}")
        time.sleep(POLL_INTERVAL_SECONDS)
        elapsed += POLL_INTERVAL_SECONDS
    raise TimeoutError("Kaggle kernel did not finish within the max wait window.")


def download_output(kaggle_user: str, slug: str, dest_dir: Path):
    kernel_ref = f"{kaggle_user}/{slug}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "kernels", "output", kernel_ref, "-p", str(dest_dir)],
        check=True
    )
    clip_path = dest_dir / "clip.mp4"
    if not clip_path.exists():
        raise FileNotFoundError("clip.mp4 not found in kernel output.")
    return clip_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True,
                        help="Path to the input image in the repo, e.g. "
                             "meditation-video-pipeline/inputs/krishna-walking-beside.webp")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION)
    parser.add_argument("--kaggle-user", required=True)
    parser.add_argument("--slug", default="sanju-meditation-clip")
    args = parser.parse_args()

    work_dir = Path("kaggle_job_i2v")
    build_kernel_folder(work_dir, args.kaggle_user, args.slug,
                        args.prompt, args.duration, args.image)
    push_kernel(work_dir)
    wait_for_completion(args.kaggle_user, args.slug)
    output_path = download_output(args.kaggle_user, args.slug, Path("output"))
    print(f"Video ready at: {output_path}")


if __name__ == "__main__":
    main()
