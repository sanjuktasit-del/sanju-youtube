"""
wan_i2v_kaggle.py  (free open-source image-to-video for @RadhaaRaam)
Runs INSIDE a Kaggle Notebook (GPU: T4 x2, forced via orchestrator_i2v.py's
machine_shape). One clip per run: one input image + one prompt -> one
5-second 720p video clip.

MODEL CHOICE (researched Dec 7, 2026 — read before changing it):
  We use Wan-AI/Wan2.2-TI2V-5B-Diffusers (Wan 2.2 TI2V 5B), NOT Wan 2.1 I2V.
  - Wan 2.1 image-to-video is 14B only. The 1.3B checkpoint is
    text-to-video ONLY, there is no official 1.3B I2V. The 14B in BF16 is
    ~31 GB of weights: it does not fit a T4's 16 GB VRAM, and it does not
    fit Kaggle's ~29 GB system RAM either. It only fits quantized (GGUF
    Q4 ~13 GB), which diffusers cannot run natively.
  - The 5B TI2V is the same Wan family (Apache 2.0), a unified
    text+image-to-video model: 720p @ 24 fps, diffusers class
    WanImageToVideoPipeline, ~10 GB in BF16. It fits a T4 with CPU offload.
    (WanPipeline is text-to-video only: its __call__ has no `image`
    argument, which is exactly the TypeError the first Kaggle run hit.)
  - Its text encoder is UMT5-XXL (11B, ~22 GB in BF16). We load it in FP8
    (~11 GB) so total RAM stays near ~21 GB, inside Kaggle's ~29 GB.
    If the FP8 load fails, we fall back to BF16 and warn (it may OOM).
  - Sequential CPU offload is the most VRAM-safe mode on a T4 (~15 GB
    usable). It is slower than plain model offload; a 5 s 720p clip takes
    roughly 20-45 min on a T4. That is fine inside a 12 h Kaggle session.

Pipeline:
  1. Install/upgrade required packages (diffusers >= 0.35.0, the first
     release with Wan 2.2 TI2V support).
  2. Decode the input image (base64-embedded by the orchestrator) and
     centre-crop + resize it to 1280x704 (the model's native 720p size).
  3. Load WanImageToVideoPipeline (TI2V-5B) with the FP8 text encoder, FP32 VAE,
     sequential CPU offload, VAE slicing + tiling.
  4. Generate 121 frames @ 24 fps (~5 s) at 40 steps, guidance 5.0.
  5. Export to /kaggle/working/clip.mp4 (the orchestrator downloads it).

Kaggle settings required:
  - GPU type is forced to T4 x2 via "machine_shape" in orchestrator_i2v.py.
  - Internet: ON (requires phone verification on your Kaggle account).
  - Kernel type: "Script", so it runs headless via `kaggle kernels push`.

Honest limits:
  - Wan motion is gentle/ambient (walking, cloth, light, mist), not acted
    dialogue with lip-sync. The story is carried by the chant audio and
    the edit, not by actors speaking on camera.
  - Faces can warp on fast motion. Keep the prompt's motion slow and
    steady (this prompt already does).
  - First run is slow: ~10 GB of model weights download + Kaggle GPU queue.
  - Output is 16:9 landscape 720p. For a vertical Short, crop in CapCut.
  - Uploading to YouTube is manual. Nothing posts without Sanju's approval.
"""

import subprocess
import sys

print("Installing/upgrading required packages...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U",
     "diffusers>=0.35.0", "transformers>=4.44.0", "accelerate>=0.33.0",
     "imageio-ffmpeg", "sentencepiece", "protobuf"],
    check=True
)

import argparse
import base64
import gc
import os
import traceback

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from PIL import Image
from transformers import UMT5EncoderModel

# --- Values the orchestrator replaces by string substitution (same pattern
# as the taxi pipeline). CLI args below override them for local testing. ---
PROMPT = os.environ.get(
    "SCENE_PROMPT",
    "Cinematic film shot. Krishna in blue and gold with a peacock feather "
    "walks beside a tired man in simple clothes on a quiet road at dawn, "
    "golden light ahead, soft mist, trees lining the road. Both walk "
    "forward steadily together in natural realtime, robes and clothes "
    "moving with each step, golden light growing warmer. Camera: smooth "
    "steady push-in, then a controlled tracking shot alongside them at "
    "eye level, 50mm lens, shallow depth of field, film grain, warm "
    "golden-hour grade, 24fps film look. No text, no captions, no watermark."
)
DURATION_SECONDS = int(os.environ.get("DURATION_SECONDS", "5"))
IMAGE_B64 = os.environ.get("IMAGE_B64", "")

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WORKDIR = "/kaggle/working"

# Native 720p size for TI2V-5B (1280x704 or 704x1280). Landscape here.
WIDTH = 1280
HEIGHT = 704
FPS = 24
NUM_INFERENCE_STEPS = 40  # model-card default for TI2V-5B
GUIDANCE_SCALE = 5.0      # model-card default for TI2V-5B

# Short English negative prompt (Wan's standard negatives, translated).
NEGATIVE_PROMPT = (
    "blurry, low quality, distorted faces, extra fingers, deformed hands, "
    "static image, watermark, text, subtitles, ugly, bad anatomy, cropped, "
    "worst quality, JPEG artefacts"
)

DTYPE = torch.bfloat16  # T4-safe dtype for the transformer + VAE path


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def prepare_image(image_path: str) -> str:
    """Centre-crop the input image to 16:9 and resize to 1280x704."""
    img = Image.open(image_path).convert("RGB")
    target_ratio = WIDTH / HEIGHT
    w, h = img.size
    if w / h > target_ratio:
        new_w = int(h * target_ratio)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = int(w / target_ratio)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    img = img.resize((WIDTH, HEIGHT), Image.LANCZOS)
    out_path = f"{WORKDIR}/input_1280x704.png"
    img.save(out_path)
    print(f"Input image prepared: {out_path} ({WIDTH}x{HEIGHT})")
    return out_path


def load_text_encoder():
    """UMT5-XXL (11B) in FP8 so it fits Kaggle's ~29 GB RAM.

    BF16 would be ~22 GB; FP8 halves it to ~11 GB. Falls back to BF16
    with a warning if the FP8 load fails (it may then OOM on RAM).
    """
    try:
        print("Loading UMT5 text encoder in FP8...")
        return UMT5EncoderModel.from_pretrained(
            MODEL_ID, subfolder="text_encoder",
            torch_dtype=torch.float8_e4m3fn,
        )
    except Exception as e:
        print(f"FP8 text encoder load failed ({e}); falling back to BF16. "
              "This may OOM on Kaggle's ~29 GB RAM.")
        return UMT5EncoderModel.from_pretrained(
            MODEL_ID, subfolder="text_encoder", torch_dtype=DTYPE,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--duration", type=int, default=None)
    parser.add_argument("--image", default=None)
    args = parser.parse_args()

    prompt = args.prompt or PROMPT
    duration = args.duration or DURATION_SECONDS
    os.makedirs(WORKDIR, exist_ok=True)

    # Resolve the input image: --image path wins, else the orchestrator's
    # embedded base64 (IMAGE_B64) is decoded to a file.
    if args.image:
        image_path = args.image
    elif IMAGE_B64:
        image_path = f"{WORKDIR}/input_image"
        print("Decoding embedded input image...")
        with open(image_path, "wb") as f:
            f.write(base64.b64decode(IMAGE_B64))
    else:
        raise RuntimeError(
            "No input image: pass --image or embed IMAGE_B64 via the orchestrator."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        raise RuntimeError("No GPU available - this pipeline requires a GPU kernel.")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name}, VRAM: {total_vram:.1f} GB")
    if "P100" in gpu_name:
        raise RuntimeError(
            "This kernel is running on a P100, which is incompatible with the current "
            "PyTorch build (dropped sm_60 support). Check machine_shape in orchestrator_i2v.py."
        )
    if total_vram < 14:
        print("WARNING: less than 14 GB VRAM detected; generation may OOM. "
              "Sequential CPU offload is already enabled.")

    prepared_image = prepare_image(image_path)

    # Wan's VAE compresses time 4x, so frame count must be 4k+1.
    num_frames = int(duration * FPS) + 1
    print(f"Generating {duration}s clip: {num_frames} frames @ {FPS} fps, "
          f"{WIDTH}x{HEIGHT}, {NUM_INFERENCE_STEPS} steps, guidance {GUIDANCE_SCALE}")

    print("Loading Wan VAE (FP32, per the official diffusers example)...")
    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float32
    )

    text_encoder = load_text_encoder()

    print("Loading WanImageToVideoPipeline (TI2V-5B, BF16)...")
    pipe = WanImageToVideoPipeline.from_pretrained(
        MODEL_ID, vae=vae, text_encoder=text_encoder,
        torch_dtype=DTYPE, low_cpu_mem_usage=True,
    )
    # Most VRAM-safe offload mode for a 15 GB-usable T4. Slower than plain
    # model offload, but it keeps peak VRAM low enough to survive.
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    print("Generating video (this is the slow part, roughly 20-45 min on a T4)...")
    image = load_image(prepared_image)
    frames = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=image,
        height=HEIGHT,
        width=WIDTH,
        num_frames=num_frames,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_INFERENCE_STEPS,
    ).frames[0]

    output_path = f"{WORKDIR}/clip.mp4"
    export_to_video(frames, output_path, fps=FPS)
    print(f"Done. Clip at: {output_path} "
          f"({len(frames)} frames, {FPS} fps, {WIDTH}x{HEIGHT})")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("FATAL ERROR IN PIPELINE:")
        traceback.print_exc()
        sys.exit(1)
