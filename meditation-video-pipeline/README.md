# Free Video Pipeline - Meditation Channel (@RadhaaRaam)

Makes a short cinematic video clip from a still picture, for free, with no
paid API and no local GPU. All heavy compute runs on Kaggle's free GPU,
started from GitHub Actions.

Credit: adapted from the Hindi taxi-reel pipeline in this repo
(`sanju-youtube-video-pipeline/`, itself adapted from
[soumyabandi252/mytho-verse-video-gen](https://github.com/soumyabandi252/mytho-verse-video-gen)).
Same idea — GitHub Actions CPU runner pushes a script to a Kaggle GPU
kernel, waits, pulls the output — rebuilt for image-to-video: one input
picture + one prompt -> one 5-second 720p clip.

## How it works

1. You press Run on the `Generate Meditation Clip` workflow in the Actions tab.
2. `meditation-video-pipeline/orchestrator_i2v.py` (GitHub Actions CPU runner):
   - reads your input image and base64-embeds it into the kernel script
     (Kaggle's push API uploads only the code file, so the image has to
     travel inside the script),
   - pushes `meditation-video-pipeline/wan_i2v_kaggle.py` to a Kaggle GPU kernel,
   - polls until the kernel finishes, then downloads `clip.mp4`.
3. On Kaggle's free GPU (T4 x2):
   - Wan 2.2 TI2V-5B animates the picture into a 5-second clip, 1280x704
     at 24 fps, 40 steps, guidance 5.0.
   - The clip is written to `/kaggle/working/clip.mp4`.
4. The workflow uploads `clip.mp4` as an artifact. Download it and use it
   in the edit manually (ffmpeg / CapCut). The chant audio is added in the
   edit, not in this pipeline.

## The model, and why it is this one

We use **Wan-AI/Wan2.2-TI2V-5B-Diffusers** (Wan 2.2 TI2V 5B), not Wan 2.1 I2V.
This was a researched choice, not a default:

- Wan 2.1 image-to-video is **14B only**. The 1.3B checkpoint is
  text-to-video only; there is no official 1.3B I2V. The 14B in BF16 is
  ~31 GB of weights: it does not fit a T4's 16 GB VRAM, and it does not
  fit Kaggle's ~29 GB system RAM either. It only fits quantized (GGUF Q4),
  which diffusers cannot run natively.
- The 5B TI2V is the same Wan family (Apache 2.0), a unified
  text+image-to-video model: 720p @ 24 fps, diffusers class `WanPipeline`,
  ~10 GB in BF16. It fits a T4 with CPU offload.
- Its text encoder is UMT5-XXL (11B, ~22 GB in BF16). We load it in FP8
  (~11 GB) so total RAM stays near ~21 GB, inside Kaggle's ~29 GB. If the
  FP8 load fails, the script falls back to BF16 and warns (it may then
  OOM on RAM).
- We use sequential CPU offload, the most VRAM-safe mode on a T4 (~15 GB
  usable). It is slower than plain model offload; a 5 s 720p clip takes
  roughly 20-45 minutes on a T4.

## Setup (only you can do this part)

1. Create a free [Kaggle](https://www.kaggle.com/) account. Turn on phone
   verification, it is required for internet + GPU kernels.
2. In Kaggle, go to Account Settings, API, "Create New Token". It downloads
   a `kaggle.json` with your `username` and `key`.
3. In this repo, go to Settings, Secrets and variables, Actions, and add:
   - `KAGGLE_USERNAME`
   - `KAGGLE_KEY`
   Never commit these. They are secrets, not files.
4. Add the workflow file (one-time, 2 minutes, in your browser):
   GitHub does not let an app create workflow files, so this one step is
   manual. On github.com, open this repo, click "Add file", "Create new
   file", name it `.github/workflows/generate-meditation-clip.yml`, and paste
   in the contents of `meditation-video-pipeline/generate-meditation-clip.yml`
   from this repo. Commit it. That is the only file I could not push for you.
5. Make sure the repo also contains `meditation-video-pipeline/` (the two
   Python files and the `inputs/` folder with the picture). If they are not
   in the repo yet, upload that folder the same way (Add file / Upload files).
6. Go to the Actions tab, select "Generate Meditation Clip", click
   "Run workflow". The defaults are already the first clip: the Krishna
   walking-beside picture, the cinematic prompt, 5 seconds.
7. Wait. First run can take 30 to 90+ minutes (about 10 GB of model
   weights download + Kaggle GPU queue + 20-45 min of generation). Later
   runs are faster. Then download `clip.mp4` from the run's Artifacts
   section.

## Cost

$0. Kaggle's free tier gives about 30 GPU-hours a week. One 5-second clip
uses roughly 0.5 to 1 GPU-hour (model download + generation), so about 30
to 60 clips a week fit in the free quota. GitHub Actions free tier covers
the orchestrator (CPU only, minutes). No card is needed anywhere.

## The first clip (defaults)

- Image: `meditation-video-pipeline/inputs/krishna-walking-beside.webp`
  (Krishna in blue and gold walking beside a tired man on a road at dawn,
  1920x1280).
- Prompt: "Cinematic film shot. Krishna in blue and gold with a peacock
  feather walks beside a tired man in simple clothes on a quiet road at
  dawn, golden light ahead, soft mist, trees lining the road. Both walk
  forward steadily together in natural realtime, robes and clothes moving
  with each step, golden light growing warmer. Camera: smooth steady
  push-in, then a controlled tracking shot alongside them at eye level,
  50mm lens, shallow depth of field, film grain, warm golden-hour grade,
  24fps film look. No text, no captions, no watermark."
- Duration: 5 seconds, 16:9 landscape, 720p (1280x704), 24 fps.

To make a different clip, change the workflow inputs when you run it
(a different image already in the repo, a new prompt, a different
duration). One clip per run.

## Honest limits

- Wan motion is gentle and ambient (walking, cloth moving, light and mist
  shifting), not acted dialogue with lip-sync. The story is carried by the
  chant audio and the edit, not by actors speaking on camera.
- Faces can warp on fast motion. Keep prompts slow and steady (the default
  prompt already does). If a face warps, regenerate with fewer steps or a
  simpler motion line.
- First run can take 30 to 90+ minutes (model download + GPU queue).
  Later runs are faster.
- Output is 16:9 landscape 720p. For a vertical Short, crop to 9:16 in
  CapCut.
- Uploading to YouTube is manual. Nothing posts without Sanju's approval.
  Watch the downloaded clip first, then use it in the edit.

## What is untested

This pipeline has NOT been run end-to-end. I cannot run Kaggle without
your secrets, so nobody has yet proven, on a real Kaggle T4:

- that the Wan 2.2 TI2V-5B weights load inside Kaggle's ~29 GB RAM with
  the FP8 text encoder (the arithmetic says ~21 GB, but it is unproven),
- that sequential CPU offload + 121 frames at 720p stays inside the T4's
  ~15 GB usable VRAM,
- how long one 5-second clip actually takes on a Kaggle T4,
- or what the clip quality looks like (motion, face stability).

What IS verified: both Python files compile, the workflow YAML parses,
and every model/API fact above was checked against the live Hugging Face
model card and the Kaggle CLI docs on Dec 7, 2026. If the first run OOMs,
the log will show where; the known fixes, in order, are: (1) it is
already on sequential offload — if it still OOMs on VRAM, drop to 480p
(change WIDTH/HEIGHT to 854x480 in `wan_i2v_kaggle.py`); (2) if it OOMs
on RAM, the FP8 text-encoder fallback already ran — the next step is
fewer inference steps (lower NUM_INFERENCE_STEPS to 20-30).
