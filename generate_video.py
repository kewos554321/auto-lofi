"""
Generate a seamlessly loopable cat video using Kling AI,
loop it to 30 minutes, then merge with lofi music.

Usage:
    python generate_video.py
    python generate_video.py --audio output/my_music.wav
    python generate_video.py --duration 1800 --audio output/my_music.wav
    python generate_video.py --resume TASK_ID --audio output/my_music.wav

Requirements:
    pip install httpx PyJWT python-dotenv
    brew install ffmpeg

Env vars (.env):
    KLING_API_KEY=...
    KLING_API_SECRET=...
"""

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx
import jwt
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────

KLING_BASE_URL = "https://api.klingai.com"
KLING_MODEL = "kling-v1-6"
KLING_MODE = "std"        # "std" or "pro"
KLING_DURATION = 10       # seconds per clip (5 or 10)
ASPECT_RATIO = "16:9"     # horizontal for lofi YouTube videos
POLL_INTERVAL = 10        # seconds between polls
POLL_TIMEOUT = 600        # max wait for Kling (10 min)

DEFAULT_PROMPT = (
    "A cute cat sitting by a rainy window in a cozy room, soft warm lamp light, "
    "lo-fi aesthetic, gentle rain drops on glass, blurred bokeh background, "
    "peaceful breathing motion, seamless loop, cinematic 4K, relaxing atmosphere"
)

NEGATIVE_PROMPT = (
    "people, humans, text, watermark, ugly, deformed, low quality, blurry"
)

OUTPUT_DIR = Path("output")


# ── Kling API ──────────────────────────────────────────────────────────────────

def _auth_headers() -> dict:
    api_key = os.environ["KLING_API_KEY"]
    api_secret = os.environ["KLING_API_SECRET"]
    now = int(time.time())
    token = jwt.encode(
        {"iss": api_key, "exp": now + 1800, "nbf": now - 5},
        api_secret,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def submit_task(prompt: str) -> str:
    """Submit a text-to-video task. Returns task_id."""
    url = f"{KLING_BASE_URL}/v1/videos/text2video"
    payload = {
        "model_name": KLING_MODEL,
        "prompt": prompt,
        "negative_prompt": NEGATIVE_PROMPT,
        "cfg_scale": 0.5,
        "mode": KLING_MODE,
        "aspect_ratio": ASPECT_RATIO,
        "duration": str(KLING_DURATION),
        "camera_control": None,
    }
    print("[kling] Submitting task...")
    resp = httpx.post(url, json=payload, headers=_auth_headers(), timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"Kling submit error: {data}")
    task_id = data["data"]["task_id"]
    print(f"[kling] Task submitted: {task_id}")
    return task_id


def poll_task(task_id: str) -> str:
    """Poll until task succeeds. Returns video URL."""
    url = f"{KLING_BASE_URL}/v1/videos/text2video/{task_id}"
    deadline = time.time() + POLL_TIMEOUT
    print(f"[kling] Polling task {task_id}...")

    while time.time() < deadline:
        resp = httpx.get(url, headers=_auth_headers(), timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") != 0:
            raise RuntimeError(f"Kling poll error: {data}")

        status = data["data"]["task_status"]
        print(f"[kling] Status: {status}          ", end="\r", flush=True)

        if status == "succeed":
            print()
            videos = data["data"]["task_result"]["videos"]
            if not videos:
                raise RuntimeError("Task succeeded but no videos returned")
            video_url = videos[0]["url"]
            print(f"[kling] Done! URL: {video_url}")
            return video_url

        if status == "failed":
            reason = data["data"].get("task_status_msg", "unknown")
            raise RuntimeError(f"Kling task failed: {reason}")

        time.sleep(POLL_INTERVAL)

    raise TimeoutError(f"Kling task {task_id} timed out after {POLL_TIMEOUT}s")


def download_video(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] Saving to {dest}...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"[download] {downloaded / total * 100:.1f}%", end="\r", flush=True)
    print(f"\n[download] Saved: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")


# ── FFmpeg helpers ─────────────────────────────────────────────────────────────

def get_duration(path: Path) -> float:
    """Get media duration in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def loop_video(clip_path: Path, target_seconds: int, output_path: Path) -> None:
    """Loop clip to target_seconds using -stream_loop (no re-encode)."""
    clip_dur = get_duration(clip_path)
    loops = int(target_seconds / clip_dur) + 5
    print(f"[ffmpeg] Looping {clip_path.name} ({clip_dur:.1f}s) x{loops} → {target_seconds}s")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-stream_loop", str(loops),
            "-i", str(clip_path),
            "-t", str(target_seconds),
            "-c", "copy",
            str(output_path),
        ],
        check=True,
    )
    print(f"[ffmpeg] Video loop done: {output_path} ({output_path.stat().st_size / 1024 / 1024:.0f} MB)")


def merge_audio_video(video_path: Path, audio_path: Path, target_seconds: int, output_path: Path) -> None:
    """
    Merge looped video with lofi music audio.
    - Loops audio if shorter than target_seconds
    - Both streams trimmed to target_seconds
    - Video stream copied (no re-encode), audio encoded to AAC 192k
    """
    audio_dur = get_duration(audio_path)
    audio_loops = int(target_seconds / audio_dur) + 2
    print(f"[ffmpeg] Audio: {audio_path.name} ({audio_dur:.0f}s), loops needed: {audio_loops}")
    print(f"[ffmpeg] Merging into {output_path.name}...")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # -stream_loop on audio input so it matches the video length
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),            # input 0: looped video (already 30 min)
            "-stream_loop", str(audio_loops),
            "-i", str(audio_path),            # input 1: audio (looped if needed)
            "-t", str(target_seconds),        # trim both to exact duration
            "-map", "0:v:0",                  # video from input 0
            "-map", "1:a:0",                  # audio from input 1
            "-c:v", "copy",                   # copy video stream (fast)
            "-c:a", "aac",                    # encode audio to AAC
            "-b:a", "192k",
            "-shortest",
            str(output_path),
        ],
        check=True,
    )
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"[ffmpeg] Merge done: {output_path} ({size_mb:.0f} MB)")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate loopable cat video via Kling + merge lofi music")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--duration", type=int, default=1800, help="Target duration in seconds (default: 1800 = 30min)")
    parser.add_argument("--audio", metavar="PATH", help="Path to lofi music WAV/MP3 to merge into final video")
    parser.add_argument("--resume", metavar="TASK_ID", help="Resume an existing Kling task by ID")
    args = parser.parse_args()

    if not os.environ.get("KLING_API_KEY") or not os.environ.get("KLING_API_SECRET"):
        raise SystemExit("Error: KLING_API_KEY and KLING_API_SECRET must be set in .env")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_path  = OUTPUT_DIR / f"{ts}_cat_clip.mp4"        # raw 10s Kling clip
    looped_path = OUTPUT_DIR / f"{ts}_cat_loop.mp4"       # looped to 30 min (video only)
    final_path  = OUTPUT_DIR / f"{ts}_cat_final.mp4"      # merged with audio

    # ── Step 1: Generate via Kling ──────────────────────────────────────────────
    if args.resume:
        task_id = args.resume
        print(f"[kling] Resuming task: {task_id}")
    else:
        task_id = submit_task(args.prompt)

    print(f"\n  Task ID (use --resume {task_id} if interrupted)\n")

    video_url = poll_task(task_id)
    download_video(video_url, clip_path)

    # ── Step 2: Loop to target duration ────────────────────────────────────────
    loop_video(clip_path, args.duration, looped_path)

    # ── Step 3: Merge with audio (optional) ────────────────────────────────────
    if args.audio:
        audio_path = Path(args.audio)
        if not audio_path.exists():
            raise SystemExit(f"Audio file not found: {audio_path}")
        merge_audio_video(looped_path, audio_path, args.duration, final_path)
        output_file = final_path
    else:
        print("[info] No --audio specified, skipping merge. Video only.")
        output_file = looped_path

    # ── Done ───────────────────────────────────────────────────────────────────
    mins = args.duration // 60
    print(f"\nDone!")
    print(f"  Raw clip : {clip_path}")
    if args.audio:
        print(f"  Loop only: {looped_path}")
    print(f"  Final    : {output_file}  ({mins} min)")


if __name__ == "__main__":
    main()
