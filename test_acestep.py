"""
ACE-Step 端到端測試腳本（Modal 雲端 GPU 版）
生成真實音樂檔案並下載到本地

GitHub: https://github.com/ace-step/ACE-Step
"""

import time
import modal
from pathlib import Path
from datetime import datetime

# ── Modal Image ───────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands(
        "apt-get update -y && apt-get install -y ffmpeg git"
    )
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "numpy<2",
        "huggingface_hub",
        "diffusers",
        "transformers",
        "accelerate",
        "soundfile",
    )
    .run_commands(
        "pip install git+https://github.com/ace-step/ACE-Step.git"
    )
)

app = modal.App("acestep-playground", image=image)

volume = modal.Volume.from_name("acestep-weights", create_if_missing=True)
CACHE_DIR = "/cache"


# ── 生成並回傳音樂 bytes ───────────────────────────────────────────────────────
@app.function(
    gpu="A10G",
    timeout=600,
    volumes={CACHE_DIR: volume},
)
def generate_track(
    prompt: str = "",
    duration: float = 30.0,
    lyrics: str = "",
) -> dict:
    import os
    import torch

    os.environ["HF_HOME"] = CACHE_DIR

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"裝置: {device}  |  CUDA: {torch.version.cuda}")

    # ── 載入 ACE-Step pipeline ────────────────────────────────────────────────
    from acestep.pipeline_ace_step import ACEStepPipeline

    checkpoint_dir = f"{CACHE_DIR}/ace-step-checkpoints"

    t0 = time.time()
    pipe = ACEStepPipeline(
        checkpoint_dir=checkpoint_dir,
        device_id=0,
        dtype="bfloat16",
    )
    volume.commit()
    print(f"模型載入耗時: {time.time() - t0:.1f}s")

    # ── 預設 prompt（lo-fi / 吉他風格）────────────────────────────────────────
    if not prompt:
        prompt = (
            "lo-fi hip hop, fingerstyle acoustic guitar, warm and mellow, "
            "jazzy chords, clean audio, relaxing study music, "
            "72 bpm, no vocals, emotional and nostalgic"
        )

    print(f"\nPrompt: {prompt}")
    print(f"時長: {duration}s")

    output_path = "/tmp/acestep_output.wav"

    t0 = time.time()
    pipe(
        prompt=prompt,
        lyrics=lyrics if lyrics else "[instrumental]",
        audio_duration=duration,
        infer_step=27,
        guidance_scale=15.0,
        scheduler_type="euler",
        cfg_type="apg",
        manual_seeds=["42"],
        task="text2music",
        save_path=output_path,
        format="wav",
    )
    print(f"生成耗時: {time.time() - t0:.1f}s")

    with open(output_path, "rb") as f:
        audio_bytes = f.read()

    return {
        "name": "acestep_demo",
        "prompt": prompt,
        "duration_s": round(duration, 1),
        "audio": audio_bytes,
    }


# ── 本地進入點 ────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(
    duration: float = 30.0,
    out_dir: str = "./output",
    prompt: str = "",
    lyrics: str = "",
):
    """
    執行方式：
        modal run test_acestep.py
        modal run test_acestep.py --duration 60
        modal run test_acestep.py --prompt "jazz piano, night club, 90 bpm"
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  ACE-Step 端到端測試")
    print(f"  時長: {duration}s  |  輸出目錄: {out_path.resolve()}")
    print("=" * 60)

    with modal.enable_output():
        track = generate_track.remote(
            prompt=prompt,
            duration=duration,
            lyrics=lyrics,
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = "_".join(track["prompt"].split()[:4]).replace(",", "")
    filename = out_path / f"{ts}_{slug}.wav"
    filename.write_bytes(track["audio"])
    size_kb = len(track["audio"]) // 1024

    print(f"\n  ✓  {filename.name}")
    print(f"     長度: {track['duration_s']}s")
    print(f"     大小: {size_kb}KB")
    print(f"     路徑: {filename.resolve()}")
