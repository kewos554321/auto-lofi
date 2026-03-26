"""
ACEStep 音樂生成（Modal GPU）。
定義 Modal app 與遠端函式，由 pipeline.py 的 local_entrypoint 呼叫。
"""

import modal

# ── Modal Image ───────────────────────────────────────────────────────────────

image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands("apt-get update -y && apt-get install -y ffmpeg git")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "numpy<2",
        "huggingface_hub",
        "diffusers",
        "transformers",
        "accelerate",
        "soundfile",
        "pyyaml",
    )
    .run_commands("pip install git+https://github.com/ace-step/ACE-Step.git")
)

app    = modal.App("auto-lofi-pipeline", image=image)
volume = modal.Volume.from_name("acestep-weights", create_if_missing=True)
CACHE_DIR = "/cache"


# ── 遠端函式 ──────────────────────────────────────────────────────────────────

@app.function(gpu="A10G", timeout=900, volumes={CACHE_DIR: volume})
def generate_music_track(prompt: str, seed: int, duration: float,
                         infer_step: int = 60, guidance_scale: float = 7.5) -> dict:
    """
    在 Modal GPU 上用 ACEStep 生成單首 lofi 音樂。
    回傳 {"seed": int, "prompt": str, "duration_s": float, "audio": bytes}
    """
    import os
    import time as _time
    import torch
    from acestep.pipeline_ace_step import ACEStepPipeline

    os.environ["HF_HOME"] = CACHE_DIR
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ACEStep] device={device} | seed={seed} | duration={duration}s")

    pipe = ACEStepPipeline(
        checkpoint_dir=f"{CACHE_DIR}/ace-step-checkpoints",
        device_id=0,
        dtype="bfloat16",
    )
    volume.commit()  # 快取模型權重，下次啟動更快

    out_path = f"/tmp/track_{seed}.wav"
    t0 = _time.time()
    pipe(
        prompt=prompt,
        lyrics="[instrumental]",
        audio_duration=duration,
        infer_step=infer_step,
        guidance_scale=guidance_scale,
        scheduler_type="euler",
        cfg_type="apg",
        manual_seeds=[str(seed)],
        task="text2music",
        save_path=out_path,
        format="wav",
    )
    elapsed = _time.time() - t0
    print(f"[ACEStep] 完成 seed={seed}，耗時 {elapsed:.1f}s")

    return {
        "seed": seed,
        "prompt": prompt,
        "duration_s": duration,
        "audio": open(out_path, "rb").read(),
    }
