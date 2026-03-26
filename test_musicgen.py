"""
MusicGen 端到端測試腳本（Modal 雲端 GPU 版）
生成真實音樂檔案並下載到本地
"""

import time
import modal
from pathlib import Path

# ── Modal Image ───────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands(
        "apt-get update -y && apt-get install -y "
        "ffmpeg git pkg-config "
        "libavformat-dev libavcodec-dev libavdevice-dev "
        "libavutil-dev libswscale-dev libswresample-dev libavfilter-dev"
    )
    .pip_install(
        "torch==2.4.0",
        "torchaudio==2.4.0",
        "numpy<2",
        "audiocraft",
    )
)

app = modal.App("musicgen-playground", image=image)

volume = modal.Volume.from_name("musicgen-weights", create_if_missing=True)
CACHE_DIR = "/cache"

# ── 生成並回傳音樂 bytes ───────────────────────────────────────────────────────
@app.function(
    gpu="A10G",
    timeout=600,
    volumes={CACHE_DIR: volume},
)
def generate_tracks(model_size: str = "small") -> list[dict]:
    import io
    import os
    import torch
    import torchaudio
    from audiocraft.models import MusicGen

    os.environ["TORCH_HOME"] = CACHE_DIR
    os.environ["HF_HOME"] = CACHE_DIR

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"裝置: {device}  |  CUDA: {torch.version.cuda}")

    t0 = time.time()
    model = MusicGen.get_pretrained(f"facebook/musicgen-{model_size}", device=device)
    volume.commit()
    print(f"模型載入耗時: {time.time() - t0:.1f}s")

    import torch

    sample_rate = model.sample_rate

    prompt = (
        "fingerstyle acoustic guitar, beautiful singing melody line, "
        "clear distinct notes, lyrical and expressive, "
        "clean warm tone, 72 bpm, no drums, no bass, no vocals, "
        "Travis picking, melodic lead guitar, emotional phrasing"
    )

    segment_sec = 29.0
    overlap_sec = 3.0   # 每段取尾端 3s 作為下一段的 prompt 條件
    overlap_samples = int(overlap_sec * sample_rate)
    num_segments = 3    # ~29s + ~26s + ~26s ≈ 81s → 截到 60s

    model.set_generation_params(duration=segment_sec)

    segments = []
    prompt_wav = None   # 第一段不帶 continuation

    for i in range(num_segments):
        print(f"\n生成段落 {i+1}/{num_segments} ({segment_sec}s)...")
        t0 = time.time()
        if prompt_wav is None:
            wav = model.generate([prompt], progress=True)
        else:
            # 用前段結尾做 continuation，旋律線自然延續
            wav = model.generate_continuation(
                prompt_wav,
                prompt_sample_rate=sample_rate,
                descriptions=[prompt],
                progress=True,
            )
        print(f"  完成  {time.time() - t0:.1f}s")
        seg = wav[0].cpu()          # (1, samples)
        segments.append(seg)
        # 取尾端作為下一段的 continuation seed
        prompt_wav = seg[..., -overlap_samples:].unsqueeze(0)

    # 拼接：去掉每段頭部的 overlap（第一段除外）
    combined = segments[0]
    for seg in segments[1:]:
        combined = torch.cat([combined, seg[..., overlap_samples:]], dim=-1)

    # 截斷保護
    combined = combined[..., : 60 * sample_rate]
    total_sec = combined.shape[-1] / sample_rate
    print(f"\n總長度: {total_sec:.1f}s")

    buf = io.BytesIO()
    torchaudio.save(buf, combined, sample_rate, format="wav")

    return [{
        "name": "guitar_demo",
        "prompt": prompt,
        "duration_s": round(total_sec, 1),
        "audio": buf.getvalue(),
    }]


# ── 本地進入點 ────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(model_size: str = "small", out_dir: str = "./output"):
    """
    執行方式：
        modal run test_musicgen.py
        modal run test_musicgen.py --model-size medium
        modal run test_musicgen.py --out-dir ./my_music
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"  MusicGen 端到端測試  (model={model_size})")
    print(f"  輸出目錄: {out_path.resolve()}")
    print("=" * 60)

    with modal.enable_output():
        tracks = generate_tracks.remote(model_size=model_size)

    track = tracks[0]
    filename = out_path / f"{track['name']}.wav"
    filename.write_bytes(track["audio"])
    size_kb = len(track["audio"]) // 1024

    print(f"\n  ✓  {filename.name}")
    print(f"     長度: {track['duration_s']}s")
    print(f"     大小: {size_kb}KB")
    print(f"     路徑: {filename.resolve()}")
