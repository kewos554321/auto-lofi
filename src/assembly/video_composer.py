"""
FFmpeg 整合：
  - 串接多首音樂 WAV
  - 循環短影片到目標長度
  - 合併影片 + 音樂成最終 MP4
"""

import json
import subprocess
from pathlib import Path

import static_ffmpeg
static_ffmpeg.add_paths()  # 自動把 ffmpeg/ffprobe binary 加入 PATH

from src.config_loader import get_config
from src.logger import get_logger

log = get_logger(__name__, get_config()["paths"]["log_file"])


def ffprobe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def _run(cmd: list[str], desc: str) -> None:
    log.debug("ffmpeg: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("%s 失敗:\n%s", desc, result.stderr[-2000:])
        raise RuntimeError(f"{desc} 失敗 (code {result.returncode})")
    log.info("%s 完成", desc)


def concat_audio(track_paths: list[Path], output_path: Path) -> None:
    """將多首 WAV 串接成一個檔案。"""
    log.info("串接 %d 首音樂 → %s", len(track_paths), output_path.name)
    concat_list = output_path.parent / "_concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in track_paths),
        encoding="utf-8",
    )
    _run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
         "-i", str(concat_list), "-c", "copy", str(output_path)],
        "音樂串接",
    )
    concat_list.unlink(missing_ok=True)
    dur = ffprobe_duration(output_path)
    log.info("串接完成: %s (%.0fs)", output_path.name, dur)


def loop_video(clip: Path, target_sec: int, output: Path) -> None:
    """循環短影片到目標秒數（串流複製，不重新編碼）。"""
    clip_dur = ffprobe_duration(clip)
    loops    = int(target_sec / clip_dur) + 5
    log.info("循環影片 %s (%.1fs) × %d → %ds", clip.name, clip_dur, loops, target_sec)
    output.parent.mkdir(parents=True, exist_ok=True)
    _run(
        ["ffmpeg", "-y",
         "-stream_loop", str(loops),
         "-i", str(clip),
         "-t", str(target_sec),
         "-c", "copy",
         str(output)],
        "影片循環",
    )
    log.info("循環影片完成: %s (%.0f MB)",
             output.name, output.stat().st_size / 1024 / 1024)


def merge_video_audio(video: Path, audio: Path, target_sec: int, output: Path) -> None:
    """合併循環影片 + 音樂；音樂不足時自動循環補滿。"""
    cfg = get_config()
    audio_dur   = ffprobe_duration(audio)
    audio_loops = int(target_sec / audio_dur) + 2
    log.info("音樂 %s (%.0fs)，循環 %d 次補滿 %ds",
             audio.name, audio_dur, audio_loops, target_sec)
    output.parent.mkdir(parents=True, exist_ok=True)
    _run(
        ["ffmpeg", "-y",
         "-i", str(video),
         "-stream_loop", str(audio_loops),
         "-i", str(audio),
         "-t", str(target_sec),
         "-map", "0:v:0",
         "-map", "1:a:0",
         "-c:v", "copy",
         "-c:a", "aac",
         "-b:a", cfg["video"]["audio_bitrate"],
         "-shortest",
         str(output)],
        "影片音樂合併",
    )
    size_mb = output.stat().st_size / 1024 / 1024
    log.info("最終影片: %s (%.0f MB)", output.name, size_mb)
