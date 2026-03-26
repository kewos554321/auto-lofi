"""
Auto Lofi Pipeline
自動生成 30 分鐘 lofi 影片：
  1. Kling AI → 可循環的貓咪 + 吉他場景（10s clip）
  2. ACEStep on Modal GPU → 多首 lofi 音樂（並行生成）
  3. FFmpeg → 循環影片 + 串接音樂 + 合併成最終 MP4

執行方式：
    python pipeline.py
    python pipeline.py --num-tracks 4
    python pipeline.py --skip-music --audio output/my_music.wav
    python pipeline.py --skip-video --video-clip output/clip.mp4
    python pipeline.py --resume JOB_ID
"""

import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from src.config_loader import get_config
from src.logger import get_logger
from src.media import kling_client
from src.assembly.video_composer import concat_audio, loop_video, merge_video_audio

cfg = get_config()
log = get_logger(__name__, cfg["paths"]["log_file"])


def _job_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def _save_state(tmp_dir: Path, state: dict) -> None:
    (tmp_dir / "state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_state(job_id: str) -> dict:
    p = Path(cfg["paths"]["tmp_dir"]) / job_id / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def generate_music(configs: list, music_dir: Path, concat_path: Path) -> None:
    """用 Modal + ACEStep 並行生成音樂（只在需要時 import Modal）。"""
    import modal
    from src.media.music_generator import app, generate_music_track

    log.info("[step2] 並行生成 %d 首 lofi 音樂（每首 %.0fs）",
             len(configs), cfg["music"]["track_duration"])
    for i, c in enumerate(configs):
        log.info("  [%d] seed=%-6d %s...", i + 1, c["seed"], c["prompt"][:55])

    args_list = [
        (c["prompt"], c["seed"], cfg["music"]["track_duration"],
         cfg["music"]["infer_step"], cfg["music"]["guidance_scale"])
        for c in configs
    ]

    with modal.enable_output():
        results = list(generate_music_track.starmap(args_list))

    track_paths = []
    for r in results:
        fname = music_dir / f"track_seed{r['seed']}.wav"
        fname.write_bytes(r["audio"])
        log.info("  ✓ %s  (%.0fs, %dKB)",
                 fname.name, r["duration_s"], len(r["audio"]) // 1024)
        track_paths.append(fname)

    concat_audio(track_paths, concat_path)


def main():
    parser = argparse.ArgumentParser(description="Auto Lofi Pipeline")
    parser.add_argument("--num-tracks", type=int,
                        default=cfg["music"]["default_num_tracks"])
    parser.add_argument("--duration", type=int,
                        default=cfg["video"]["target_duration"])
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--skip-music", action="store_true")
    parser.add_argument("--video-clip", default="")
    parser.add_argument("--audio", default="")
    parser.add_argument("--image", default="",
                        help="直接提供參考圖（本地路徑或 URL），跳過圖片生成")
    parser.add_argument("--resume", default="",
                        help="Job ID 繼續上次的任務")
    args = parser.parse_args()

    job_id  = args.resume or _job_id()
    tmp_dir = Path(cfg["paths"]["tmp_dir"]) / job_id
    out_dir = Path(cfg["paths"]["output_dir"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_path   = tmp_dir / "cat_clip.mp4"
    looped_path = tmp_dir / "cat_loop.mp4"
    music_dir   = tmp_dir / "tracks"
    concat_path = tmp_dir / "music_concat.wav"
    final_path  = out_dir / f"{job_id}_lofi.mp4"

    log.info("=" * 55)
    log.info("Auto Lofi Pipeline  job=%s", job_id)
    log.info("影片長度: %d 分鐘 | 音樂軌數: %d", args.duration // 60, args.num_tracks)
    log.info("=" * 55)

    # ── Step 1: Kling 影片 ────────────────────────────────────────────────────
    if args.skip_video and args.video_clip:
        clip_path = Path(args.video_clip)
        log.info("[step1] 跳過影片生成，使用: %s", clip_path)
    elif clip_path.exists():
        log.info("[step1] 已有影片 clip，跳過: %s", clip_path.name)
    else:
        if not cfg["kling"]["api_key"] or not cfg["kling"]["api_secret"]:
            sys.exit("錯誤: 請在 .env 設定 KLING_API_KEY 和 KLING_API_SECRET")

        state = _load_state(job_id)

        # Step 1a: 取得參考圖（外部提供 or Kling 生成）
        image_url = state.get("image_url") or args.image or None
        if args.image and Path(args.image).exists():
            # 本地圖片 → 上傳轉 base64 給 img2video
            import base64
            image_b64 = base64.b64encode(Path(args.image).read_bytes()).decode()
            image_url = f"data:image/jpeg;base64,{image_b64}"
            log.info("[step1a] 使用本地參考圖: %s", args.image)
        elif args.image:
            # 直接當 URL
            image_url = args.image
            log.info("[step1a] 使用參考圖 URL: %s", image_url[:60])
        elif not image_url:
            log.info("[step1a] 生成靜態參考圖...")
            image_url = kling_client.generate_image(
                prompt=cfg["video_prompt"],
                negative_prompt=cfg["video_negative_prompt"],
            )
            _save_state(tmp_dir, {**state, "image_url": image_url})
            state["image_url"] = image_url

        # Step 1b: 靜態圖 → 影片（鏡頭更穩）
        kling_task_id = state.get("kling_task_id")
        if not kling_task_id:
            log.info("[step1b] 提交 img2video 任務...")
            kling_task_id = kling_client.submit_img2video(
                image_url=image_url,
                prompt=cfg["video_motion_prompt"],
                negative_prompt=cfg["video_negative_prompt"],
            )
            _save_state(tmp_dir, {**state, "kling_task_id": kling_task_id})
            log.info("  → 若中斷，用 --resume %s 繼續", job_id)
        else:
            log.info("[step1b] 恢復 img2video 任務: %s", kling_task_id)

        video_url = kling_client.poll_video_task(kling_task_id)
        kling_client.download_video(video_url, clip_path)

    # ── Step 2: ACEStep 音樂（Modal GPU，並行）────────────────────────────────
    if args.skip_music and args.audio:
        concat_path = Path(args.audio)
        log.info("[step2] 跳過音樂生成，使用: %s", concat_path)
    elif concat_path.exists():
        log.info("[step2] 已有串接音樂，跳過: %s", concat_path.name)
    else:
        music_dir.mkdir(parents=True, exist_ok=True)
        configs = cfg["music_prompts"][:args.num_tracks]
        generate_music(configs, music_dir, concat_path)

    # ── Step 3: FFmpeg 整合 ────────────────────────────────────────────────────
    log.info("[step3] 循環影片 → %d 分鐘", args.duration // 60)
    loop_video(clip_path, args.duration, looped_path)

    log.info("[step4] 合併影片 + 音樂 → %s", final_path.name)
    merge_video_audio(looped_path, concat_path, args.duration, final_path)

    log.info("=" * 55)
    log.info("完成！%d 分鐘 lofi 影片", args.duration // 60)
    log.info("  原始片段 : %s", clip_path)
    log.info("  循環影片 : %s", looped_path)
    log.info("  音樂合集 : %s", concat_path)
    log.info("  最終影片 : %s", final_path)
    log.info("=" * 55)


if __name__ == "__main__":
    main()
