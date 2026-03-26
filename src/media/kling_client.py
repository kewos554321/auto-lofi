"""
Kling AI client：
  - generate_image()     文字 → 靜態圖（img2video 的參考圖）
  - submit_img2video()   靜態圖 → 影片（鏡頭更穩定）
  - poll_video_task()    輪詢影片任務
  - download_video()     下載影片
"""

import time
from pathlib import Path

import httpx
import jwt

from src.config_loader import get_config
from src.logger import get_logger

_BASE_URL = "https://api.klingai.com"

log = get_logger(__name__, get_config()["paths"]["log_file"])


def _auth_headers() -> dict:
    cfg = get_config()["kling"]
    now = int(time.time())
    token = jwt.encode(
        {"iss": cfg["api_key"], "exp": now + 1800, "nbf": now - 5},
        cfg["api_secret"],
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def _post(endpoint: str, payload: dict) -> dict:
    resp = httpx.post(f"{_BASE_URL}{endpoint}", json=payload,
                      headers=_auth_headers(), timeout=30)
    if not resp.is_success:
        raise RuntimeError(f"Kling HTTP {resp.status_code}: {resp.text}")
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"Kling 錯誤: {data}")
    return data


def _get(endpoint: str) -> dict:
    resp = httpx.get(f"{_BASE_URL}{endpoint}", headers=_auth_headers(), timeout=30)
    if not resp.is_success:
        raise RuntimeError(f"Kling HTTP {resp.status_code}: {resp.text}")
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"Kling 錯誤: {data}")
    return data


# ── Step 1: 文字 → 靜態圖 ──────────────────────────────────────────────────────

def generate_image(prompt: str, negative_prompt: str = "") -> str:
    """用 Kling 生成靜態圖，回傳圖片 URL。"""
    cfg = get_config()["kling"]
    log.info("Kling 生成靜態圖...")
    data = _post("/v1/images/generations", {
        "model_name": "kling-v1",
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "image_ratio": cfg["aspect_ratio"].replace(":", "-"),  # "16:9" → "16-9"
        "image_count": 1,
    })
    task_id = data["data"]["task_id"]
    log.info("Kling 圖片 task_id: %s", task_id)

    # 輪詢圖片任務
    deadline = time.time() + cfg["poll_timeout"]
    while time.time() < deadline:
        result = _get(f"/v1/images/generations/{task_id}")
        status = result["data"]["task_status"]
        log.debug("圖片狀態: %s", status)
        if status == "succeed":
            images = result["data"]["task_result"]["images"]
            url = images[0]["url"]
            log.info("靜態圖完成: %s", url)
            return url
        if status == "failed":
            raise RuntimeError(f"Kling 圖片失敗: {result}")
        time.sleep(cfg["poll_interval"])

    raise TimeoutError("Kling 圖片任務逾時")


# ── Step 2: 靜態圖 → 影片（鏡頭更穩）──────────────────────────────────────────

def submit_img2video(image_url: str, prompt: str, negative_prompt: str = "") -> str:
    """用參考圖生成影片任務，回傳 task_id。"""
    cfg = get_config()["kling"]
    log.info("Kling 提交 img2video 任務...")
    data = _post("/v1/videos/image2video", {
        "model_name": cfg["model"],
        "image_url": image_url,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "cfg_scale": 0.5,
        "mode": cfg["mode"],
        "duration": str(cfg["clip_duration"]),
    })
    task_id = data["data"]["task_id"]
    log.info("img2video task_id: %s", task_id)
    return task_id


# ── 共用：輪詢影片任務 ─────────────────────────────────────────────────────────

def poll_video_task(task_id: str) -> str:
    """輪詢影片任務直到完成，回傳影片 URL。"""
    cfg = get_config()["kling"]
    deadline = time.time() + cfg["poll_timeout"]
    log.info("輪詢影片任務 %s...", task_id)

    while time.time() < deadline:
        data = _get(f"/v1/videos/image2video/{task_id}")
        status = data["data"]["task_status"]
        log.debug("影片狀態: %s", status)
        if status == "succeed":
            videos = data["data"]["task_result"]["videos"]
            if not videos:
                raise RuntimeError("任務成功但無影片")
            url = videos[0]["url"]
            log.info("影片完成: %s", url)
            return url
        if status == "failed":
            raise RuntimeError(f"Kling 影片失敗: {data}")
        time.sleep(cfg["poll_interval"])

    raise TimeoutError(f"Kling 影片任務 {task_id} 逾時")


# ── 下載 ───────────────────────────────────────────────────────────────────────

def download_video(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("下載影片 → %s", dest)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=8192):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r[download] {done / total * 100:.1f}%", end="", flush=True)
    print()
    log.info("下載完成: %s (%.1f MB)", dest.name, dest.stat().st_size / 1024 / 1024)
