import math
from pathlib import Path
import cv2


def video_metadata(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or n <= 0:
        raise ValueError("Video has no readable FPS/frame count")
    return {"fps": fps, "frame_count": n, "duration_s": n / fps, "width": w, "height": h}


def extract_frames(path, out_dir, interval_s: float = 2.0, max_frames: int = 60,
                   max_width: int = 960, start_epoch: float = 0.0) -> tuple[list[dict], float]:
    """Sample frames every `interval_s` seconds (auto-widened so at most `max_frames` are kept).
    Timestamp = start_epoch + frame_index / fps, so original video timing is preserved.
    Returns (frames, interval_used)."""
    meta = video_metadata(path)
    fps = meta["fps"]
    interval = max(interval_s, 1.0 / fps)
    if meta["duration_s"] / interval > max_frames:
        interval = meta["duration_s"] / max_frames
    step = max(1, int(round(interval * fps)))
    targets = set(range(0, meta["frame_count"], step))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    frames, idx = [], 0
    while len(frames) < max_frames:
        if not cap.grab():
            break
        if idx in targets:
            ok, img = cap.retrieve()
            if ok:
                h, w = img.shape[:2]
                if w > max_width:
                    img = cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
                fp = out / f"frame_{idx:07d}.jpg"
                cv2.imwrite(str(fp), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frames.append({"frame_id": f"f{idx:07d}", "ts": start_epoch + idx / fps, "video_t": idx / fps,
                               "path": str(fp), "width": img.shape[1], "height": img.shape[0]})
        idx += 1
    cap.release()
    return frames, step / fps
