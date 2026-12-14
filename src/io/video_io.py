"""
Video frames as project images: extract every Nth frame of a video file.
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".webm")


@dataclass
class VideoInfo:
    frames: int
    fps: float
    width: int
    height: int

    @property
    def seconds(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


def video_info(path: str) -> Optional[VideoInfo]:
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None
        return VideoInfo(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                         int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def extract_frames(path: str, out_dir: str, step: int = 1, start: int = 0, end: Optional[int] = None,
                   max_frames: Optional[int] = None, ext: str = ".jpg",
                   progress: Optional[Callable[[int, int], bool]] = None) -> List[str]:
    """
    Write frames start, start+step, ... (before `end`) as <video stem>_<frame:06d><ext>.
    Frame numbers in the names are the video's own, so labels can be matched
    back to time stamps (frame / fps). Returns the written paths.
    """
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f"Could not open the video {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    end = min(end, total) if end and total else (end or total or None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    step = max(1, int(step))
    written: List[str] = []
    wanted = len(range(start, end, step)) if end else None
    if max_frames:
        wanted = min(wanted, max_frames) if wanted else max_frames
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frame_no = start
        while end is None or frame_no < end:
            if max_frames and len(written) >= max_frames:
                break
            if progress and not progress(len(written), wanted or 0):
                break
            ok = cap.grab()
            if not ok:
                break
            if (frame_no - start) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                target = out / f"{stem}_{frame_no:06d}{ext}"
                params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext.lower() in (".jpg", ".jpeg") else []
                if not cv2.imwrite(str(target), frame, params):
                    raise OSError(f"Could not write {target}")
                written.append(str(target))
            frame_no += 1
    finally:
        cap.release()
    return written
