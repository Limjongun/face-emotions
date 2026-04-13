"""
REMOVE BACKGROUND VIDEO (HUMAN) pakai YOLOv8-Seg
Output: MP4 background hijau (greenscreen) + opsi 1080p

Install:
  pip install ultralytics opencv-python numpy

Run:
  python remove_bg_video_yolo_seg.py
"""

from ultralytics import YOLO
import cv2
import os
import numpy as np

# ================== KONFIGURASI ==================
SEG_WEIGHTS = r"D:\face\runs\segment\my-seg6\weights\best.pt"

VIDEO_IN  = r"D:\face\vcc2.mp4"      # ganti
VIDEO_OUT = r"D:\face\output_nobg_green_1080pw.mp4"

CONF = 0.35
IMG_SIZE = 640
DEVICE = 0  # 0 untuk GPU, atau "cpu"

TARGET_CLASS_NAMES = {"person", "human", "people"}

MORPH_KERNEL = 3
FEATHER_BLUR = 5

FORCE_1080P = True
TARGET_W, TARGET_H = 1920, 1080
KEEP_ASPECT_WITH_PADDING = True

# warna background pengganti (greenscreen)
BG_COLOR_BGR = (0, 255, 0)

# tracking agar mask stabil (pakai track, bukan predict)
USE_TRACK = True


def resize_bgr_to_1080p(img_bgr, target_w=1920, target_h=1080, keep_aspect=True):
    h, w = img_bgr.shape[:2]
    if not keep_aspect:
        return cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def build_union_mask(result, orig_hw):
    H, W = orig_hw
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return None

    masks = result.masks.data
    if masks is None or len(masks) == 0:
        return None

    masks_np = masks.detach().cpu().numpy().astype(np.float32)     # (N, mh, mw)
    cls_np = result.boxes.cls.detach().cpu().numpy().astype(int)   # (N,)
    names = result.names

    human_idxs = []
    for i, cid in enumerate(cls_np):
        cname = str(names.get(int(cid), "")).lower()
        if cname in TARGET_CLASS_NAMES:
            human_idxs.append(i)

    use_idxs = human_idxs if len(human_idxs) > 0 else list(range(masks_np.shape[0]))

    union = None
    for i in use_idxs:
        m = masks_np[i]
        if m.shape[0] != H or m.shape[1] != W:
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        union = m if union is None else np.maximum(union, m)

    return np.clip(union, 0.0, 1.0)


def postprocess_mask(mask01: np.ndarray):
    m = (mask01 * 255).astype(np.uint8)

    if MORPH_KERNEL and MORPH_KERNEL > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL, MORPH_KERNEL))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)

    if FEATHER_BLUR and FEATHER_BLUR > 0:
        b = FEATHER_BLUR if FEATHER_BLUR % 2 == 1 else FEATHER_BLUR + 1
        m = cv2.GaussianBlur(m, (b, b), 0)

    return (m.astype(np.float32) / 255.0)


def composite_green(frame_bgr, mask01):
    """
    mask01 0..1: 1 = manusia, 0 = background
    Output: frame dengan background hijau
    """
    if mask01 is None:
        return frame_bgr

    m = np.clip(mask01, 0.0, 1.0).astype(np.float32)
    m3 = np.dstack([m, m, m])

    fg = frame_bgr.astype(np.float32)
    bg = np.full_like(fg, BG_COLOR_BGR, dtype=np.float32)

    out = fg * m3 + bg * (1 - m3)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    if not os.path.exists(SEG_WEIGHTS):
        raise FileNotFoundError(f"weights tidak ditemukan: {SEG_WEIGHTS}")
    if not os.path.exists(VIDEO_IN):
        raise FileNotFoundError(f"video input tidak ditemukan: {VIDEO_IN}")

    model = YOLO(SEG_WEIGHTS)

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise RuntimeError("Gagal membuka video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_w = TARGET_W if FORCE_1080P else in_w
    out_h = TARGET_H if FORCE_1080P else in_h

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError("Gagal membuat VideoWriter. Coba ganti output path/codec.")

    print("Mulai proses video... tekan 'q' untuk berhenti.")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        H, W = frame.shape[:2]

        # ====== pakai track supaya stabil antar frame ======
        if USE_TRACK:
            r = model.track(frame, conf=CONF, imgsz=IMG_SIZE, device=DEVICE, persist=True, verbose=False)[0]
        else:
            r = model.predict(frame, conf=CONF, imgsz=IMG_SIZE, device=DEVICE, verbose=False)[0]

        mask01 = build_union_mask(r, (H, W))
        if mask01 is not None:
            mask01 = postprocess_mask(mask01)

        out_frame = composite_green(frame, mask01)

        if FORCE_1080P:
            out_frame = resize_bgr_to_1080p(out_frame, TARGET_W, TARGET_H, KEEP_ASPECT_WITH_PADDING)

        writer.write(out_frame)
        cv2.imshow("NoBG Video (Green)", out_frame)

        if frame_idx % 30 == 0:
            print(f"Frame: {frame_idx}")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("Selesai.")
    print(f"Output video: {os.path.abspath(VIDEO_OUT)}")


if __name__ == "__main__":
    main()
