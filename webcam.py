from ultralytics import YOLO
import cv2
import os
import time
import webbrowser
from collections import deque

# ================== KONFIGURASI ==================
WEIGHTS = r"D:\face\runs\train\signal-yolo11s\weights\best.pt"
WEBCAM_INDEX = 0

IMG_SIZE = 640
DEVICE = 0          # 0 untuk GPU, atau "cpu"
CONF_THRES = 0.78   # threshold tinggi (coba 0.75 - 0.85)
IOU_THRES = 0.5

# "Jeda antar frame": hanya proses 1 dari N frame
PROCESS_EVERY_N_FRAMES = 3  # semakin besar = semakin ada jeda/lebih ringan

# Stabilizer: gesture harus muncul konsisten sebelum dianggap "diterima"
STABLE_NEED = 4      # butuh N kemunculan berturut-turut
MIN_GESTURE_GAP = 0.6  # detik, jeda minimal antar gesture yang diterima

# Sequence settings
SEQ_TIMEOUT = 7.0       # detik, urutan harus selesai dalam waktu ini
TRIGGER_COOLDOWN = 8.0  # detik, cooldown setelah trigger buka web

# Mapping kombinasi gesture -> URL
# Sesuaikan nama label sesuai dataset kamu: 'palm', 'pistol', 'v', 'twin', dll.
SEQUENCES = {
    ("palm", "pistol", "v", "twin"): "https://www.google.com",        # buka Google
    ("thumb", "v"): "https://www.youtube.com",                        # contoh web lain
    ("palm", "palm"): "https://web.whatsapp.com",                     # contoh web lain
    ("v", "v", "thumb"): "https://chat.openai.com",                   # contoh web lain
}

# Style drawing
BOX_THICKNESS = 1
FONT_THICKNESS = 1
LABEL_BG_COLOR = (255, 0, 0)         # biru (BGR)
LABEL_TEXT_COLOR = (255, 255, 255)   # putih
LABEL_ALPHA = 0.78
BOX_COLOR = (0, 255, 255)            # kuning


def draw_label_box_alpha(img, text, x, y,
                         bg_color=LABEL_BG_COLOR,
                         text_color=LABEL_TEXT_COLOR,
                         font_scale=0.55,
                         thickness=1,
                         pad=6,
                         alpha=0.78):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x1 = int(x)
    y2 = int(y)
    y1 = int(y2 - th - baseline - pad * 2)
    x2 = int(x1 + tw + pad * 2)

    h, w = img.shape[:2]
    if y1 < 0:  # kalau kepentok atas, pindah ke bawah
        y1 = int(y2)
        y2 = int(y1 + th + baseline + pad * 2)

    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w - 1, x2); y2 = min(h - 1, y2)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    tx = x1 + pad
    ty = y2 - pad
    cv2.putText(img, text, (tx, ty), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_box_elegant(img, xyxy, label=None, color=BOX_COLOR, thickness=1):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        draw_label_box_alpha(img, label, x1, y1, alpha=LABEL_ALPHA, thickness=FONT_THICKNESS)


def overlay_status(img, lines, x=10, y=25, line_h=22):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x, y + i * line_h), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    if not os.path.exists(WEIGHTS):
        raise FileNotFoundError(f"weights tidak ditemukan: {WEIGHTS}")

    model = YOLO(WEIGHTS)

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("Gagal membuka webcam.")
        return

    # Buffer stabilizer untuk label
    last_labels = deque(maxlen=STABLE_NEED)
    stable_label = None
    stable_conf = 0.0

    # History gesture diterima (label, timestamp)
    accepted = deque()
    last_accept_time = 0.0
    last_accept_label = None

    last_trigger_time = 0.0
    frame_idx = 0

    print("Infer combo running... tekan 'q' keluar | 'r' reset sequence")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        now = time.time()

        # default display: tetap tampilkan frame, tapi infer hanya tiap N frame
        det_label, det_conf, det_box = None, 0.0, None

        if frame_idx % PROCESS_EVERY_N_FRAMES == 0:
            results = model.predict(
                source=frame,
                imgsz=IMG_SIZE,
                conf=CONF_THRES,
                iou=IOU_THRES,
                device=DEVICE,
                verbose=False
            )

            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                # Ambil deteksi terbaik (confidence tertinggi)
                best_i = int(r.boxes.conf.argmax().item())
                conf = float(r.boxes.conf[best_i].item())
                cls_id = int(r.boxes.cls[best_i].item())
                name = model.names.get(cls_id, str(cls_id))
                xyxy = r.boxes.xyxy[best_i].tolist()

                det_label, det_conf, det_box = name, conf, xyxy

            # Update stabilizer
            last_labels.append(det_label)

            # Stabil jika label sama berturut-turut dan tidak None
            if len(last_labels) == STABLE_NEED and last_labels.count(last_labels[0]) == STABLE_NEED and last_labels[0] is not None:
                stable_label = last_labels[0]
                stable_conf = det_conf
            else:
                # kalau tidak stabil, jangan ubah stable_label (biar tidak flicker cepat)
                pass

            # Terima gesture bila:
            # 1) sudah stabil
            # 2) tidak sama dengan gesture terakhir yang diterima
            # 3) ada jeda minimal antar accept
            if stable_label is not None:
                if (stable_label != last_accept_label) and ((now - last_accept_time) >= MIN_GESTURE_GAP):
                    last_accept_label = stable_label
                    last_accept_time = now

                    accepted.append((stable_label, now))

                    # Buang history yang terlalu lama (lebih dari timeout)
                    while accepted and (now - accepted[0][1]) > SEQ_TIMEOUT:
                        accepted.popleft()

                    # Cek apakah suffix history cocok salah satu sequence
                    hist_labels = [x[0] for x in accepted]
                    for seq, url in SEQUENCES.items():
                        if len(hist_labels) >= len(seq) and tuple(hist_labels[-len(seq):]) == seq:
                            # Cooldown trigger
                            if (now - last_trigger_time) >= TRIGGER_COOLDOWN:
                                last_trigger_time = now
                                print(f"[TRIGGER] {seq} -> {url}")
                                webbrowser.open(url, new=2)  # buka tab baru

                                # Reset history supaya tidak trigger ulang
                                accepted.clear()
                                last_accept_label = None
                            break

        # Draw deteksi terbaru (kalau ada)
        if det_box is not None:
            draw_box_elegant(frame, det_box, label=f"{det_label} {det_conf:.2f}", thickness=BOX_THICKNESS)

        # Overlay status
        hist_labels = [x[0] for x in accepted]
        status_lines = [
            f"CONF_THRES={CONF_THRES} | every={PROCESS_EVERY_N_FRAMES} frames | stable_need={STABLE_NEED}",
            f"Stable: {stable_label} ({stable_conf:.2f})" if stable_label else "Stable: -",
            f"Seq: {' -> '.join(hist_labels) if hist_labels else '-'}",
            "Keys: q=quit | r=reset"
        ]
        overlay_status(frame, status_lines)

        cv2.imshow("Hand Signal Combo", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        if key == ord('r'):
            accepted.clear()
            last_labels.clear()
            stable_label = None
            last_accept_label = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
