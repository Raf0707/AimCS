import json
import cv2
import numpy as np
import time
import os

CFG_PATH = "config.json"

def load_cfg(path=CFG_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def to_np(arr):
    return np.array(arr, dtype=np.int32)

def find_largest_contour(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    return largest

def main():
    cfg = load_cfg()

    # video source may be int (0) or path string
    vs = cfg.get("video", {}).get("source", 0)
    try:
        video_source = int(vs)
    except Exception:
        video_source = vs

    frame_w = cfg.get("video", {}).get("frame_width", None)
    frame_h = cfg.get("video", {}).get("frame_height", None)
    show_fps = cfg.get("video", {}).get("show_fps", True)

    color = cfg.get("detection", {}).get("color", {})
    lower1 = to_np(color.get("lower1", [0,120,70]))
    upper1 = to_np(color.get("upper1", [10,255,255]))
    lower2 = to_np(color.get("lower2", [170,120,70]))
    upper2 = to_np(color.get("upper2", [180,255,255]))

    min_contour_area = cfg.get("detection", {}).get("min_contour_area", 300)
    morph = cfg.get("detection", {}).get("morphology", {})
    kernel_size = morph.get("kernel_size", 7)
    open_it = morph.get("open_iterations", 1)
    close_it = morph.get("close_iterations", 1)

    visual = cfg.get("visual", {})
    show_mask = visual.get("show_mask", True)
    crosshair_size = visual.get("crosshair_size", 20)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Не удаётся открыть источник видео:", video_source)
        return

    if frame_w and frame_h:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_h)

    fps_last = time.time()
    fps = 0.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        frame_center = (w // 2, h // 2)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_it)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_it)

        contour = find_largest_contour(mask, min_contour_area)
        target_pos = None
        if contour is not None:
            M = cv2.moments(contour)
            if M.get("m00", 0) != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                target_pos = (cx, cy)
                cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
                cv2.circle(frame, target_pos, 6, (0, 255, 0), -1)
                cv2.putText(frame, f"Target: {cx},{cy}", (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # draw crosshair
        cx, cy = frame_center
        s = crosshair_size
        cv2.line(frame, (cx - s, cy), (cx + s, cy), (255, 255, 255), 1)
        cv2.line(frame, (cx, cy - s), (cx, cy + s), (255, 255, 255), 1)
        cv2.circle(frame, frame_center, 4, (255, 255, 255), -1)

        if target_pos is not None:
            tx, ty = target_pos
            dx = tx - cx
            dy = ty - cy
            dist = (dx*dx + dy*dy) ** 0.5
            cv2.arrowedLine(frame, frame_center, target_pos, (0, 255, 255), 2, tipLength=0.05)
            cv2.putText(frame, f"dx={dx}, dy={dy}, dist={int(dist)}", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        if show_mask:
                    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    mask_resized = cv2.resize(mask_bgr, (w // 3, h // 3))
                    # place mask in top-right corner
                    mh, mw = mask_resized.shape[:2]
                    frame[0:mh, w-mw:w] = mask_resized
        
                # FPS calculation
                if show_fps:
                    t1 = time.time()
                    fps = 0.9 * fps + 0.1 * (1.0 / (t1 - fps_last)) if fps_last else 0.0
                    fps_last = t1
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
                cv2.imshow("Aim Demo", frame)
        
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break
        
            cap.release()
            cv2.destroyAllWindows()
        
        if name == "main":
            main()
