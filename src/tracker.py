"""
✏️ Air Drawing — Draw with your fingers in the air!
=====================================================
GESTURES:
  ☝️  Index finger only     → DRAW mode  (draws on canvas)
  ✌️  Index + Middle        → MOVE mode  (hover, no drawing)
  ✊  Fist                  → ERASE area under hand
  🖐  Open hand (5 fingers) → CLEAR entire canvas
  👍  Thumbs up             → SAVE screenshot

CONTROLS:
  1-7       → Change color
  +/-       → Brush size up/down
  Q         → Quit
  C         → Clear canvas
  S         → Save drawing
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────
COLORS = {
    "1": ("Red",       (0,   0,   255)),
    "2": ("Orange",    (0,   140, 255)),
    "3": ("Yellow",    (0,   220, 220)),
    "4": ("Green",     (0,   210,  80)),
    "5": ("Cyan",      (220, 200,   0)),
    "6": ("Blue",      (255,  80,   0)),
    "7": ("Magenta",   (200,   0, 200)),
    "8": ("White",     (255, 255, 255)),
}

ERASER_RADIUS   = 40
DEFAULT_COLOR   = "1"
DEFAULT_BRUSH   = 8
MIN_BRUSH       = 2
MAX_BRUSH       = 40
SMOOTHING       = 0.65      # 0=no smoothing, 1=frozen
SAVE_DIR        = os.path.expanduser("~/Desktop")

# ──────────────────────────────────────────────────────────
# MediaPipe setup
# ──────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

FINGER_TIPS = [4, 8, 12, 16, 20]

def finger_states(lm, handedness):
    up = []
    up.append(lm[4].x < lm[3].x if handedness == "Right" else lm[4].x > lm[3].x)
    for tip in FINGER_TIPS[1:]:
        up.append(lm[tip].y < lm[tip - 2].y)
    return up   # [thumb, index, middle, ring, pinky]

def detect_gesture(states):
    t, i, m, r, p = states
    if i and not m and not r and not p:
        return "DRAW"
    if i and m and not r and not p:
        return "MOVE"
    if not any(states):
        return "ERASE"
    if all(states):
        return "CLEAR"
    if t and not i and not m and not r and not p:
        return "SAVE"
    return "MOVE"

# ──────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────
def put_text(img, text, pos, scale=0.6, color=(255,255,255), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, scale, (0,0,0), thickness+2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness)

def draw_panel(img, x1, y1, x2, y2, color=(15,15,25), alpha=0.7):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)

def draw_cursor(img, cx, cy, gesture, color, brush):
    if gesture == "DRAW":
        cv2.circle(img, (cx, cy), brush, color, -1)
        cv2.circle(img, (cx, cy), brush+2, (255,255,255), 1)
    elif gesture == "MOVE":
        cv2.circle(img, (cx, cy), 12, (200,200,200), 2)
        cv2.line(img, (cx-16, cy), (cx+16, cy), (200,200,200), 1)
        cv2.line(img, (cx, cy-16), (cx, cy+16), (200,200,200), 1)
    elif gesture == "ERASE":
        cv2.circle(img, (cx, cy), ERASER_RADIUS, (80,80,80), 2)
        cv2.circle(img, (cx, cy), ERASER_RADIUS, (30,30,30), -1)
        put_text(img, "ERASE", (cx-25, cy+5), 0.45, (150,150,150))

def draw_color_palette(img, current_key, w):
    """Draw color swatches at top."""
    sw = 36   # swatch width
    gap = 6
    total = len(COLORS) * (sw + gap) - gap
    sx = (w - total) // 2
    sy = 10
    for i, (key, (name, bgr)) in enumerate(COLORS.items()):
        x = sx + i * (sw + gap)
        selected = (key == current_key)
        cv2.rectangle(img, (x, sy), (x+sw, sy+sw), bgr, -1)
        if selected:
            cv2.rectangle(img, (x-3, sy-3), (x+sw+3, sy+sw+3), (255,255,255), 2)
        put_text(img, key, (x+12, sy+sw-6), 0.4,
                 (0,0,0) if sum(bgr) > 400 else (255,255,255), 1)

# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("❌ Camera not found.")
        return

    ret, frame = cap.read()
    h, w = frame.shape[:2]

    canvas      = np.zeros((h, w, 3), dtype=np.uint8)   # drawing layer
    prev_pt     = None
    smooth_pt   = None
    color_key   = DEFAULT_COLOR
    brush_size  = DEFAULT_BRUSH
    save_count  = 0
    prev_time   = time.time()
    gesture     = "MOVE"
    flash_msg   = ""
    flash_timer = 0

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.75,
        min_tracking_confidence=0.65,
    )

    print("✏️  Air Drawing started! Use gestures to draw.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        _, bgr = COLORS[color_key]

        results = hands.process(rgb)

        cx, cy = -1, -1
        if results.multi_hand_landmarks:
            for hand_lms, hand_info in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                label  = hand_info.classification[0].label
                lm     = hand_lms.landmark
                states = finger_states(lm, label)
                gesture = detect_gesture(states)

                # Index fingertip as drawing point
                tip = lm[8]
                raw_x, raw_y = int(tip.x * w), int(tip.y * h)

                # Smooth the position
                if smooth_pt is None:
                    smooth_pt = (raw_x, raw_y)
                else:
                    sx = int(smooth_pt[0] * SMOOTHING + raw_x * (1 - SMOOTHING))
                    sy = int(smooth_pt[1] * SMOOTHING + raw_y * (1 - SMOOTHING))
                    smooth_pt = (sx, sy)
                cx, cy = smooth_pt

                # ── Act on gesture ──────────────────────
                if gesture == "DRAW":
                    if prev_pt:
                        cv2.line(canvas, prev_pt, (cx, cy), bgr, brush_size)
                        # Glow effect: draw wider semi-transparent line beneath
                        glow = canvas.copy()
                        cv2.line(glow, prev_pt, (cx, cy), bgr, brush_size * 3)
                        cv2.addWeighted(glow, 0.15, canvas, 0.85, 0, canvas)
                    prev_pt = (cx, cy)

                elif gesture == "ERASE":
                    cv2.circle(canvas, (cx, cy), ERASER_RADIUS, (0,0,0), -1)
                    prev_pt = None

                elif gesture == "CLEAR":
                    canvas[:] = 0
                    prev_pt   = None
                    flash_msg   = "Canvas Cleared!"
                    flash_timer = time.time()

                elif gesture == "SAVE":
                    prev_pt = None
                    # debounce: save once per thumbs-up hold
                    if time.time() - flash_timer > 1.5:
                        combined = cv2.addWeighted(frame, 0.3, canvas, 0.9, 0)
                        fname = os.path.join(SAVE_DIR, f"air_drawing_{save_count:03d}.png")
                        cv2.imwrite(fname, combined)
                        save_count += 1
                        flash_msg   = f"Saved! → {fname}"
                        flash_timer = time.time()
                        print(f"💾 {flash_msg}")

                else:  # MOVE
                    prev_pt = None

                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
        else:
            prev_pt   = None
            smooth_pt = None
            gesture   = "MOVE"

        # ── Blend canvas onto frame ──────────────────────
        mask = canvas.astype(bool).any(axis=2)
        frame[mask] = cv2.addWeighted(frame, 0.15, canvas, 0.95, 0)[mask]

        # ── Color palette ────────────────────────────────
        draw_color_palette(frame, color_key, w)

        # ── Bottom HUD ───────────────────────────────────
        draw_panel(frame, 0, h-52, w, h)

        gesture_colors = {
            "DRAW":  (0, 220, 100),
            "MOVE":  (180, 180, 180),
            "ERASE": (0, 100, 255),
            "CLEAR": (0, 0, 255),
            "SAVE":  (0, 200, 255),
        }
        g_color = gesture_colors.get(gesture, (180,180,180))
        put_text(frame, f"✦ {gesture}", (16, h-22), 0.65, g_color, 1)

        color_name = COLORS[color_key][0]
        put_text(frame, f"Color: {color_name}", (160, h-22), 0.55, bgr)
        put_text(frame, f"Brush: {brush_size}px", (340, h-22), 0.55, (200,200,200))

        fps = 1 / max(time.time() - prev_time, 1e-6)
        prev_time = time.time()
        put_text(frame, f"FPS: {fps:.0f}", (w-110, h-22), 0.55, (100,255,180))

        legend = "1-8:Color  +/-:Brush  C:Clear  S:Save  Q:Quit"
        put_text(frame, legend, (int(w/2)-200, h-22), 0.45, (140,140,140))

        # ── Cursor ───────────────────────────────────────
        if cx >= 0:
            draw_cursor(frame, cx, cy, gesture, bgr, brush_size)

        # ── Flash message ────────────────────────────────
        if flash_msg and time.time() - flash_timer < 2.0:
            alpha = min(1.0, 2.0 - (time.time() - flash_timer))
            color = (int(0*alpha), int(220*alpha), int(120*alpha))
            put_text(frame, flash_msg, (w//2 - 180, h//2),
                     0.9, color, 2)
        elif time.time() - flash_timer >= 2.0:
            flash_msg = ""

        cv2.imshow("✏️  Air Drawing — Point to draw!", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas[:] = 0
            flash_msg, flash_timer = "Canvas Cleared!", time.time()
        elif key == ord('s'):
            combined = cv2.addWeighted(frame, 0.3, canvas, 0.9, 0)
            fname = os.path.join(SAVE_DIR, f"air_drawing_{save_count:03d}.png")
            cv2.imwrite(fname, combined)
            save_count += 1
            flash_msg, flash_timer = f"Saved! → {fname}", time.time()
            print(f"💾 {flash_msg}")
        elif chr(key) in COLORS:
            color_key = chr(key)
        elif key == ord('+') or key == ord('='):
            brush_size = min(brush_size + 2, MAX_BRUSH)
        elif key == ord('-'):
            brush_size = max(brush_size - 2, MIN_BRUSH)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("👋 Air Drawing closed.")

if __name__ == "__main__":
    main()