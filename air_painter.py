import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# ─── Landmark smoother (fixes jittery drawing) ─────────────────────
class LandmarkSmoother:
    """
    Stores last N positions and returns their average.
    This makes the drawing line smooth instead of shaky.
    """
    def __init__(self, buffer_size=5):
        self.xs = deque(maxlen=buffer_size)
        self.ys = deque(maxlen=buffer_size)

    def update(self, x, y):
        self.xs.append(x)
        self.ys.append(y)

    def get(self):
        if not self.xs:
            return 0, 0
        # Return average of last N positions
        return int(np.mean(self.xs)), int(np.mean(self.ys))

    def reset(self):
        self.xs.clear()
        self.ys.clear()

smoother = LandmarkSmoother(buffer_size=5)

# ─── MediaPipe setup ───────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,           # 0=fast, 1=accurate (use 1)
    min_detection_confidence=0.80,
    min_tracking_confidence=0.80
)

# Custom landmark drawing style (thin, subtle on PIP)
lm_style  = mp_draw.DrawingSpec(color=(0,200,100), thickness=1, circle_radius=2)
con_style = mp_draw.DrawingSpec(color=(0,150,80),  thickness=1)

# ─── Webcam setup ──────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

ret, frame = cap.read()
h, w, _ = frame.shape

# ─── UI layout constants ────────────────────────────────────────────
TOOLBAR_H     = 100   # tall enough for 2 rows, no overlap
ROW1_Y        = 35    # center y of row 1 (colors + tools)
ROW2_Y        = 75    # center y of row 2 (gesture hints)

COLOR_X_START = 120   # where color dots begin
COLOR_RADIUS  = 14    # dot radius
COLOR_GAP     = 36    # gap between dot centers

PIP_W, PIP_H  = 220, 124   # webcam PIP size
DEAD_ZONE     = 3           # min pixel movement before drawing

# ─── Colors (smartboard marker style) ─────────────────────────────
# Stored as BGR (OpenCV format)
COLORS = {
    'blue':   (180, 80,  20),
    'red':    (30,  30,  200),
    'green':  (20,  150, 30),
    'black':  (20,  20,  20),
    'purple': (170, 30,  130),
    'orange': (0,   130, 230),
    'yellow': (0,   200, 240),
    'teal':   (150, 130, 10),
}
COLOR_LIST  = list(COLORS.items())   # [(name, bgr), ...]
color_idx   = 0
draw_color  = COLOR_LIST[0][1]
brush_size  = 4

# ─── Canvas (the whiteboard) ───────────────────────────────────────
def make_canvas():
    c = np.ones((h, w, 3), dtype=np.uint8) * 248
    # Draw faint grid
    for y in range(TOOLBAR_H, h, 60):
        cv2.line(c, (0, y), (w, y), (228, 228, 225), 1)
    for x in range(0, w, 60):
        cv2.line(c, (x, TOOLBAR_H), (x, h), (228, 228, 225), 1)
    return c

canvas = make_canvas()

# ─── Draw toolbar ─────────────────────────────────────────────────
def draw_toolbar(board, cur_color_idx, cur_mode, cur_brush, hand_ok):
    # Background — two rows
    cv2.rectangle(board, (0, 0), (w, TOOLBAR_H), (32, 32, 52), -1)

    # Row separator
    cv2.line(board, (0, 56), (w, 56), (55, 55, 80), 1)

    # Bottom border
    cv2.line(board, (0, TOOLBAR_H), (w, TOOLBAR_H), (70, 70, 100), 2)

    # ── Row 1: title | colors | size | mode badge | status ──────────
    # App title
    cv2.putText(board, "Air Painter",
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 220), 1)

    # Vertical separator after title
    cv2.line(board, (100, 10), (100, 50), (70, 70, 100), 1)

    # Color dots — row 1
    for i, (name, bgr) in enumerate(COLOR_LIST):
        cx = COLOR_X_START + i * COLOR_GAP
        if i == cur_color_idx:
            # White ring for selected
            cv2.circle(board, (cx, ROW1_Y), COLOR_RADIUS + 5, (255, 255, 255), 2)
        cv2.circle(board, (cx, ROW1_Y), COLOR_RADIUS, bgr, -1)
        # Subtle border on dot
        cv2.circle(board, (cx, ROW1_Y), COLOR_RADIUS, (90, 90, 110), 1)

    # Separator after colors
    sep1_x = COLOR_X_START + len(COLOR_LIST) * COLOR_GAP + 14
    cv2.line(board, (sep1_x, 10), (sep1_x, 50), (70, 70, 100), 1)

    # Brush size circles
    sizes     = [3, 6, 11]
    size_keys = ['S', 'M', 'L']
    bx = sep1_x + 18
    for i, (sz, key) in enumerate(zip(sizes, size_keys)):
        cx = bx + i * 46
        col = (255, 255, 255) if sizes[i] == cur_brush else (120, 120, 140)
        cv2.circle(board, (cx, ROW1_Y), sz, col, -1)
        if sizes[i] == cur_brush:
            cv2.circle(board, (cx, ROW1_Y), sz + 5, (200, 200, 220), 1)
        cv2.putText(board, key,
                    (cx - 4, ROW1_Y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (130, 130, 150), 1)

    # Separator after sizes
    sep2_x = bx + len(sizes) * 46 + 14
    cv2.line(board, (sep2_x, 10), (sep2_x, 50), (70, 70, 100), 1)

    # Mode badge
    MODE_STYLES = {
        'draw':  ((15, 150, 55),  'Drawing'),
        'erase': ((160, 80, 30),  'Erasing'),
        'laser': ((30,  30, 200), 'Laser  '),
        'pause': ((80,  80, 90),  'Paused '),
    }
    badge_bgr, badge_txt = MODE_STYLES.get(cur_mode, ((80,80,90), cur_mode))
    mbx = sep2_x + 12
    cv2.rectangle(board, (mbx, 16), (mbx + 100, 50), badge_bgr, -1)
    cv2.rectangle(board, (mbx, 16), (mbx + 100, 50), (200, 200, 220), 1)
    cv2.putText(board, badge_txt,
                (mbx + 8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Hand status (far right)
    dot_col = (60, 210, 80) if hand_ok else (80, 80, 200)
    dot_txt = "Hand on" if hand_ok else "No hand"
    cv2.circle(board, (w - 16, ROW1_Y), 7, dot_col, -1)
    cv2.putText(board, dot_txt,
                (w - 95, ROW1_Y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, dot_col, 1)

    # ── Row 2: gesture hints ─────────────────────────────────────────
    hints = [
        "1 finger=draw", "2 fingers=erase", "3 fingers=laser",
        "fist=pause", "5 fingers=clear",
        "|", "C=color", "S/M/L=size", "X=clear", "P=save", "Q=quit"
    ]
    hx = 12
    for h_txt in hints:
        col = (90, 90, 110) if h_txt == "|" else (160, 160, 180)
        cv2.putText(board, h_txt,
                    (hx, ROW2_Y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1)
        tw, _ = cv2.getTextSize(h_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        hx += tw[0] + 14

# ─── Finger up detection (improved) ───────────────────────────────
def fingers_up(lm):
    """
    Returns [thumb, index, middle, ring, pinky] — True if finger is up.
    Uses y-coordinate comparison with buffer for stability.
    """
    # Thumb: compare tip (4) vs base (2) horizontally
    thumb = lm[4].x < lm[3].x   # works for right hand; adjust if needed

    # Other fingers: tip y must be clearly above pip joint y
    # Adding 0.02 buffer reduces false positives
    index  = lm[8].y  < lm[6].y  - 0.02
    middle = lm[12].y < lm[10].y - 0.02
    ring   = lm[16].y < lm[14].y - 0.02
    pinky  = lm[20].y < lm[18].y - 0.02

    return [thumb, index, middle, ring, pinky]

# ─── Gesture recognition (more stable) ────────────────────────────
def get_gesture(f):
    """
    Takes fingers list and returns gesture name.
    More explicit rules = fewer mis-fires.
    """
    thumb, index, middle, ring, pinky = f
    fingers_up_count = sum([index, middle, ring, pinky])  # exclude thumb

    if fingers_up_count == 0:
        return 'fist'      # closed fist = pause
    elif index and not middle and not ring and not pinky:
        return 'draw'      # only index up
    elif index and middle and not ring and not pinky:
        return 'erase'     # index + middle up
    elif index and middle and ring and not pinky:
        return 'laser'     # 3 fingers up
    elif index and middle and ring and pinky:
        return 'clear'     # all 4 fingers up (5 with thumb)
    else:
        return 'none'

# ─── State ────────────────────────────────────────────────────────
prev_x, prev_y = 0, 0
mode           = 'draw'
gesture_stable = 'none'
gesture_count  = 0
GESTURE_HOLD   = 3   # frames gesture must be held before acting

# ─── Main loop ────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False          # faster processing
    result = hands.process(rgb)
    rgb.flags.writeable = True

    # Build display from canvas
    display = canvas.copy()
    hand_ok = result.multi_hand_landmarks is not None

    # ── Webcam PIP (bottom right) ────────────────────────────────────
    pip = cv2.resize(frame, (PIP_W, PIP_H))
    px  = w - PIP_W - 10
    py  = h - PIP_H - 10
    cv2.rectangle(display, (px-2, py-2), (px+PIP_W+2, py+PIP_H+2), (60,60,90), 2)
    display[py:py+PIP_H, px:px+PIP_W] = pip

    # ── Hand processing ──────────────────────────────────────────────
    if result.multi_hand_landmarks:
        for hand_lm in result.multi_hand_landmarks:
            lm = hand_lm.landmark

            # Raw fingertip position
            raw_x = int(lm[8].x * w)
            raw_y = int(lm[8].y * h)

            # Feed into smoother
            smoother.update(raw_x, raw_y)
            cx, cy = smoother.get()   # smoothed position

            # Gesture detection with stability check
            f        = fingers_up(lm)
            gesture  = get_gesture(f)

            # Only change mode after gesture held for N frames
            if gesture == gesture_stable:
                gesture_count += 1
            else:
                gesture_stable = gesture
                gesture_count  = 0

            if gesture_count >= GESTURE_HOLD:
                if gesture == 'clear':
                    canvas    = make_canvas()
                    prev_x, prev_y = 0, 0
                    smoother.reset()
                elif gesture == 'fist':
                    mode = 'pause'
                    prev_x, prev_y = 0, 0
                    smoother.reset()
                elif gesture in ('draw', 'erase', 'laser'):
                    mode = gesture

            # ── Check if pointing at color dots in toolbar ────────────
            if cy < TOOLBAR_H and cy > 5:
                for i, (name, bgr) in enumerate(COLOR_LIST):
                    dot_cx = COLOR_X_START + i * COLOR_GAP
                    dist   = ((cx - dot_cx)**2 + (cy - ROW1_Y)**2) ** 0.5
                    if dist < COLOR_RADIUS + 6:
                        color_idx  = i
                        draw_color = bgr

            # ── Drawing logic (only below toolbar) ───────────────────
            if cy > TOOLBAR_H + 5:
                if mode == 'draw':
                    if prev_x != 0 and prev_y != 0:
                        # Dead-zone: only draw if moved enough
                        dist = ((cx - prev_x)**2 + (cy - prev_y)**2) ** 0.5
                        if dist > DEAD_ZONE:
                            cv2.line(canvas,
                                     (prev_x, prev_y), (cx, cy),
                                     draw_color, brush_size,
                                     lineType=cv2.LINE_AA)
                    prev_x, prev_y = cx, cy

                elif mode == 'erase':
                    prev_x, prev_y = 0, 0
                    cv2.circle(canvas, (cx, cy), 35, (248, 248, 248), -1)
                    # Redraw grid dots in erased area (keep grid visible)
                    for gy in range(TOOLBAR_H, h, 60):
                        for gx in range(0, w, 60):
                            if abs(gx-cx) < 40 and abs(gy-cy) < 40:
                                cv2.line(canvas, (gx-1, gy), (gx+1, gy),
                                         (228,228,225), 1)

                elif mode == 'laser':
                    prev_x, prev_y = 0, 0
                    # Laser: draw on display only (not canvas)
                    cv2.circle(display, (cx, cy), 10, (30, 30, 220), -1)
                    cv2.circle(display, (cx, cy), 16, (100, 100, 255), 2)
                    cv2.circle(display, (cx, cy), 24, (160, 160, 255), 1)

                elif mode == 'pause':
                    prev_x, prev_y = 0, 0

            else:
                prev_x, prev_y = 0, 0

            # ── Cursor dot ────────────────────────────────────────────
            if cy > TOOLBAR_H:
                cur_col = draw_color if mode == 'draw' else (160, 160, 200)
                cv2.circle(display, (cx, cy), brush_size + 4, cur_col, 2)
                cv2.circle(display, (cx, cy), 2, cur_col, -1)

    else:
        # No hand — reset everything
        smoother.reset()
        prev_x, prev_y = 0, 0

    # ── Draw toolbar on top ──────────────────────────────────────────
    draw_toolbar(display, color_idx, mode, brush_size, hand_ok)

    cv2.imshow("Air Painter  |  Smartboard", display)

    # ── Keyboard controls ────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF
    if   key == ord('q'):
        break
    elif key == ord('c'):
        color_idx  = (color_idx + 1) % len(COLOR_LIST)
        draw_color = COLOR_LIST[color_idx][1]
    elif key == ord('s'):
        brush_size = 3
    elif key == ord('m'):
        brush_size = 6
    elif key == ord('l'):
        brush_size = 11
    elif key == ord('x'):
        canvas = make_canvas()
    elif key == ord('p'):
        cv2.imwrite("smartboard_screenshot.png", display)
        print("Saved: smartboard_screenshot.png")

cap.release()
cv2.destroyAllWindows()