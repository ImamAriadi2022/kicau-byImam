"""
================================================================================
  Real-Time Hand Gesture Recognition Application
  -----------------------------------------------
  Author  : Imam Ariadi
  Project : kicau-byImam
  Date    : 2026-04-24

  Features:
    1. OK Sign          -> Toggle MP3 music playback (pygame.mixer)
    2. Rock/Metal Sign  -> Overlay transparent fire.png with alpha blending
    3. Pinch-All Sign   -> Trigger a bird.png animation flying across screen

  Dependencies:
    pip install opencv-python mediapipe pygame numpy

  Asset Files (place them in the same directory as this script):
    - music.mp3   : Any MP3 audio track you want to play
    - fire.png    : A transparent PNG of a fire effect
    - bird.png    : A transparent PNG of a bird silhouette

  HOW TO RUN:
    python hand_gesture_app.py

  PRESS 'q' to quit.
================================================================================

  *** ALPHA BLENDING EXPLAINED ***
  --------------------------------
  A transparent PNG has 4 channels: Blue, Green, Red, Alpha (BGRA).
  The Alpha channel encodes per-pixel opacity (0 = fully transparent, 255 = fully opaque).

  To blend the overlay onto the background frame without black boxes we:
    1. Split the overlay into its BGR color channels and the Alpha channel.
    2. Normalise Alpha to the range [0.0, 1.0] by dividing by 255.
    3. For each pixel:
         out = (alpha * overlay_BGR)  +  ((1 - alpha) * background_BGR)
       This formula smoothly mixes overlay pixels onto the background based on
       each pixel's individual opacity — so fully transparent areas remain invisible
       and fully opaque areas completely replace the background.
  This is implemented in the `overlay_transparent()` helper function below.
================================================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os
import sys

# ---------------------------------------------------------------------------
# Optional pygame import — gracefully handle missing dependency
# ---------------------------------------------------------------------------
try:
    import pygame
    pygame.mixer.init()
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("[WARNING] pygame not found. Music feature will be disabled.")
    print("          Install it with:  pip install pygame")

# ============================================================================
#  CONFIGURATION — Edit these paths to point to your actual asset files
# ============================================================================
MUSIC_PATH = "music.mp3"   # <-- Replace with the full path to your MP3
FIRE_PATH  = "fire.png"    # <-- Replace with the full path to your fire PNG
BIRD_PATH  = "bird.png"    # <-- Replace with the full path to your bird PNG

# Gesture tuning constants
OK_DISTANCE_THRESHOLD    = 0.07   # Normalised distance: thumb tip <-> index tip
PINCH_ALL_THRESHOLD      = 0.10   # Normalised distance: all 5 tips to centroid
ROCK_CURL_THRESHOLD      = 0.05   # How curled a finger must be to count as "down"

MUSIC_DEBOUNCE_SECS      = 1.5    # Seconds between allowed music toggles
BIRD_ANIMATION_SECS      = 3.0    # How long the bird flies across the screen
BIRD_SPEED_PX            = 8      # Pixels per frame the bird moves

# Overlay sizing (fraction of frame width)
FIRE_WIDTH_FRACTION      = 0.40   # Fire image takes up 40 % of frame width
BIRD_WIDTH_FRACTION      = 0.20   # Bird image takes up 20 % of frame width


# ============================================================================
#  HELPER: Alpha-blend a transparent BGRA overlay onto a BGR background frame
# ============================================================================
def overlay_transparent(background: np.ndarray,
                         overlay_bgra: np.ndarray,
                         x: int, y: int) -> np.ndarray:
    """
    Paste `overlay_bgra` (a BGRA image with transparency) onto `background`
    (a BGR frame) at pixel position (x, y) — top-left corner of the overlay.

    Only the intersection of the overlay and the background is composited;
    out-of-bounds pixels are silently ignored.

    Parameters
    ----------
    background   : np.ndarray  BGR frame from the webcam (H x W x 3)
    overlay_bgra : np.ndarray  Transparent PNG loaded with cv2.IMREAD_UNCHANGED (H x W x 4)
    x, y         : int         Top-left pixel coordinates on the background

    Returns
    -------
    np.ndarray   A new BGR frame with the overlay composited in.
    """
    # Work on a copy so we don't mutate the original frame
    output = background.copy()

    h_ov, w_ov = overlay_bgra.shape[:2]
    h_bg, w_bg = background.shape[:2]

    # Compute the region-of-interest (ROI) bounds, clamped to frame edges
    x1_bg = max(x, 0)
    y1_bg = max(y, 0)
    x2_bg = min(x + w_ov, w_bg)
    y2_bg = min(y + h_ov, h_bg)

    # Corresponding slice on the overlay image
    x1_ov = x1_bg - x
    y1_ov = y1_bg - y
    x2_ov = x1_ov + (x2_bg - x1_bg)
    y2_ov = y1_ov + (y2_bg - y1_bg)

    if x2_bg <= x1_bg or y2_bg <= y1_bg:
        return output  # Nothing to draw

    overlay_crop = overlay_bgra[y1_ov:y2_ov, x1_ov:x2_ov]
    background_roi = output[y1_bg:y2_bg, x1_bg:x2_bg]

    # --- The alpha blending formula ---
    # alpha is per-pixel opacity in [0.0, 1.0]
    alpha = overlay_crop[:, :, 3:4].astype(np.float32) / 255.0      # shape (H, W, 1)
    overlay_bgr = overlay_crop[:, :, :3].astype(np.float32)          # shape (H, W, 3)
    bg_float    = background_roi.astype(np.float32)                   # shape (H, W, 3)

    # Blend:  out = alpha * overlay  +  (1 - alpha) * background
    blended = alpha * overlay_bgr + (1.0 - alpha) * bg_float
    output[y1_bg:y2_bg, x1_bg:x2_bg] = blended.astype(np.uint8)

    return output


# ============================================================================
#  HELPER: Load and resize a PNG preserving alpha channel
# ============================================================================
def load_png(path: str, target_width: int) -> np.ndarray | None:
    """
    Load a PNG with transparency and resize it to `target_width` pixels wide
    (aspect ratio preserved). Returns None if the file cannot be opened.
    """
    if not os.path.exists(path):
        print(f"[WARNING] Asset not found: '{path}'")
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[WARNING] cv2.imread failed for: '{path}'")
        return None
    if img.shape[2] == 3:
        # No alpha channel — add a fully-opaque alpha channel
        alpha_ch = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha_ch], axis=2)
    h, w = img.shape[:2]
    scale  = target_width / w
    new_h  = int(h * scale)
    resized = cv2.resize(img, (target_width, new_h), interpolation=cv2.INTER_AREA)
    return resized


# ============================================================================
#  HELPER: Euclidean distance between two MediaPipe landmark objects
# ============================================================================
def dist(lm_a, lm_b) -> float:
    return np.sqrt((lm_a.x - lm_b.x) ** 2 + (lm_a.y - lm_b.y) ** 2)


# ============================================================================
#  GESTURE DETECTORS
# ============================================================================
def is_finger_up(lm, tip_id: int, pip_id: int) -> bool:
    """
    Returns True if the finger whose TIP is `tip_id` and whose PIP joint is
    `pip_id` is extended (tip higher than PIP in image space — lower y value).
    Works well for Index, Middle, Ring, Pinky fingers.
    """
    return lm[tip_id].y < lm[pip_id].y


def detect_ok_sign(lm) -> bool:
    """
    OK Sign: Thumb tip [4] and Index tip [8] pinched close together,
             Middle [12], Ring [16], Pinky [20] are extended.
    """
    thumb_index_close = dist(lm[4], lm[8]) < OK_DISTANCE_THRESHOLD
    middle_up = is_finger_up(lm, 12, 10)
    ring_up   = is_finger_up(lm, 16, 14)
    pinky_up  = is_finger_up(lm, 20, 18)
    return thumb_index_close and middle_up and ring_up and pinky_up


def detect_rock_sign(lm) -> bool:
    """
    Rock / Metal Sign: Index [8] and Pinky [20] are up,
                       Middle [12] and Ring [16] are folded down.
    We check that the middle and ring tips are BELOW their respective PIP
    joints (curled inward), while index and pinky tips are ABOVE their PIPs.
    """
    index_up  = is_finger_up(lm, 8,  6)
    pinky_up  = is_finger_up(lm, 20, 18)
    # Curled: tip y is GREATER than pip y (lower on screen = curled)
    middle_down = not is_finger_up(lm, 12, 10)
    ring_down   = not is_finger_up(lm, 16, 14)
    return index_up and pinky_up and middle_down and ring_down


def detect_pinch_all(lm) -> bool:
    """
    Pinch-All / Bird Beak: All five fingertips [4,8,12,16,20] converge
    toward a common centroid point.
    We compute the average position of the five tips and check that every
    tip's distance to that centroid is below the threshold.
    """
    tips = [lm[4], lm[8], lm[12], lm[16], lm[20]]
    cx = np.mean([t.x for t in tips])
    cy = np.mean([t.y for t in tips])

    class _Pt:
        def __init__(self, x, y): self.x = x; self.y = y

    centroid = _Pt(cx, cy)
    for tip in tips:
        if dist(tip, centroid) > PINCH_ALL_THRESHOLD:
            return False
    return True


# ============================================================================
#  MUSIC CONTROLLER  (wraps pygame.mixer)
# ============================================================================
class MusicController:
    def __init__(self, music_path: str):
        self.playing       = False
        self.last_toggle   = 0.0
        self._loaded       = False

        if not PYGAME_AVAILABLE:
            return

        if not os.path.exists(music_path):
            print(f"[WARNING] Music file not found: '{music_path}'")
            return

        try:
            pygame.mixer.music.load(music_path)
            self._loaded = True
            print(f"[INFO] Music loaded: {music_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load music: {e}")

    def toggle(self):
        """Toggle play/stop with debounce protection."""
        now = time.time()
        if now - self.last_toggle < MUSIC_DEBOUNCE_SECS:
            return  # Still within cooldown window — ignore

        self.last_toggle = now

        if not self._loaded or not PYGAME_AVAILABLE:
            print("[INFO] Music toggle skipped (asset unavailable).")
            return

        if self.playing:
            pygame.mixer.music.stop()
            self.playing = False
            print("[MUSIC] Stopped.")
        else:
            pygame.mixer.music.play(-1)   # -1 = loop indefinitely
            self.playing = True
            print("[MUSIC] Playing.")

    def stop(self):
        """Hard-stop; called on application exit."""
        if PYGAME_AVAILABLE and self._loaded and self.playing:
            pygame.mixer.music.stop()
            self.playing = False

    @property
    def status_text(self) -> str:
        return "[ MUSIK: PLAYING ]" if self.playing else "[ MUSIK: STOPPED ]"

    @property
    def status_color(self):
        return (50, 220, 50) if self.playing else (80, 80, 220)


# ============================================================================
#  BIRD ANIMATION STATE
# ============================================================================
class BirdAnimator:
    def __init__(self, frame_width: int, frame_height: int):
        self.fw          = frame_width
        self.fh          = frame_height
        self.active      = False
        self.x           = 0
        self.direction   = 1     # +1 = moving right, -1 = moving left
        self.end_time    = 0.0

    def trigger(self, start_right=True):
        """Start a new animation run."""
        if self.active:
            return  # Already flying
        self.active    = True
        self.direction = 1 if start_right else -1
        self.x         = -200 if start_right else self.fw + 200
        self.end_time  = time.time() + BIRD_ANIMATION_SECS
        print("[BIRD] Animation triggered.")

    def update(self):
        """Advance position; deactivate when time is up."""
        if not self.active:
            return
        if time.time() >= self.end_time:
            self.active = False
            return
        self.x += BIRD_SPEED_PX * self.direction

    @property
    def y(self) -> int:
        """Vertical centre — upper third of the frame."""
        return self.fh // 5


# ============================================================================
#  ON-SCREEN HUD HELPERS
# ============================================================================
FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.75
THICKNESS  = 2

def draw_text_with_shadow(frame: np.ndarray, text: str, pos: tuple,
                           color=(255, 255, 255), scale=FONT_SCALE,
                           thickness=THICKNESS):
    """Draw text with a dark drop-shadow for readability."""
    x, y = pos
    # Shadow
    cv2.putText(frame, text, (x + 2, y + 2), FONT, scale,
                (0, 0, 0), thickness + 1, cv2.LINE_AA)
    # Foreground
    cv2.putText(frame, text, (x, y), FONT, scale,
                color, thickness, cv2.LINE_AA)


def draw_hud(frame: np.ndarray,
             music_ctrl: MusicController,
             fire_active: bool,
             bird_active: bool,
             gesture_label: str):
    """
    Render the heads-up display panel in the top-left corner of the frame.
    Lines printed:
      Line 1: Music state
      Line 2: Fire effect state (only when active)
      Line 3: Bird state       (only when active)
      Line 4: Detected gesture label
    """
    y_offset = 35
    line_h   = 30

    draw_text_with_shadow(frame, music_ctrl.status_text,
                          (15, y_offset), color=music_ctrl.status_color)
    y_offset += line_h

    if fire_active:
        draw_text_with_shadow(frame, "[ EFEK API AKTIF ]",
                              (15, y_offset), color=(30, 120, 255))
        y_offset += line_h

    if bird_active:
        draw_text_with_shadow(frame, "[ MEMANGGIL BURUNG... ]",
                              (15, y_offset), color=(200, 200, 50))
        y_offset += line_h

    if gesture_label:
        draw_text_with_shadow(frame, f"Gesture: {gesture_label}",
                              (15, y_offset), color=(220, 220, 220),
                              scale=0.60)


# ============================================================================
#  MAIN APPLICATION
# ============================================================================
def main():
    # ------------------------------------------------------------------
    # 1. Initialise video capture
    # ------------------------------------------------------------------
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check that it is connected and not in use.")
        sys.exit(1)

    # Attempt to set a sensible resolution (720p); falls back to default if unsupported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Webcam resolution: {frame_w} x {frame_h}")

    # ------------------------------------------------------------------
    # 2. Initialise MediaPipe Hands
    # ------------------------------------------------------------------
    mp_hands    = mp.solutions.hands
    mp_drawing  = mp.solutions.drawing_utils
    mp_styles   = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,          # Track one hand for clarity
        min_detection_confidence=0.70,
        min_tracking_confidence=0.60,
    )

    # ------------------------------------------------------------------
    # 3. Load asset images
    # ------------------------------------------------------------------
    fire_img = load_png(FIRE_PATH, int(frame_w * FIRE_WIDTH_FRACTION))
    bird_img = load_png(BIRD_PATH, int(frame_w * BIRD_WIDTH_FRACTION))

    # ------------------------------------------------------------------
    # 4. Initialise controllers
    # ------------------------------------------------------------------
    music_ctrl   = MusicController(MUSIC_PATH)
    bird_anim    = BirdAnimator(frame_w, frame_h)

    # State flags
    ok_was_active   = False   # Edge-detector: was OK sign active last frame?

    print("\n[INFO] Application started. Press 'q' to quit.\n")

    # ==================================================================
    #  MAIN LOOP
    # ==================================================================
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from webcam. Exiting.")
            break

        # Mirror the frame so it feels like a mirror (more intuitive)
        frame = cv2.flip(frame, 1)

        # Convert BGR -> RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run hand detection
        results = hands.process(rgb_frame)

        # Current-frame gesture flags
        gesture_label = "None"
        fire_active   = False
        bird_triggered = False

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]   # First hand only

            # Draw skeleton (connections + landmark dots) on the frame
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

            lm = hand_landmarks.landmark   # Shorthand alias

            # ------------------------------------------------------------
            # GESTURE 1: OK Sign  ->  Music toggle
            # ------------------------------------------------------------
            if detect_ok_sign(lm):
                gesture_label = "OK Sign"
                # Rising-edge detection: only toggle when the gesture
                # first appears (not every frame it is held)
                if not ok_was_active:
                    music_ctrl.toggle()
                ok_was_active = True
            else:
                ok_was_active = False

            # ------------------------------------------------------------
            # GESTURE 2: Rock Sign  ->  Fire overlay
            # ------------------------------------------------------------
            if detect_rock_sign(lm):
                gesture_label = "Rock Sign"
                fire_active   = True

            # ------------------------------------------------------------
            # GESTURE 3: Pinch-All  ->  Bird animation
            # ------------------------------------------------------------
            if detect_pinch_all(lm):
                gesture_label  = "Pinch All (Bird)"
                bird_triggered = True
                bird_anim.trigger(start_right=True)

        # ------------------------------------------------------------------
        # APPLY FIRE OVERLAY
        # ------------------------------------------------------------------
        if fire_active and fire_img is not None:
            fh_img, fw_img = fire_img.shape[:2]
            # Place fire at bottom-centre of the frame
            fire_x = (frame_w - fw_img) // 2
            fire_y = frame_h - fh_img - 10
            frame = overlay_transparent(frame, fire_img, fire_x, fire_y)

        # ------------------------------------------------------------------
        # APPLY BIRD ANIMATION OVERLAY
        # ------------------------------------------------------------------
        bird_anim.update()
        if bird_anim.active and bird_img is not None:
            bh_img, bw_img = bird_img.shape[:2]
            frame = overlay_transparent(frame, bird_img,
                                        int(bird_anim.x),
                                        bird_anim.y - bh_img // 2)

        # ------------------------------------------------------------------
        # DRAW HUD
        # ------------------------------------------------------------------
        draw_hud(frame, music_ctrl, fire_active, bird_anim.active, gesture_label)

        # ------------------------------------------------------------------
        # SHOW FRAME
        # ------------------------------------------------------------------
        cv2.imshow("Hand Gesture Recognition — tekan 'q' untuk keluar", frame)

        # ------------------------------------------------------------------
        # KEYBOARD INPUT
        # ------------------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] 'q' pressed. Shutting down...")
            break

    # ==================================================================
    #  CLEANUP
    # ==================================================================
    music_ctrl.stop()
    hands.close()
    cap.release()
    cv2.destroyAllWindows()
    if PYGAME_AVAILABLE:
        pygame.mixer.quit()
    print("[INFO] Application closed cleanly.")


# ============================================================================
#  ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    main()
