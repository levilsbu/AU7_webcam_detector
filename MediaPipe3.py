import cv2
import mediapipe as mp
import numpy as np
import time
import os
from collections import deque

# ==========================
# CONFIG
# ==========================

HISTORY = 200

# Tracking quality
BIG_EYE_DIFF = 0.08

# Stability / blink-like rejection (computed on gap, NO smoothing)
STABLE_EPS = 0.005
STABLE_FRAMES_ON = 2
STABLE_FRAMES_OFF = 2
BLINK_SPEED = 0.018

# Graph scaling
GRAPH_SCALE = 400

# Auto-calibration
CALIBRATION_SECONDS = 1.0
MIN_CALIB_SAMPLES = 12

# --- Thresholds derived from baseline ---
AU7_MULT = 0.6
RELEASE_MULT = 0.8

# Too-closed: keep it VERY close to the real limit so it only blocks relaxed full closure
TOO_CLOSED_MULT = 0.12
TOO_CLOSED_MIN = 0.002  # absolute floor to avoid becoming "too tiny" due to baseline drift/noise

# Slowly adapt baseline over time (helps lighting/head pose drift)
BASELINE_ADAPT_ALPHA = 0.02

# Only needed for the NEW MediaPipe Tasks API (when mp.solutions is missing)
TASK_MODEL_PATH = "face_landmarker.task"

# ==========================
# UTILS
# ==========================

def get_screen_size_windows_fallback():
    try:
        import ctypes
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return None, None


def get_point(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def compute_eye_local(upper, lower, cornerL, cornerR):
    """
    Returns:
      up_v, low_v: vertical coords in eye-local axis, normalized by eye width
    """
    eye_vec = cornerR - cornerL
    eye_width = np.linalg.norm(eye_vec)
    if eye_width < 1e-6:
        return None

    eye_x = eye_vec / eye_width
    eye_y = np.array([-eye_x[1], eye_x[0]], dtype=np.float32)  # perpendicular

    center = (cornerL + cornerR) * 0.5

    up_v = float(np.dot(upper - center, eye_y) / eye_width)
    low_v = float(np.dot(lower - center, eye_y) / eye_width)

    return up_v, low_v


# ==========================
# LANDMARK PROVIDER (legacy or tasks)
# ==========================

class FaceLandmarksProvider:
    def __init__(self):
        self.mode = None
        self._legacy = None
        self._task = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.mode = "legacy"
            self._legacy = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True
            )
            return

        self.mode = "tasks"

        if not os.path.exists(TASK_MODEL_PATH):
            raise FileNotFoundError(
                f"[MediaPipe Tasks] '{TASK_MODEL_PATH}' not found.\n"
                "Download it and place it next to your script:\n"
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task\n"
            )

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=TASK_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self._task = FaceLandmarker.create_from_options(options)

    def process(self, rgb_frame, timestamp_ms: int):
        if self.mode == "legacy":
            results = self._legacy.process(rgb_frame)
            if results.multi_face_landmarks:
                return results.multi_face_landmarks[0].landmark
            return None

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._task.detect_for_video(mp_image, timestamp_ms)
        if result.face_landmarks and len(result.face_landmarks) > 0:
            return result.face_landmarks[0]
        return None

    def close(self):
        try:
            if self._legacy is not None:
                self._legacy.close()
        except Exception:
            pass
        try:
            if self._task is not None:
                self._task.close()
        except Exception:
            pass


# ==========================
# MAIN
# ==========================

def main():
    provider = FaceLandmarksProvider()
    cap = cv2.VideoCapture(0)

    WIN = "AU7 Detector"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    screen_w, screen_h = get_screen_size_windows_fallback()
    if screen_w is None or screen_h is None:
        screen_w, screen_h = 1280, 720
    window_sized = False

    # Continuous graph signals
    signal_up = deque(maxlen=HISTORY)
    signal_low = deque(maxlen=HISTORY)
    signal_au7 = deque(maxlen=HISTORY)

    # State
    au7_active = False
    prev_gap = None
    stable_count = 0

    # Last valid values for continuous plotting
    last_up = 0.0
    last_low = 0.0
    last_gap = None

    # Calibration
    calib_start = time.time()
    calib_gaps = []
    baseline_gap = None

    AU7_THRESHOLD = None
    RELEASE_THRESHOLD = None
    TOO_CLOSED_GAP = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape

        if not window_sized:
            target_w = screen_w
            target_h = int(target_w * (h / w))
            if target_h > screen_h:
                target_h = screen_h
                target_w = int(target_h * (w / h))
            cv2.resizeWindow(WIN, target_w, target_h)
            window_sized = True

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_ms = int(time.time() * 1000)
        landmarks = provider.process(rgb, timestamp_ms)

        have_valid_measurement = False
        chosen_up, chosen_low, chosen_gap = last_up, last_low, last_gap

        if landmarks is not None:
            # LEFT eye
            l_upper = get_point(landmarks, 159, w, h)
            l_lower = get_point(landmarks, 145, w, h)
            l_cornerL = get_point(landmarks, 33, w, h)
            l_cornerR = get_point(landmarks, 133, w, h)
            left = compute_eye_local(l_upper, l_lower, l_cornerL, l_cornerR)

            # RIGHT eye
            r_upper = get_point(landmarks, 386, w, h)
            r_lower = get_point(landmarks, 374, w, h)
            r_cornerL = get_point(landmarks, 362, w, h)
            r_cornerR = get_point(landmarks, 263, w, h)
            right = compute_eye_local(r_upper, r_lower, r_cornerL, r_cornerR)

            if left and right:
                upL, lowL = left
                upR, lowR = right

                gapL = lowL - upL
                gapR = lowR - upR

                # Reject mismatch
                if abs(gapL - gapR) <= BIG_EYE_DIFF:
                    # Use the MORE CLOSED eye for decision + graph
                    if gapL <= gapR:
                        chosen_up, chosen_low, chosen_gap = upL, lowL, gapL
                    else:
                        chosen_up, chosen_low, chosen_gap = upR, lowR, gapR

                    have_valid_measurement = True
                    last_up, last_low, last_gap = chosen_up, chosen_low, chosen_gap

                    # Dots
                    dot_color = (0, 0, 255) if au7_active else (255, 255, 255)
                    cv2.circle(frame, tuple(l_upper.astype(int)), 2, dot_color, -1)
                    cv2.circle(frame, tuple(l_lower.astype(int)), 2, dot_color, -1)
                    cv2.circle(frame, tuple(r_upper.astype(int)), 2, dot_color, -1)
                    cv2.circle(frame, tuple(r_lower.astype(int)), 2, dot_color, -1)

        now = time.time()

        # --------------------------
        # Calibration (baseline)
        # --------------------------
        if baseline_gap is None:
            if have_valid_measurement and chosen_gap is not None and chosen_gap > 0.0:
                calib_gaps.append(chosen_gap)

            if (now - calib_start) >= CALIBRATION_SECONDS and len(calib_gaps) >= MIN_CALIB_SAMPLES:
                baseline_gap = float(np.median(calib_gaps))

                AU7_THRESHOLD = baseline_gap * AU7_MULT
                RELEASE_THRESHOLD = baseline_gap * RELEASE_MULT
                TOO_CLOSED_GAP = max(baseline_gap * TOO_CLOSED_MULT, TOO_CLOSED_MIN)

                au7_active = False
                prev_gap = None
                stable_count = 0

        # --------------------------
        # Update baseline slowly when calm/open (adapts drift)
        # --------------------------
        if baseline_gap is not None and have_valid_measurement and chosen_gap is not None:
            gap = chosen_gap
            if (not au7_active) and (gap > 0.0) and (gap > baseline_gap * 0.85):
                baseline_gap = (1.0 - BASELINE_ADAPT_ALPHA) * baseline_gap + BASELINE_ADAPT_ALPHA * gap
                AU7_THRESHOLD = baseline_gap * AU7_MULT
                RELEASE_THRESHOLD = baseline_gap * RELEASE_MULT
                TOO_CLOSED_GAP = max(baseline_gap * TOO_CLOSED_MULT, TOO_CLOSED_MIN)

        # --------------------------
        # AU7 decision
        # --------------------------
        if baseline_gap is not None and have_valid_measurement and chosen_gap is not None:
            gap = chosen_gap

            if prev_gap is None:
                prev_gap = gap

            dg = abs(gap - prev_gap)

            # Stability update (siempre)
            if abs(gap - prev_gap) < STABLE_EPS:
                stable_count += 1
            else:
                stable_count = max(0, stable_count - 1)

            if not au7_active:
                # NOT ACTIVE:
                # - Si se cruzan (gap<=0) => es blink/cierre: NO activar AU7
                if gap <= 0.0:
                    stable_count = 0

                # - Cambio rápido => blink/motion: NO activar AU7
                elif dg > BLINK_SPEED:
                    stable_count = 0

                # - Demasiado cerrado "relajado" => NO activar AU7
                elif gap < TOO_CLOSED_GAP:
                    stable_count = 0

                else:
                    # Activación con estabilidad
                    if (gap < AU7_THRESHOLD) and (stable_count >= STABLE_FRAMES_ON):
                        au7_active = True

            else:
                # ACTIVE:
                # IMPORTANTE: NO desactivar por cerrar/cross/blink-speed.
                # SOLO soltar cuando se abre lo suficiente + estabilidad.
                if (gap > RELEASE_THRESHOLD) and (stable_count >= STABLE_FRAMES_OFF):
                    au7_active = False

            prev_gap = gap

        else:
            if baseline_gap is None:
                au7_active = False

        # --------------------------
        # Continuous store for graph
        # --------------------------
        signal_up.append(last_up)
        signal_low.append(last_low)
        signal_au7.append(1 if au7_active else 0)

        # ==========================
        # GRAPH (upper visually ABOVE, lower BELOW)  [no toco tu mapping aquí]
        # ==========================
        graph_h = 200
        graph_w = w
        graph = np.zeros((graph_h, graph_w, 3), dtype=np.uint8)

        if len(signal_up) > 1:
            for i in range(1, len(signal_up)):
                x1 = int((i - 1) * graph_w / HISTORY)
                x2 = int(i * graph_w / HISTORY)

                a1 = signal_up[i - 1]
                a2 = signal_up[i]
                b1 = signal_low[i - 1]
                b2 = signal_low[i]

                y1_up = int(graph_h / 2 + a1 * GRAPH_SCALE)
                y2_up = int(graph_h / 2 + a2 * GRAPH_SCALE)
                y1_lo = int(graph_h / 2 + b1 * GRAPH_SCALE)
                y2_lo = int(graph_h / 2 + b2 * GRAPH_SCALE)

                on = (signal_au7[i] == 1)
                line_color = (0, 0, 255) if on else (255, 255, 255)

                cv2.line(graph, (x1, y1_up), (x2, y2_up), line_color, 1)
                cv2.line(graph, (x1, y1_lo), (x2, y2_lo), line_color, 1)

        frame[0:graph_h, 0:graph_w] = cv2.addWeighted(
            frame[0:graph_h, 0:graph_w],
            0.4,
            graph,
            0.6,
            0
        )

        cv2.imshow(WIN, frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    provider.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
