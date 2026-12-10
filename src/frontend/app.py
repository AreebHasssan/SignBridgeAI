import base64
import math
import os
import sys
import time
import cv2
import numpy as np
import mediapipe as mp
import streamlit as st
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Resolve paths relative to src/ (src/frontend/app.py -> src/)
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(FRONTEND_DIR)
BACKEND_DIR = os.path.join(SRC_DIR, "backend")
MODEL_DIR = os.path.join(SRC_DIR, "model")
if BACKEND_DIR not in sys.path:
    sys.path.append(BACKEND_DIR)

from training import FCNN

HAND_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
PTH_MODEL_PATH = os.path.join(MODEL_DIR, "sign_language_model.pth")
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "sign_language_model.onnx")
BG_VIDEO_PATH = os.path.join(FRONTEND_DIR, "background.mp4")
BG_WEBP_PATH = os.path.join(FRONTEND_DIR, "background.webp")

# Number of steady frames needed before writing a detected letter into the input field
STABLE_FRAMES = 6


@st.cache_resource
def load_sign_model(mtime=0.0):
    """Load the newly trained model (.pth) if it exists, otherwise use .onnx."""
    default_classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    if os.path.exists(PTH_MODEL_PATH):
        checkpoint = torch.load(PTH_MODEL_PATH, map_location="cpu")
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            classes = [c.upper() for c in checkpoint["classes"]]
            state_dict = checkpoint["model_state_dict"]
        else:
            classes = default_classes
            state_dict = checkpoint
        model = FCNN(num_classes=len(classes))
        model.load_state_dict(state_dict)
        model.eval()
        return ("pth", model, classes)
    return ("onnx", cv2.dnn.readNetFromONNX(ONNX_MODEL_PATH), default_classes)


@st.cache_data
def load_base64_file(file_path):
    """Read a binary file as base64 for the front-page background."""
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def create_hand_detector():
    """Create a MediaPipe HandLandmarker in VIDEO mode for smooth hand tracking."""
    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def predict_letter(landmarks, sign_model, frame_width=1, frame_height=1, handedness="Right"):
    """Extract 21 (x, y) hand landmarks (42 numbers) and predict A-Z / words."""
    aspect_ratio = frame_width / frame_height

    coords = []
    for point in landmarks:
        x = (1.0 - point.x) if handedness == "Left" else point.x
        x = (x - 0.5) * aspect_ratio + 0.5
        coords.append(x)
        coords.append(point.y)

    input_data = np.array([coords], dtype=np.float32)
    model_type, net, classes = sign_model
    if model_type == "pth":
        with torch.no_grad():
            predictions = net(torch.tensor(input_data)).numpy()[0]
    else:
        net.setInput(input_data)
        predictions = net.forward()[0]

    max_index = int(np.argmax(predictions))
    return classes[max_index]


def distance(point_a, point_b):
    """Return 2D distance between two landmarks."""
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def is_finger_extended(landmarks, tip_idx, pip_idx):
    """Check if a finger is open (works at any hand angle, up or sideways)."""
    return distance(landmarks[tip_idx], landmarks[0]) > distance(landmarks[pip_idx], landmarks[0]) * 1.12


def is_index_only_pose(landmarks):
    """True when only the index finger is extended (used for drawing Z)."""
    return (
        is_finger_extended(landmarks, 8, 6)
        and not is_finger_extended(landmarks, 12, 10)
        and not is_finger_extended(landmarks, 16, 14)
        and not is_finger_extended(landmarks, 20, 18)
    )


def is_finger_moving(points):
    """True while the tracked fingertip is actively moving."""
    if len(points) < 5:
        return False
    return math.hypot(points[-1][0] - points[-5][0], points[-1][1] - points[-5][1]) > 0.025


def detect_z_motion(points):
    """Detect a 'Z' shape traced in the air: horizontal -> diagonal down -> horizontal."""
    n = len(points)
    if n < 10:
        return False

    p3 = points[-1]
    for start in range(0, min(12, n - 8)):
        p0 = points[start]
        for i in range(start + 2, n - 5):
            p1 = points[i]
            dx1 = p1[0] - p0[0]
            dy1 = abs(p1[1] - p0[1])
            if abs(dx1) < 0.06 or dy1 > 0.08:
                continue

            for j in range(i + 2, n - 2):
                p2 = points[j]
                dx2 = p2[0] - p1[0]
                dy2 = p2[1] - p1[1]
                if dy2 < 0.05 or dx1 * dx2 >= 0 or abs(dx2) < 0.05:
                    continue

                dx3 = p3[0] - p2[0]
                dy3 = abs(p3[1] - p2[1])
                if dx1 * dx3 > 0 and abs(dx3) >= 0.06 and dy3 <= 0.08:
                    return True
    return False


def draw_motion_trail(frame, points, color):
    """Draw a small dot trail on the video so the user can see their Z path."""
    h, w = frame.shape[:2]
    for x, y in points:
        cv2.circle(frame, (int(x * w), int(y * h)), 4, color, -1)


def format_sign_text(label, uppercase=True):
    """Convert a predicted label into text in the selected case."""
    if label == "SPACE":
        return " "
    text = label.upper() if uppercase else label.lower()
    if len(label) > 1:
        return text + " "
    return text


def init_state():
    """Initialize all session state values once."""
    defaults = {
        "page": "home",
        "camera_on": False,
        "cloud_camera": False,
        "last_cloud_photo": None,
        "typed_text": "",
        "input_version": 0,
        "uppercase": True,
        "cap": None,
        "hand_detector": None,
        "last_timestamp": 0,
        "candidate_letter": "",
        "same_letter_count": 0,
        "z_tip_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def start_webcam():
    """Open the webcam (or switch to browser camera_input on Streamlit Cloud)."""
    st.session_state.cloud_camera = False
    if st.session_state.cap is None:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not cap.isOpened() and os.name == "nt":
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            st.session_state.cloud_camera = True
            st.session_state.camera_on = True
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        st.session_state.cap = cap

    if st.session_state.hand_detector is None:
        st.session_state.hand_detector = create_hand_detector()

    st.session_state.last_timestamp = 0
    st.session_state.candidate_letter = ""
    st.session_state.same_letter_count = 0
    st.session_state.z_tip_history = []
    st.session_state.camera_on = True


def stop_webcam():
    """Release the webcam and close the MediaPipe detector cleanly."""
    st.session_state.camera_on = False
    st.session_state.cloud_camera = False
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None
    if st.session_state.hand_detector is not None:
        st.session_state.hand_detector.close()
        st.session_state.hand_detector = None


def show_front_page():
    """Show the SignBridge AI landing page with background video and Get Started button."""
    if os.path.exists(BG_VIDEO_PATH):
        video_b64 = load_base64_file(BG_VIDEO_PATH)
        st.markdown(
            f"""
            <video autoplay muted loop playsinline
                style="position:fixed; inset:0; width:100vw; height:100vh; object-fit:cover; z-index:-2;">
                <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
            </video>
            <div style="position:fixed; inset:0; background:rgba(8,15,32,0.55); z-index:-1;"></div>
            """,
            unsafe_allow_html=True,
        )
    elif os.path.exists(BG_WEBP_PATH):
        webp_b64 = load_base64_file(BG_WEBP_PATH)
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: linear-gradient(rgba(8,15,32,0.45), rgba(8,15,32,0.55)),
                                  url("data:image/webp;base64,{webp_b64}");
                background-size: cover;
                background-position: center;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 18vh;'></div>", unsafe_allow_html=True)
    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        st.markdown(
            """
            <div style="text-align:center; padding: 2.5rem; border-radius: 18px;
                        background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(56, 189, 248, 0.35);">
                <h1 style="color: #ffffff; font-size: 3.2rem; margin-bottom: 0.4rem;">SignBridge AI</h1>
                <p style="color: #cbd5e1; font-size: 1.15rem; margin-bottom: 1.5rem;">
                    Real-Time Sign Language to Text Translator
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        _, btn_col, _ = st.columns([1, 1.2, 1])
        with btn_col:
            if st.button("Get Started", type="primary", use_container_width=True):
                st.session_state.page = "detector"
                st.rerun()


def show_detector_page():
    """Show left webcam, middle Start/Stop button, and right text input + buttons."""
    mtime = os.path.getmtime(PTH_MODEL_PATH) if os.path.exists(PTH_MODEL_PATH) else 0.0
    sign_model = load_sign_model(mtime)

    header_col, back_col = st.columns([5, 1])
    with header_col:
        st.title("SignBridge AI")
    with back_col:
        st.write("")
        if st.button("Back", use_container_width=True):
            stop_webcam()
            st.session_state.page = "home"
            st.rerun()

    # Keep manual edits if user typed inside the input field
    current_key = f"typed_text_{st.session_state.input_version}"
    if current_key in st.session_state:
        st.session_state.typed_text = st.session_state[current_key]

    left_col, mid_col, right_col = st.columns([2.2, 0.7, 1.8])

    with left_col:
        video_box = st.empty()
        letter_box = st.empty()
        if not st.session_state.camera_on:
            video_box.info("Webcam is off. Click **Start** in the middle to begin.")
        elif st.session_state.cloud_camera:
            photo = st.camera_input("Browser Camera (Cloud Mode)")
            if photo is not None:
                photo_bytes = photo.getvalue()
                img_arr = np.frombuffer(photo_bytes, dtype=np.uint8)
                bgr_frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                h, w = rgb_frame.shape[:2]

                # Run IMAGE-mode detection on browser snapshot
                detector = vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
                        num_hands=1,
                        min_hand_detection_confidence=0.5,
                    )
                )
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame))
                detector.close()

                detected = "No hand detected"
                if result.hand_landmarks:
                    lm = result.hand_landmarks[0]
                    handedness = "Right"
                    if result.handedness and result.handedness[0]:
                        handedness = result.handedness[0][0].category_name
                    vision.drawing_utils.draw_landmarks(
                        rgb_frame,
                        lm,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )
                    raw_label = predict_letter(lm, sign_model, w, h, handedness)
                    detected = raw_label.upper() if st.session_state.uppercase else raw_label.lower()
                    if photo_bytes != st.session_state.last_cloud_photo:
                        st.session_state.last_cloud_photo = photo_bytes
                        st.session_state.typed_text += format_sign_text(
                            raw_label, uppercase=st.session_state.uppercase
                        )
                        st.session_state.input_version += 1

                video_box.image(rgb_frame, channels="RGB", use_container_width=True)
                letter_box.caption(f"Detected Sign: **{detected}**")

    with mid_col:
        st.markdown("<div style='height: 120px;'></div>", unsafe_allow_html=True)
        if not st.session_state.camera_on:
            if st.button("Start", type="primary", use_container_width=True):
                start_webcam()
                st.rerun()
        else:
            if st.button("Stop", use_container_width=True):
                stop_webcam()
                st.rerun()

    with right_col:
        text_input_box = st.empty()

        c1, c2, c3 = st.columns(3)
        if c1.button("Space", use_container_width=True):
            st.session_state.typed_text += " "
            st.session_state.input_version += 1
        if c2.button("Backspace", use_container_width=True):
            st.session_state.typed_text = st.session_state.typed_text[:-1]
            st.session_state.input_version += 1
        if c3.button("Clear", use_container_width=True):
            st.session_state.typed_text = ""
            st.session_state.input_version += 1

        u_col, l_col = st.columns(2)
        if u_col.button("Uppercase", use_container_width=True):
            st.session_state.uppercase = True
            st.session_state.typed_text = st.session_state.typed_text.upper()
            st.session_state.input_version += 1
        if l_col.button("Lowercase", use_container_width=True):
            st.session_state.uppercase = False
            st.session_state.typed_text = st.session_state.typed_text.lower()
            st.session_state.input_version += 1

        case_label = "UPPERCASE" if st.session_state.uppercase else "lowercase"
        st.caption(f"Writing Mode: **{case_label}**")

        text_input_box.text_input(
            "Detected Text",
            value=st.session_state.typed_text,
            key=f"typed_text_{st.session_state.input_version}",
        )

    # Fast native webcam loop (keeps cap open across button clicks so webcam never resets)
    if st.session_state.camera_on and st.session_state.cap is not None:
        last_letter_shown = None
        while st.session_state.camera_on:
            ret, frame = st.session_state.cap.read()
            if not ret:
                video_box.warning("Could not read frame from webcam.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_height, frame_width = rgb_frame.shape[:2]

            timestamp_ms = max(st.session_state.last_timestamp + 1, int(time.time() * 1000))
            st.session_state.last_timestamp = timestamp_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = st.session_state.hand_detector.detect_for_video(mp_image, timestamp_ms)

            current_letter = "No hand detected"
            hand_label_pos = None

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                handedness = "Right"
                if result.handedness and result.handedness[0]:
                    handedness = result.handedness[0][0].category_name

                vision.drawing_utils.draw_landmarks(
                    rgb_frame,
                    hand_landmarks,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    vision.drawing_styles.get_default_hand_landmarks_style(),
                    vision.drawing_styles.get_default_hand_connections_style(),
                )

                z_detected = False
                active_motion = False
                z_history = st.session_state.z_tip_history

                if is_index_only_pose(hand_landmarks):
                    z_history.append((hand_landmarks[8].x, hand_landmarks[8].y))
                    z_history = z_history[-35:]
                    st.session_state.z_tip_history = z_history
                    if is_finger_moving(z_history):
                        active_motion = True
                        draw_motion_trail(rgb_frame, z_history, (0, 255, 255))
                    if detect_z_motion(z_history):
                        z_detected = True
                        st.session_state.z_tip_history = []
                else:
                    st.session_state.z_tip_history = []

                if z_detected:
                    current_letter = "Z" if st.session_state.uppercase else "z"
                    st.session_state.typed_text += current_letter
                    st.session_state.input_version += 1
                    text_input_box.text_input(
                        "Detected Text",
                        value=st.session_state.typed_text,
                        key=f"typed_text_{st.session_state.input_version}",
                    )
                    st.session_state.candidate_letter = "Z"
                    st.session_state.same_letter_count = -STABLE_FRAMES
                else:
                    raw_label = predict_letter(
                        hand_landmarks,
                        sign_model,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        handedness=handedness,
                    )
                    current_letter = (
                        raw_label.upper() if st.session_state.uppercase else raw_label.lower()
                    )

                    if active_motion:
                        st.session_state.same_letter_count = 0
                    elif raw_label == st.session_state.candidate_letter:
                        st.session_state.same_letter_count += 1
                    else:
                        st.session_state.candidate_letter = raw_label
                        st.session_state.same_letter_count = 1

                    if st.session_state.same_letter_count == STABLE_FRAMES:
                        st.session_state.typed_text += format_sign_text(
                            raw_label, uppercase=st.session_state.uppercase
                        )
                        st.session_state.input_version += 1
                        text_input_box.text_input(
                            "Detected Text",
                            value=st.session_state.typed_text,
                            key=f"typed_text_{st.session_state.input_version}",
                        )
                        st.session_state.same_letter_count = -STABLE_FRAMES

                max_x = max(p.x for p in hand_landmarks)
                min_y = min(p.y for p in hand_landmarks)
                max_y = max(p.y for p in hand_landmarks)
                label_x = max(10, min(int((1.0 - max_x) * frame_width), frame_width - 80))
                label_y = int(min_y * frame_height) - 12
                if label_y < 35:
                    label_y = min(int(max_y * frame_height) + 35, frame_height - 15)
                hand_label_pos = (label_x, label_y)
            else:
                st.session_state.candidate_letter = ""
                st.session_state.same_letter_count = 0
                st.session_state.z_tip_history = []

            rgb_frame = cv2.flip(rgb_frame, 1)
            if hand_label_pos is not None:
                cv2.putText(
                    rgb_frame,
                    current_letter,
                    hand_label_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3,
                )

            video_box.image(rgb_frame, channels="RGB", use_container_width=True)
            if current_letter != last_letter_shown:
                letter_box.caption(f"Detected Sign: **{current_letter}**")
                last_letter_shown = current_letter


def main():
    st.set_page_config(page_title="SignBridge AI", layout="wide")
    init_state()

    if st.session_state.page == "home":
        show_front_page()
    else:
        show_detector_page()


if __name__ == "__main__":
    main()
