import os
import threading
import time
import zipfile
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Resolve paths relative to src/ (src/backend/collect.py -> src/)
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORDS_DIR = os.path.join(SRC_DIR, "words")
ZIP_PATH = os.path.join(SRC_DIR, "data-csv", "hand_landmarks.csv.zip")
HAND_MODEL_PATH = os.path.join(SRC_DIR, "model", "hand_landmarker.task")
os.makedirs(WORDS_DIR, exist_ok=True)

LETTERS = list("abcdefghijklmnopqrstuvwxyz")


def get_all_labels():
    """Return a-z plus any custom word folders already inside 'words/'."""
    labels = list(LETTERS)
    if os.path.isdir(WORDS_DIR):
        for name in sorted(os.listdir(WORDS_DIR)):
            if os.path.isdir(os.path.join(WORDS_DIR, name)):
                clean = name.lower()
                if clean not in labels:
                    labels.append(clean)
    return labels

# Extended arrow key codes for OpenCV waitKeyEx on Windows (and Linux/macOS)
LEFT_ARROW_KEYS = (2424832, 65361)
RIGHT_ARROW_KEYS = (2555904, 65363)


def create_hand_detector():
    """Create a MediaPipe HandLandmarker in VIDEO mode for smooth hand landmarks."""
    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)


def landmarks_to_csv_row(label, landmarks, handedness, frame_width, frame_height):
    """Format 21 (x, y) hand landmarks into one CSV row string."""
    aspect_ratio = frame_width / frame_height
    coords = []
    for point in landmarks:
        x = (1.0 - point.x) if handedness == "Left" else point.x
        x = (x - 0.5) * aspect_ratio + 0.5
        coords.append(f"{x}")
        coords.append(f"{point.y}")
    return f"{label}," + ",".join(coords)


def get_word_folder(letter):
    """Create (if needed) and return the subfolder path inside 'words/'."""
    folder = os.path.join(WORDS_DIR, letter)
    os.makedirs(folder, exist_ok=True)
    return folder


def get_next_number(folder, letter):
    """Find the next unused image number so existing images are appended, not overwritten."""
    existing = os.listdir(folder)
    number = len(existing) + 1
    while os.path.exists(os.path.join(folder, f"{letter}_{number}.jpg")):
        number += 1
    return number


def select_letter(letter):
    """Open or create the folder for a letter and return its info."""
    folder = get_word_folder(letter)
    saved_count = len(os.listdir(folder))
    next_number = get_next_number(folder, letter)
    print(f"Selected folder: {folder} (existing images: {saved_count})")
    return letter, folder, saved_count, next_number


def update_landmarks_zip(captured_items, zip_path=ZIP_PATH):
    """Extract landmarks from captured images and append them to hand_landmarks.csv.zip."""
    if not os.path.exists(zip_path):
        print(f"Dataset zip not found: {zip_path}")
        return 0

    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.2,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    new_lines = []
    try:
        for item in captured_items:
            if len(item) == 3:
                label, img_path, live_row = item
            else:
                label, img_path = item
                live_row = None

            if live_row is not None:
                new_lines.append(live_row)
                continue

            image = cv2.imread(img_path)
            if image is None:
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]

            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.hand_landmarks:
                # Retry once on a brighter image for dim lighting
                bright_rgb = cv2.convertScaleAbs(rgb, alpha=1.6, beta=30)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=bright_rgb))

            if not result.hand_landmarks:
                print(f"No hand detected in {img_path}, skipped.")
                continue

            handedness = "Right"
            if result.handedness and result.handedness[0]:
                handedness = result.handedness[0][0].category_name

            new_lines.append(
                landmarks_to_csv_row(label, result.hand_landmarks[0], handedness, w, h)
            )
    finally:
        detector.close()

    if not new_lines:
        print("No hands detected in captured images. hand_landmarks.csv.zip was not changed.")
        return 0

    with zipfile.ZipFile(zip_path, "r") as zin:
        existing_bytes = zin.read("hand_landmarks.csv")

    if existing_bytes and not existing_bytes.endswith(b"\n"):
        existing_bytes += b"\r\n"
    new_bytes = ("\r\n".join(new_lines) + "\r\n").encode("utf-8")

    # Write to a temp zip first so the original zip stays safe
    tmp_zip = zip_path + ".tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zout:
        zout.writestr("hand_landmarks.csv", existing_bytes + new_bytes)
    os.replace(tmp_zip, zip_path)

    print(f"Updated {zip_path}: added {len(new_lines)} new sample(s).")
    return len(new_lines)


def main():
    # CAP_DSHOW avoids camera startup/frame stalls on Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    hand_detector = create_hand_detector()
    last_timestamp = 0

    labels = get_all_labels()
    current_index = 0  # Start at 'a'
    current_letter, current_folder, saved_count, next_number = select_letter(labels[current_index])
    last_saved_time = 0.0
    last_saved_name = ""
    captured_files = []
    save_threads = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from webcam.")
                break

            display_frame = frame.copy()

            # Detect hand landmarks and draw them on display_frame (keep 'frame' clean for saving)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_h, frame_w = rgb_frame.shape[:2]
            timestamp_ms = max(last_timestamp + 1, int(time.time() * 1000))
            last_timestamp = timestamp_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = hand_detector.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    vision.drawing_utils.draw_landmarks(
                        display_frame,
                        hand_landmarks,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )

            hand_status = "Hand: Ready" if result.hand_landmarks else "Hand: Not detected"
            status_text = f"Folder: words/{current_letter}  |  Saved: {saved_count}  |  {hand_status}"

            # Show status and instructions on screen
            cv2.putText(
                display_frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display_frame,
                "a-z / Arrows = Change | SPACE = New Word | 1 = Capture | 2 = Quit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )

            # Briefly show saved filename without pausing the video
            if time.time() - last_saved_time < 0.8 and last_saved_name:
                cv2.putText(
                    display_frame,
                    f"Saved: {last_saved_name}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("Capture Hand Signs", display_frame)

            # waitKeyEx captures special keys like Left and Right arrows on Windows
            key = cv2.waitKeyEx(1)

            # Right Arrow -> move to next letter/word
            if key in RIGHT_ARROW_KEYS:
                current_index = (current_index + 1) % len(labels)
                current_letter, current_folder, saved_count, next_number = select_letter(
                    labels[current_index]
                )

            # Left Arrow -> move to previous letter/word
            elif key in LEFT_ARROW_KEYS:
                current_index = (current_index - 1) % len(labels)
                current_letter, current_folder, saved_count, next_number = select_letter(
                    labels[current_index]
                )

            # SPACE (32) -> type any multi-letter word (e.g. 'space', 'hello')
            elif key == 32:
                new_word = input("\nEnter word/label name (e.g. space, hello): ").strip().lower()
                if new_word:
                    if new_word not in labels:
                        labels.append(new_word)
                    current_index = labels.index(new_word)
                    current_letter, current_folder, saved_count, next_number = select_letter(
                        new_word
                    )

            # Typing any letter A-Z or a-z jumps straight to that lowercase folder
            elif (ord("a") <= key <= ord("z")) or (ord("A") <= key <= ord("Z")):
                typed_letter = chr(key).lower()
                current_index = labels.index(typed_letter)
                current_letter, current_folder, saved_count, next_number = select_letter(
                    typed_letter
                )

            # Press 1 to capture/save in background so video never freezes
            elif key == ord("1"):
                image_name = f"{current_letter}_{next_number}.jpg"
                image_path = os.path.join(current_folder, image_name)
                t = threading.Thread(
                    target=cv2.imwrite,
                    args=(image_path, frame.copy()),
                )
                t.start()
                save_threads.append(t)

                # Save already-detected live landmarks right away if visible on screen
                live_row = None
                if result.hand_landmarks:
                    handedness = "Right"
                    if result.handedness and result.handedness[0]:
                        handedness = result.handedness[0][0].category_name
                    live_row = landmarks_to_csv_row(
                        current_letter, result.hand_landmarks[0], handedness, frame_w, frame_h
                    )

                captured_files.append((current_letter, image_path, live_row))
                saved_count += 1
                next_number += 1
                last_saved_time = time.time()
                last_saved_name = image_name
                print(f"Saved: {image_path}")

            # Press 2 (or ESC) to quit
            elif key in (ord("2"), 27):
                break
    finally:
        cap.release()
        hand_detector.close()
        cv2.destroyAllWindows()

    # Wait for any background image writes to finish before updating the dataset
    for t in save_threads:
        t.join()

    if captured_files:
        answer = input(
            f"\nYou captured {len(captured_files)} image(s). "
            "Do you want to update hand_landmarks.csv.zip? (y/n): "
        ).strip().lower()
        if answer in ("y", "yes"):
            update_landmarks_zip(captured_files)


if __name__ == "__main__":
    main()
