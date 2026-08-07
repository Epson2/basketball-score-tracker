import os
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import supervision as sv
    from trackers import ByteTrackTracker
    ROBOFLOW_TRACKERS_AVAILABLE = True
except ImportError:
    ROBOFLOW_TRACKERS_AVAILABLE = False


# =========================
# SETTINGS
# =========================

VIDEO_PATH = "videos/1v1s.MOV"
OUTPUT_DIR = "output"

ENABLE_POSE = False
ENABLE_RIM_MODEL = False

SHOW_WINDOW = False
SAVE_OUTPUT_VIDEO = True

BALL_MODEL_PATH = "yolov8m.pt"
POSE_MODEL_PATH = "./yolov8n-pose.pt"
RIM_MODEL_PATH = "backend/models/rim_detector.pt"

YOLO_IMGSZ = 640
BALL_CONFIDENCE = 0.10

rim_box = (885, 430, 40, 50)

TARGET_CLASSES = ["person", "sports ball", "frisbee", "baseball glove"]
BALL_LIKE_CLASSES = ["sports ball", "frisbee", "baseball glove"]

MAX_TRAJECTORY_POINTS = 160
MAX_MISSING_FRAMES = 4
NET_FALL_FRAMES = 4
MAX_X_DRIFT = 45

LOCK_DISTANCE = 220
SHOT_POINTS = 1

PERSON_CONFIDENCE = 0.15
PERSON_MIN_AREA = 2500
PERSON_MIN_HEIGHT = 80
PERSON_MIN_ASPECT_RATIO = 0.9

MAX_PLAYER_MISSING_FRAMES = 45

PLAYER_COLORS = {
    1: (255, 0, 0),
    2: (0, 0, 255),
}


# =========================
# DEVICE
# =========================

def get_device():
    if torch.cuda.is_available():
        return 0
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = get_device()
print(f"Using device: {DEVICE}")


# =========================
# MODELS
# =========================

ball_model = YOLO(BALL_MODEL_PATH)
pose_model = YOLO(POSE_MODEL_PATH) if ENABLE_POSE else None

rim_model = None
if ENABLE_RIM_MODEL and os.path.exists(RIM_MODEL_PATH):
    rim_model = YOLO(RIM_MODEL_PATH)


# =========================
# VIDEO SETUP
# =========================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
output_path = f"{OUTPUT_DIR}/{video_name}_original_tracking_stable_players.mp4"

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps == 0:
    fps = 30

video_writer = None
if SAVE_OUTPUT_VIDEO:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))


# =========================
# TRACKERS
# =========================

def make_person_tracker():
    if not ROBOFLOW_TRACKERS_AVAILABLE:
        return None

    try:
        return ByteTrackTracker(
            track_activation_threshold=0.15,
            lost_track_buffer=90,
            minimum_matching_threshold=0.65,
            frame_rate=int(fps),
        )
    except TypeError:
        return ByteTrackTracker()


person_tracker = make_person_tracker()


# =========================
# STATE
# =========================

ball_positions = []
real_ball_positions = []

missing_frames = 0
detected_rim_box = None

shot_started = False
ball_was_above_rim = False
ball_entered_rim = False
shot_result = "WAITING"

ball_tracker = None
tracking_ball = False

player_scores = {1: 0, 2: 0}

locked_players = {}
players_locked = False

locked_player_missing_frames = {1: 0, 2: 0}

last_ball_owner = None
current_shooter = None
last_counted_result = None


# =========================
# HELPERS
# =========================

def create_ball_tracker():
    try:
        return cv2.TrackerCSRT_create()
    except AttributeError:
        return cv2.legacy.TrackerCSRT_create()


def predict_next_position(points):
    if len(points) < 2:
        return None

    x1, y1 = points[-2]
    x2, y2 = points[-1]

    dx = x2 - x1
    dy = y2 - y1

    return int(x2 + dx), int(y2 + dy)


def is_straight_down(points, frames=4, max_x_drift=45):
    if len(points) < frames:
        return False

    recent = points[-frames:]
    x_values = [p[0] for p in recent]
    y_values = [p[1] for p in recent]

    x_drift = max(x_values) - min(x_values)

    moving_down_all = all(
        y_values[i] > y_values[i - 1]
        for i in range(1, len(y_values))
    )

    return moving_down_all and x_drift <= max_x_drift


def update_person_tracker(detections):
    if person_tracker is None:
        return None

    try:
        return person_tracker.update(detections)
    except AttributeError:
        return person_tracker.update_with_detections(detections)


def get_tracked_people_yolo(results):
    if not ROBOFLOW_TRACKERS_AVAILABLE or person_tracker is None:
        return None

    boxes = []
    confidences = []
    class_ids = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = ball_model.names[class_id]
        confidence = float(box.conf[0])

        if class_name != "person":
            continue

        x1, y1, x2, y2 = map(float, box.xyxy[0])

        w = x2 - x1
        h = y2 - y1
        area = w * h
        aspect_ratio = h / max(w, 1)

        if confidence < PERSON_CONFIDENCE:
            continue
        if area < PERSON_MIN_AREA:
            continue
        if h < PERSON_MIN_HEIGHT:
            continue
        if aspect_ratio < PERSON_MIN_ASPECT_RATIO:
            continue

        boxes.append([x1, y1, x2, y2])
        confidences.append(confidence)
        class_ids.append(class_id)

    if len(boxes) == 0:
        return None

    detections = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.array(confidences, dtype=np.float32),
        class_id=np.array(class_ids, dtype=int),
    )

    return update_person_tracker(detections)


def get_player_centers(tracked_people):
    players = {}

    if tracked_people is None:
        return players

    if tracked_people.tracker_id is None:
        return players

    for i in range(len(tracked_people.xyxy)):
        tracker_id = int(tracked_people.tracker_id[i])
        x1, y1, x2, y2 = tracked_people.xyxy[i].astype(int)

        w = x2 - x1
        h = y2 - y1
        area = w * h
        aspect_ratio = h / max(w, 1)

        if area < PERSON_MIN_AREA:
            continue
        if h < PERSON_MIN_HEIGHT:
            continue
        if aspect_ratio < PERSON_MIN_ASPECT_RATIO:
            continue

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        players[tracker_id] = {
            "box": (x1, y1, x2, y2),
            "center": (cx, cy),
            "area": area,
        }

    return players


def lock_main_players(players):
    global players_locked, locked_players, locked_player_missing_frames

    if players_locked:
        return

    if len(players) < 2:
        return

    top_two = sorted(
        players.items(),
        key=lambda x: x[1]["area"],
        reverse=True
    )[:2]

    # Initial identity only: P1 = starting left, P2 = starting right
    top_two = sorted(
        top_two,
        key=lambda x: x[1]["center"][0]
    )

    locked_players = {
        1: top_two[0][0],
        2: top_two[1][0],
    }

    locked_player_missing_frames = {1: 0, 2: 0}
    players_locked = True

    print("Locked players:")
    print(locked_players)


def recover_locked_players(players):
    global players_locked, locked_players, locked_player_missing_frames

    if not players_locked:
        lock_main_players(players)
        return

    for player_num, tracker_id in list(locked_players.items()):
        if tracker_id in players:
            locked_player_missing_frames[player_num] = 0
        else:
            locked_player_missing_frames[player_num] += 1

    p1_missing = locked_player_missing_frames.get(1, 0)
    p2_missing = locked_player_missing_frames.get(2, 0)

    # Important fix:
    # Do NOT relock if only one player is missing.
    # Only relock if BOTH players are lost.
    if p1_missing > MAX_PLAYER_MISSING_FRAMES and p2_missing > MAX_PLAYER_MISSING_FRAMES:
        print("Both players lost. Re-locking...")

        players_locked = False
        locked_players = {}
        locked_player_missing_frames = {1: 0, 2: 0}

        lock_main_players(players)


def draw_tracked_people(frame, tracked_people):
    if tracked_people is None:
        return

    if tracked_people.tracker_id is None:
        return

    for i in range(len(tracked_people.xyxy)):
        tracker_id = int(tracked_people.tracker_id[i])

        player_num = None

        for num, locked_id in locked_players.items():
            if tracker_id == locked_id:
                player_num = num
                break

        if player_num is None:
            continue

        x1, y1, x2, y2 = tracked_people.xyxy[i].astype(int)
        color = PLAYER_COLORS[player_num]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        cv2.putText(
            frame,
            f"PLAYER {player_num}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )


def find_closest_player_to_ball(players, ball_point):
    if ball_point is None:
        return None

    if not players_locked:
        return None

    bx, by = ball_point

    closest_player = None
    closest_dist = float("inf")

    for player_num, tracker_id in locked_players.items():
        if tracker_id not in players:
            continue

        px, py = players[tracker_id]["center"]

        dist = np.hypot(bx - px, by - py)

        if dist < closest_dist:
            closest_dist = dist
            closest_player = player_num

    if closest_dist > LOCK_DISTANCE:
        return None

    return closest_player


def choose_best_ball(results):
    best_ball = None
    best_conf = 0

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = ball_model.names[class_id]
        confidence = float(box.conf[0])

        if class_name not in TARGET_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if class_name in BALL_LIKE_CLASSES:
            if confidence > best_conf:
                best_conf = confidence
                best_ball = (x1, y1, x2, y2, class_name, confidence)

    return best_ball


def draw_overlay(frame, rx, ry, rw, rh, frame_count, relock_count):
    cv2.rectangle(
        frame,
        (rx, ry),
        (rx + rw, ry + rh),
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "RIM AREA",
        (rx, ry - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    for i in range(1, len(ball_positions)):
        cv2.line(
            frame,
            ball_positions[i - 1],
            ball_positions[i],
            (0, 0, 255),
            2
        )

    result_color = (0, 255, 0) if shot_result == "MAKE" else (0, 0, 255)

    cv2.putText(
        frame,
        f"Shot Result: {shot_result}",
        (50, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        result_color,
        3
    )

    cv2.putText(
        frame,
        f"Current Shooter: {current_shooter}",
        (50, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Last Ball Owner: {last_ball_owner}",
        (50, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    if players_locked:
        cv2.putText(
            frame,
            f"Locked: P1={locked_players.get(1)} P2={locked_players.get(2)}",
            (50, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Missing: P1={locked_player_missing_frames.get(1, 0)} P2={locked_player_missing_frames.get(2, 0)}",
            (50, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )
    else:
        cv2.putText(
            frame,
            "Locking main 2 players...",
            (50, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

    y_offset = 265

    cv2.putText(
        frame,
        "1v1 Scoreboard",
        (50, y_offset),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    for player_num in [1, 2]:
        y_offset += 40
        color = PLAYER_COLORS[player_num]
        score = player_scores[player_num]

        cv2.putText(
            frame,
            f"Player {player_num}: {score}",
            (50, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.putText(
        frame,
        f"Frame: {frame_count}",
        (50, y_offset + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Relocks: {relock_count}",
        (50, y_offset + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    if not ROBOFLOW_TRACKERS_AVAILABLE:
        cv2.putText(
            frame,
            "Install: pip install trackers supervision",
            (50, y_offset + 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


# =========================
# MAIN LOOP
# =========================

start_time = time.time()

frame_count = 0
yolo_ball_count = 0
csrt_ball_count = 0
predicted_ball_count = 0
person_track_count = 0
relock_count = 0
yolo_calls = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    annotated_frame = frame.copy() if (SAVE_OUTPUT_VIDEO or SHOW_WINDOW) else frame

    if detected_rim_box is not None:
        rx, ry, rw, rh = detected_rim_box
    else:
        rx, ry, rw, rh = rim_box

    rim_bottom = ry + rh

    ball_detected_this_frame = False

    # Original behavior: YOLO every frame
    results = ball_model(
        frame,
        conf=BALL_CONFIDENCE,
        imgsz=YOLO_IMGSZ,
        device=DEVICE,
        verbose=False
    )

    yolo_calls += 1

    tracked_people = get_tracked_people_yolo(results)
    players = get_player_centers(tracked_people)

    if tracked_people is not None and tracked_people.tracker_id is not None:
        person_track_count += len(tracked_people.tracker_id)

    before_locked_players = locked_players.copy()
    recover_locked_players(players)

    if before_locked_players != locked_players and players_locked:
        relock_count += 1

    draw_tracked_people(annotated_frame, tracked_people)

    if len(ball_positions) > 0:
        closest_player = find_closest_player_to_ball(players, ball_positions[-1])

        if closest_player is not None and current_shooter is None:
            last_ball_owner = closest_player

    best_ball = choose_best_ball(results)

    if best_ball is not None:
        x1, y1, x2, y2, class_name, confidence = best_ball

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        ball_positions.append((center_x, center_y))
        real_ball_positions.append((center_x, center_y))

        ball_detected_this_frame = True
        missing_frames = 0
        yolo_ball_count += 1

        ball_tracker = create_ball_tracker()
        ball_tracker.init(frame, (x1, y1, x2 - x1, y2 - y1))
        tracking_ball = True

        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(annotated_frame, (center_x, center_y), 6, (0, 0, 255), -1)

        cv2.putText(
            annotated_frame,
            f"YOLO Ball {class_name} {confidence:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    elif tracking_ball and ball_tracker is not None:
        success, tracked_box = ball_tracker.update(frame)

        if success:
            x, y, w, h = map(int, tracked_box)
            center_x = x + w // 2
            center_y = y + h // 2

            ball_positions.append((center_x, center_y))
            ball_detected_this_frame = True
            csrt_ball_count += 1

            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (255, 165, 0), 2)
            cv2.circle(annotated_frame, (center_x, center_y), 6, (255, 165, 0), -1)

            cv2.putText(
                annotated_frame,
                "CSRT Ball",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 165, 0),
                2
            )
        else:
            tracking_ball = False

    if (
        not ball_detected_this_frame
        and len(ball_positions) >= 2
        and missing_frames < MAX_MISSING_FRAMES
    ):
        predicted = predict_next_position(ball_positions)

        if predicted is not None:
            px, py = predicted

            if rx - 250 <= px <= rx + rw + 250 and ry - 250 <= py <= ry + rh + 250:
                ball_positions.append((px, py))
                missing_frames += 1
                predicted_ball_count += 1

                cv2.circle(annotated_frame, (px, py), 6, (255, 0, 255), -1)

                cv2.putText(
                    annotated_frame,
                    "Predicted Ball",
                    (px, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 255),
                    2
                )

    if len(ball_positions) > MAX_TRAJECTORY_POINTS:
        ball_positions.pop(0)

    if len(real_ball_positions) > MAX_TRAJECTORY_POINTS:
        real_ball_positions.pop(0)

    # =========================
    # SAME SHOT LOGIC
    # =========================

    if len(ball_positions) >= 2:
        center_x, center_y = ball_positions[-1]
        previous_y = ball_positions[-2][1]
        moving_down = center_y > previous_y

        inside_rim_x = rx <= center_x <= rx + rw
        inside_rim_y = ry <= center_y <= ry + rh
        inside_rim = inside_rim_x and inside_rim_y

        if center_y < ry and rx - 180 <= center_x <= rx + rw + 180:
            ball_was_above_rim = True
            shot_started = True
            shot_result = "SHOT TRACKING"

            if current_shooter is None:
                current_shooter = last_ball_owner

        if ball_was_above_rim and inside_rim and moving_down:
            ball_entered_rim = True
            shot_result = "BALL ENTERED RIM"

        if ball_entered_rim and is_straight_down(
            ball_positions,
            NET_FALL_FRAMES,
            MAX_X_DRIFT
        ):
            shot_result = "MAKE"

        if shot_started and center_y > rim_bottom + 120 and not ball_entered_rim:
            shot_result = "MISS"

    if shot_result in ["MAKE", "MISS"] and shot_result != last_counted_result:
        if current_shooter is not None:
            if shot_result == "MAKE":
                player_scores[current_shooter] += SHOT_POINTS

            print(f"Player {current_shooter}: {shot_result}")

        last_counted_result = shot_result

        shot_started = False
        ball_was_above_rim = False
        ball_entered_rim = False
        current_shooter = None
        shot_result = "WAITING"

    draw_overlay(annotated_frame, rx, ry, rw, rh, frame_count, relock_count)

    if SAVE_OUTPUT_VIDEO and video_writer is not None:
        video_writer.write(annotated_frame)

    if SHOW_WINDOW:
        cv2.imshow("1v1 Shot Detection + Stable Original Player Tracking", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


elapsed_time = time.time() - start_time
processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

print("\nFinal 1v1 Score:")
for player_num in [1, 2]:
    print(f"Player {player_num}: {player_scores[player_num]}")

print("\nDebug Counts:")
print(f"Frames: {frame_count}")
print(f"YOLO calls: {yolo_calls}")
print(f"YOLO ball detections: {yolo_ball_count}")
print(f"CSRT ball fallback detections: {csrt_ball_count}")
print(f"Predicted ball points: {predicted_ball_count}")
print(f"Person track updates: {person_track_count}")
print(f"Relocks: {relock_count}")
print(f"Elapsed seconds: {elapsed_time:.2f}")
print(f"Processing FPS: {processing_fps:.2f}")

cap.release()

if video_writer is not None:
    video_writer.release()

cv2.destroyAllWindows()

if SAVE_OUTPUT_VIDEO:
    print(f"\nSaved analyzed video to: {output_path}")