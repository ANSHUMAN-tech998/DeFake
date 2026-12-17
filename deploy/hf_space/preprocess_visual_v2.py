import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from pathlib import Path

# Base directory of this file
BASE_DIR = Path(__file__).resolve().parent
FULL_RANGE_MODEL = str(BASE_DIR / "blaze_face_full_range.tflite")

# Full-range model at confidence 0.3 - best balance of detection rate vs false positives
base_options = python.BaseOptions(model_asset_path=FULL_RANGE_MODEL)
options = vision.FaceDetectorOptions(
    base_options=base_options,
    min_detection_confidence=0.3,
    running_mode=vision.RunningMode.IMAGE
)
mp_face = vision.FaceDetector.create_from_options(options)


def extract_face_crop(frame, margin=0.25, target_size=(224, 224)):
    """
    Extract face crop from frame using MediaPipe BlazeFace Full-Range detection.
    
    Args:
        frame: BGR image (H, W, 3) from cv2.imread or video capture
        margin: Fraction of face bbox to add as margin (default 0.25 = 25%)
        target_size: Output size (width, height) default (224, 224)
    
    Returns:
        face_crop: RGB image (224, 224, 3) as uint8, or None if no face detected
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = mp_face.detect(mp_image)
    
    if not result.detections:
        return None
    
    # Use the detection with highest confidence
    best_detection = max(result.detections, key=lambda d: d.categories[0].score)
    bbox = best_detection.bounding_box
    
    x = bbox.origin_x
    y = bbox.origin_y
    bw = bbox.width
    bh = bbox.height
    
    mx = int(bw * margin)
    my = int(bh * margin)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(w, x + bw + mx)
    y2 = min(h, y + bh + my)
    
    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
    
    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, target_size, interpolation=cv2.INTER_LINEAR)
    return face_resized


def extract_faces_from_video(video_path, n_frames=32, target_crops=16):
    """
    Extract face crops from a video.
    
    Args:
        video_path: Path to video file
        n_frames: Number of frames to sample for detection
        target_crops: Number of face crops to keep (first N with faces)
    
    Returns:
        List of face crops (RGB, 224x224) and their frame indices
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], "Cannot open video"
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return [], "Zero frames"
    
    indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
    
    crops = []
    frame_indices = []
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        
        face_crop = extract_face_crop(frame)
        if face_crop is not None:
            crops.append(face_crop)
            frame_indices.append(idx)
            if len(crops) >= target_crops:
                break
    
    cap.release()
    return crops, frame_indices, None