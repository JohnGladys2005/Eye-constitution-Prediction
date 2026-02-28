import cv2
import numpy as np
import pandas as pd
import os
import mediapipe as mp

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

# Read your label file
labels_df = pd.read_csv("eyes_labels.csv")  # filename,label
image_dir = "dataset/eye_faces"
results = []

def extract_eye_crop(image, landmarks, left_idxs, right_idxs):
    h, w = image.shape[:2]

    def get_eye_box(idxs):
        points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idxs]
        x_coords, y_coords = zip(*points)
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        eye_crop = image[y_min:y_max, x_min:x_max]
        return eye_crop, x_max - x_min, y_max - y_min

    left_eye, lw, lh = get_eye_box(left_idxs)
    right_eye, rw, rh = get_eye_box(right_idxs)
    return left_eye, right_eye, [(lw, lh), (rw, rh)]

# Feature extraction from cropped eye
def extract_features(eye_img):
    if eye_img.shape[0] < 10 or eye_img.shape[1] < 10:
        return None

    resized = cv2.resize(eye_img, (100, 60))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    dominant_hue = int(np.argmax(hist))

    redness = np.mean(resized[:, :, 2])

    hls = cv2.cvtColor(resized, cv2.COLOR_BGR2HLS)
    luminance = hls[:, :, 1]
    white_mask = cv2.inRange(luminance, 180, 255)
    white_area = np.sum(white_mask > 0) / (resized.shape[0] * resized.shape[1])

    sharpness = cv2.Laplacian(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

    return dominant_hue, redness, white_area, sharpness

# Left & Right eye landmark indexes from MediaPipe
LEFT_EYE_IDXS = [33, 133, 160, 159, 158, 157, 173, 153]
RIGHT_EYE_IDXS = [362, 263, 387, 386, 385, 384, 398, 382]

# Loop over images
for _, row in labels_df.iterrows():
    filename = row["filename"]
    label = row["label"]
    path = os.path.join(image_dir, filename)

    if not os.path.exists(path):
        print(f"❌ File missing: {filename}")
        continue

    img = cv2.imread(path)
    if img is None:
        print(f"⚠️ Can't read: {filename}")
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results_mp = face_mesh.process(img_rgb)

    if not results_mp.multi_face_landmarks:
        print(f"❌ Face not detected in: {filename}")
        continue

    landmarks = results_mp.multi_face_landmarks[0].landmark

    left_eye, right_eye, dims = extract_eye_crop(img, landmarks, LEFT_EYE_IDXS, RIGHT_EYE_IDXS)

    left_features = extract_features(left_eye)
    right_features = extract_features(right_eye)

    if left_features and right_features:
        # Aspect ratio = average of (w/h) for both eyes
        aspect_ratios = [(dims[0][0] / dims[0][1]), (dims[1][0] / dims[1][1])]
        aspect_ratio = np.mean(aspect_ratios)

        avg_features = np.mean([left_features, right_features], axis=0)

        results.append({
            "filename": filename,
            "aspect_ratio": round(aspect_ratio, 4),
            "dominant_hue": int(avg_features[0]),
            "redness": round(avg_features[1], 2),
            "white_area": round(avg_features[2], 4),
            "sharpness": round(avg_features[3], 2),
            "label": label
        })
    else:
        print(f"👁️ Eye crop too small or not valid in: {filename}")

# Save final output
output_df = pd.DataFrame(results)
output_df.to_csv("eye_features_labeled.csv", index=False)
print("✅ Features saved to 'eye_features_labeled.csv'")
