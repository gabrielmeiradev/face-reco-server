import cv2
import numpy as np
import mediapipe as mp
import state


def clean_and_crop_face(image_path):
    mp_selfie_segmentation = mp.solutions.selfie_segmentation

    img = cv2.imread(image_path)
    if img is None:
        return None, "Image read error"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    with state.ai_lock:
        faces = state.face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None, "No face found"

    (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    margin = 40
    x1, y1 = max(0, x - margin), max(0, y - margin)
    x2, y2 = min(img.shape[1], x + w + margin), min(img.shape[0], y + h + margin)

    face = img[y1:y2, x1:x2]
    rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as segmenter:
        seg_result = segmenter.process(rgb_face)
        mask = seg_result.segmentation_mask > 0.1
        bg = np.zeros(face.shape, dtype=np.uint8)
        output = np.where(mask[:, :, None], face, bg)

    clean_path = image_path.replace(".png", "_clean.png")
    cv2.imwrite(clean_path, output)
    return clean_path, None
