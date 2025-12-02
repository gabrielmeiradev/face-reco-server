import cv2
import mediapipe as mp
import numpy as np
import time
from PIL import Image, ImageDraw, ImageFont
import state
import app_config


def create_rounded_rectangle_mask(width, height, radius):
    """Create a mask for rounded rectangle"""
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (width - radius, height), 255, -1)
    cv2.rectangle(mask, (0, radius), (width, height - radius), 255, -1)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    cv2.circle(mask, (width - radius, radius), radius, 255, -1)
    cv2.circle(mask, (radius, height - radius), radius, 255, -1)
    cv2.circle(mask, (width - radius, height - radius), radius, 255, -1)
    return mask


def draw_rounded_rectangle(img, pt1, pt2, color, thickness, radius):
    """Draw a rounded rectangle"""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Draw main rectangles
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    
    # Draw corners
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)


def draw_gradient_overlay(frame, h, w, status):
    """Create a modern gradient overlay"""
    overlay = frame.copy()
    
    if "NÃO AUTORIZADO" in status:
        color1, color2 = (40, 20, 60), (20, 10, 100)
        accent = (80, 60, 255)
    elif "AUTORIZADO" in status:
        color1, color2 = (20, 60, 40), (10, 100, 60)
        accent = (60, 255, 140)
    else:
        color1, color2 = (40, 40, 50), (20, 20, 30)
        accent = (200, 200, 200)
    
    # Create gradient background for status bar
    for i in range(120):
        alpha = i / 120
        color = tuple(int(c1 * (1 - alpha) + c2 * alpha) for c1, c2 in zip(color1, color2))
        cv2.rectangle(overlay, (0, h - 120 + i), (w, h - 120 + i + 1), color, -1)
    
    # Blend with original frame
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    return accent


def draw_face_detection_box(frame, detection, w, h, color, status):
    """Draw focus-style face detection box"""
    bbox = detection.location_data.relative_bounding_box
    x1, y1 = int(bbox.xmin * w), int(bbox.ymin * h)
    x2, y2 = int((bbox.xmin + bbox.width) * w), int((bbox.ymin + bbox.height) * h)
    
    # Add padding
    padding = 15
    x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
    x2, y2 = min(w, x2 + padding), min(h - 120, y2 + padding)
    
    # Draw corner brackets (focus frame style)
    corner_length = 30
    corner_thickness = 4
    
    # Top-left corner
    cv2.line(frame, (x1, y1 + corner_length), (x1, y1), color, corner_thickness)
    cv2.line(frame, (x1, y1), (x1 + corner_length, y1), color, corner_thickness)
    
    # Top-right corner
    cv2.line(frame, (x2, y1 + corner_length), (x2, y1), color, corner_thickness)
    cv2.line(frame, (x2, y1), (x2 - corner_length, y1), color, corner_thickness)
    
    # Bottom-left corner
    cv2.line(frame, (x1, y2 - corner_length), (x1, y2), color, corner_thickness)
    cv2.line(frame, (x1, y2), (x1 + corner_length, y2), color, corner_thickness)
    
    # Bottom-right corner
    cv2.line(frame, (x2, y2 - corner_length), (x2, y2), color, corner_thickness)
    cv2.line(frame, (x2, y2), (x2 - corner_length, y2), color, corner_thickness)


def draw_status_icon(draw, x, y, status, accent_color):
    """Draw status icon"""
    if "AUTORIZADO" in status:
        # Checkmark
        points = [(x, y+10), (x+8, y+18), (x+20, y)]
        for i in range(len(points) - 1):
            draw.line([points[i], points[i+1]], fill=accent_color, width=4)
    elif "NÃO AUTORIZADO" in status:
        # X mark
        draw.line([(x, y), (x+20, y+20)], fill=accent_color, width=4)
        draw.line([(x+20, y), (x, y+20)], fill=accent_color, width=4)
    else:
        # Search icon (circle with line)
        draw.ellipse([x, y, x+18, y+18], outline=accent_color, width=3)
        draw.line([(x+15, y+15), (x+22, y+22)], fill=accent_color, width=3)


def draw_ui(frame, detections, status, w, h, r):
    """Enhanced UI drawing with modern design"""
    # Determine colors based on status
    if "NÃO AUTORIZADO" in status:
        box_color = (80, 60, 255)  # Purple-red
    elif "AUTORIZADO" in status:
        box_color = (60, 255, 140)  # Green
    else:
        box_color = (200, 200, 200)  # Gray
    
    # Draw gradient overlay and get accent color
    accent_color = draw_gradient_overlay(frame, h, w, status)
    
    # Draw face detection boxes
    for detection in detections:
        draw_face_detection_box(frame, detection, w, h, box_color, status)
    
    # Convert to PIL for text rendering
    status_bar = frame[h-120:h, :].copy()
    pil_img = Image.fromarray(cv2.cvtColor(status_bar, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    
    # Draw status icon
    draw_status_icon(draw, 25, 35, status, accent_color)
    
    # Draw status text with shadow
    text_x, text_y = 60, 30
    
    # Shadow
    draw.text((text_x + 2, text_y + 2), status, font=app_config.FONT, fill=(0, 0, 0))
    # Main text
    draw.text((text_x, text_y), status, font=app_config.FONT, fill=(255, 255, 255))
    
    # Draw detection count
    if detections:
        count_text = f"Faces: {len(detections)}"
        draw.text((text_x + 2, text_y + 42), count_text, font=app_config.FONT, fill=(0, 0, 0))
        draw.text((text_x, text_y + 40), count_text, font=app_config.FONT, fill=(180, 180, 180))
    
    # Draw timestamp
    timestamp = time.strftime("%H:%M:%S")
    try:
        small_font = ImageFont.truetype(app_config.FONT.path, 16)
    except:
        small_font = ImageFont.load_default()
    
    time_bbox = draw.textbbox((0, 0), timestamp, font=small_font)
    time_w = time_bbox[2] - time_bbox[0]
    draw.text((w - time_w - 22, text_y + 42), timestamp, font=small_font, fill=(0, 0, 0))
    draw.text((w - time_w - 20, text_y + 40), timestamp, font=small_font, fill=(150, 150, 150))
    
    # Convert back to OpenCV
    frame[h-120:h, :] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # Add decorative line at top of status bar
    cv2.line(frame, (0, h-120), (w, h-120), accent_color, 2)


def camera_loop():
    global state
    cap = cv2.VideoCapture(0)
    CORNER_RADIUS = 14

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        state.running = False
        return

    mp_face_detection = mp.solutions.face_detection

    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6) as face_detector:
        print("--- CAMERA: Stream started ---")

        while state.running:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            small_frame = cv2.resize(frame, (0, 0), fx=0.4, fy=0.4)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            results = face_detector.process(rgb_small)
            detections = results.detections if results.detections else []

            if state.frame_queue.empty():
                state.frame_queue.put((small_frame.copy(), detections))

            if not state.result_queue.empty():
                match, dist, _ = state.result_queue.get()
                if not detections:
                    state.current_status = "Nenhuma Face"
                elif match and dist < app_config.CONFIDENCE_THRESHOLD:
                    state.current_status = f"AUTORIZADO: {match}"
                else:
                    state.current_status = "NÃO AUTORIZADO"

            draw_ui(frame, detections, state.current_status, w, h, CORNER_RADIUS)

            cv2.imshow("SECURE RECOGNITION", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                state.running = False

    cap.release()
    cv2.destroyAllWindows()