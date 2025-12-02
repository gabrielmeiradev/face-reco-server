import threading
import queue
import cv2

# Queues for passing frames and results between threads
frame_queue = queue.Queue(maxsize=1)
result_queue = queue.Queue(maxsize=1)

# Locks and flags
ai_lock = threading.Lock()
running = True
current_status = "Aguardando..."

# Face cascade used by the image helper
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
