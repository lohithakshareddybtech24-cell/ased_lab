import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from collections import deque

# -------- SETTINGS --------
MODEL_PATH = "best_model (2).pth"
IMG_SIZE = 224
BUFFER_SIZE = 20

# -------- DEVICE --------
device = torch.device("cpu")

# -------- LOAD MODEL --------
model = models.resnet34(weights=None)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, 4)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

class_names = ['c', 'fist', 'index', 'ok']

# -------- TRANSFORM --------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------- TEMPORAL BUFFER --------
pred_buffer = deque(maxlen=BUFFER_SIZE)

# -------- WHITEBOARD --------
canvas = None
drawing = False
erasing = False

prev_x, prev_y = None, None


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, _ = frame.shape
    box_size = 300
    x1 = w//2 - box_size//2
    y1 = h//2 - box_size//2
    x2 = x1 + box_size
    y2 = y1 + box_size

    roi = frame[y1:y2, x1:x2]
    roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))

    # Preprocess
    img = transform(roi_resized).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)
        gesture = class_names[predicted.item()]

    pred_buffer.append(gesture)

    # Majority vote
    print(gesture)
    pred_buffer.append(gesture)
    final_gesture = max(set(pred_buffer), key=pred_buffer.count)


    # -------- STATE MACHINE --------
    if final_gesture == "index":
        drawing = True
        erasing = False
    elif final_gesture == "fist":
        drawing = False
        erasing = False
    elif final_gesture == "thumb":
        erasing = True
        drawing = False
    elif final_gesture == "c":
        canvas = np.zeros_like(frame)

    # -------- DRAWING LOGIC --------
    # --- Find hand contour inside ROI ---
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(largest_contour) > 1000:
            x, y, w_box, h_box = cv2.boundingRect(largest_contour)
            cx = x1 + x + w_box // 2
            cy = y1 + y + h_box // 2

            if drawing:
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (cx, cy), (0, 255, 0), 5)
                prev_x, prev_y = cx, cy

            elif erasing:
                cv2.circle(canvas, (cx, cy), 30, (0, 0, 0), -1)
                prev_x, prev_y = None, None

            else:
                prev_x, prev_y = None, None

    

    combined = cv2.add(frame, canvas)

    cv2.rectangle(combined, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(combined, f"Gesture: {final_gesture}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Virtual Whiteboard", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
