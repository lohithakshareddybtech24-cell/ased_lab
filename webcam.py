import torch
import cv2
import torch.nn.functional as F
from collections import deque
from torchvision import transforms, models
import torch.nn as nn
import numpy as np

# -------- SETTINGS --------
num_classes = 4
class_names = ["c", "fist", "index", "ok"]
# --------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.resnet34(pretrained=False)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, num_classes)
)

model.load_state_dict(torch.load("best_model (2).pth", map_location=device))
model = model.to(device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Start webcam
cap = cv2.VideoCapture(0)

# Whiteboard variables
canvas = None
prev_x, prev_y = None, None

draw_color = (255,0,0)
brush_thickness = 8
eraser_thickness = 40

pred_buffer = deque(maxlen=25)
pred_class = "..."
conf = torch.tensor([0.0])

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Create canvas same size as frame
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Improve lighting
    frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=20)

    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2

    size = 200

    x1 = max(cx - size, 0)
    y1 = max(cy - size, 0)
    x2 = min(cx + size, w)
    y2 = min(cy + size, h)

    cropped = frame[y1:y2, x1:x2]

    # Draw detection box
    cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)

    if cropped.size == 0:
        continue

    # Preprocess image
    img = transform(cropped)
    img = img.unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():

        outputs = model(img)
        probs = F.softmax(outputs, dim=1)

        conf, preds = torch.max(probs, 1)

        if conf.item() > 0.5:
            pred_buffer.append(class_names[preds.item()])

    # Smooth predictions
    if len(pred_buffer) > 0:
        pred_class = max(set(pred_buffer), key=pred_buffer.count)
    else:
        pred_class = "..."

    # Finger position (center box)
    finger_x = cx
    finger_y = cy

    # ---------- COLOR BAR ----------
    cv2.rectangle(frame,(0,0),(160,60),(255,0,0),-1)
    cv2.rectangle(frame,(160,0),(320,60),(0,255,0),-1)
    cv2.rectangle(frame,(320,0),(480,60),(0,0,255),-1)
    cv2.rectangle(frame,(480,0),(640,60),(0,255,255),-1)

    # ---------- GESTURE LOGIC ----------

    # Color selection
    if pred_class == "index" and finger_y < 60:

        if finger_x < 160:
            draw_color = (255,0,0)

        elif finger_x < 320:
            draw_color = (0,255,0)

        elif finger_x < 480:
            draw_color = (0,0,255)

        elif finger_x < 640:
            draw_color = (0,255,255)

        prev_x, prev_y = None, None

    # Draw
    elif pred_class == "index":

        if prev_x is None:
            prev_x, prev_y = finger_x, finger_y

        cv2.line(canvas,(prev_x,prev_y),(finger_x,finger_y),
                 draw_color,brush_thickness)

        prev_x, prev_y = finger_x, finger_y

    # Erase
    elif pred_class == "ok":

        if prev_x is None:
            prev_x, prev_y = finger_x, finger_y

        cv2.line(canvas,(prev_x,prev_y),(finger_x,finger_y),
                 (0,0,0),eraser_thickness)

        prev_x, prev_y = finger_x, finger_y

    # Stop drawing
    elif pred_class == "fist":

        prev_x, prev_y = None, None

    # Clear board
    elif pred_class == "c":

        canvas[:] = 0

    # ---------- MERGE CANVAS ----------
    frame = cv2.add(frame, canvas)

    # Show prediction text
    cv2.putText(
        frame,
        f"{pred_class} ({conf.item():.2f})",
        (20,100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Gesture Whiteboard", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()