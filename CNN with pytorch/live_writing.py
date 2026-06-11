import cv2                    # OpenCV for image/video processing
import numpy as np           # NumPy for array handling   


# My edits : 
import torch
from model import MNISTCNN 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MNISTCNN().to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()


# -------------------- PREDICTION FUNCTION --------------------  # added now

def predict_digit(canvas, model, device):   # added now
    
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)   # added now

    gray = cv2.GaussianBlur(gray, (5, 5), 0)          # added now

    coords = cv2.findNonZero(gray)                    # added now

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)         # added now
        digit = gray[y:y+h, x:x+w]                    # added now
    else:
        digit = gray                                 # added now

    digit = cv2.resize(digit, (28, 28))              # added now

    _, digit = cv2.threshold(digit, 50, 255, cv2.THRESH_BINARY)  # added now

    digit = digit / 255.0                           # added now

    tensor = torch.tensor(digit, dtype=torch.float32)  # added now

    tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)  # added now

    with torch.no_grad():                           # added now
        output = model(tensor)                      # added now
        _, pred = torch.max(output, 1)              # added now

    return pred.item()                             # added now


# -------------------- LOAD HSV VALUES --------------------

# This flag decides whether we load saved HSV values
loadFromSys = True

if loadFromSys:
    # Load previously saved HSV range from file
    hsv_value = np.load('hsv_value.npy')


# -------------------- CAMERA SETUP --------------------

cap = cv2.VideoCapture(0)    # Start webcam

# Set resolution
cap.set(3, 1280)             # Width
cap.set(4, 720)              # Height


# -------------------- MORPHOLOGY SETUP --------------------

# Kernel = small matrix used for image processing (erosion/dilation)
# Think of it like a brush/filter applied to image

kernel = np.ones((5, 5), np.uint8)


# -------------------- CANVAS SETUP --------------------

# Canvas = blank image where we will draw
canvas = None

# Previous coordinates (used to draw continuous lines)
x1 = 0
y1 = 0

# Minimum contour area to ignore noise
noise_thresh = 800


# -------------------- MAIN LOOP --------------------

while True:

    # Read frame from webcam
    ret, frame = cap.read()

    if not ret:
        break

    # Flip horizontally (mirror effect)
    frame = cv2.flip(frame, 1)


    # Initialize canvas only once
    if canvas is None:
        canvas = np.zeros_like(frame)


    # -------------------- COLOR CONVERSION --------------------

    # Convert BGR → HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


    # -------------------- HSV RANGE --------------------

    if loadFromSys:
        lower_range = hsv_value[0]
        upper_range = hsv_value[1]


    # -------------------- MASK CREATION --------------------

    # Keep only selected color
    mask = cv2.inRange(hsv, lower_range, upper_range)


    # -------------------- NOISE REMOVAL --------------------

    # Erosion: removes small white noise
    mask = cv2.erode(mask, kernel, iterations=1)

    # Dilation: restores object size
    mask = cv2.dilate(mask, kernel, iterations=2)


    # -------------------- FIND CONTOURS --------------------

    # Contours = boundaries of detected objects
    contours, hierarchy = cv2.findContours(
        mask, 
        cv2.RETR_EXTERNAL,        # only outer contours
        cv2.CHAIN_APPROX_SIMPLE   # compress contour points
    )


    # -------------------- OBJECT TRACKING --------------------

    if contours:

        # Get largest contour (biggest object)
        c = max(contours, key=cv2.contourArea)

        # Calculate area
        area = cv2.contourArea(c)

        # Ignore small noisy objects
        if area > noise_thresh:

            # Get bounding rectangle
            x2, y2, w, h = cv2.boundingRect(c)

            # If first frame, just store position
            if x1 == 0 and y1 == 0:
                x1, y1 = x2, y2

            else:
                # Draw line from previous point to current point

                # cv2.line(image, start_point, end_point, color, thickness)
                canvas = cv2.line(
                    canvas,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    6                 # increased thickness for better digit clarity # added now
                )

            # Update previous point
            x1, y1 = x2, y2

        else:
            x1, y1 = 0, 0

    else:
        x1, y1 = 0, 0


    # -------------------- COMBINE DRAWING --------------------

    # Overlay drawing on live frame
    frame = cv2.add(frame, canvas)


    # Stack canvas + frame for display
    stacked = np.hstack((canvas, frame))

    cv2.imshow('Screen_Pen', cv2.resize(stacked, None, fx=0.6, fy=0.6))


    # -------------------- KEY CONTROLS --------------------

    key = cv2.waitKey(1)

    # ESC to exit
    if key == 27:
        break

    # Press 'c' to clear canvas
    if key & 0xFF == ord('c'):
        canvas = None

    # Press 'p' to predict digit   # added now
    if key & 0xFF == ord('p'):    # added now
        digit = predict_digit(canvas, model, device)  # added now
        print("Predicted Digit:", digit)              # added now


# -------------------- CLEANUP --------------------

cap.release()
cv2.destroyAllWindows()