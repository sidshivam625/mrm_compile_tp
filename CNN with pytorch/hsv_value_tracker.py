import cv2                    # OpenCV: used for image and video processing
import numpy as np           # NumPy: used for handling arrays (images are arrays)


# -------------------- CAMERA SETUP --------------------

# Start capturing video from webcam
# 0 means default camera (laptop webcam usually)
cap = cv2.VideoCapture(0)

# Set width and height of the camera frame
# Property ID 3 = width, 4 = height
cap.set(3, 1280)   # Set width to 1280 pixels
cap.set(4, 720)    # Set height to 720 pixels


# -------------------- TRACKBAR BASICS --------------------

# A "trackbar" is basically a slider in a window.
# You can drag it left/right to change a value in real-time.
# We use it here to adjust HSV color ranges interactively.

# OpenCV requires a callback function for trackbars.
# Even if we don't use it, we must define it.
def nothing(x):
    # x is the current value of the trackbar (automatically passed)
    pass


# Create a window where trackbars will appear
cv2.namedWindow('Trackbars')


# -------------------- CREATE TRACKBARS --------------------

# Syntax of createTrackbar:
# cv2.createTrackbar(name, window_name, initial_value, max_value, callback_function)

# LOWER HSV values (minimum range)

cv2.createTrackbar("L - H", "Trackbars", 0, 179, nothing)
# "L - H" = name of trackbar (Lower Hue)
# "Trackbars" = window where it appears
# 0 = initial value
# 179 = maximum value (Hue range in OpenCV is 0–179)
# nothing = callback function

cv2.createTrackbar("L - S", "Trackbars", 0, 255, nothing)
# Lower Saturation (0–255)

cv2.createTrackbar("L - V", "Trackbars", 0, 255, nothing)
# Lower Value (brightness) (0–255)


# UPPER HSV values (maximum range)

cv2.createTrackbar("U - H", "Trackbars", 179, 179, nothing)
# Upper Hue

cv2.createTrackbar("U - S", "Trackbars", 255, 255, nothing)
# Upper Saturation

cv2.createTrackbar("U - V", "Trackbars", 255, 255, nothing)
# Upper Value


# -------------------- MAIN LOOP --------------------

# Infinite loop to keep reading frames from camera
while True:

    # Read a frame from webcam
    ret, frame = cap.read()

    # ret = True if frame captured successfully
    # frame = actual image (NumPy array)

    if not ret:
        break   # stop if camera fails


    # Flip the image horizontally (mirror effect)
    # 1 = horizontal flip
    frame = cv2.flip(frame, 1)


    # Convert image from BGR → HSV
    # BGR = default color format in OpenCV
    # HSV = easier for color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


    # -------------------- GET TRACKBAR VALUES --------------------

    # Get current slider positions (user-controlled values)

    l_h = cv2.getTrackbarPos("L - H", "Trackbars")
    l_s = cv2.getTrackbarPos("L - S", "Trackbars")
    l_v = cv2.getTrackbarPos("L - V", "Trackbars")

    u_h = cv2.getTrackbarPos("U - H", "Trackbars")
    u_s = cv2.getTrackbarPos("U - S", "Trackbars")
    u_v = cv2.getTrackbarPos("U - V", "Trackbars")


    # -------------------- CREATE RANGE --------------------

    # Combine values into arrays
    # These define the color range we want to detect

    lower_range = np.array([l_h, l_s, l_v])
    upper_range = np.array([u_h, u_s, u_v])


    # -------------------- MASK CREATION --------------------

    # cv2.inRange(image, lower_bound, upper_bound)

    # It checks each pixel:
    # If pixel value is within range → WHITE (255)
    # Otherwise → BLACK (0)

    mask = cv2.inRange(hsv, lower_range, upper_range)


    # -------------------- APPLY MASK --------------------

    # cv2.bitwise_and(src1, src2, mask)

    # Keeps only the parts where mask is white
    # Everything else becomes black

    res = cv2.bitwise_and(frame, frame, mask=mask)


    # -------------------- DISPLAY PREPARATION --------------------

    # Mask is single channel (black/white)
    # Convert it to 3-channel so we can stack with other images

    mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


    # Stack images horizontally:
    # [mask | original frame | result]

    stacked = np.hstack((mask_3, frame, res))


    # Resize for better display (otherwise too large)
    cv2.imshow('Trackbars', cv2.resize(stacked, None, fx=0.4, fy=0.4))


    # -------------------- KEY HANDLING --------------------

    # Wait 1 millisecond for key press
    key = cv2.waitKey(1)

    # If ESC key is pressed → exit
    if key == 27:
        break

    # If 's' key is pressed → save HSV values
    if key == ord('s'):

        # Store lower and upper values
        thearray = [[l_h, l_s, l_v], [u_h, u_s, u_v]]

        print(thearray)

        # Save as file (hsv_value.npy)
        np.save('hsv_value', thearray)

        break


# -------------------- CLEANUP --------------------

# Release camera (very important)
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()