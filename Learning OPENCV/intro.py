import cv2 as cv
# Imports the OpenCV library.
# Input: None
# Output: Gives access to OpenCV functions (video, image processing, etc.)

capture = cv.VideoCapture('video1.mp4')
# Creates a VideoCapture object to read video.
# Input: 'video1.mp4' (file path) OR integer (0,1,2 for webcam)
# Output: capture object that can read frames from the video source

# Example:
# cv.VideoCapture(0) -> uses default webcam

while True:
    # Infinite loop to continuously read frames from video

    isTrue, frame = capture.read()
    # Reads one frame from the video
    # Input: capture object (internally reads next frame)
    # Output:
    #   isTrue -> Boolean (True if frame read successfully, False if video ended/error)
    #   frame  -> Image (numpy array representing the frame)

    cv.imshow('Video', frame)
    # Displays the frame in a window
    # Input:
    #   'Video' -> window name (string)
    #   frame   -> image to display
    # Output:
    #   Opens/updates a window showing the video frame

    if cv.waitKey(20) & 0xFF == ord('d'):
        # Waits 20 milliseconds for a key press
        # Input:
        #   20 -> delay in milliseconds
        # Output:
        #   Returns ASCII value of key pressed (or -1 if no key)
        #
        # "& 0xFF" ensures compatibility across systems
        # ord('d') converts character 'd' to ASCII value
        #
        # Condition:
        #   If 'd' key is pressed -> break loop

        break

capture.release()
# Releases the video capture object
# Input: capture object
# Output:
#   Frees camera/file resource so it can be used elsewhere

cv.destroyAllWindows()
# Closes all OpenCV windows
# Input: None
# Output: All GUI windows created by OpenCV are closed

cv.waitKey(0)
# Waits indefinitely for a key press
# Input: 0 (means infinite wait)
# Output:
#   Program pauses until any key is pressed
#
# NOTE: This line is unnecessary here because windows are already destroyed above 



import cv2 as cv


capture = cv.VideoCapture('video1.mp4')  
# or 0 ,1 ,2 for webcam

while True:  
    isTrue, frame = capture.read() 
    cv.imshow('Video', frame) 


    if cv.waitKey(20) & 0xFF == ord('d'):
        break
capture.release()
cv.destroyAllWindows()



cv.waitKey(0) 
