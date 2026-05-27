Air Painter — Virtual Smartboard via Hand Tracking
Draw on screen using just your finger in the air. No mouse, no touchscreen — just your webcam and your hand.
Built with MediaPipe + OpenCV, this project demonstrates real-time hand landmark detection, gesture recognition, and fingertip-tracked drawing on a virtual canvas.

📸 Demo
GestureAction
☝️ 1 fingerDraw mode
✌️ 2 fingersErase mode
🤟 3 fingersLaser pointer
✊ FistPause
🖐️ Open palmClear canvas

🚀 Features

Real-time freehand drawing at 30fps
8 marker colours selectable by pointing at toolbar
3 brush sizes — Small, Medium, Large
4 gesture-controlled modes — Draw, Erase, Laser, Pause
Temporal landmark smoothing to eliminate jitter
Picture-in-Picture webcam feed
Keyboard shortcuts for all actions
Save canvas as PNG with one key press


🛠️ Tech Stack
Library             Version               Purpose
Python              3.9 – 3.11            Runtime
OpenCV (cv2)        ≥ 4.5                 Frame capture, drawing, display
MediaPipe           ≥ 0.10                Hand landmark detection (21 points)
NumPy               ≥ 1.21                Canvas array operations, smoothing
collections (deque) built-in              Sliding window buffer