# Body Analyser (Fall Detector)

A real-time webcam body posture tracker and fall detector built in Python using **OpenCV** and **MediaPipe**.

## What It Does

It watches your webcam feed live and figures out what position you're in—whether you are **standing**, **sitting**, **lying down**, or if you **just fell**. It also displays a clean live status dashboard right below the camera feed that flashes red if a fall is detected.

---


https://github.com/user-attachments/assets/7aed9932-8139-4cb6-b50b-c26990bd0215


---

## How It Works

Instead of guessing from raw pixels, the program tracks key body points (**shoulders, hips, and knees**) using MediaPipe Pose:

1. **Fall Detection:** It keeps track of your hip height over the last 15 frames. If your hips suddenly drop down fast, it triggers a **Possible Fall** alarm.
2. **Posture Check:** By comparing your thigh height to your torso height and checking if your spine is upright or flat, it tells the difference between:
   * **Standing**
   * **Sitting**
   * **Lying Down**
3. **Safety Checks:** If no one is in front of the camera or your hips/shoulders aren't clearly visible, it lets you know (`No Person` / `Can't See Full Body`) instead of guessing wrong.

## How to Run It

1. Create/activate the virtual environment and install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the script:
   ```bash
   python fall-detector.py
   ```

3. Press **`q`** anytime to close the camera window and quit.
