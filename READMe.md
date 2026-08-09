# Driver Attention System

---

## The moment it matters

Picture this. It is 2 AM. Long road. No traffic. Your eyes start to feel heavy. You blink a little slower. Your head dips just a bit.

That is the exact moment this system is built for.

This project is a real-time driver monitoring tool. It watches your face through a webcam, reads how open your eyes are, tracks where your head is pointing, and starts raising alarms if things look wrong. The longer you stay inattentive, the louder and more urgent those alarms get.

---

## What it actually does

The system does a few things at once, all running together in a loop.

**It reads your eyes.** Using a method called Eye Aspect Ratio (EAR), it measures how open each eye is by comparing the vertical and horizontal distances between specific points on your eyelid. When eyes close, that ratio drops. When it stays low long enough, the system flags it as drowsiness.

**It watches your head.** If your chin is dipping toward your chest or you are looking too far to the side, it catches that too. Head pose is worked out using a 3D face model and six landmark points (nose tip, chin, eye corners, mouth corners).

**It learns your normal.** For the first few seconds after launch, it watches you with eyes open and figures out your personal EAR baseline. It then sets your drowsy threshold from that, not from a hard-coded guess. It keeps adjusting quietly in the background as you drive.

**It counts your blinks.** Normal blink rate is somewhere between 10 and 30 blinks per minute. If you are blinking way less, that is a sign of fatigue or zoning out. The system shows your live blink rate on screen.

---

## How the alert system works

There are three stages. Each one kicks in if you stay inattentive long enough.

**Stage 1 (0 to 10 seconds)**
A soft beep at 660 Hz plays on a loop. A voice says something like "Hey, eyes on the road." The screen border turns orange. Still gentle.

**Stage 2 (10 to 30 seconds)**
The beep gets sharper, 880 Hz. The voice is more serious now. The screen starts pulsing red. This is the point where most people snap back awake.

**Stage 3 (30+ seconds)**
Everything gets urgent. The beep goes to 1100 Hz. The voice alerts happen faster, forced through the queue so nothing blocks them. The screen flashes. This is the emergency mode.

Once your eyes open and stay open, everything resets. The alarms stop, the timers clear, and the system goes back to watching quietly.

---

## A closer look at the pieces

### Eye tracking

The landmark model used here is MediaPipe Face Mesh, which gives 468 face points in real time. Only 12 of those matter for eyes: six around the left eye, six around the right. From those six points, three distances are calculated and combined into the EAR formula. The result is smoothed over a small rolling window so a single frame of noise does not trigger anything.

![EAR diagram showing open and closed eye with landmark points](images.jpeg)

<video src="video.mp4" controls width="640"></video>

### Head pose

This part uses a technique called solvePnP. You give it six 3D points from a known face model and the matching 2D screen positions, and it figures out how the head is rotated in space. From that rotation, three angles come out: pitch (nodding up and down), yaw (turning left and right), and roll (tilting sideways). Only pitch and yaw are used for alerts here.

### Sound

Three alarm sounds are generated fresh at startup using numpy, no audio files needed. They are square waves at different frequencies and volumes. Pygame handles playing them. The TTS (text to speech) voice runs in a separate thread with its own queue so it never blocks the video loop.

---

## The calibration flow

When you first start the system, a progress bar shows "Calibrating... 0%" and counts up. It is collecting your open-eye EAR values over about 90 frames. Once it has enough, it takes the 85th percentile of those values and multiplies by 0.62 to set your threshold. This ratio is intentional: it gives breathing room so minor drooping does not trigger false alarms, but a real closure does.

After that, the system recalibrates quietly every 30 seconds using a buffer of recent open-eye readings. This handles gradual changes like lighting shifts or you adjusting your seat.

---

## Edge cases it handles

**Camera blocked.** If the frame is too dark or shows almost no variation (like someone covered the lens), the system detects it within half a second and shows a warning instead of falsely triggering the alarm.

**No face found.** If you lean out of frame or the lighting makes detection fail, it gives a short grace period. After 30 frames without a face, it starts treating the situation the same as drowsiness.

**Pausing.** There is a pause button (or press P on the keyboard). It freezes all detection and clears any active alarm. Useful for traffic stops or handing the wheel to someone else.

---

## Running the system

The main file is a single Python script. When you run it, a window opens with the camera feed on the left and a small control panel on the right.

Dependencies you need:

- opencv-python
- mediapipe
- pygame
- pyttsx3
- numpy
- customtkinter
- Pillow

Keyboard shortcuts:

- **P** to pause or resume
- **R** to restart and recalibrate from scratch
- **Q** to quit

---

## Why it was built this way

Most drowsiness detectors you find are either research papers or expensive hardware. This one runs on a regular webcam and a decent laptop. No special sensors, no cloud connection, no subscription.

The goal was something that a person could actually use. Not a demo, not a prototype, not something that only works in a lab. The calibration, the adaptive threshold, the staged alerts, all of that was built around the idea that real driving conditions are messy and every face is different.

---

## What the numbers mean

| Signal | What it means when low or high |
|---|---|
| EAR | Low means eyes are closing |
| Blinks per minute | Low means possible fatigue or zoning out, high might mean irritation |
| Pitch | Big downward pitch means head drooping toward chest |
| Yaw | Large yaw means head turned too far sideways |

---

## Final note

This system does not make decisions for you. It does not brake the car or call anyone. It just keeps watch and makes noise. What you do with that noise is still entirely up to you.

That is by design.
