import cv2
import mediapipe as mp
import math
import sys
import time
import threading
import queue
import numpy as np
import pyttsx3
from collections import deque
import pygame
import customtkinter as ctk
from PIL import Image, ImageTk

# ══════════════════════════════════════════════════════════════════════════════
#  AUDIO & TTS 
# ══════════════════════════════════════════════════════════════════════════════
pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

def _make_beep(frequency, beep_dur, pause_dur, volume, sr=44100):
    fb = int(beep_dur  * sr)
    fp = int(pause_dur * sr)
    t  = np.linspace(0, beep_dur, fb, False)
    w  = np.concatenate((volume * np.sign(np.sin(2 * np.pi * frequency * t)),
                         np.zeros(fp)))
    w  = (w * 32767).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack((w, w)))

alarm_stage1 = _make_beep(660,  0.40, 0.60, 0.25)
alarm_stage2 = _make_beep(880,  0.35, 0.35, 0.35)
alarm_stage3 = _make_beep(1100, 0.20, 0.15, 0.50)

_tts_queue    = queue.Queue(maxsize=1)
_tts_running  = True
_tts_speaking = threading.Event()

def _speak_once(message: str):
    engine = pyttsx3.init()
    engine.setProperty('rate', 155)
    engine.setProperty('volume', 1.0)
    engine.say(message)
    engine.runAndWait()
    engine.stop()

def _tts_worker():
    while _tts_running:
        try:
            msg = _tts_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        _tts_speaking.set()
        try:
            _speak_once(msg)
        except Exception as e:
            print(f"[TTS] {e}")
        finally:
            _tts_speaking.clear()
            _tts_queue.task_done()

_tts_thread = threading.Thread(target=_tts_worker, daemon=True)
_tts_thread.start()

def speak_alert(message: str, force: bool = False):
    if force:
        while True:
            try:
                _tts_queue.get_nowait()
                _tts_queue.task_done()
            except queue.Empty:
                break
    if not force and (_tts_speaking.is_set() or not _tts_queue.empty()):
        return
    try:
        _tts_queue.put_nowait(message)
    except queue.Full:
        pass

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS & PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),     # Nose tip       — lm 1
    (0.0,   -63.6, -12.5),     # Chin           — lm 152
    (-43.3,  32.7, -26.0),     # Left eye corner  — lm 263
    (43.3,   32.7, -26.0),     # Right eye corner — lm 33
    (-28.9, -28.9, -24.1),     # Left mouth       — lm 287
    (28.9,  -28.9, -24.1),     # Right mouth      — lm 57
], dtype=np.float64)
MODEL_LM_IDS = [1, 152, 263, 33, 287, 57]

EAR_SMOOTHING_WINDOW  = 5
DROWSY_TIME_THRESHOLD = 1.5    # Translates to ~45-50 frames at 30fps
NO_FACE_FRAMES        = 30
AUTO_CALIB_FRAMES     = 90
AUTO_CALIB_PERCENTILE = 85
CALIB_RATIO           = 0.62
DEFAULT_EAR_THRESHOLD = 0.20
EAR_MIN               = 0.10
EAR_MAX               = 0.45
EAR_THRESH_HARD_CAP   = 0.22
RECALIB_WINDOW_SEC    = 30
RECALIB_BUFFER_SIZE   = 120
RECALIB_ALPHA         = 0.25
FRAME_BRIGHTNESS_MIN  = 15
FRAME_VARIANCE_MIN    = 50
PITCH_DOWN_WARN       = 20
PITCH_DOWN_ALERT      = 35
YAW_WARN              = 30
YAW_ALERT             = 50
BLINK_COOLDOWN_FRAMES = 3
BLINK_RATE_WINDOW_SEC = 60
STAGE2_SEC      = 10
STAGE3_SEC      = 30
STAGE1_INTERVAL = 3.0
STAGE2_INTERVAL = 2.0
STAGE3_INTERVAL = 1.5

STAGE1_MSGS = ["Hey! Eyes on the road!", "Stay focused, driver!", "Pay attention!"]
STAGE2_MSGS = ["Wake up! You are drifting!", "Driver alert! Eyes open!", "Danger! Stay awake!"]
STAGE3_MSGS = ["Wake up now!", "Critical alert! Wake up!", "Emergency! Open your eyes!"]
HEAD_DOWN_MSGS  = ["Please lift your head.", "Head up, driver!", "Raise your head and look forward."]
HEAD_SIDE_MSGS  = ["Please face forward.", "Eyes on the road ahead.", "Look straight ahead."]
OBSTRUCT_FRAMES = 15

# ── Pure Math Helpers ─────────────────────────────────────────────────────────
def dist(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

def calculate_ear(eye_idx, lms):
    p1, p2, p3, p4, p5, p6 = [lms[i] for i in eye_idx]
    v1 = dist(p2, p6); v2 = dist(p3, p5); h = dist(p1, p4)
    return 0.0 if h == 0 else (v1 + v2) / (2.0 * h)

def eye_points(eye_idx, lms, fw, fh):
    return [(int(lms[i].x * fw), int(lms[i].y * fh)) for i in eye_idx]

def get_head_pose(lms, fw, fh):
    img_pts = np.array([(lms[i].x * fw, lms[i].y * fh) for i in MODEL_LM_IDS], dtype=np.float64)
    focal   = fw
    cam_mat = np.array([[focal, 0, fw / 2], [0, focal, fh / 2], [0, 0, 1]], dtype=np.float64)
    dist_co = np.zeros((4, 1))
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, img_pts, cam_mat, dist_co, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return None
    rmat, _ = cv2.Rodrigues(rvec)
    sy   = math.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
    if not (sy < 1e-6):
        pitch = math.degrees(math.atan2( rmat[2,1], rmat[2,2]))
        yaw   = math.degrees(math.atan2(-rmat[2,0], sy))
        roll  = math.degrees(math.atan2( rmat[1,0], rmat[0,0]))
    else:
        pitch = math.degrees(math.atan2(-rmat[1,2], rmat[1,1]))
        yaw   = math.degrees(math.atan2(-rmat[2,0], sy))
        roll  = 0.0
    return pitch, yaw, roll

def classify_head(pitch, yaw):
    abs_pitch, abs_yaw = abs(pitch), abs(yaw)
    if abs_pitch >= PITCH_DOWN_ALERT:  return ('down', 'alert')
    if abs_pitch >= PITCH_DOWN_WARN:   return ('down', 'warn')
    if abs_yaw   >= YAW_ALERT:         return ('side', 'alert')
    if abs_yaw   >= YAW_WARN:          return ('side', 'warn')
    return ('ok', None)

def get_stage(elapsed): 
    return 3 if elapsed >= STAGE3_SEC else 2 if elapsed >= STAGE2_SEC else 1


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION CLASS
# ══════════════════════════════════════════════════════════════════════════════
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class DriverAttentionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Driver Attention System")
        
        # ── State Variables ───────────────────────────────────────────────────
        self.ear_buffer         = deque(maxlen=EAR_SMOOTHING_WINDOW)
        self.blink_timestamps   = deque()
        self.last_eye_open      = True
        self.blink_frame_gap    = 0
        self.eyes_closed_since  = None
        self.no_face_counter    = 0
        self.alarm_on           = False
        self.current_alarm      = None
        self.drowsy_start_time  = None
        self.last_voice_time    = 0.0
        self.voice_msg_index    = 0
        self.ear_threshold      = DEFAULT_EAR_THRESHOLD
        self.threshold_locked   = False
        self.calib_ears         = []
        self.calib_done         = False
        self.recalib_buffer     = deque(maxlen=RECALIB_BUFFER_SIZE)
        self.last_recalib_time  = 0.0
        self.last_head_warn_time= 0.0
        self.HEAD_WARN_COOLDOWN = 4.0
        self.paused             = False
        self.obstructed         = False
        self._obstruct_count    = 0

        # ── MediaPipe Init ────────────────────────────────────────────────────
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh    = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.cap = cv2.VideoCapture(0)

        # ── UI Layout ─────────────────────────────────────────────────────────
        self.video_label = ctk.CTkLabel(self.root, text="")
        self.video_label.pack(side="left", padx=20, pady=20, expand=True, fill="both")

        self.control_frame = ctk.CTkFrame(self.root, width=250)
        self.control_frame.pack(side="right", padx=20, pady=20, fill="y")

        ctk.CTkLabel(self.control_frame, text="Controls", font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(20, 30))

        self.pause_btn = ctk.CTkButton(self.control_frame, text="Pause / Resume", command=self.toggle_pause)
        self.pause_btn.pack(pady=10)

        self.restart_btn = ctk.CTkButton(self.control_frame, text="Restart System", command=self.restart_system, fg_color="#b30000", hover_color="#800000")
        self.restart_btn.pack(pady=10)
        
        # Keyboard bindings
        self.root.bind('<p>', lambda e: self.toggle_pause())
        self.root.bind('<r>', lambda e: self.restart_system())
        self.root.bind('<q>', lambda e: self.on_closing())

        # Start loop
        self.update_video()

    # ── Logic Helpers ─────────────────────────────────────────────────────────
    def smoothed_ear(self, new_val):
        self.ear_buffer.append(new_val)
        return sum(self.ear_buffer) / len(self.ear_buffer)

    def auto_calibrate(self, ear_val):
        if not self.calib_done:
            if ear_val > 0.15:
                self.calib_ears.append(ear_val)
            if len(self.calib_ears) >= AUTO_CALIB_FRAMES:
                p85 = float(np.percentile(self.calib_ears, AUTO_CALIB_PERCENTILE))
                self.ear_threshold = max(EAR_MIN, min(p85 * CALIB_RATIO, EAR_THRESH_HARD_CAP))
                self.threshold_locked = True
                self.calib_done = True
                self.last_recalib_time = time.time()
            return self.calib_done

        if ear_val > self.ear_threshold * 1.10:
            self.recalib_buffer.append(ear_val)

        now = time.time()
        if (now - self.last_recalib_time >= RECALIB_WINDOW_SEC and len(self.recalib_buffer) >= RECALIB_BUFFER_SIZE // 2):
            p85_new = float(np.percentile(self.recalib_buffer, AUTO_CALIB_PERCENTILE))
            new_thresh = max(EAR_MIN, min(p85_new * CALIB_RATIO, EAR_THRESH_HARD_CAP))
            self.ear_threshold = RECALIB_ALPHA * new_thresh + (1.0 - RECALIB_ALPHA) * self.ear_threshold
            self.last_recalib_time = now
        return True

    def update_blink_rate(self, eye_open: bool) -> float:
        self.blink_frame_gap = max(0, self.blink_frame_gap - 1)
        if not self.last_eye_open and eye_open and self.blink_frame_gap == 0:
            self.blink_timestamps.append(time.time())
            self.blink_frame_gap = BLINK_COOLDOWN_FRAMES
        self.last_eye_open = eye_open
        now = time.time()
        while self.blink_timestamps and now - self.blink_timestamps[0] > BLINK_RATE_WINDOW_SEC:
            self.blink_timestamps.popleft()
        ew = min(now - (self.blink_timestamps[0] if self.blink_timestamps else now), BLINK_RATE_WINDOW_SEC)
        return 0.0 if ew < 5 else len(self.blink_timestamps) / (ew / 60.0)

    def check_obstruction(self, frame) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_val = float(np.mean(gray))
        variance = float(np.var(gray))
        blocked = (mean_val < FRAME_BRIGHTNESS_MIN) or (variance < FRAME_VARIANCE_MIN)
        self._obstruct_count = (self._obstruct_count + 1) if blocked else 0
        return self._obstruct_count >= OBSTRUCT_FRAMES

    def switch_alarm(self, stage):
        target = {1: alarm_stage1, 2: alarm_stage2, 3: alarm_stage3}[stage]
        if self.current_alarm is not target:
            if self.current_alarm: self.current_alarm.stop()
            target.play(loops=-1)
            self.current_alarm = target
            self.alarm_on = True

    def maybe_speak_alert(self, elapsed):
        stage = get_stage(elapsed)
        interval = {1: STAGE1_INTERVAL, 2: STAGE2_INTERVAL, 3: STAGE3_INTERVAL}[stage]
        now = time.time()
        if now - self.last_voice_time < interval: return
        msgs = {1: STAGE1_MSGS, 2: STAGE2_MSGS, 3: STAGE3_MSGS}[stage]
        speak_alert(msgs[self.voice_msg_index % len(msgs)], force=(stage == 3))
        self.last_voice_time = now
        self.voice_msg_index += 1

    def maybe_speak_head(self, direction):
        now = time.time()
        if now - self.last_head_warn_time < self.HEAD_WARN_COOLDOWN: return
        msg = HEAD_DOWN_MSGS[0] if direction == 'down' else HEAD_SIDE_MSGS[0]
        speak_alert(msg)
        self.last_head_warn_time = now

    def reset_drowsy_state(self):
        self.eyes_closed_since = None
        self.drowsy_start_time = None
        self.last_voice_time = 0.0
        self.voice_msg_index = 0
        if self.current_alarm:
            self.current_alarm.stop()
            self.current_alarm = None
        self.alarm_on = False

    # ── UI Actions ────────────────────────────────────────────────────────────
    def toggle_pause(self):
        self.paused = not self.paused
        if self.paused:
            self.reset_drowsy_state()
            self.pause_btn.configure(text="System Paused", fg_color="#e68a00")
        else:
            self.pause_btn.configure(text="Pause / Resume", fg_color=["#3a7ebf", "#1f538d"])

    def restart_system(self):
        self.paused = False
        self.pause_btn.configure(text="Pause / Resume", fg_color=["#3a7ebf", "#1f538d"])
        self.reset_drowsy_state()
        self.blink_timestamps.clear()
        self.ear_buffer.clear()
        self.recalib_buffer.clear()
        self.ear_threshold = DEFAULT_EAR_THRESHOLD
        self.calib_done = False
        self.calib_ears.clear()

    # ── Drawing Helpers ───────────────────────────────────────────────────────
    def draw_calib_status(self, frame, fh):
        if self.calib_done:
            label, col = f"Thresh:{self.ear_threshold:.3f}(adaptive)", (160, 160, 0)
            cv2.putText(frame, label, (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        else:
            pct = int(len(self.calib_ears) / AUTO_CALIB_FRAMES * 100)
            cv2.putText(frame, f"Calibrating...{pct}%", (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 200), 1)

    def draw_eye_overlay(self, frame, pts, ear, thresh):
        arr = np.array(pts, dtype=np.int32)
        color = (0, 255, 0) if ear >= thresh else (0, 0, 255)
        ov = frame.copy()
        cv2.fillPoly(ov, [arr], color)
        cv2.addWeighted(ov, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [arr], True, color, 1)
        for p in pts:
            cv2.circle(frame, p, 3, color, -1)
            cv2.circle(frame, p, 4, (255,255,255), 1)
        p1,p2,p3,p4,p5,p6 = pts
        cv2.line(frame,p2,p6,(255,255,0),1)
        cv2.line(frame,p3,p5,(255,255,0),1)
        cv2.line(frame,p1,p4,(0,165,255),1)

    def draw_ear_bar(self, frame, ear, thresh, x=20, y=120, w=160, h=14):
        fill = int(min(ear / EAR_MAX, 1.0) * w)
        col = (0,200,80) if ear >= thresh else (0,200,200) if ear >= thresh*0.75 else (0,60,220)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (50,50,50), -1)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (120,120,120), 1)
        cv2.rectangle(frame, (x,y), (x+fill,y+h), col, -1)
        tx = x + int((thresh / EAR_MAX) * w)
        cv2.line(frame, (tx,y-2), (tx,y+h+2), (255,255,255), 2)
        cv2.putText(frame,"EAR",(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.4,(200,200,200),1)

    def draw_status_badge(self, frame, drowsy, ear):
        bg,text,tc = ((0,0,180),"DROWSY",(0,0,255)) if drowsy else ((0,100,0),"AWAKE",(0,255,80))
        cv2.rectangle(frame,(10,10),(160,48),bg,-1)
        cv2.rectangle(frame,(10,10),(160,48),tc,1)
        cv2.putText(frame,text,(20,38),cv2.FONT_HERSHEY_SIMPLEX,0.9,tc,2)
        cv2.putText(frame,f"EAR:{ear:.2f}",(170,35),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    def draw_blink_rate(self, frame, bpm, fh):
        col = (0,200,80) if 10<=bpm<=30 else (0,165,255) if bpm<10 else (0,60,220)
        cv2.putText(frame,f"Blinks/min:{bpm:.0f}",(20,fh-110),cv2.FONT_HERSHEY_SIMPLEX,0.5,col,1)

    def draw_head_pose_indicator(self, frame, pitch, yaw, direction, severity):
        fh, fw = frame.shape[:2]
        col = (0,60,220) if severity == 'alert' else (0,165,255)
        cv2.putText(frame, f"Head: pitch={pitch:+.0f} yaw={yaw:+.0f}", (20, fh-130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        if direction != 'ok':
            warn_text = "LIFT YOUR HEAD!" if direction == 'down' else "FACE FORWARD!"
            cv2.putText(frame, warn_text, (fw//2-160, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)

    def draw_obstruction_overlay(self, frame):
        fh, fw = frame.shape[:2]
        cv2.rectangle(frame,(0,0),(fw,fh),(0,165,255),8)
        cv2.putText(frame,"CAMERA OBSTRUCTED",(fw//2-200,fh//2-15), cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,165,255),3)

    def draw_paused_overlay(self, frame):
        fh, fw = frame.shape[:2]
        ov = frame.copy()
        cv2.rectangle(ov,(0,0),(fw,fh),(0,0,0),-1)
        cv2.addWeighted(ov,0.65,frame,0.35,0,frame)
        cv2.putText(frame,"SYSTEM PAUSED",(fw//2-195,fh//2-20),cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,200,255),3)

    def draw_alert_stage_ui(self, frame, elapsed, stage):
        fh, fw = frame.shape[:2]
        now = time.time()
        if stage == 1:
            cv2.rectangle(frame,(0,0),(fw,fh),(0,140,255),4)
            cv2.putText(frame,f"Not attentive: {elapsed:.1f}s",(20,fh-80), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,140,255),2)
        elif stage == 2:
            pa = 0.15 + 0.15 * abs(math.sin(now*3))
            ov = frame.copy(); cv2.rectangle(ov,(0,0),(fw,fh),(0,0,200),-1)
            cv2.addWeighted(ov,pa,frame,1-pa,0,frame)
            cv2.rectangle(frame,(0,0),(fw,fh),(0,0,255),6)
            cv2.putText(frame,f"Not attentive: {elapsed:.1f}s",(20,fh-80), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,80,255),2)
        else:
            pulse = int((now % 0.5) < 0.25)
            if pulse:
                ov = frame.copy(); cv2.rectangle(ov,(0,0),(fw,fh),(0,0,255),-1)
                cv2.addWeighted(ov,0.35,frame,0.65,0,frame)
            cv2.rectangle(frame,(0,0),(fw,fh),(0,0,255),10)
            cv2.putText(frame,f"Not attentive: {elapsed:.1f}s",(20,fh-140), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)

    def draw_stage_bar(self, frame, elapsed):
        fh, fw = frame.shape[:2]
        bx, by, bh = 20, fh-20, 8
        bw, span = fw-40, STAGE3_SEC+15
        s2x, s3x = bx+int((STAGE2_SEC/span)*bw), bx+int((STAGE3_SEC/span)*bw)
        cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(40,40,40),-1)
        cv2.rectangle(frame,(bx,by),(s2x,by+bh),(30,100,180),-1)
        cv2.rectangle(frame,(s2x,by),(s3x,by+bh),(30,30,180),-1)
        cv2.rectangle(frame,(s3x,by),(bx+bw,by+bh),(0,0,160),-1)
        cv2.rectangle(frame,(bx,by),(bx+int(min(elapsed/span,1.0)*bw),by+bh),(0,200,255),-1)
        cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(90,90,90),1)

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def update_video(self):
        ok, frame = self.cap.read()
        if ok:
            fh, fw = frame.shape[:2]

            if self.paused:
                self.draw_paused_overlay(frame)
            elif self.check_obstruction(frame):
                self.reset_drowsy_state()
                self.draw_obstruction_overlay(frame)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)

                if results.multi_face_landmarks:
                    self.no_face_counter = 0
                    if self.alarm_on and self.drowsy_start_time is not None and self.eyes_closed_since is None:
                        self.reset_drowsy_state()

                    lms = results.multi_face_landmarks[0].landmark
                    l_ear = calculate_ear(LEFT_EYE, lms)
                    r_ear = calculate_ear(RIGHT_EYE, lms)
                    raw_ear = (l_ear + r_ear) / 2.0
                    avg_ear = self.smoothed_ear(raw_ear)

                    self.auto_calibrate(avg_ear)

                    eye_open = avg_ear >= self.ear_threshold
                    blink_bpm = self.update_blink_rate(eye_open)

                    lpts = eye_points(LEFT_EYE, lms, fw, fh)
                    rpts = eye_points(RIGHT_EYE, lms, fw, fh)
                    self.draw_eye_overlay(frame, lpts, l_ear, self.ear_threshold)
                    self.draw_eye_overlay(frame, rpts, r_ear, self.ear_threshold)
                    self.draw_ear_bar(frame, avg_ear, self.ear_threshold)
                    self.draw_blink_rate(frame, blink_bpm, fh)
                    self.draw_calib_status(frame, fh)

                    pose = get_head_pose(lms, fw, fh)
                    head_dir = 'ok'
                    if pose is not None:
                        pitch, yaw, roll = pose
                        head_dir, head_sev = classify_head(pitch, yaw)

                        if head_dir != 'ok':
                            self.draw_head_pose_indicator(frame, pitch, yaw, head_dir, head_sev)
                            self.maybe_speak_head(head_dir)
                            if head_sev == 'alert':
                                if self.eyes_closed_since is None:
                                    self.eyes_closed_since = time.time()
                                eye_open = False
                            else:
                                if self.alarm_on or self.drowsy_start_time is not None:
                                    self.reset_drowsy_state()
                                self.eyes_closed_since = None
                                self.draw_status_badge(frame, False, avg_ear)

                    if not eye_open and head_dir == 'ok' or not eye_open:
                        if self.eyes_closed_since is None:
                            self.eyes_closed_since = time.time()
                        
                        closed_dur = time.time() - self.eyes_closed_since

                        if closed_dur >= DROWSY_TIME_THRESHOLD:
                            self.draw_status_badge(frame, True, avg_ear)
                            cv2.putText(frame, "DROWSINESS DETECTED!", (50, fh-160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                            
                            if self.drowsy_start_time is None:
                                self.drowsy_start_time = time.time()
                                
                            elapsed = time.time() - self.drowsy_start_time
                            stage = get_stage(elapsed)
                            self.switch_alarm(stage)
                            self.draw_alert_stage_ui(frame, elapsed, stage)
                            self.draw_stage_bar(frame, elapsed)
                            self.maybe_speak_alert(elapsed)
                        else:
                            pct = int((closed_dur / DROWSY_TIME_THRESHOLD) * 100)
                            self.draw_status_badge(frame, False, avg_ear)
                            cv2.putText(frame, f"Eyes closing... {pct}%", (20,155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 1)
                    else:
                        if self.alarm_on or self.drowsy_start_time is not None:
                            self.reset_drowsy_state()
                        self.eyes_closed_since = None
                        self.draw_status_badge(frame, False, avg_ear)

                else:
                    self.eyes_closed_since = None
                    self.no_face_counter += 1
                    if self.no_face_counter >= NO_FACE_FRAMES:
                        if self.drowsy_start_time is None: self.drowsy_start_time = time.time()
                        elapsed = time.time() - self.drowsy_start_time
                        stage = get_stage(elapsed)
                        self.switch_alarm(stage)
                        cv2.putText(frame,"NO FACE DETECTED!",(30,fh//2-20), cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,0,255),3)
                        self.draw_alert_stage_ui(frame, elapsed, stage)
                        self.draw_stage_bar(frame, elapsed)
                        self.maybe_speak_alert(elapsed)
                    else:
                        self.reset_drowsy_state()
                        cv2.putText(frame,"No face detected...",(20,40), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,165,255),2)

            # Push Final Frame to UI
            final_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(final_rgb)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(fw, fh))
            
            self.video_label.configure(image=ctk_img)
            self.video_label.image = ctk_img

        # Loop at ~60fps
        self.root.after(15, self.update_video)

    def on_closing(self):
        global _tts_running
        _tts_running = False
        self.cap.release()
        pygame.mixer.quit()
        self.root.destroy()
        sys.exit(0)

if __name__ == "__main__":
    app_window = ctk.CTk()
    app = DriverAttentionApp(app_window)
    app_window.protocol("WM_DELETE_WINDOW", app.on_closing)
    app_window.mainloop()