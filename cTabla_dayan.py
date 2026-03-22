import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import math
import os

# ==========================================
# 1. SOUND MANAGER
# ==========================================
class SoundManager:
    def __init__(self, sound_dir="sounds"):
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512) # Low latency buffer
        self.sounds = {}
        self.sound_dir = sound_dir
        
        # Explicitly map our internal short names to your actual filenames
        self.file_mapping = {
            # Dayan
            "ta": "130421__mmiron__na.wav",
            "tun": "130416__mmiron__tun.wav",
            "ti": "130415__mmiron__te_middlefinger.wav",
            "re": "130427__mmiron__re.wav",
            # Bayan
            "gha": "sounds/130406__mmiron__ghe.wav",
            "ke": "sounds/130413__mmiron__ke.wav"
        }
        
        for bol_name, filename in self.file_mapping.items():
            path = os.path.join(self.sound_dir, filename)
            
            if os.path.exists(path):
                self.sounds[bol_name] = pygame.mixer.Sound(path)
                print(f"[AUDIO] Successfully linked '{bol_name}' to {filename}")
            else:
                self.sounds[bol_name] = None
                print(f"[AUDIO] Warning: {path} not found. Visual tap only.")

    def play(self, bol_name):
        # Now bol_name ("re") will perfectly match the key in our dictionary
        if bol_name in self.sounds and self.sounds[bol_name] is not None:
            self.sounds[bol_name].play() 
        else:
            print(f">>> PLAYING: {bol_name.upper()}") # Console fallback

# ==========================================
# 2. TABLA ZONE DETECTOR (Clean & Streamlined)
# ==========================================
class TablaDetector:
    def __init__(self):
        self.center = None
        self.ellipses_data = [] 

    def update_rings(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)

        kernel = np.ones((5,5), np.uint8)
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        candidate_ellipses = []
        for cnt in contours:
            if len(cnt) >= 50: 
                ellipse = cv2.fitEllipse(cnt)
                (cx, cy), (width, height), angle = ellipse
                if width > 30 and height > 30 and min(width, height) / max(width, height) > 0.4:
                    candidate_ellipses.append(ellipse)

        if not candidate_ellipses: return

        # Group and sort
        cxs = [e[0][0] for e in candidate_ellipses]
        cys = [e[0][1] for e in candidate_ellipses]
        med_cx, med_cy = np.median(cxs), np.median(cys)

        concentric = [e for e in candidate_ellipses if math.hypot(e[0][0] - med_cx, e[0][1] - med_cy) < 50]

        if len(concentric) >= 2:
            concentric = sorted(concentric, key=lambda e: max(e[1][0], e[1][1]))
            
            unique_ellipses = []
            for ell in concentric:
                if not unique_ellipses or (max(ell[1]) - max(unique_ellipses[-1][1]) > 30):
                    unique_ellipses.append(ell)

            # Smooth updating (Alpha blending) to prevent minor camera jitters
            if self.center:
                alpha = 0.3 # 30% new position, 70% old position
                self.center = (int(self.center[0] * (1-alpha) + med_cx * alpha), 
                               int(self.center[1] * (1-alpha) + med_cy * alpha))
            else:
                self.center = (int(med_cx), int(med_cy))
                
            self.ellipses_data = unique_ellipses

    def get_zone(self, x, y):
        if not self.center or len(self.ellipses_data) < 2: return "unknown"
        for i, ell in enumerate(self.ellipses_data):
            center, axes, angle = ell
            poly = cv2.ellipse2Poly((int(center[0]), int(center[1])), (int(axes[0]/2), int(axes[1]/2)), int(angle), 0, 360, 5)
            if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
                if i == 0: return "syahi"
                if i == 1: return "maidan" if len(self.ellipses_data) >= 3 else "kinar"
                if i == 2: return "kinar"
        return "outside"

    def draw(self, frame):
        if self.center:
            cv2.circle(frame, self.center, 4, (0, 255, 0), -1)
            for ell in self.ellipses_data:
                center, axes, angle = ell
                cv2.ellipse(frame, (int(center[0]), int(center[1])), (int(axes[0]/2), int(axes[1]/2)), angle, 0, 360, (0, 255, 0), 2)

# ==========================================
# 3. FINGER PHYSICS & TAP DETECTOR
# ==========================================
class FingerTracker:
    def __init__(self):
        # Finger IDs in MediaPipe
        self.fingers = {
            "index": 8,
            "middle": 12,
            "ring": 16,
            "pinky": 20
        }
        # State tracking per finger
        self.history = {name: {"pos": None, "speed": 0, "last_tap": 0, "is_tapping": False} 
                        for name in self.fingers}
        
        # --- TAP TUNING PARAMETERS ---
        self.TAP_SPEED_DROP = 0.05  # How fast speed must drop to register a strike
        self.MIN_STRIKE_SPEED = 0.08 # Must be moving this fast before stopping
        self.DEBOUNCE = 0.1 # Seconds between allowed taps per finger

    def process_fingers(self, hand_landmarks, width, height):
        taps_detected = []

        for name, lm_id in self.fingers.items():
            lm = hand_landmarks.landmark[lm_id]
            current_pos = np.array([lm.x, lm.y, lm.z]) # 3D position
            
            state = self.history[name]
            state["is_tapping"] = False # Reset visual flag

            if state["pos"] is not None:
                # Calculate 3D speed (distance between frames)
                speed = np.linalg.norm(current_pos - state["pos"])
                
                # TAP LOGIC: A tap is a sudden deceleration after a fast movement
                # If we were moving fast, and suddenly stopped, it's a strike.
                if state["speed"] > self.MIN_STRIKE_SPEED and speed < self.TAP_SPEED_DROP:
                    current_time = time.time()
                    if (current_time - state["last_tap"]) > self.DEBOUNCE:
                        # Convert normalized x,y to pixel coordinates for zone checking
                        px, py = int(lm.x * width), int(lm.y * height)
                        taps_detected.append({"finger": name, "pos": (px, py)})
                        
                        state["last_tap"] = current_time
                        state["is_tapping"] = True # For visual feedback
                
                state["speed"] = speed
            
            state["pos"] = current_pos
            
        return taps_detected

    def draw(self, frame, hand_landmarks, width, height):
        for name, lm_id in self.fingers.items():
            lm = hand_landmarks.landmark[lm_id]
            px, py = int(lm.x * width), int(lm.y * height)
            
            # Change color if currently tapping
            color = (0, 0, 255) if self.history[name]["is_tapping"] else (255, 0, 255)
            cv2.circle(frame, (px, py), 12, color, cv2.FILLED)
            cv2.putText(frame, name, (px - 20, py - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


# ==========================================
# 4. MAIN APPLICATION
# ==========================================
def main():
    audio = SoundManager("sounds")
    tabla = TablaDetector()
    tracker = FingerTracker()

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, 
                           min_detection_confidence=0.7, min_tracking_confidence=0.5)
    
    cap = cv2.VideoCapture(0)
    frame_counter = 0

    print("--- TABLA TRACKER STARTED ---")
    print("Press 'q' to quit.")

    while True:
        success, img = cap.read()
        if not success: break
        
        img = cv2.flip(img, 1)
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 1. PROCESS HANDS FIRST
        results = hands.process(img_rgb)

        # 2. OCCLUSION CHECK (The "Freeze" Logic)
        is_hand_occluding = False
        
        # Only check for occlusion if we already know where the tabla is
        if results.multi_hand_landmarks and tabla.center:
            # Calculate the boundary: The outermost ring radius + a 50 pixel safety buffer
            outer_radius = 150 # Safe default
            if tabla.ellipses_data:
                outer_radius = max(tabla.ellipses_data[-1][1]) / 2 
            boundary_radius = outer_radius + 50 

            for hand_landmarks in results.multi_hand_landmarks:
                # We check the Wrist (0), Index tip (8), and Middle tip (12)
                for lm_id in [0, 8, 12]: 
                    lm = hand_landmarks.landmark[lm_id]
                    px, py = int(lm.x * w), int(lm.y * h)
                    
                    # Distance from this hand part to the center of the tabla
                    dist = math.hypot(px - tabla.center[0], py - tabla.center[1])
                    
                    if dist < boundary_radius:
                        is_hand_occluding = True
                        break # Break inner loop
                if is_hand_occluding: break # Break outer loop

        # 3. UPDATE RINGS (Only if the hand is safely away)
        # We also draw a visual indicator so you know if it's locked or scanning
        if is_hand_occluding:
            cv2.putText(img, "RINGS LOCKED (Playing Mode)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(img, "RINGS SCANNING", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if frame_counter % 15 == 0:
                tabla.update_rings(img)
        
        frame_counter += 1

        # 4. ANALYZE TAPS AND PLAY AUDIO
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                taps = tracker.process_fingers(hand_landmarks, w, h)
                
                for tap in taps:
                    finger = tap["finger"]
                    zone = tabla.get_zone(tap["pos"][0], tap["pos"][1])
                    
                    if zone != "outside" and zone != "unknown":
                        if finger == "index" and zone == "kinar": audio.play("ta")
                        elif (finger == "index" or finger == "middle") and zone == "maidan": audio.play("tun")
                        elif finger == "middle" and zone == "syahi": audio.play("ti")
                        elif finger == "index" and zone == "syahi": audio.play("re")

                tracker.draw(img, hand_landmarks, w, h)

        # Draw Output
        tabla.draw(img)
        cv2.imshow("Virtual Tabla", img)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()