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
            "gha": "130406__mmiron__ghe.wav",
            "ke": "130413__mmiron__ke.wav"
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
# 2. TABLA ZONE DETECTOR
# ==========================================
class TablaDetector:
    def __init__(self):
        # Store data independently for Left (Bayan) and Right (Dayan) drums
        self.drums = {"Left": {"center": None, "ellipses": []}, 
                      "Right": {"center": None, "ellipses": []}}

    def update_rings(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        candidate_ellipses = []
        for cnt in contours:
            if len(cnt) >= 50: 
                ellipse = cv2.fitEllipse(cnt)
                (cx, cy), (width, height), angle = ellipse
                if width > 30 and height > 30 and min(width, height) / max(width, height) > 0.4:
                    candidate_ellipses.append(ellipse)

        if not candidate_ellipses: return

        # CLUSTERING LOGIC: Group rings that are near each other into separate drums
        clusters = []
        for e in candidate_ellipses:
            added = False
            for cluster in clusters:
                # If this ring is within 150px of an existing drum center, it belongs to that drum
                if math.hypot(e[0][0] - cluster[0][0][0], e[0][1] - cluster[0][0][1]) < 150:
                    cluster.append(e)
                    added = True
                    break
            if not added:
                clusters.append([e])

        valid_drums = []
        for cluster in clusters:
            if len(cluster) >= 2: # A drum must have at least an inner and outer ring
                cluster = sorted(cluster, key=lambda e: max(e[1][0], e[1][1]))
                
                # Deduplicate
                unique_ellipses = []
                for ell in cluster:
                    if not unique_ellipses or (max(ell[1]) - max(unique_ellipses[-1][1]) > 30):
                        unique_ellipses.append(ell)
                
                # Center of this specific drum
                cxs = [e[0][0] for e in unique_ellipses]
                cys = [e[0][1] for e in unique_ellipses]
                valid_drums.append({"center": (int(np.median(cxs)), int(np.median(cys))), "ellipses": unique_ellipses})

        # ASSIGNMENT LOGIC: Left side of screen = Bayan, Right side = Dayan
        if len(valid_drums) == 2:
            valid_drums = sorted(valid_drums, key=lambda d: d["center"][0])
            self.drums["Left"] = valid_drums[0]  # Bayan
            self.drums["Right"] = valid_drums[1] # Dayan
        elif len(valid_drums) == 1:
            # If we only see one, assign it based on which side of the screen it's on
            drum = valid_drums[0]
            screen_midpoint = frame.shape[1] / 2
            if drum["center"][0] < screen_midpoint:
                self.drums["Left"] = drum
            else:
                self.drums["Right"] = drum

    def get_zone(self, hand_label, x, y):
        # Look up the correct drum based on which hand is tapping
        drum = self.drums[hand_label]
        if not drum["center"] or len(drum["ellipses"]) < 2: return "unknown"
        
        for i, ell in enumerate(drum["ellipses"]):
            center, axes, angle = ell
            poly = cv2.ellipse2Poly((int(center[0]), int(center[1])), (int(axes[0]/2), int(axes[1]/2)), int(angle), 0, 360, 5)
            if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
                if i == 0: return "syahi"
                if i == 1: return "maidan" if len(drum["ellipses"]) >= 3 else "kinar"
                if i == 2: return "kinar"
        return "outside"

    def draw(self, frame):
        for side, drum in self.drums.items():
            if drum["center"]:
                color = (255, 0, 0) if side == "Left" else (0, 255, 0) # Bayan is Blue, Dayan is Green
                cv2.circle(frame, drum["center"], 4, color, -1)
                for ell in drum["ellipses"]:
                    center, axes, angle = ell
                    cv2.ellipse(frame, (int(center[0]), int(center[1])), (int(axes[0]/2), int(axes[1]/2)), angle, 0, 360, color, 2)
                cv2.putText(frame, "Bayan" if side == "Left" else "Dayan", 
                            (drum["center"][0]-20, drum["center"][1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# ==========================================
# 3. FINGER TRACKER AND TAP DETECTOR
# ==========================================
class FingerTracker:
    def __init__(self):
        self.fingers = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
        # Independent histories for Left and Right hands
        self.history = {
            "Left": {name: {"pos": None, "speed": 0, "last_tap": 0, "is_tapping": False} for name in self.fingers},
            "Right": {name: {"pos": None, "speed": 0, "last_tap": 0, "is_tapping": False} for name in self.fingers}
        }
        
        self.TAP_SPEED_DROP = 0.05  
        self.MIN_STRIKE_SPEED = 0.08 
        self.DEBOUNCE = 0.15 

    def process_fingers(self, hand_landmarks, hand_label, width, height):
        taps_detected = []
        
        # Security check in case MediaPipe flips a weird label
        if hand_label not in self.history: return taps_detected 

        for name, lm_id in self.fingers.items():
            lm = hand_landmarks.landmark[lm_id]
            current_pos = np.array([lm.x, lm.y, lm.z])
            
            state = self.history[hand_label][name] # Access the specific hand's memory
            state["is_tapping"] = False 

            if state["pos"] is not None:
                speed = np.linalg.norm(current_pos - state["pos"])
                if state["speed"] > self.MIN_STRIKE_SPEED and speed < self.TAP_SPEED_DROP:
                    current_time = time.time()
                    if (current_time - state["last_tap"]) > self.DEBOUNCE:
                        px, py = int(lm.x * width), int(lm.y * height)
                        taps_detected.append({"finger": name, "pos": (px, py), "hand": hand_label})
                        state["last_tap"] = current_time
                        state["is_tapping"] = True 
                
                state["speed"] = speed
            state["pos"] = current_pos
        return taps_detected

    def draw(self, frame, hand_landmarks, hand_label, width, height):
        if hand_label not in self.history: return
        for name, lm_id in self.fingers.items():
            lm = hand_landmarks.landmark[lm_id]
            px, py = int(lm.x * width), int(lm.y * height)
            color = (0, 0, 255) if self.history[hand_label][name]["is_tapping"] else (255, 0, 255)
            cv2.circle(frame, (px, py), 12, color, cv2.FILLED)



# ==========================================
# 4. MAIN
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

    while True:
        success, img = cap.read()
        if not success: break
        
        img = cv2.flip(img, 1) # Flip 
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)

        # 1. OCCLUSION CHECK
        is_hand_occluding = False
        if results.multi_hand_landmarks:
            for side, drum in tabla.drums.items():
                if drum["center"]:
                    outer_radius = max(drum["ellipses"][-1][1]) / 2 if drum["ellipses"] else 150
                    boundary_radius = outer_radius + 50 
                    
                    for hand_landmarks in results.multi_hand_landmarks:
                        for lm_id in [0, 8, 12]: 
                            lm = hand_landmarks.landmark[lm_id]
                            px, py = int(lm.x * w), int(lm.y * h)
                            if math.hypot(px - drum["center"][0], py - drum["center"][1]) < boundary_radius:
                                is_hand_occluding = True
                                break
                        if is_hand_occluding: break
                if is_hand_occluding: break

        # 2. UPDATE RINGS
        if is_hand_occluding:
            cv2.putText(img, "RINGS LOCKED (Playing Mode)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(img, "RINGS SCANNING", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if frame_counter % 15 == 0:
                tabla.update_rings(img)
        frame_counter += 1

        # 3. ANALYZE TAPS AND PLAY AUDIO
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Extract the Hand Label from MediaPipe (Left or Right)
                hand_label = results.multi_handedness[idx].classification[0].label
                
                taps = tracker.process_fingers(hand_landmarks, hand_label, w, h)
                
                for tap in taps:
                    finger = tap["finger"]
                    # Check zone based on WHICH hand tapped
                    zone = tabla.get_zone(hand_label, tap["pos"][0], tap["pos"][1])
                    
                    if zone != "outside" and zone != "unknown":
                        if hand_label == "Right": # Dayan Playing
                            if finger == "index" and zone == "kinar": audio.play("ta")
                            elif (finger == "index" or finger == "middle") and zone == "maidan": audio.play("tun")
                            elif finger == "middle" and zone == "syahi": audio.play("ti")
                            elif finger == "index" and zone == "syahi": audio.play("re")
                            
                        elif hand_label == "Left": # Bayan Playing
                            if zone == "maidan": audio.play("gha") # Open bass sound
                            elif zone == "syahi": audio.play("ke") # Closed slap sound

                tracker.draw(img, hand_landmarks, hand_label, w, h)

        tabla.draw(img)
        cv2.imshow("Virtual Tabla", img)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()