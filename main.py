import cv2 # type: ignore
import mediapipe as mp # type: ignore
import numpy as np # type: ignore
import torch # type: ignore
import torch.nn.functional as F # type: ignore

model = torch.load("lip_language_model.pth", map_location="cpu") # type: ignore
model.eval() # type: ignore

mp_face_mesh = mp.solutions.face_mesh # type: ignore
MOUTH_LANDMARKS = list(range(61, 88))  

def extract_mouth_roi(frame, landmarks, roi_size=96): # type: ignore
    h, w = frame.shape[:2] # type: ignore
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks] # type: ignore
    xs = [p[0] for p in points]; ys = [p[1] for p in points]
    cx, cy = int(np.mean(xs)), int(np.mean(ys)) # type: ignore
    size = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 1.8)
    x1, y1 = max(0, cx - size//2), max(0, cy - size//2)
    x2, y2 = min(w, cx + size//2), min(h, cy + size//2) # type: ignore
    roi = frame[y1:y2, x1:x2] # type: ignore
    roi = cv2.resize(roi, (roi_size, roi_size)) # type: ignore
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) # type: ignore
    return gray # type: ignore

cap = cv2.VideoCapture(0) # type: ignore

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh: # type: ignore
    frame_buf = []
    clip_len = 40  
    while True:
        ret, frame = cap.read() # type: ignore
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # type: ignore
        res = face_mesh.process(rgb) # type: ignore

        if res.multi_face_landmarks: # type: ignore
            lm = res.multi_face_landmarks[0].landmark # type: ignore
            mouth = [lm[i] for i in MOUTH_LANDMARKS] # type: ignore
            roi = extract_mouth_roi(frame, mouth) # type: ignore
            frame_buf.append(roi) # type: ignore

            if len(frame_buf) > clip_len: # type: ignore
                frame_buf.pop(0)

            if len(frame_buf) == clip_len: # type: ignore
                x = np.stack(frame_buf, axis=0)[None, None, ...] / 255.0   # type: ignore
                x = torch.tensor(x, dtype=torch.float32) # type: ignore
                with torch.no_grad(): # type: ignore
                    logits = model(x) # type: ignore
                    probs = F.softmax(logits, dim=1).numpy()[0] # type: ignore
                pred_lang = np.argmax(probs) # type: ignore
                conf = probs[pred_lang] # type: ignore
                cv2.putText(frame, f"Language: {pred_lang} ({conf:.2f})", # type: ignore
                            (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2) # type: ignore

        cv2.imshow("Lip Language Detector", frame) # type: ignore
        if cv2.waitKey(1) & 0xFF == ord('q'): # type: ignore
            break

cap.release() # type: ignore
cv2.destroyAllWindows() # type: ignore
