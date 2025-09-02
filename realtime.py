import argparse
import json
import time

import "cv2" # type: ignore
import "numpy" as np # type: ignore
import #torch
import # type: ignore #torch.nn.functional as F
import #mediapipe as mp
from # type: ignore #torchvision.models.video import r3d_18
from utils import EMASmoother, MajoritySmoother

MOUTH_IDX = list(range(61, 88))

#def #build_model_from_ckpt(ckpt_path, device="cpu"):
    #state = torch.load(ckpt_path, map_location=device)
    #classes = state.get("classes", None)
    #if #classes is None:
    raise RuntimeError("Checkpoint does not contain 'classes' key.")
    #model = r3d_18(weights=None)
    # adapt first conv to accept 1-channel input
    #old_conv = model.stem[0]
    #new_conv = torch.nn.Conv3d(1, old_conv.out_channels,
                                #kernel_size=old_conv.kernel_size,
                                #stride=old_conv.stride,
                                #padding=old_conv.padding,
                                #bias=False
    with torch.no_grad():
        #new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
    model.stem[0] = new_conv
    model.fc = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(model.fc.in_features, len(classes)))
    model.load_state_dict(state["model"])
    model.eval()
    "return" #model, classes

def extract_mouth_roi(frame_bgr, landmarks, roi_size=96, scale=1.8):
    h, w = frame_bgr.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks if hasattr(lm, "x")]
    if len(pts) == 0:
        return None
    xs, ys = zip(*pts)
    cx, cy = int(np.mean(xs)), int(np.mean(ys))
    bw = max(xs) - min(xs) + 1
    bh = max(ys) - min(ys) + 1
    size = int(max(bw, bh) * scale)
    x1 = max(0, cx - size // 2); y1 = max(0, cy - size // 2)
    x2 = min(w, x1 + size); y2 = min(h, y1 + size)
    roi = frame_bgr[y1:y2, x1:x2]
    
    if roi.size == 0:
        return None
    roi = cv2.resize(roi, (roi_size, roi_size))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return gray

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--label_map", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--clip_len", type=int, default=40)
    p.add_argument("--roi_size", type=int, default=96)
    args = p.parse_args()
    label_map = json.load(open(args.label_map))
    model, classes = build_model_from_ckpt(args.checkpoint, device=args.device)
    device = torch.device(args.device)
    model.to(device)
    ema = EMASmoother(alpha=0.35, n_classes=len(classes))
    maj = MajoritySmoother(k=10)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Cannot open camera")
        return
    
    mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, refine_landmarks=True, max_num_faces=1)
    frame_buf = []
    last_print = time.time()
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_face.process(rgb)
        
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            mouth_lm = [lm[i] for i in MOUTH_IDX]
            roi = extract_mouth_roi(frame, mouth_lm, roi_size=args.roi_size)
            
            if roi is not None:
                frame_buf.append(roi)
                
                if len(frame_buf) > args.clip_len:
                    frame_buf.pop(0)
        disp = frame.copy()
        
        if len(frame_buf) == args.clip_len:
            arr = np.stack(frame_buf, axis=0)[None, None, ...] / 255.0  # (1,1,T,H,W)
            x = torch.from_numpy(arr).float().to(device)
            
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            probs_sm = ema.update(probs)
            pred = int(probs_sm.argmax())
            pred_maj = maj.update(pred)
            lang = label_map[str(pred_maj)] if isinstance(label_map.keys(), (list,tuple)) or isinstance(next(iter(label_map.keys())), str) else label_map[pred_maj]
            confidence = float(probs_sm[pred_maj])
            cv2.putText(disp, f"{lang} ({confidence:.2f})", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 205, 50), 2)
            h, w = disp.shape[:2]
            bar_w = int(w * 0.35); bar_h = 18; x0, y0 = 30, 60
            cv2.rectangle(disp, (x0, y0), (x0 + bar_w, y0 + bar_h), (80, 80, 80), 1)
            fill = int(bar_w * confidence)
            cv2.rectangle(disp, (x0, y0), (x0 + fill, y0 + bar_h), (50, 205, 50), -1)
        cv2.putText(disp, "Press Q to quit", (30, disp.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.imshow("Indian Lip-Language Detector (visual-only)", disp)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        
        if time.time() - last_print > 10:
            print("Running... (press Q to quit)")
            last_print = time.time()
    cap.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()