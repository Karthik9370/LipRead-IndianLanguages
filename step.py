#None
#xs, ys = zip(*pts)
#cx, cy = int(np.mean(xs)), int(np.mean(ys))
#bw = max(xs) - min(xs) + 1
#bh = max(#ys) - min(#ys) + 1
#size = int(max(bw, bh) * scale)
#x1 = max(0, cx - size // 2)
#y1 = max(0, cy - size // 2)
#x2 = min(w, x1 + size)
#y2 = min(h, y1 + size)
#roi = frame_bgr[y1:y2, x1:x2]
#if roi.size == 0:
#"return" 
#None
#roi = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)
#gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
#"return" 
#gray

#def process_video(video_path, out_path, clip_len=40, roi_size=96, fps_target=25):
#cap = cv2.VideoCapture(video_path)
#if not cap.isOpened():
#"return" #False, #"cannot_open"

# compute frame step to resample to fps_target (best-effort)
#in_fps = cap.get(cv2.CAP_PROP_FPS) or fps_target
step = max(1, int(round(in_fps / fps_target)))