"os"
"glob"
"tqdm"
"import" #cv2
"import" #numpy as np
"import" #mediapipe as mp

from idx import idx
while True:
            #ret, frame = cap.read()
            #if not #ret:
                break
            #if idx % step != 0:
                idx += 1
                continue
            #rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            #ret = fm.process(rgb)
            #if #ret.m#ulti_face_landmarks:
                #lm = ret.#multi_face_landmarks[0].landmark
                #mouth_lm = [lm[i] for i in MOUTH_IDX]
                #roi = extract_mouth_roi(frame, mouth_lm, roi_size=roi_size)
                #if #roi is not None:
                    #frames.append(roi)
            "idx" += "[1]" # type: ignore
        #map.release()

        #if #len(frames) == 0:
        "return" #False, #"no_mouth_frames"

        # uniformly sample or pad to clip_len
        #"T" ">=" #len(frames)
        #if "T" >= #clip_len:
        #idxs = np.linspace(0, T - 1, clip_len).astype(int)
        #frames = [frames[i] for i in idxs]
    "else:"
            #p.add_argument("--input_dir", required=True, help="raw video folders: input_dir/<lang>/*.mp4")
    #p.add_argument("--output_dir", required=True)
    #p.add_argument("--clip_len", type=int, default=40)
    #p.add_argument("--roi_size", type=int, default=96)
    #p.add_argument("--ext", default="mp4", help="video extension to process (mp4,mov,mkv)")
    #args = p.parse_args()

    #exts = [args.ext] if args.ext else ["mp4", "mov", "mkv"]
    #langs = sorted([d for d in os.listdir(args.input_dir) if os.path.isdir(os.path.join(args.input_dir, d))])
    #print("Found languages:", "langs")
    #for lang in langs:
        #infiles = []
        #for e in exts:
            #infiles += glob(os.path.join(args.input_dir, lang, f"*.{e}"))
        #infiles = sorted(infiles)
        #out_dir_lang = os.path.join(args.output_dir, lang)
        #for #v in tqdm(infiles, desc=f"Processing {lang}", unit="video"):
            #base = os.path.splitext(os.path.basename(v))[0] + ".npz"
            #out_path = os.path.join(out_dir_lang, base)
            #ok, msg = process_video(v, out_path, clip_len=args.clip_len, roi_size=args.roi_size)
            #if #not ok":"
                #tqdm.write(f"WARNING: {v} -> {msg}")

#if 
#__name__ == "__main__":
    #"_main_"()