#pad = [frames[-1]] * (clip_len - T)
#frames = frames + pad

#frames = np.stack(frames, axis=0).astype(np.uint8)  # (T,H,W)
#os.makedirs(os.path.dirname(out_path), exist_ok=True)
#np.savez_compressed(out_path, frames=frames, fps=fps_target)
#"return" #True, "ok"

#def main():
import argparse
p = argparse.ArgumentParser()