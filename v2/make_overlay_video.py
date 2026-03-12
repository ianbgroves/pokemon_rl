"""
Render an overlay video of all training episodes on the Pokemon Red world map.
Crops to the active area for speed. Reads gzip CSVs from train_and_visualize.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import mediapy as media


def get_sprite_by_coords(img, x, y):
    sy = 34 + 17 * y
    sx = 9 + 17 * x
    alpha_v = np.array([255, 127, 39, 255], dtype=np.uint8)
    sprite = img[sy : sy + 16, sx : sx + 16]
    return np.where(
        (sprite == alpha_v).all(axis=2).reshape(16, 16, 1),
        np.array([[[0, 0, 0, 0]]]),
        sprite,
    ).astype(np.uint8)


MAP_OFFSETS = {
    0: np.array([0, 0]), 1: np.array([-10, 72]), 2: np.array([-10, 180]),
    12: np.array([0, 36]), 13: np.array([0, 144]), 14: np.array([30, 172]),
    15: np.array([80, 190]), 33: np.array([-50, 64]), 37: np.array([-9, 2]),
    38: np.array([-9, -7]), 39: np.array([21, 2]), 40: np.array([21, -6]),
    41: np.array([30, 47]), 42: np.array([30, 55]), 43: np.array([30, 72]),
    44: np.array([30, 64]), 47: np.array([21, 136]), 49: np.array([21, 108]),
    50: np.array([21, 108]), 51: np.array([-35, 137]), 52: np.array([-10, 189]),
    53: np.array([-10, 198]), 54: np.array([-21, 169]), 55: np.array([-19, 177]),
    56: np.array([-30, 163]), 57: np.array([-19, 177]), 58: np.array([-25, 154]),
    59: np.array([83, 227]), 60: np.array([123, 227]), 61: np.array([152, 227]),
    68: np.array([65, 190]),
}
GLOBAL_OFFSET = np.array([1056 - 16 * 12, 331])
FULL_MAP_H = 4000


def game_to_pixel(x, y, map_idx):
    """Convert game coords to pixel coords on the full 4000x4000 map."""
    offset = MAP_OFFSETS.get(map_idx, np.array([0, 0]))
    if offset is None:
        offset = np.array([0, 0])
        x, y = 0, 0
    coord = GLOBAL_OFFSET + 16 * (offset + np.array([x, y]))
    coord[1] = FULL_MAP_H - coord[1]
    return coord


if __name__ == "__main__":

    coord_dir = Path("runs/coord_data")
    vis_dir = Path("../visualization")
    output_file = "pokemon_training_overlay.mp4"
    step_subsample = 16

    if not coord_dir.exists() or not list(coord_dir.glob("*.csv.gz")):
        print(f"ERROR: No coordinate data in {coord_dir}. Run train_and_visualize.py first!")
        sys.exit(1)

    # Load coordinate data
    print("Loading coordinate data...")
    csv_files = sorted(coord_dir.glob("*.csv.gz"))
    print(f"  Found {len(csv_files)} episode files")
    dfs = [pd.read_csv(f, compression="gzip")[["x", "y", "map"]] for f in csv_files]
    min_len = min(len(df) for df in dfs)
    coords = np.array(
        [df.iloc[:min_len].to_numpy().astype(np.uint8) for df in dfs]
    ).transpose(1, 0, 2)  # (steps, episodes, 3)
    coords = coords[::step_subsample]
    n_steps, n_eps, _ = coords.shape
    print(f"  {n_eps} episodes, {n_steps} frames (after {step_subsample}x subsample)")

    # Compute bounding box in pixel space
    print("Computing crop region...")
    pxs = np.array([
        game_to_pixel(int(coords[s, e, 0]), -int(coords[s, e, 1]), int(coords[s, e, 2]))
        for s in range(n_steps) for e in range(n_eps)
    ])
    margin = 120
    x0 = max(0, int(pxs[:, 0].min()) - margin)
    x1 = min(4000, int(pxs[:, 0].max()) + margin + 16)
    y0 = max(0, int(pxs[:, 1].min()) - margin)
    y1 = min(4000, int(pxs[:, 1].max()) + margin + 16)
    cw, ch = x1 - x0, y1 - y0
    print(f"  Crop: ({x0},{y0}) -> ({x1},{y1})  =  {cw}x{ch} pixels")

    # Load and crop map
    map_path = vis_dir / "poke_map" / "pokemap_full_calibrated_CROPPED_1.png"
    chars_path = vis_dir / "poke_map" / "characters.png"
    if not chars_path.exists():
        chars_path = vis_dir / "sprites" / "characters.png"

    print("Loading map...")
    full_map = np.array(Image.open(map_path).convert("RGB"))
    bg = full_map[y0:y1, x0:x1].copy()
    del full_map
    print(f"  Cropped bg: {bg.shape}")

    chars_img = np.array(Image.open(chars_path).convert("RGBA"))
    walks = [get_sprite_by_coords(chars_img, x, 0) for x in [1, 4, 6, 8]]

    # Render
    print(f"\nRendering {n_steps} frames to {output_file}...")
    ok = 0
    err = 0
    with media.VideoWriter(output_file, (ch, cw), codec="h264", input_format="rgb", fps=30) as wr:
        state = [{"dir": 0, "map": 40} for _ in range(n_eps)]
        pbar = tqdm(range(n_steps), desc="Rendering")
        for idx in pbar:
            frame = bg.copy()
            step = coords[idx]
            prev = coords[idx - 1] if idx > 0 else np.tile([5, 3, 40], (n_eps, 1))
            for r in range(n_eps):
                cx, cy, cm = int(step[r, 0]), int(step[r, 1]), int(step[r, 2])
                px_, py_ = int(prev[r, 0]), int(prev[r, 1])
                dx, dy = cx - px_, cy - py_
                if abs(dx) + abs(dy) > 1:
                    state[r]["map"] = cm
                # direction
                ddx = min(max(dx, -1), 1)
                ddy = -min(max(dy, -1), 1)
                if step[r, 2] == prev[r, 2]:
                    if ddx > 0: state[r]["dir"] = 3
                    elif ddx < 0: state[r]["dir"] = 2
                    elif ddy > 0: state[r]["dir"] = 1
                    elif ddy < 0: state[r]["dir"] = 0

                pc = game_to_pixel(cx, -cy, state[r]["map"])
                # offset into crop
                px_c = pc[0] - x0
                py_c = pc[1] - y0
                if py_c < 0 or px_c < 0 or py_c + 16 > ch or px_c + 16 > cw:
                    err += 1
                    continue
                sprite = walks[state[r]["dir"]]
                mask = sprite[:, :, 3] != 0
                frame[py_c:py_c+16, px_c:px_c+16][mask] = sprite[mask, :3]
                ok += 1
            wr.add_image(frame)
            pbar.set_description(f"ok:{ok} err:{err}")

    print(f"\nDone! {ok} sprites rendered, {err} errors")
    print(f"Video: {Path(output_file).resolve()}")
