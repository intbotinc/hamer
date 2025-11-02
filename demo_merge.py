from pathlib import Path

import cv2
import mediapy as media
import numpy as np
import tyro


def merge_npz_files(npz_files: list[Path], out_file: Path):
    if len(npz_files) == 0:
        print(f"No npz files found to merge in {out_file}")
        return
    merged = {}
    for npz_file in npz_files:
        data = dict(np.load(npz_file, allow_pickle=True))
        for key, value in data.items():
            if key not in merged:
                merged[key] = []
            merged[key].append(value)
    for key in merged:
        merged[key] = np.concatenate(merged[key], axis=0)
        print(f"  Merged {key}: {merged[key].shape}")
    frames = [int(p.stem.split("_")[0]) for p in npz_files]
    merged["frames"] = np.array(frames, dtype=np.int32)
    np.savez_compressed(out_file, **merged)
    return frames


def merge_imgs_to_video(img_files: list[Path], out_file: Path, fps: int):
    if len(img_files) == 0:
        print(f"No image files found to merge in {out_file}")
        return
    imgs = [cv2.imread(str(p))[:, :, ::-1] for p in img_files]
    media.write_video(str(out_file), imgs, fps=fps)


def main(inp_dir: str, fps: int = 15, out_dir: str = "./demo_out/merged"):
    inp_dir = Path(inp_dir)
    motion_name = inp_dir.name
    assert inp_dir.is_dir(), f"{inp_dir} is not a directory"
    assert inp_dir.exists(), f"{inp_dir} does not exist"

    ### Merge npz files
    npz_files = sorted(inp_dir.glob("*.npz"), key=lambda p: int(p.stem.split("_")[0]))
    npz_left_files = [p for p in npz_files if "left" in p.stem]
    npz_right_files = [p for p in npz_files if "right" in p.stem]

    out_dir = Path(out_dir) / motion_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Merge all frames for left hand...")
    left_frames = merge_npz_files(npz_left_files, out_dir / f"{motion_name}_left.npz")
    print("Merge all frames for right hand...")
    right_frames = merge_npz_files(npz_right_files, out_dir / f"{motion_name}_right.npz")
    print(f"Merged {len(npz_left_files)} left files and {len(npz_right_files)} right files into {out_dir}")

    if left_frames != right_frames:
        print(
            f"Unmatched indices:\n  left-right = {list(set(left_frames) - set(right_frames))}\n  right-left = {list(set(right_frames) - set(left_frames))}"
        )

    ### Merge images to video
    img_files = sorted(inp_dir.glob("*all*.jpg"), key=lambda p: int(p.stem.split("_")[0]))
    print("Merge all frames to video...")
    merge_imgs_to_video(img_files, out_dir / f"{motion_name}.mp4", fps)
    print(f"Merged {len(img_files)} images into video {out_dir / f'{motion_name}.mp4'}")


if __name__ == "__main__":
    tyro.cli(main)
