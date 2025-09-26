from pathlib import Path

import numpy as np
import tyro


def merge_npz_files(npz_files: list[Path], out_file: Path):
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
    np.savez_compressed(out_file, **merged)


def main(inp_dir: str, out_dir: str = "./demo_out/merged", suffix: str = ".npz"):
    inp_dir = Path(inp_dir)
    motion_name = inp_dir.name
    assert inp_dir.is_dir(), f"{inp_dir} is not a directory"
    assert inp_dir.exists(), f"{inp_dir} does not exist"

    npz_files = sorted(inp_dir.glob(f"*{suffix}"), key=lambda p: int(p.stem.split("_")[0]))
    npz_left_files = [p for p in npz_files if "left" in p.stem]
    npz_right_files = [p for p in npz_files if "right" in p.stem]
    assert [p.stem.replace("left", "") for p in npz_left_files] == [
        p.stem.replace("right", "") for p in npz_right_files
    ], "Mismatched left and right files"
    if len(npz_left_files) == 0 or len(npz_right_files) == 0:
        print("No left or right files found. Exiting.")
        return

    out_dir = Path(out_dir) / motion_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Merge all frames for left hand...")
    merge_npz_files(npz_left_files, out_dir / f"{motion_name}_left{suffix}")

    print("Merge all frames for right hand...")
    merge_npz_files(npz_right_files, out_dir / f"{motion_name}_right{suffix}")

    print(f"Merged {len(npz_left_files)} left files and {len(npz_right_files)} right files into {out_dir}")


if __name__ == "__main__":
    tyro.cli(main)
