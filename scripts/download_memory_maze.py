"""Download Memory Maze 9x9 archives from the authors' Google Drive folder and unzip them.

  pip install gdown
  python scripts/download_memory_maze.py --parts eval --out $DATA/raw        # 3.24 GB, 1k trajectories
  python scripts/download_memory_maze.py --parts train0 train1 --out $DATA/raw  # ~9.4 GB each, ~2.9k each

Folder: https://drive.google.com/drive/folders/1-tMdUzshBEEIo5EjBnECn7IFK1lJLFsQ (linked from the Memory Maze
README). Each train part holds 1/10 of the 29k training trajectories.
"""
import argparse
import subprocess
import zipfile
from pathlib import Path

FILES = {
    "eval": "18YPeLnu_TkVx7r4mZjeQ9gSMPEI-jtiP",
    "train0": "1EdWafDjZG3VUo7CXTERx7fTx4IqWWNvC",
    "train1": "1Kyn8seqBiU8drJ8uyS2RSgeefLatUCzi",
    "train2": "1FaxOJJu6hbPjkab5dtCu-QWxMVDEcj5T",
    "train3": "1S6G-knZUG2V0Jhobseb_2-_V5n2jhVMS",
    "train4": "1br0-EZfh4aTY5E66_m-PXR9i0v1IA1-8",
    "train5": "17ZGVQ8fGVv9FlEQiLy-j_M9r4NlABY3i",
    "train6": "10vPLCDjv4AC35TkdwAkgUrrAvAhIQJ9v",
    "train7": "1vebIvddC4UG78YSpbGTJlr-Hl1ScZeGV",
    "train8": "1KmVoAofGWnwBJ0EqClYqWNBzENMA8riE",
    "train9": "1N4eiw0DV-HrxWSkhRDmBV6skGTiOUz5B",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["eval"], choices=list(FILES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        z = out / f"{part}.zip"
        if not (out / part / ".done").exists():
            if not z.exists():
                subprocess.run(["gdown", FILES[part], "-O", str(z)], check=True)
            with zipfile.ZipFile(z) as f:
                f.extractall(out / part)
            (out / part / ".done").touch()
            if not a.keep_zip:
                z.unlink()
        print(f"{part}: {len(list((out / part).rglob('*.npz')))} trajectories in {out / part}")


if __name__ == "__main__":
    main()
