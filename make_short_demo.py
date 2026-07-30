from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a short demo from a longer result video.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="crosswalk_demo.mp4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.input)
    output = Path(args.output)

    if not source.exists():
        raise FileNotFoundError(source)

    # Intro, pedestrian event, and final summary.
    filter_graph = (
        "[0:v]trim=start=0:end=3,setpts=PTS-STARTPTS[v0];"
        "[0:v]trim=start=48:end=64,setpts=PTS-STARTPTS[v1];"
        "[0:v]trim=start=67:end=71,setpts=PTS-STARTPTS[v2];"
        "[v0][v1][v2]concat=n=3:v=1:a=0[outv]"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-filter_complex",
        filter_graph,
        "-map",
        "[outv]",
        "-c:v",
        "libx264",
        "-crf",
        "21",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]

    subprocess.run(command, check=True)
    print(output)


if __name__ == "__main__":
    main()
