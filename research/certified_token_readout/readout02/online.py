"""Use the identical six-arm randomization and windows from the 01 stream."""

from geometry import build

from stream import run

if __name__ == "__main__":
    run(
        lambda w: {
            arm: build("tiny", arm, w)
            for arm in ("dense", "bounded", "adaptive", "previous", "anchor", "both")
        }
    )
