"""Fetch and verify the pinned UniShape sources and optional training initializer."""
import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from wstc.runtime import ROOT, read_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="also obtain the initializer")
    parser.add_argument("--local-source", type=Path, help="existing checkout of the pinned UniShape revision")
    args = parser.parse_args()
    pinned = read_json(ROOT / "config/unishape.json")
    base = "https://raw.githubusercontent.com/ZLiu21/UniShape/" + pinned["commit"]
    curl = shutil.which("curl")
    for name, expected in pinned["files"].items():
        is_checkpoint = name.endswith(".pth")
        if is_checkpoint and not args.training:
            continue
        target = ROOT / ("pretrained" if is_checkpoint else "vendor/UniShape/models") / Path(name).name
        if target.is_file() and sha256(target) == expected:
            print(f"Verified {target.relative_to(ROOT)}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temporary:
            staged = Path(temporary) / target.name
            if args.local_source is not None:
                shutil.copyfile(args.local_source / name, staged)
            elif curl:
                subprocess.run(
                    [curl, "--fail", "--location", "--silent", "--show-error", "--max-time", "120",
                     "--output", str(staged), f"{base}/{name}"],
                    check=True,
                )
            else:
                with urlopen(f"{base}/{name}", timeout=120) as response, staged.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            if staged.suffix == ".py":
                staged.write_bytes(staged.read_bytes().replace(b"\r\n", b"\n"))
            if sha256(staged) != expected:
                raise ValueError(f"SHA-256 mismatch for UniShape file {name}. Use the pinned upstream snapshot.")
            staged.replace(target)
        print(f"Verified {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
