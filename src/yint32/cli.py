"""P. C. O'Brien's Y-int32 packet CLI."""
import argparse
from pathlib import Path
import numpy as np
from .archive import KINDS, Archive, save


def main(argv=None):
    p = argparse.ArgumentParser(description="Lossless Y32P packets. Raw data are signed little-endian INT64.")
    cmds = p.add_subparsers(dest="command", required=True)
    for name in ("pack", "unpack", "count", "mask", "info"):
        cmd = cmds.add_parser(name)
        cmd.add_argument("source", type=Path)
        if name in ("count", "mask"):
            cmd.add_argument("threshold", type=int, help="positive magnitude in code units")
        if name in ("pack", "unpack", "mask"):
            cmd.add_argument("destination", type=Path)
        if name == "pack":
            cmd.add_argument("--kind", choices=KINDS, default="groups", help="groups covers every INT64 code")
            cmd.add_argument("--level", type=int, default=3)
    o = p.parse_args(argv)
    if o.command == "pack":
        if o.source.stat().st_size % 8:
            p.error("truncated int64 input")
        print(save(o.destination, np.fromfile(o.source, dtype="<i8"), o.kind, level=o.level))
    else:
        with Archive(o.source) as a:
            if o.command == "info":
                print(a.kind, a.samples, a.size)
            elif o.command == "count":
                print(a.count(o.threshold))
            else:
                data = (
                    a.array().to_int64().astype("<i8", copy=False).tobytes()
                    if o.command == "unpack"
                    else a.bitmap(o.threshold)
                )
                with o.destination.open("xb") as f:
                    f.write(data)


if __name__ == "__main__":
    main()
