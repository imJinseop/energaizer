"""Run one workload and store its acquisition time in the raw sample CSV."""

from pathlib import Path
import subprocess
import sys
import tempfile
import time


def add_duration(path, seconds):
    # Preserve the sampler's numeric text and delimiter (cuBLAS uses ", ").
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "samples"
        with path.open("rb") as src, tmp.open("wb") as out:
            header = src.readline().rstrip(b"\r\n")
            sep = b", " if b", " in header else b","
            out.write(header + sep + b"measurement_duration_s\n")
            suffix = sep + f"{seconds:.6f}\n".encode()
            for line in src:
                out.write(line.rstrip(b"\r\n") + suffix)
        tmp.chmod(path.stat().st_mode)
        tmp.replace(path)


def measure(output, args):
    # PyTorch chooses its iteration count at runtime and adds it to the filename.
    def outputs():
        paths = output.parent.glob(output.name + "_iter*.csv") if output.suffix != ".csv" else [output]
        return {p: p.stat().st_mtime_ns for p in paths if p.exists()}

    previous = outputs()
    start = time.monotonic()
    status = 0
    while args:
        end = args.index("--then") if "--then" in args else len(args)
        result = subprocess.run(args[:end])
        status = status or result.returncode
        args = args[end + 1:]
    duration = time.monotonic() - start
    if not status:
        changed = [p for p, stamp in outputs().items() if previous.get(p) != stamp]
        if len(changed) != 1:
            raise RuntimeError(f"Expected one new or updated raw CSV for {output}, got {changed}")
        add_duration(changed[0], duration)
    return status


if __name__ == "__main__":
    sys.exit(measure(Path(sys.argv[1]), sys.argv[2:]))
