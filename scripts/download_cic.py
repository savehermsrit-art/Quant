"""Download the corrected research release with verified byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj, disk_usage
from urllib.request import Request, urlopen

RAW = Path(__file__).resolve().parents[1] / "data/raw"

URL = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip"
SIZE = 343549013
BLOCK = 8 * 1024**2


def download(reserve_gib=50):
    RAW.mkdir(parents=True, exist_ok=True)
    destination = RAW / "CICIDS2017_improved.zip"
    if destination.is_file():
        if destination.stat().st_size != SIZE:
            raise ValueError("Existing archive has an unexpected size. Preserve it elsewhere and retry.")
        return destination
    if reserve_gib < 0:
        raise ValueError("The disk reserve must be nonnegative.")
    if disk_usage(RAW).free - 2 * SIZE < reserve_gib * 1024**3:
        raise OSError(f"Downloading this archive would exceed the {reserve_gib:g} GiB disk reserve.")
    staging = RAW / ".cic-download"
    staging.mkdir(exist_ok=True)

    def receive(start):
        end = min(start + BLOCK, SIZE) - 1
        part = staging / str(start)
        if part.is_file() and part.stat().st_size == end - start + 1:
            return part
        partial = part.with_suffix(".part")
        request = Request(URL, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=45) as response, partial.open("wb") as output:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                        raise OSError("Dataset server returned an unexpected byte range.")
                    copyfileobj(response, output, length=256 * 1024)
                if partial.stat().st_size != end - start + 1:
                    raise OSError("Downloaded range is incomplete.")
                partial.replace(part)
                return part
            except OSError:
                partial.unlink(missing_ok=True)
                if attempt == 3:
                    raise

    with ThreadPoolExecutor(max_workers=6) as executor:
        parts = []
        for part in executor.map(receive, range(0, SIZE, BLOCK)):
            parts.append(part)
            print(f"Received {len(parts)}/{(SIZE + BLOCK - 1) // BLOCK} ranges", flush=True)
    assembled = staging / "complete.zip"
    with assembled.open("wb") as file:
        for part in parts:
            with part.open("rb") as incoming:
                copyfileobj(incoming, file, length=1024 * 1024)
    if assembled.stat().st_size != SIZE:
        raise OSError("Assembled archive is incomplete.")
    if not destination.exists():
        assembled.replace(destination)
    else:
        assembled.unlink()
    for part in parts:
        part.unlink()
    if not any(staging.iterdir()):
        staging.rmdir()
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-gib", type=float, default=50)
    print(download(parser.parse_args().reserve_gib))

