"""Downloads the water network of Baden-Württemberg (ATKIS Basis-DLM).

Only the stream lines and water areas are read from the statewide zip, via
HTTP range requests (~0.2 of 0.8 GB), and stored as one GeoPackage with the
layers "streams" and "water_areas". Used by derive_hydrology.py.

Usage:
    python -m biotope_detection.data_setup.download_water
"""

import argparse
import io
import pathlib
import shutil
import tempfile
import urllib.request
import zipfile

import geopandas as gpd

from biotope_detection import paths

BDLM_URL = "https://opengeodata.lgl-bw.de/data/bdlm/bdlm_bw_shp.zip"
LAYERS = {"gew01_l": "streams", "gew01_f": "water_areas"}


class HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url):
        """Reads the file size.

        Args:
            url: File URL; the server must support range requests.
        """
        self.url, self.pos = url, 0
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD")
        ) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        """Returns True: the file is readable."""
        return True

    def seekable(self):
        """Returns True: the file is seekable."""
        return True

    def tell(self):
        """Returns the current position."""
        return self.pos

    def seek(self, offset, whence=0):
        """Moves the current position.

        Args:
            offset: Offset in bytes.
            whence: 0 = from start, 1 = from current, 2 = from end.

        Returns:
            New position.
        """
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[
            whence
        ]
        return self.pos

    def readinto(self, buf):
        """Reads bytes into a buffer with one range request.

        Args:
            buf: Writable buffer.

        Returns:
            Number of bytes read.
        """
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req) as r:
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    """Downloads the water layers into a GeoPackage."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", default=str(paths.DATA_DIR / "Gewaesser" / "gewaesser.gpkg")
    )
    args = p.parse_args()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        with zipfile.ZipFile(
            io.BufferedReader(HttpFile(BDLM_URL), buffer_size=8 << 20)
        ) as z:
            for info in z.infolist():
                name = info.filename.rsplit("/", 1)[-1]
                if name.split(".")[0] in LAYERS or name in (
                    "Aktualitaet.txt",
                    "Meta-BasisDLM.txt",
                ):
                    print(
                        f"fetching {name} ({info.compress_size / 1e6:.0f} MB)"
                    )
                    info.filename = name
                    z.extract(info, tmp)
        part = (
            pathlib.Path(tmp) / out.name
        )  # inside the temp folder, so a crash leaves no half file behind
        for src, layer in LAYERS.items():
            g = gpd.read_file(
                pathlib.Path(tmp) / f"{src}.shp",
                columns=["OBJART_TXT", "HYD", "NAM"],
            )
            g = g.rename(
                columns={"OBJART_TXT": "objart", "HYD": "hyd", "NAM": "name"}
            )
            g.to_file(part, driver="GPKG", layer=layer)
            print(f"{layer}: {len(g)} features")
        shutil.move(part, out)
        print(
            (pathlib.Path(tmp) / "Aktualitaet.txt")
            .read_text()
            .strip()
            .replace("\n", " "),
            f"-> saved {out}",
        )


if __name__ == "__main__":
    main()
