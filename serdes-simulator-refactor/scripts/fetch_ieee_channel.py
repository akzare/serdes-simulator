"""Download the IEEE 802.3ck example channels into data/ieee_3ck/.

    python scripts/fetch_ieee_channel.py

The files are public tools posted by the IEEE P802.3ck task force (mellitz_3ck_04_1119_CACR).
They are not redistributed in this repository. Read the terms on the IEEE 802.3 site before
reusing the data, and cite the source (Mellitz et al., IEEE 802.3ck task force, 2019) in any
write-up. Verify that the URL is still current; it was taken from the original notebooks.
"""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.ieee802.org/3/ck/public/tools/cucable/mellitz_3ck_04_1119_CACR.zip"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "ieee_3ck"
WANTED = "Tp0_Tp5_28p5db_FQSFP_thru.s4p"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / WANTED
    if target.exists():
        print(f"already present: {target}")
        return 0
    archive = DEST / "mellitz_3ck_04_1119_CACR.zip"
    print(f"downloading {URL}")
    try:
        urllib.request.urlretrieve(URL, archive)
    except OSError as exc:
        print(f"download failed ({exc}). Download the zip manually, extract {WANTED} to {DEST}, or set SERDES_IEEE_S4P.")
        return 1
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.endswith(WANTED)]
        if not members:
            print(f"{WANTED} not found in the archive")
            return 1
        target.write_bytes(zf.read(members[0]))
    archive.unlink()
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
