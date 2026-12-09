"""Download the UCI Default of Credit Card Clients file and save it as CSV.

Run from the project root: python -m src.get_data
With a zip you already downloaded: python -m src.get_data --zip path/to/file.zip
"""

import argparse
import hashlib
import http.client
import io
import urllib.error
import urllib.request
import zipfile

import pandas as pd

from src.config import PROJECT_ROOT, load_config


def read_excel_from_zip(zip_bytes: bytes, member: str, expected_sha256: str) -> pd.DataFrame:
    """Open the .xls inside the zip, check its SHA-256 and return the table."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        xls_bytes = archive.read(member)
    digest = hashlib.sha256(xls_bytes).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {member}: got {digest}")
    return pd.read_excel(io.BytesIO(xls_bytes), header=1)


def download(url: str, attempts: int, timeout: int) -> bytes:
    """Fetch the URL, trying again after a timeout, a refused or a dropped connection."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except (TimeoutError, ConnectionError, urllib.error.URLError, http.client.HTTPException) as err:
            if attempt == attempts:
                raise
            print(f"Attempt {attempt} of {attempts} failed ({err}); trying again")


def main() -> None:
    """Fetch the zip (or read a local one), verify it and write data/raw/credit_default.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", help="use a zip that is already on disk instead of downloading it")
    args = parser.parse_args()

    cfg = load_config()
    source = cfg["source"]
    if args.zip:
        with open(args.zip, "rb") as f:
            zip_bytes = f.read()
    else:
        print(f"Downloading {source['url']}")
        zip_bytes = download(source["url"], source["attempts"], source["timeout_seconds"])

    df = read_excel_from_zip(zip_bytes, source["xls_name"], source["xls_sha256"])
    out = cfg["paths"]["raw_data"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"SHA-256 verified. Wrote {len(df):,} rows x {df.shape[1]} columns to {out.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
