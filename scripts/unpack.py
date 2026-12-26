"""Unpack results/raw_results.zip (bundled to keep the repository under 100 files)."""
import os, zipfile

res = os.path.join(os.path.dirname(__file__), "..", "results")
if not os.path.isdir(os.path.join(res, "raw")):
    zipfile.ZipFile(os.path.join(res, "raw_results.zip")).extractall(res)
    print("unpacked raw results")
