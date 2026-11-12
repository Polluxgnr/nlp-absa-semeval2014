"""Download the original SemEval-2014 Task 4 XML files into data/raw.

The files are mirrored on the Hugging Face Hub (alexcadillon/SemEval2014Task4),
which hosts the unmodified XML released by the task organisers
(https://alt.qcri.org/semeval2014/task4/).

Run:  python data/scripts/download.py
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/alexcadillon/SemEval2014Task4/resolve/main/"
FILES = {
    "Laptop_Train_v2.xml": "SemEval'14-ABSA-TrainData_v2 & AnnotationGuidelines/Laptop_Train_v2.xml",
    "Restaurants_Train_v2.xml": "SemEval'14-ABSA-TrainData_v2 & AnnotationGuidelines/Restaurants_Train_v2.xml",
    "Laptops_Test_Gold.xml": "ABSA_Gold_TestData/Laptops_Test_Gold.xml",
    "Restaurants_Test_Gold.xml": "ABSA_Gold_TestData/Restaurants_Test_Gold.xml",
}


def download(out_dir: Path = Path("data/raw")) -> None:
    """Fetch every file that is not already present."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        target = out_dir / name
        if target.exists():
            print(f"skip {name} (exists)")
            continue
        url = BASE + urllib.parse.quote(remote)
        with urllib.request.urlopen(url, timeout=60) as r:
            target.write_bytes(r.read())
        print(f"downloaded {name}")


if __name__ == "__main__":
    download()
