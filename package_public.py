"""Create the GitHub upload archive from an explicit public-file list."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parents[1] / "deliverables" / "shanghai-index-direction-prediction-github.zip"
FILES = [
    ".gitignore", "README.md", "requirements.txt", "predict_direction.py",
    "package_public.py", "docs/method.md",
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as archive:
    for relative in FILES:
        archive.write(ROOT / relative, f"shanghai-index-direction-prediction/{relative}")
print(OUTPUT)

