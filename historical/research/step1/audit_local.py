"""Reproduce the Step 1 local inventory without changing source images."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def main():
    project = Path(__file__).resolve().parents[2]
    root = project / "Dataset Images" / "Dataset_for_Model"
    output = Path(__file__).resolve().parent
    rows = []
    failures = []
    hashes = defaultdict(list)
    headers = defaultdict(Counter)
    other = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            other.append(relative)
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(relative)
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
            headers[path.parent.name][f"{width}x{height} {mode}"] += 1
            rows.append(dict(path=relative, folder=path.parent.name,
                             bytes=path.stat().st_size, sha256=digest,
                             width=width, height=height, mode=mode))
        except Exception as error:
            failures.append(dict(path=relative, error=str(error)))
    with (output / "image_inventory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "folder", "bytes", "sha256", "width", "height", "mode"])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(images=len(rows), unique_file_hashes=len(hashes),
                   folder_counts=dict(Counter(row["folder"] for row in rows)),
                   headers={key: dict(value) for key, value in headers.items()},
                   exact_duplicate_groups=[group for group in hashes.values() if len(group) > 1],
                   structural_verification_failures=failures, non_image_files=other,
                   limitations=["Structural verification does not validate all decoded pixels or semantic labels.",
                                "File hashes do not establish independence or rule out transformed copies.",
                                "No class annotations are inferred from filenames."])
    (output / "local_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(rows), "unique_file_hashes": len(hashes),
                      "structural_failures": len(failures), "non_image_files": len(other)}))


if __name__ == "__main__":
    main()
