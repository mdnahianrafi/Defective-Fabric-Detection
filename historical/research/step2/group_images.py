"""Build provisional groups and a perceptual-neighbor review queue.

Perceptual similarity only creates review candidates, never automatic merges.
Run from the project root with Python, Pillow, NumPy, and SciPy installed.
"""
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def islam_family(path):
    name = re.split(r"\.rf\.", Path(path).name.lower(), maxsplit=1)[0]
    name = re.sub(r"(?:[_\.](?:jpe?g|png|webp))+$", "", name)
    return re.sub(r"_augmented_\d+$", "", name)


def main():
    project = Path(__file__).resolve().parents[2]
    root = project / "Dataset Images" / "Dataset_for_Model"
    output = Path(__file__).resolve().parent
    inventory_path = project / "research/step1/image_inventory.csv"
    with inventory_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    cache_path = output / "image_features.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            cache[(item["path"], item["sha256"])] = item
    features = []
    with cache_path.open("a", encoding="utf-8") as stream:
        for number, row in enumerate(rows, 1):
            data = (root / row["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Image changed since Step 1: {row['path']}")
            item = cache.get((row["path"], row["sha256"]))
            if item is None:
                with Image.open(io.BytesIO(data)) as original:
                    rgb = ImageOps.exif_transpose(original).convert("RGB")
                    pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    gray = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
                    coefficients = dctn(np.asarray(gray, dtype=float), norm="ortho")[:8, :8].flatten()
                    bits = coefficients > np.median(coefficients[1:])
                    bits[0] = False
                    phash = np.packbits(bits).tobytes().hex()
                item = dict(path=row["path"], sha256=row["sha256"], pixel_sha256=pixel_hash, phash=phash)
                stream.write(json.dumps(item) + "\n")
                stream.flush()
            features.append(item)
            if number % 1000 == 0:
                print(f"Verified and decoded {number}/{len(rows)} images", flush=True)

    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    edges = []
    for evidence, keys in [
        ("exact_file", [row["sha256"] for row in rows]),
        ("exact_oriented_rgb", [item["pixel_sha256"] for item in features]),
        ("candidate_islam_filename_family", [islam_family(row["path"]) if row["folder"] == "fabric_defect" else None for row in rows]),
    ]:
        first = {}
        for index, key in enumerate(keys):
            if key is None:
                continue
            if key in first:
                prior = first[key]
                parents[find(index)] = find(prior)
                edges.append(dict(path_a=rows[prior]["path"], path_b=rows[index]["path"], evidence=evidence))
            else:
                first[key] = index
    decisions_path = output / "reviewed_links.csv"
    if decisions_path.exists():
        path_index = {row["path"]: index for index, row in enumerate(rows)}
        with decisions_path.open(newline="", encoding="utf-8") as stream:
            for decision in csv.DictReader(stream):
                if decision["decision"] != "same_scene":
                    continue
                left = path_index[decision["path_a"]]
                right = path_index[decision["path_b"]]
                parents[find(left)] = find(right)
                edges.append(dict(path_a=decision["path_a"], path_b=decision["path_b"],
                                  evidence="assistant_visual_same_scene_requires_human_confirmation"))
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    ids = {}
    for indices in groups.values():
        member_paths = sorted(rows[index]["path"] for index in indices)
        group_id = "provisional_" + hashlib.sha256("\n".join(member_paths).encode()).hexdigest()[:16]
        for index in indices:
            ids[index] = group_id
    manifest = []
    for index, row in enumerate(rows):
        manifest.append(dict(path=row["path"], folder=row["folder"], sha256=row["sha256"],
                             pixel_sha256=features[index]["pixel_sha256"], group_id=ids[index],
                             group_size=len(groups[find(index)]),
                             grouping_status="provisional_requires_scene_review"))
    write_csv(output / "provisional_groups.csv", manifest, list(manifest[0]))
    write_csv(output / "group_evidence.csv", edges, ["path_a", "path_b", "evidence"])

    representatives = [min(indices) for indices in groups.values()]
    hashes = np.array([list(bytes.fromhex(features[index]["phash"])) for index in representatives], dtype=np.uint8)
    bitcounts = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)
    neighbors = set()
    for local_index, index in enumerate(representatives):
        distances = bitcounts[np.bitwise_xor(hashes, hashes[local_index])].sum(axis=1)
        distances[local_index] = 999
        ranked = np.argsort(distances, kind="stable")[:3]
        for match in ranked:
            if distances[match] <= 12:
                pair = tuple(sorted((local_index, int(match))))
                neighbors.add((int(distances[match]), *pair))
    candidates = []
    for distance, left, right in sorted(neighbors):
        a, b = representatives[left], representatives[right]
        candidates.append(dict(candidate_id=f"pair_{len(candidates)+1:05d}",
                               path_a=rows[a]["path"], path_b=rows[b]["path"],
                               group_a=ids[a], group_b=ids[b], phash_distance=distance,
                               review_decision="", reviewer="", notes=""))
    write_csv(output / "near_duplicate_review.csv", candidates,
              ["candidate_id", "path_a", "path_b", "group_a", "group_b", "phash_distance", "review_decision", "reviewer", "notes"])
    summary = dict(images=len(rows), provisional_groups=len(groups),
                   folder_group_counts={folder:len({ids[i] for i,row in enumerate(rows) if row["folder"] == folder}) for folder in sorted({row["folder"] for row in rows})},
                   group_size_distribution=dict(Counter(len(indices) for indices in groups.values())),
                   evidence_edge_counts=dict(Counter(edge["evidence"] for edge in edges)),
                   decoded_rgb_unique=len({item["pixel_sha256"] for item in features}),
                   cross_folder_exact_pixel_groups=[sorted({rows[i]["folder"] for i in indices}) for indices in groups.values() if len({rows[i]["folder"] for i in indices}) > 1],
                   neighbor_candidate_pairs=len(candidates), inventory_sha256=hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
                   limitations=["Filename families are provisional and do not establish garment identity.",
                                "At most three nearest neighbors per representative with 64-bit DCT hash distance <=12 are queued; this is not exhaustive.",
                                "Rotations, crops, changed views, and separate exposures may evade this search.",
                                "Similar fabric patterns may be unrelated; perceptual matches are not automatically merged.",
                                "No class labels, independent garment counts, or split readiness are established."])
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
