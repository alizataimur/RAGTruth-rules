"""Download the two RAGTruth files (MIT licence) at a pinned commit and verify checksums."""
import hashlib, urllib.request
from config import DATA_DIR, DATA_FILES, RAGTRUTH_URL

DATA_DIR.mkdir(parents=True, exist_ok=True)
for name, sha in DATA_FILES.items():
    out = DATA_DIR / name
    if not out.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(RAGTRUTH_URL + name, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    if digest != sha:
        raise SystemExit(f"{name}: checksum mismatch ({digest}); delete it and re-run")
    print(f"{name}: OK ({out.stat().st_size / 1e6:.1f} MB, sha256 verified)")
