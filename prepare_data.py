"""Download openly licensed photos from iNaturalist and split them by photographer."""
import csv, hashlib, io, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from PIL import Image
from common import FAMILIAR, UNFAMILIAR

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "animal-cnn-student-project/1.0"}
# Candidate scientific names (iNaturalist naming differs between domestic forms)
TAXA = {"buffalo": ["Bubalus bubalis"], "cat": ["Felis catus"],
        "chicken": ["Gallus gallus domesticus", "Gallus domesticus"],
        "cow": ["Bos taurus"], "dog": ["Canis familiaris", "Canis lupus familiaris"],
        "goat": ["Capra hircus"], "horse": ["Equus caballus", "Equus ferus caballus"],
        "pig": ["Sus domesticus", "Sus scrofa domesticus"], "sheep": ["Ovis aries"],
        "camel": ["Camelus dromedarius"], "donkey": ["Equus asinus", "Equus africanus asinus"]}
TARGET = {**{c: 400 for c in FAMILIAR}, **{c: 150 for c in UNFAMILIAR}}
MIN_FAMILIAR, MAX_PER_OBSERVER = 200, 5

def get(url, **params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3: raise
            time.sleep(3 * (attempt + 1))

def taxon_id(names):
    for name in names:
        for t in get(f"{API}/taxa", q=name, per_page=30).json()["results"]:
            if name.lower() in (t["name"].lower(), str(t.get("matched_term", "")).lower()):
                print(f"  {name} -> {t['name']} (id {t['id']})")
                return t["id"]
        time.sleep(1)
    raise RuntimeError(f"No iNaturalist taxon found for {names}")

def candidates(tid, want):
    per_observer, found = Counter(), []
    for page in range(1, 26):
        res = get(f"{API}/observations", taxon_id=tid, photos="true", per_page=200, page=page,
                  photo_license="cc0,cc-by,cc-by-nc").json()["results"]
        time.sleep(1)  # respect the API rate limit
        for o in res:
            user = o["user"]["id"]
            if per_observer[user] >= MAX_PER_OBSERVER or not o["photos"]:
                continue
            p = o["photos"][0]  # one photo per observation
            per_observer[user] += 1
            found.append({"observer": user, "observation": o["id"], "photo": p["id"],
                          "license": p.get("license_code"), "attribution": p.get("attribution"),
                          "url": p["url"].replace("square", "medium")})
        if len(found) >= want or len(res) < 200:
            break
    return found[:want]

def fetch(row):
    try:
        img = Image.open(io.BytesIO(get(row["url"]).content)).convert("RGB")
    except (requests.RequestException, OSError):
        return row, None
    return row, img

def dhash(img):
    px = list(img.convert("L").resize((9, 8)).getdata())
    return "".join("1" if px[r*9+c] > px[r*9+c+1] else "0" for r in range(8) for c in range(8))

def split_of(observer):
    """All photos by one photographer go to the same split (prevents leakage)."""
    h = int(hashlib.md5(str(observer).encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"

def main(root="data"):
    root, seen, rows = Path(root), set(), []
    for cls in FAMILIAR + UNFAMILIAR:
        print(cls)
        items = candidates(taxon_id(TAXA[cls]), TARGET[cls])
        kept = 0
        with ThreadPoolExecutor(8) as pool:
            for row, img in pool.map(fetch, items):
                if img is None: continue
                keys = {hashlib.md5(img.tobytes()).hexdigest(), dhash(img)}
                if keys & seen: continue
                seen |= keys
                split = split_of(row["observer"]) if cls in FAMILIAR else "unfamiliar_test"
                sub = root / ("familiar/" + split if cls in FAMILIAR else "unfamiliar") / cls
                sub.mkdir(parents=True, exist_ok=True)
                img.thumbnail((320, 320))
                path = sub / f"{row['photo']}.jpg"
                img.save(path, quality=92)
                rows.append({"class": cls, "split": split, "file": path.as_posix(), **row})
                kept += 1
        print(f"  kept {kept}")
        if cls in FAMILIAR and kept < MIN_FAMILIAR:
            raise RuntimeError(f"{cls}: only {kept} distinct images; need {MIN_FAMILIAR}")
    with open(root / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
