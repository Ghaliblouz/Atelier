"""
Persistent image URL/path cache.

Strategy (in priority order):
  1. Memory cache  — instant, populated at startup from disk
  2. Disk cache    — survives app restarts (models/image_cache.json)
  3. Local dataset — data/images/{id}.jpg from the Kaggle download
                     Real product photos, exact match by product ID.
  4. Unsplash pool — curated fashion photo IDs per category/colour.
                     Fallback when local image not found.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_PROJECT_ROOT    = Path(__file__).resolve().parents[2]
_IMAGES_DIR      = _PROJECT_ROOT / "data" / "images"
_UPSCALED_DIR    = _PROJECT_ROOT / "data" / "images_upscaled"
_CACHE_FILE      = _PROJECT_ROOT / "models" / "image_cache.json"

# Kaggle cache locations (small + full dataset)
_KAGGLE_SMALL  = Path.home() / ".cache/kagglehub/datasets/paramaggarwal/fashion-product-images-small/versions/1/images"
_KAGGLE_FULL   = Path.home() / ".cache/kagglehub/datasets/paramaggarwal/fashion-product-images-dataset/versions/1/images"

# ---------------------------------------------------------------------------
# Product-ID index  (name → id, built once from styles.csv)
# ---------------------------------------------------------------------------

_name_to_id: dict[str, str] = {}
_id_index_built = False
_index_lock = threading.Lock()


def _build_name_index() -> None:
    global _id_index_built
    with _index_lock:
        if _id_index_built:
            return
        csv_path = _PROJECT_ROOT / "data" / "styles.csv"
        if not csv_path.exists():
            csv_path = _PROJECT_ROOT / "styles.csv"
        if csv_path.exists():
            import pandas as pd
            try:
                df = pd.read_csv(csv_path, usecols=["id", "productDisplayName"],
                                 on_bad_lines="skip")
                for _, row in df.iterrows():
                    _name_to_id[str(row["productDisplayName"])] = str(int(row["id"]))
            except Exception:
                pass
        _id_index_built = True


# ---------------------------------------------------------------------------
# AI super-resolution (lazy singleton — loaded once on first use)
# ---------------------------------------------------------------------------

_sr_model = None
_sr_lock = threading.Lock()


def _get_sr_model():
    global _sr_model
    if _sr_model is None:
        with _sr_lock:
            if _sr_model is None:
                try:
                    from super_image import A2nModel
                    import torch
                    m = A2nModel.from_pretrained("eugenesiow/a2n", scale=4)
                    m.eval()
                    _sr_model = m
                except Exception:
                    _sr_model = None  # fallback to LANCZOS if unavailable
    return _sr_model


def _upscale(src: Path) -> Path:
    """
    Upscale a small product image (60×80) to 240×320 using AI super-resolution.
    Falls back to LANCZOS if super-image is unavailable.
    Cached to data/images_upscaled/ so each image is processed only once.
    """
    dest = _UPSCALED_DIR / src.stem / ".png"
    dest = _UPSCALED_DIR / f"{src.stem}.png"
    if dest.exists():
        return dest
    _UPSCALED_DIR.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    img = Image.open(src)

    if img.width >= 200:
        # Already full-res, just copy
        dest = _UPSCALED_DIR / src.name
        img.save(dest, quality=92)
        return dest

    model = _get_sr_model()
    if model is not None:
        try:
            from super_image import ImageLoader
            import torch
            inputs = ImageLoader.load_image(img)
            with torch.no_grad():
                preds = model(inputs)
            ImageLoader.save_image(preds, str(dest))
            return dest
        except Exception:
            pass

    # LANCZOS fallback
    img = img.resize((img.width * 5, img.height * 5), Image.LANCZOS)
    from PIL import ImageFilter
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=2))
    dest = _UPSCALED_DIR / src.name
    img.save(dest, quality=92)
    return dest


def _local_image_path(product_name: str) -> Path | None:
    """
    Return a usable local .jpg path for a product, or None if not found.
    Checks full-res dataset first, then upscales the small dataset image.
    """
    if not _id_index_built:
        _build_name_index()

    pid = _name_to_id.get(product_name)
    if not pid:
        return None

    # Full-res dataset (no upscaling needed)
    for img_dir in (_IMAGES_DIR, _KAGGLE_FULL):
        p = img_dir / f"{pid}.jpg"
        if p.exists():
            return p

    # Small dataset — upscale on demand
    for img_dir in (_KAGGLE_SMALL,):
        p = img_dir / f"{pid}.jpg"
        if p.exists():
            return _upscale(p)

    return None


# ---------------------------------------------------------------------------
# Unsplash fallback pools
# ---------------------------------------------------------------------------

_TOPS_MEN = [
    "photo-1521572163474-6864f9cf17ab", "photo-1503341504253-dff4815485f1",
    "photo-1581655353564-df123a1eb820", "photo-1586363104862-3a5e2ab60d99",
    "photo-1529374255404-311a2a4f1fd9", "photo-1562157873-818bc0726f68",
    "photo-1571945153237-4929e783af4a", "photo-1556821840-3a63f15732ce",
    "photo-1585487000160-6ebcfceb0d03", "photo-1523381210434-271e8be1f52b",
    "photo-1519058082700-08a0b56da9b4", "photo-1602810316693-3667c854239a",
]
_TOPS_MEN_BLUE = [
    "photo-1617137968427-85924c800a22", "photo-1594938298603-c8148c4b5f8a",
    "photo-1596755389378-c31d21fd1273", "photo-1608234808654-2a8875faa7fd",
    "photo-1591047139829-d91aecb6caea", "photo-1516826957135-700dedea698c",
    "photo-1598033129183-c4f50c736f10",
]
_TOPS_MEN_BLACK = [
    "photo-1516257984-b1b4d707412e", "photo-1583743814966-8936f5b7be1a",
    "photo-1618354691373-d851c5c3a990", "photo-1503342217505-b0a15ec3261c",
    "photo-1594938374182-a57f50f32a5b", "photo-1571341607531-cb0034394bcd",
]
_TOPS_WOMEN = [
    "photo-1515886657613-9f3515b0c78f", "photo-1445205170230-053b83016050",
    "photo-1434389677669-e08b4cac3105", "photo-1469334031218-e382a71b716b",
    "photo-1485968579580-b6d095142e6e", "photo-1496747611176-843222e1e57c",
    "photo-1552902865-b72c031ac5ea", "photo-1548142813-c348350df52b",
    "photo-1554412933-514a83d2f3c8", "photo-1539109136881-3be0616acf4b",
    "photo-1581044777550-4cfa60707c03", "photo-1490481651871-ab68de25d43d",
]
_BOTTOMS_MEN = [
    "photo-1542272604-787c3835535d", "photo-1604176354204-9268737828e4",
    "photo-1624378439575-d8705ad7ae80", "photo-1473966968600-fa801b869a1a",
    "photo-1541099649105-f69ad21f3246", "photo-1584370848010-d7fe6bc767ec",
    "photo-1605518216938-7c31b7b14ad0", "photo-1617196034183-421b4040ed20",
    "photo-1591195853828-11db59a44f43",
]
_BOTTOMS_WOMEN = [
    "photo-1595950653106-6c9ebd614d3a", "photo-1548126032-079a0fb0099d",
    "photo-1560243563-062bfc001d68", "photo-1583496661160-fb5974574850",
    "photo-1582418702059-97ebafb35d09", "photo-1515347619252-60a4bf4fff4f",
    "photo-1509631179647-0177331693ae", "photo-1504198453319-5ce911bafcde",
]
_SHOES_MEN_CASUAL = [
    "photo-1542291026-7eec264c27ff", "photo-1549298916-b41d501d3772",
    "photo-1491553895911-0055eca6402d", "photo-1560769629-975ec94e6a86",
    "photo-1600185365483-26d7a4cc7519", "photo-1608231387042-66d1773d3028",
    "photo-1515955656352-a1fa3ffcd111", "photo-1606107557195-0e29a4b5b4aa",
    "photo-1595341888016-a392ef81b7de", "photo-1551107696-a4b0c5a0d9a2",
]
_SHOES_MEN_FORMAL = [
    "photo-1614252235316-8c857d38b5f4", "photo-1631984564919-1f6c8b2bcff8",
    "photo-1512341689857-198e7e2f3ca8", "photo-1543163521-1bf539c55dd2",
    "photo-1588117305388-c2631a279f82",
]
_SHOES_WOMEN_CASUAL = [
    "photo-1584735175315-9d5df23be35e", "photo-1542219550-37153d387c27",
    "photo-1560769629-975ec94e6a86", "photo-1600185365483-26d7a4cc7519",
    "photo-1549298916-b41d501d3772", "photo-1606107557195-0e29a4b5b4aa",
    "photo-1551107696-a4b0c5a0d9a2",
]
_SHOES_WOMEN_FORMAL = [
    "photo-1516478177764-9fe5bd7e9717", "photo-1515347619252-60a4bf4fff4f",
    "photo-1602452920335-6a132309c7c8", "photo-1543163521-1bf539c55dd2",
    "photo-1614252235316-8c857d38b5f4",
]
_ACCESSORIES = [
    "photo-1523779917675-b6ed3a42a561", "photo-1548036328-c9fa89d128fa",
    "photo-1611085583191-a3b181a88401", "photo-1608042314453-ae338d9c6738",
    "photo-1553062407-98eeb64c6a62", "photo-1564485377539-4af72d5a0b94",
    "photo-1590874103328-eac38a683ce7", "photo-1584917865442-de89df76afd3",
    "photo-1622560480605-d83c853bc5c3", "photo-1601924994987-69e26d50dc26",
]
_OUTERWEAR_MEN = [
    "photo-1544022613-e87ca75a784a", "photo-1551698618-1dfe5d97d256",
    "photo-1539533113208-f6df8cc8b543", "photo-1548883354-94bcfe321cbb",
    "photo-1591047139829-d91aecb6caea", "photo-1520367445093-50dc08a59d9d",
    "photo-1611312449408-fcece27cdbb7",
]
_OUTERWEAR_WOMEN = [
    "photo-1515886657613-9f3515b0c78f", "photo-1578932750294-f5075e85f44a",
    "photo-1608234808654-2a8875faa7fd", "photo-1544022613-e87ca75a784a",
    "photo-1551698618-1dfe5d97d256",
]
_DEFAULT = [
    "photo-1483985988355-763728e1935b", "photo-1490481651871-ab68de25d43d",
    "photo-1515886657613-9f3515b0c78f", "photo-1469334031218-e382a71b716b",
]

_POOL_MAP: dict[str, list[str]] = {
    "Top_Men": _TOPS_MEN, "Top_Men_Blue": _TOPS_MEN_BLUE,
    "Top_Men_Navy Blue": _TOPS_MEN_BLUE, "Top_Men_Black": _TOPS_MEN_BLACK,
    "Top_Women": _TOPS_WOMEN,
    "Bottom_Men": _BOTTOMS_MEN, "Bottom_Women": _BOTTOMS_WOMEN,
    "Shoe_Men": _SHOES_MEN_CASUAL, "Shoe_Men_Formal": _SHOES_MEN_FORMAL,
    "Shoe_Women": _SHOES_WOMEN_CASUAL, "Shoe_Women_Formal": _SHOES_WOMEN_FORMAL,
    "Accessory": _ACCESSORIES,
    "Outerwear_Men": _OUTERWEAR_MEN, "Outerwear_Women": _OUTERWEAR_WOMEN,
}


def _unsplash_url(photo_id: str) -> str:
    return f"https://images.unsplash.com/{photo_id}?w=500&q=80"


def _get_pool(product_type: str, color: str, gender: str) -> list[str]:
    return (
        _POOL_MAP.get(f"{product_type}_{gender}_{color}")
        or _POOL_MAP.get(f"{product_type}_{gender}")
        or _POOL_MAP.get(f"{product_type}_{color}")
        or _POOL_MAP.get(product_type)
        or _DEFAULT
    )


# ---------------------------------------------------------------------------
# Disk cache helpers
# ---------------------------------------------------------------------------

_lock = threading.Lock()


def _load_disk_cache() -> dict[str, str]:
    if _CACHE_FILE.exists():
        try:
            with open(_CACHE_FILE) as f:
                data = json.load(f)
            return {k: v for k, v in data.items() if v}
        except Exception:
            pass
    return {}


def _save_disk_cache(cache: dict) -> None:
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_FILE, "w") as f:
        json.dump({k: v for k, v in cache.items() if v}, f)


_mem_cache: dict[str, str] = _load_disk_cache()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_image(
    product_name: str,
    product_type: str = "",
    color: str = "",
    gender: str = "",
) -> str | None:
    """
    Return a local file path or Unsplash URL for `product_name`.

    Priority: memory cache → local dataset image → Unsplash pool fallback.
    """
    if product_name in _mem_cache:
        cached = _mem_cache[product_name]
        # Validate local paths still exist (dataset may have moved)
        if cached.startswith("/"):
            if Path(cached).exists():
                return cached
            # Path stale — fall through to re-resolve
            del _mem_cache[product_name]
        else:
            return cached

    # Try local dataset image (upscaled if small)
    local = _local_image_path(product_name)
    if local:
        url = str(local)
    else:
        # Unsplash fallback
        pool = _get_pool(product_type, color, gender)
        idx = abs(hash(product_name)) % len(pool)
        url = _unsplash_url(pool[idx])

    with _lock:
        _mem_cache[product_name] = url
        try:
            _save_disk_cache(_mem_cache)
        except Exception:
            pass

    return url


def is_cached(name: str) -> bool:
    return name in _mem_cache


def prefetch_images(
    items: list[dict] | list[str],
) -> None:
    """
    Pre-populate the cache for a batch of items.

    For Unsplash fallback items sharing a pool, assigns distinct pool slots
    so no two items in the same batch show the same photo.
    """
    if not items:
        return

    def _entry(item) -> tuple[str, str, str, str]:
        if isinstance(item, dict):
            return (
                item.get("name", ""),
                item.get("product_type", ""),
                item.get("color", ""),
                item.get("gender", ""),
            )
        return (str(item), "", "", "")

    entries = [_entry(i) for i in items]
    to_fetch = [(n, pt, c, g) for n, pt, c, g in entries
                if n and n not in _mem_cache]
    if not to_fetch:
        return

    if not _id_index_built:
        _build_name_index()

    pool_used: dict[int, set[int]] = defaultdict(set)
    assignments: dict[str, str] = {}

    for name, pt, color, gender in to_fetch:
        # Prefer local dataset image
        local = _local_image_path(name)
        if local:
            assignments[name] = str(local)
            continue

        # Unsplash with batch-unique slot assignment
        pool = _get_pool(pt, color, gender)
        pid = id(pool)
        base = abs(hash(name)) % len(pool)
        idx = base
        for offset in range(len(pool)):
            candidate = (base + offset) % len(pool)
            if candidate not in pool_used[pid]:
                idx = candidate
                break
        pool_used[pid].add(idx)
        assignments[name] = _unsplash_url(pool[idx])

    with _lock:
        _mem_cache.update(assignments)
        try:
            _save_disk_cache(_mem_cache)
        except Exception:
            pass
