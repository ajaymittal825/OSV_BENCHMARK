"""Finding, loading and preprocessing the CEDAR and BHSig260 images.

Expected layout (one folder per writer, as in the common Kaggle copies):

    <root>/.../CEDAR/<writer>/original_<writer>_<n>.png
    <root>/.../CEDAR/<writer>/forgeries_<writer>_<n>.png
    <root>/.../BHSig260-Bengali/<writer>/B-S-<writer>-G-<nn>.tif   (and -F-)
    <root>/.../BHSig260-Hindi/<writer>/H-S-<writer>-G-<nn>.tif     (and -F-)

The writer of a BHSig260 image is taken from its folder. In BHSig260-Hindi the
genuine files in folder 123 carry the name of writer 124, so the folder is the
only reliable label (24 genuine and 30 forged signatures for every writer).
"""

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # BHSig260 TIFF tags trigger harmless warnings
import cv2  # noqa: E402
import numpy as np  # noqa: E402

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

H, W = 80, 128  # stored image size (rows, columns)


def preprocess(path, H=H, W=W):
    """Grey level, Otsu crop, invert, resize to fit 80x128 keeping the aspect ratio, centre."""
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(f"cannot read image {path}")
    im = cv2.GaussianBlur(im, (3, 3), 0)
    _, bw = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(bw)
    if len(xs) == 0:
        crop = 255 - im
    else:
        y0, y1 = np.percentile(ys, [0.5, 99.5]).astype(int)
        x0, x1 = np.percentile(xs, [0.5, 99.5]).astype(int)
        crop = (255 - im)[y0:y1 + 1, x0:x1 + 1]
        crop[crop < np.percentile(255 - im, 50) + 10] = 0
    h, w = crop.shape
    s = min(H / h, W / w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.uint8)
    oy, ox = (H - nh) // 2, (W - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = r
    return out


def find_dataset_dir(root, name):
    """Return the folder called `name` under `root` that holds numbered writer folders."""
    for dirpath, dirnames, _ in os.walk(root):
        if os.path.basename(dirpath) == name and sum(d.isdigit() for d in dirnames) >= 10:
            return dirpath
    raise FileNotFoundError(
        f"No folder named '{name}' with numbered writer sub-folders was found under {root}. "
        "See README.md for the expected layout.")


def list_items(ddir, name):
    """List (relative path, writer, genuine) for every image of a dataset, in a fixed order."""
    items = []
    for wdir in os.listdir(ddir):
        full = os.path.join(ddir, wdir)
        if not (wdir.isdigit() and os.path.isdir(full)):
            continue
        for f in os.listdir(full):
            if name == "CEDAR":
                m = re.match(r"(original|forgeries)_(\d+)_(\d+)\.png$", f)
                if m:
                    items.append((os.path.join(wdir, f), int(m.group(2)), int(m.group(1) == "original")))
            else:
                m = re.match(r"[BH]-S-(\d+)-([GF])-(\d+)\.tif$", f)
                if m:
                    items.append((os.path.join(wdir, f), int(wdir), int(m.group(2) == "G")))
    items.sort()  # sorted by path; this order fixes the reference draws, so keep it
    return items


def file_md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_dataset(root, name, cache_dir=None, workers=4, verbose=True):
    """Return X (n,80,128) uint8, writer ids w, genuine flags g and the MD5 of each image file h."""
    if cache_dir:
        cp = os.path.join(cache_dir, f"{name}.npz")
        if os.path.exists(cp):
            d = np.load(cp)
            if "h" in d:
                return d["X"], d["w"], d["g"], d["h"]
    ddir = find_dataset_dir(root, name)
    items = list_items(ddir, name)
    paths = [os.path.join(ddir, p) for p, _, _ in items]
    with ThreadPoolExecutor(workers) as ex:
        X = np.stack(list(ex.map(preprocess, paths)))
    w = np.array([i[1] for i in items])
    g = np.array([i[2] for i in items])
    h = np.array([file_md5(p) for p in paths])
    check_counts(name, w, g)
    if verbose:
        n_dup = len(h) - len(np.unique(h))
        print(f"{name}: {len(X)} images, {len(np.unique(w))} writers, "
              f"{g.sum()} genuine, {(1 - g).sum()} skilled forgeries, {n_dup} exact duplicate files  [{ddir}]")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(os.path.join(cache_dir, f"{name}.npz"), X=X, w=w, g=g, h=h)
    return X, w, g, h


EXPECTED = {"CEDAR": (55, 24, 24), "BHSig260-Bengali": (100, 24, 30), "BHSig260-Hindi": (160, 24, 30)}


def check_counts(name, w, g):
    nw, ng, nf = EXPECTED[name]
    ws = np.unique(w)
    bad = [int(x) for x in ws if (g[w == x] == 1).sum() != ng or (g[w == x] == 0).sum() != nf]
    if len(ws) != nw or bad:
        raise ValueError(f"{name}: expected {nw} writers with {ng} genuine and {nf} forged signatures each; "
                         f"found {len(ws)} writers, writers with other counts: {bad[:10]}")


def load_all(root, names, cache_dir=None, workers=4):
    return {n: dict(zip(("X", "w", "g", "h"), load_dataset(root, n, cache_dir, workers))) for n in names}


def duplicate_report(name, w, g, h, pool_size=14):
    """Exact duplicate files of one dataset and how many test genuine signatures of the
    benchmark protocol have an exact copy in the writer's reference pool."""
    import collections
    groups = collections.defaultdict(list)
    for i, x in enumerate(h):
        groups[x].append(i)
    dup = [v for v in groups.values() if len(v) > 1]
    redundant = sum(len(v) - 1 for v in dup)
    leak = 0
    for x in np.unique(w):
        gi = np.where((w == x) & (g == 1))[0]
        pool = set(h[gi[:pool_size]])
        leak += sum(h[i] in pool for i in gi[pool_size:])
    n_test = sum(len(np.where((w == x) & (g == 1))[0]) - pool_size for x in np.unique(w))
    return dict(dataset=name, images=len(h), duplicate_groups=len(dup), redundant_copies=redundant,
                redundant_pct=round(100 * redundant / len(h), 2),
                mixed_genuine_forgery_groups=sum(len(set(g[v])) > 1 for v in dup),
                cross_writer_groups=sum(len(set(w[v])) > 1 for v in dup),
                writers_affected=len({int(w[i]) for v in dup for i in v}),
                test_genuine_with_copy_in_pool=int(leak), test_genuine=int(n_test),
                leak_pct=round(100 * leak / n_test, 2))
