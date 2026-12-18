from pathlib import Path
import sys
from collections import Counter

import numpy as np
from PIL import Image


def check(root):
    if not all((root / split / kind).is_dir() for split in ('train', 'val', 'test')
               for kind in ('images', 'labels')):
        print('Missing split directories. Pass the dataset root containing train, val and test.')
        return False
    ok = True
    for split, expected in [('train', 8000), ('val', 100), ('test', 100)]:
        base = root / split
        target = {'.jpg': 800, '.png': 7200} if split == 'train' else {'.jpg': 100}
        paths = [p for p in (base / 'images').rglob('*')
                 if p.is_file() and p.suffix in target]
        counts = Counter(p.suffix for p in paths)
        images = {p.relative_to(base / 'images').with_suffix(''): p for p in paths}
        duplicates = len(paths) - len(images)
        masks = {p.relative_to(base / 'labels').with_suffix(''): p
                 for p in (base / 'labels').rglob('*') if p.is_file() and p.suffix == '.png'}
        modes, ids = Counter(), set()
        unreadable = mismatched = invalid = 0
        for name, path in masks.items():
            try:
                with Image.open(path) as im:
                    modes[im.mode] += 1
                    arr = np.asarray(im)
                    if im.format != 'PNG' or arr.ndim != 2 or arr.dtype != np.uint8:
                        invalid += 1
                    else:
                        ids.update(map(int, np.unique(arr)))
                    if name in images:
                        with Image.open(images[name]) as image:
                            image.load()
                            mismatched += int(image.size != im.size)
            except (OSError, ValueError, Image.DecompressionBombError):
                unreadable += 1
        missing = len(images.keys() ^ masks.keys())
        print(split, 'images', dict(counts), 'labels', len(masks), 'expected', expected,
              'duplicates', duplicates, 'unpaired', missing, 'modes', dict(modes),
              'IDs', sorted(ids), 'invalid', invalid, 'size_mismatch', mismatched,
              'read_errors', unreadable)
        ok &= (counts == target and len(images) == expected and not duplicates
               and not (missing or invalid or mismatched or unreadable)
               and bool(ids - {255}) and ids <= {0, 1, 2, 3, 255})
    return ok


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('data/glass_connector')
    raise SystemExit(0 if check(root) else 1)
