"""High-confidence and outlier visual evidence for classified foreground animals."""
from collections import defaultdict
from pathlib import Path
import hashlib
import io
import json
import sqlite3
import numpy as np
import torch
from PIL import Image, ImageDraw
from src.global_attribution import batch_cams

VERSION = 'fg-classified-outlier-v2-full-probs'
EXT = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}


def images_in(root):
    root = Path(root)
    return sorted(
        p for p in root.rglob('*')
        if p.is_file() and p.suffix.lower() in EXT
        and not any(part.startswith('.') or part == '__MACOSX' for part in p.relative_to(root).parts)
    )


def animal_inventory(classified_root):
    """Read already classified / foreground animal images from assets/animal/fg_classified/<animal_class>/..."""
    classified_root = Path(classified_root)
    rows = []
    for animal_dir in sorted(p for p in classified_root.iterdir() if p.is_dir() and not p.name.startswith('.') and p.name != '__MACOSX') if classified_root.is_dir() else []:
        for p in images_in(animal_dir):
            rows.append({
                'path': str(p.resolve()),
                'kind': 'animal',
                'label': animal_dir.name,
                'name': p.relative_to(classified_root).as_posix(),
            })
    return rows


def pokemon_inventory(bank, root):
    seen = set()
    rows = []
    for r in bank.index.to_dict('records'):
        p = (Path(root) / str(r['image_path'])).resolve()
        if not p.is_file() or p in seen:
            continue
        seen.add(p)
        rows.append({'path': str(p), 'kind': 'pokemon', 'label': str(r['label']), 'name': p.name})
    return rows


def open_input(row):
    """Open image as white-composited RGB. Transparent areas become white."""
    with Image.open(row['path']) as src:
        src.load()
        rgba = src.convert('RGBA')
    white = Image.new('RGBA', rgba.size, 'white')
    return Image.alpha_composite(white, rgba).convert('RGB')


def file_key(row):
    p = Path(row['path'])
    s = p.stat()
    fields = [VERSION, row['kind'], row['label'], str(p), s.st_size, s.st_mtime_ns]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def model_key(model, processor):
    payload = [VERSION, model.name_or_path, model.config.to_dict(), processor.to_dict(), torch.__version__]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]


class Cache:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS predictions (key TEXT PRIMARY KEY, label TEXT, confidence REAL, probs BLOB NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS cams (key TEXT PRIMARY KEY, data BLOB)')
        self.db.commit()

    def close(self):
        self.db.close()

    def predictions(self):
        return {k: (label, c, np.frombuffer(probs, dtype='<f4').copy())
                for k, label, c, probs in self.db.execute('SELECT key,label,confidence,probs FROM predictions')}

    def put_predictions(self, rows):
        self.db.executemany('INSERT OR REPLACE INTO predictions VALUES (?,?,?,?)', rows)
        self.db.commit()

    def get_cam(self, key):
        hit = self.db.execute('SELECT data FROM cams WHERE key=?', (key,)).fetchone()
        if hit is None:
            return None
        with np.load(io.BytesIO(hit[0]), allow_pickle=False) as z:
            return z['maps'].copy()

    def put_cam(self, key, maps):
        b = io.BytesIO()
        np.savez_compressed(b, maps=np.asarray(maps, dtype=np.float32))
        self.db.execute('INSERT OR REPLACE INTO cams VALUES (?,?)', (key, b.getvalue()))
        self.db.commit()


def keyed(rows):
    out = []
    for r in rows:
        try:
            out.append(dict(r, key=file_key(r)))
        except OSError:
            continue
    return out


def predict_missing(model, processor, rows, cache, batch_size=8, progress=None):
    known = cache.predictions()
    todo = [r for r in rows if r['key'] not in known]
    skipped = []
    device = next(model.parameters()).device
    for start in range(0, len(todo), batch_size):
        batch = []
        imgs = []
        for r in todo[start:start + batch_size]:
            try:
                imgs.append(open_input(r))
                batch.append(r)
            except (OSError, ValueError) as e:
                skipped.append((r['name'], str(e)))
        if imgs:
            with torch.no_grad():
                px = processor(images=imgs, return_tensors='pt')['pixel_values'].to(device)
                logits = model(pixel_values=px).logits
                probs = logits.float().softmax(-1).cpu().numpy()
            if not np.isfinite(probs).all():
                raise ValueError('Non-finite model probabilities; scan stopped.')
            ids = probs.argmax(axis=1)
            cache.put_predictions([
                (r['key'], str(model.config.id2label[int(i)]), float(pr[i]), pr.astype('<f4').tobytes())
                for r, i, pr in zip(batch, ids, probs)
            ])
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))
    return skipped


def with_predictions(rows, known):
    return [dict(r, predicted=known[r['key']][0], confidence=known[r['key']][1], probs=known[r['key']][2]) for r in rows if r['key'] in known]


def canonical(label):
    return str(label).strip().casefold()


def choose_reference_pokemon(pokemon, ref_min=.8):
    refs = defaultdict(list)
    for p in pokemon:
        if canonical(p['label']) == canonical(p['predicted']) and p['confidence'] >= ref_min:
            refs[canonical(p['label'])].append(p)
    chosen = {}
    for cls, rows in refs.items():
        chosen[cls] = sorted(rows, key=lambda r: (-r['confidence'], r['key']))[0]
    return chosen


def _diverse_take(rows, limit, primary_key):
    """Take items while preferring diversity in the chosen key, then fill with the best remaining."""
    first, rest, seen = [], [], set()
    for r in rows:
        key = primary_key(r)
        if key in seen:
            rest.append(r)
        else:
            first.append(r)
            seen.add(key)
    return (first + rest)[:limit]


def make_high_pairs(animals, pokemon, high=.8, limit=8, ref_min=.8):
    refs = choose_reference_pokemon(pokemon, ref_min=ref_min)
    eligible = [a for a in animals if a['confidence'] >= high and canonical(a['predicted']) in refs]
    eligible = sorted(eligible, key=lambda r: (-r['confidence'], r['label'], r['key']))
    chosen = _diverse_take(eligible, limit, primary_key=lambda r: (r['label'], canonical(r['predicted'])))
    pairs = [(a, refs[canonical(a['predicted'])], {
        'group': 'high',
        'detail': f"High-confidence {a['label']} → {a['predicted']} ({a['confidence']:.1%})",
    }) for a in chosen]
    counts = {
        'total_high': sum(a['confidence'] >= high for a in animals),
        'eligible': len(eligible),
    }
    return pairs, counts


def label_ids(model):
    return {canonical(label): int(i) for i, label in model.config.id2label.items()}


def make_outlier_pairs(animals, pokemon, ids, high=.9, limit=8, rare_max_count=3,
                       rare_max_fraction=.1, rest_p90_max=.3, min_class_size=10, ref_min=.8,
                       expected_counts=None):
    """Detect rare confidence spikes for a fixed target, over ALL images of a species.

    Both absolute and relative rarity must hold. The remaining images must have low
    target probabilities (90th percentile <= rest_p90_max), irrespective of their top-1.
    Compare against a same-species image near the median of the remainder.
    """
    refs = choose_reference_pokemon(pokemon, ref_min)
    by_class = defaultdict(list)
    for a in animals:
        by_class[a['label']].append(a)
    candidates = []
    excluded_classes = []
    for species, rows in sorted(by_class.items()):
        rows = sorted(rows, key=lambda r: r['key'])
        n = len(rows)
        if n < min_class_size or (expected_counts is not None and n != expected_counts.get(species)):
            excluded_classes.append(species)
            continue
        probs = np.stack([r['probs'] for r in rows])
        # high is > .5, so a high target probability must also be top-1.
        targets = {canonical(r['predicted']) for r in rows if r['confidence'] >= high}
        for target in sorted(targets):
            if target not in ids or target not in refs:
                continue
            j = ids[target]
            v = probs[:, j]
            exceptional = np.flatnonzero(v >= high)
            count = len(exceptional)
            if not count or count > rare_max_count or count/n > rare_max_fraction + 1e-12:
                continue
            rest = np.flatnonzero(v < high)
            if not len(rest):
                continue
            median = float(np.median(v[rest]))
            p90 = float(np.quantile(v[rest], .9))
            if p90 > rest_p90_max:
                continue
            # Pick the ordinary image using probability only, not attribution or appearance.
            control_i = min(rest, key=lambda i: (abs(float(v[i])-median), rows[i]['key']))
            control = dict(rows[control_i], target_id=j, target_label=refs[target]['label'], target_probability=float(v[control_i]))
            for i in exceptional:
                a = rows[i]
                meta = dict(group='outlier', count=count, total=n, median=median, p90=p90,
                            gap=float(v[i])-p90, control=control, target_id=j,
                            target_label=refs[target]['label'], target_probability=float(v[i]))
                candidates.append((a, refs[target], meta))
    candidates.sort(key=lambda t: (-t[2]['gap'], t[2]['count']/t[2]['total'], -t[0]['confidence'], t[0]['key']))
    # First show distinct species-target combinations; additional cases can still be displayed.
    first, rest, seen = [], [], set()
    for pair in candidates:
        k = (pair[0]['label'], pair[2]['target_id'])
        (rest if k in seen else first).append(pair)
        seen.add(k)
    return (first+rest)[:limit], dict(classes=len(by_class), candidates=len(candidates),
        excluded_classes=excluded_classes, candidate_keys={a['key'] for a, _, _ in candidates})


def target_row(row, target_id, target_label=None):
    target_id = int(target_id)
    return dict(row, target_id=target_id, target_label=target_label or row['predicted'],
                target_probability=float(row['probs'][target_id]))


def cam_key(row):
    return f"{row['key']}:{row['target_id']}"


def prepare_cams(model, processor, rows, cache, progress=None, batch_size=2):
    layers = list(range(1, model.config.num_hidden_layers + 1))
    unique = {cam_key(r): r for r in rows}
    todo = [r for key, r in unique.items() if cache.get_cam(key) is None]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        imgs = [open_input(r) for r in batch]
        pred, confidence, maps, _ = batch_cams(model, processor, imgs, layers,
                                               targets=[r['target_id'] for r in batch])
        for i, r in enumerate(batch):
            if str(model.config.id2label[pred[i]]) != r['predicted']:
                raise ValueError('Prediction changed since scan; remove the new evidence cache and rescan.')
            if not np.isclose(confidence[i], r['target_probability'], atol=.002, rtol=.01):
                raise ValueError('Target probability changed since scan; remove the new evidence cache and rescan.')
            cache.put_cam(cam_key(r), np.stack([maps[l][i] for l in layers]))
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))


def positive_indices(grid, k):
    g = np.asarray(grid)
    if g.ndim != 2 or not np.isfinite(g).all(): return np.array([], dtype=int)
    order = np.argsort(-g.ravel(), kind='stable')
    return order[g.ravel()[order] > 0][:k]


def occlusion_check(model, processor, row, grid, k, trials=5):
    """Hide marked patches simultaneously; compare with equally sized random masks.
    Perturbation is applied on the actual resized model input, not a display thumbnail.
    """
    g = np.asarray(grid)
    marked = positive_indices(g, k)
    if not len(marked): return None
    device = next(model.parameters()).device
    im = open_input(row)
    x = processor(images=im, return_tensors='pt')['pixel_values'].to(device)
    grey = processor(images=Image.new('RGB', im.size, (128,128,128)), return_tensors='pt')['pixel_values'].to(device)
    gh, gw = g.shape
    h, w = x.shape[-2:]
    if h % gh or w % gw: raise ValueError('Unexpected patch grid size')
    rng = np.random.default_rng(42)
    pool = np.setdiff1d(np.arange(g.size), marked)
    if len(pool) < len(marked): return None
    selections = [marked] + [rng.choice(pool, len(marked), replace=False) for _ in range(trials)]
    inputs = [x]
    for sel in selections:
        changed = x.clone()
        for idx in sel:
            y, z = divmod(int(idx), gw)
            ys, xs = slice(y*h//gh,(y+1)*h//gh), slice(z*w//gw,(z+1)*w//gw)
            changed[...,ys,xs] = grey[...,ys,xs]
        inputs.append(changed)
    with torch.no_grad():
        probs = model(pixel_values=torch.cat(inputs)).logits.float().softmax(-1)[:,row['target_id']].cpu().numpy()
    return dict(before=float(probs[0]), marked=float(probs[1]), random=float(probs[2:].mean()), n=len(marked))


def annotate(image, grid, k=5, side=320):
    """Original colours, thin red numbered boxes on strictly positive evidence only."""
    image = image.copy()
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    ratio = side / max(image.size)
    image = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (side, side), 'white')
    x0 = (side - image.width) // 2
    y0 = (side - image.height) // 2
    canvas.paste(image, (x0, y0))
    draw = ImageDraw.Draw(canvas)
    g = np.asarray(grid)
    if not np.isfinite(g).all() or not (g > 0).any():
        return canvas, 0
    h, w = g.shape
    order = positive_indices(g, k)
    for rank, index in enumerate(order, 1):
        y, x = divmod(int(index), w)
        x1 = x0 + round(x * image.width / w)
        x2 = x0 + round((x + 1) * image.width / w) - 1
        y1 = y0 + round(y * image.height / h)
        y2 = y0 + round((y + 1) * image.height / h) - 1
        draw.rectangle((x1, y1, x2, y2), outline=(215, 35, 52), width=2)
        if x2 - x1 >= 12 and y2 - y1 >= 12:
            draw.rectangle((x1, y1, x1 + 11, y1 + 12), fill=(215, 35, 52))
            draw.text((x1 + 2, y1), str(rank), fill='white')
    return canvas, len(order)
