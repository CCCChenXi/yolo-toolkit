#!/usr/bin/env python
"""Relabel full-window screenshots with the reviewed-data v19 model.

Reviewed labels are never modified. For unreviewed images, every class known by
v19 is replaced by v19 output; classes absent from v19 are preserved. Small
singleton controls get a targeted crop fallback only when the full-window pass
missed them. The priority-review batch is synchronized from the same source
labels while preserving anything the reviewer has already marked as reviewed.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

APP_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')


def imread_u(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def iou(a, b) -> float:
    ix0 = max(float(a['x0']), float(b['x0']))
    iy0 = max(float(a['y0']), float(b['y0']))
    ix1 = min(float(a['x1']), float(b['x1']))
    iy1 = min(float(a['y1']), float(b['y1']))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    aa = max(0.0, float(a['x1']) - float(a['x0'])) * max(0.0, float(a['y1']) - float(a['y0']))
    bb = max(0.0, float(b['x1']) - float(b['x0'])) * max(0.0, float(b['y1']) - float(b['y0']))
    return inter / max(1e-6, aa + bb - inter)


def nms(boxes, threshold: float = 0.45):
    kept = []
    for box in sorted(boxes, key=lambda item: float(item.get('conf', 0.0)), reverse=True):
        if all(iou(box, other) < threshold for other in kept):
            kept.append(box)
    return kept


def clip_box(box, width: int, height: int):
    box = dict(box)
    box['x0'] = max(0.0, min(width - 1.0, float(box['x0'])))
    box['y0'] = max(0.0, min(height - 1.0, float(box['y0'])))
    box['x1'] = max(box['x0'] + 1.0, min(float(width), float(box['x1'])))
    box['y1'] = max(box['y0'] + 1.0, min(float(height), float(box['y1'])))
    return box


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def infer(model, image, size: int, conf: float, device: str):
    result = model.predict(
        image, imgsz=size, conf=conf, device=device,
        verbose=False, max_det=400,
    )[0]
    boxes = []
    for box in result.boxes:
        x0, y0, x1, y1 = (float(v) for v in box.xyxy[0].tolist())
        boxes.append({
            'cls': model.names[int(box.cls.item())],
            'conf': float(box.conf.item()),
            'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
        })
    return boxes


def labels_text(boxes, width: int, height: int) -> str:
    lines = []
    for box in boxes:
        x0, y0, x1, y1 = (float(box[k]) for k in ('x0', 'y0', 'x1', 'y1'))
        lines.append(
            f"{int(box['id'])} {(x0 + x1) / 2 / width:.6f} "
            f"{(y0 + y1) / 2 / height:.6f} "
            f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
        )
    return '\n'.join(lines) + ('\n' if lines else '')


def normalize_boxes(boxes, width: int, height: int, name_to_id):
    deduped = []
    groups = {}
    for box in boxes:
        name = box.get('cls')
        if name not in name_to_id:
            continue
        item = clip_box(box, width, height)
        item['cls'] = name
        item['id'] = name_to_id[name]
        item['conf'] = round(float(item.get('conf', 1.0)), 6)
        groups.setdefault(name, []).append(item)
    for name in sorted(groups, key=lambda value: name_to_id[value]):
        deduped.extend(nms(groups[name], 0.45))

    # A session row and an unread session row share the same list geometry.
    rows = [box for box in deduped if box['cls'] in ('session_item', 'unread_session')]
    if len(rows) >= 2:
        sx0 = statistics.median(float(box['x0']) for box in rows)
        sx1 = statistics.median(float(box['x1']) for box in rows)
        sh = statistics.median(float(box['y1']) - float(box['y0']) for box in rows)
        for box in rows:
            cy = (float(box['y0']) + float(box['y1'])) / 2.0
            box['x0'], box['x1'] = sx0, sx1
            box['y0'], box['y1'] = cy - sh / 2.0, cy + sh / 2.0

    deduped = [clip_box(box, width, height) for box in deduped]
    return sorted(deduped, key=lambda box: (box['id'], box['y0'], box['x0']))


def crop_fallback(model, image, predicted, conf: float, device: str):
    height, width = image.shape[:2]
    present = {box['cls'] for box in predicted}
    additions = []
    rules = (
        ({'wechat_button', 'discover_button', 'moments_entry'},
         (0, 0, min(260, width), height), 640),
        ({'chat_info_button', 'moment_more_button'},
         (max(0, width - 420), 0, width, min(220, height)), 640),
        ({'send_button', 'cancel_button'},
         (0, max(0, height - 130), width, height), 960),
    )
    for targets, (x0, y0, x1, y1), size in rules:
        missing = targets - present
        if not missing or x1 <= x0 or y1 <= y0:
            continue
        crop = image[y0:y1, x0:x1]
        found = {}
        for box in infer(model, crop, size, max(0.16, conf), device):
            if box['cls'] not in missing:
                continue
            old = found.get(box['cls'])
            if old is None or box['conf'] > old['conf']:
                found[box['cls']] = box
        for box in found.values():
            box['x0'] += x0
            box['x1'] += x0
            box['y0'] += y0
            box['y1'] += y0
            box['method'] = 'v19_targeted_crop'
            additions.append(box)
    return additions


def relabel_main(args, model, supplement_model, classes, name_to_id):
    image_root = Path(args.images)
    label_root = Path(args.labels)
    images = sorted(
        path for path in image_root.rglob('*')
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    if args.limit:
        images = images[:args.limit]
    model_classes = set(model.names.values())
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    counts = {name: 0 for name in name_to_id}
    stats = {
        'images': len(images), 'updated': 0, 'reviewed_skipped': 0,
        'missing_label': 0, 'fallback_boxes': 0, 'unknown_preserved': 0,
        'manual_skipped': 0, 'supplement_boxes': 0,
        'classes_known_by_v19': len(model_classes),
    }
    started = time.time()

    for index, image_path in enumerate(images, 1):
        meta_path = label_root / f'{image_path.stem}.json'
        txt_path = label_root / f'{image_path.stem}.txt'
        if not meta_path.exists():
            stats['missing_label'] += 1
            continue
        meta = load_json(meta_path)
        if meta.get('reviewed'):
            stats['reviewed_skipped'] += 1
            continue
        if any(box.get('origin') == 'manual' for box in meta.get('boxes', [])):
            stats['manual_skipped'] += 1
            continue

        image = imread_u(image_path)
        if image is None:
            stats['missing_label'] += 1
            continue
        height, width = image.shape[:2]
        old_boxes = meta.get('boxes', [])
        preserved = copy.deepcopy([
            box for box in old_boxes
            if box.get('cls') not in model_classes and box.get('cls') in name_to_id
        ])
        stats['unknown_preserved'] += len(preserved)

        predicted = infer(model, image, args.imgsz, args.conf, args.device)
        fallback = crop_fallback(model, image, predicted, args.conf, args.device)
        stats['fallback_boxes'] += len(fallback)
        predicted.extend(fallback)

        if supplement_model is not None:
            present = {box['cls'] for box in predicted}
            for box in infer(
                supplement_model, image, args.imgsz,
                args.supplement_conf, args.device,
            ):
                if box['cls'] not in ('chat_member_avatar', 'moment_more_button'):
                    continue
                if box['cls'] in present:
                    continue
                box['method'] = 'v17_reviewed99_supplement'
                predicted.append(box)
                present.add(box['cls'])
                stats['supplement_boxes'] += 1

        new_boxes = []
        for box in predicted:
            if box['cls'] not in name_to_id:
                continue
            item = clip_box(box, width, height)
            item['id'] = name_to_id[item['cls']]
            item['origin'] = 'prelabel'
            if 'method' not in item:
                item['method'] = 'v19_reviewed_full'
            new_boxes.append(item)

        # Keep a reviewed-data model miss from erasing a usable navigation box.
        if not any(box['cls'] == 'wechat_button' for box in new_boxes):
            old_wechat = next((box for box in old_boxes if box.get('cls') == 'wechat_button'), None)
            if old_wechat:
                item = clip_box(old_wechat, width, height)
                item.update(
                    id=name_to_id['wechat_button'], origin='prelabel',
                    method='v19_wechat_fallback',
                )
                new_boxes.append(item)

        boxes = new_boxes + preserved

        # Header ellipsis and moment ellipsis are easily confused.
        info_boxes = [box for box in boxes if box['cls'] == 'chat_info_button']
        boxes = [
            box for box in boxes
            if not (box['cls'] == 'moment_more_button'
                    and any(iou(box, info_box) > 0.10 for info_box in info_boxes))
        ]

        wechat = next((box for box in boxes if box['cls'] == 'wechat_button'), None)
        if wechat:
            ww = float(wechat['x1']) - float(wechat['x0'])
            wh = float(wechat['y1']) - float(wechat['y0'])
            wcx = (float(wechat['x0']) + float(wechat['x1'])) / 2.0
            wcy = (float(wechat['y0']) + float(wechat['y1'])) / 2.0
            dcx, dcy = wcx + 0.5, wcy + 143.95
            boxes = [box for box in boxes if box['cls'] != 'discover_button']
            boxes.append({
                'cls': 'discover_button', 'id': name_to_id['discover_button'],
                'x0': dcx - ww / 2.0, 'y0': dcy - wh / 2.0,
                'x1': dcx + ww / 2.0, 'y1': dcy + wh / 2.0,
                'conf': 0.95, 'origin': 'prelabel',
                'method': 'v11_relative_to_wechat',
            })

        boxes = normalize_boxes(boxes, width, height, name_to_id)
        for box in boxes:
            counts[box['cls']] += 1
            box['x0'] = round(box['x0'], 1)
            box['y0'] = round(box['y0'], 1)
            box['x1'] = round(box['x1'], 1)
            box['y1'] = round(box['y1'], 1)

        meta['boxes'] = boxes
        meta['reviewed'] = False
        meta['reviewed_at'] = ''
        meta['updated_at'] = now
        meta['model'] = args.model_label
        atomic_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=1))
        atomic_text(txt_path, labels_text(boxes, width, height))
        stats['updated'] += 1

        if index % 25 == 0 or index == len(images):
            elapsed = time.time() - started
            print(
                f"progress {index}/{len(images)} updated={stats['updated']} "
                f"reviewed_skipped={stats['reviewed_skipped']} "
                f"manual_skipped={stats['manual_skipped']} elapsed={elapsed:.0f}s",
                flush=True,
            )

    stats['class_counts'] = {name: count for name, count in counts.items() if count}
    stats['elapsed_seconds'] = round(time.time() - started, 1)
    return stats


def sync_priority(priority_root: Path, source_labels: Path, name_to_id):
    selection_path = priority_root / 'selection.json'
    if not selection_path.exists():
        return {'enabled': False, 'reason': 'selection.json missing'}
    selection = load_json(selection_path)
    labels_root = priority_root / 'labels'
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    stats = {
        'entries': len(selection), 'updated': 0, 'reviewed_skipped': 0,
        'manual_skipped': 0, 'missing_source': 0,
    }
    for entry in selection:
        source_stem = entry['stem']
        new_stem = entry.get('new_stem') or source_stem
        source_json = source_labels / f'{source_stem}.json'
        priority_json = labels_root / f'{new_stem}.json'
        priority_txt = labels_root / f'{new_stem}.txt'
        if not source_json.exists() or not priority_json.exists():
            stats['missing_source'] += 1
            continue
        current = load_json(priority_json)
        if current.get('reviewed'):
            stats['reviewed_skipped'] += 1
            continue
        if any(box.get('origin') == 'manual' for box in current.get('boxes', [])):
            stats['manual_skipped'] += 1
            continue
        source = load_json(source_json)
        boxes = copy.deepcopy(source.get('boxes', []))
        width, height = (int(v) for v in (current.get('size') or source.get('size')))
        boxes = normalize_boxes(boxes, width, height, name_to_id)
        for box in boxes:
            box['x0'] = round(box['x0'], 1)
            box['y0'] = round(box['y0'], 1)
            box['x1'] = round(box['x1'], 1)
            box['y1'] = round(box['y1'], 1)
        current['boxes'] = boxes
        current['reviewed'] = False
        current['reviewed_at'] = ''
        current['updated_at'] = now
        current['model'] = args.model_label
        atomic_text(priority_json, json.dumps(current, ensure_ascii=False, indent=1))
        atomic_text(priority_txt, labels_text(boxes, width, height))
        stats['updated'] += 1
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=r'D:\陈曦\projects\wechat-vision\models\v19_reviewed_full.pt')
    parser.add_argument('--supplement-model', default=r'D:\陈曦\projects\wechat-vision\models\v17_final99.pt')
    parser.add_argument('--images', default=str(APP_ROOT / 'data/v19_full/images'))
    parser.add_argument('--labels', default=str(APP_ROOT / 'data/v19_full/labels'))
    parser.add_argument('--priority', default=str(APP_ROOT / 'data/v19_priority_full2'))
    parser.add_argument('--classes', default=str(APP_ROOT / 'data/classes.json'))
    parser.add_argument('--conf', type=float, default=0.30)
    parser.add_argument('--supplement-conf', type=float, default=0.30)
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--device', default='0')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--model-label', default='v19_reviewed_full')
    parser.add_argument('--skip-priority', action='store_true')
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    from ultralytics import YOLO
    model = YOLO(str(model_path))
    supplement_model = None
    supplement_path = Path(args.supplement_model)
    if supplement_path.exists():
        supplement_model = YOLO(str(supplement_path))
    class_rows = load_json(Path(args.classes))['classes']
    name_to_id = {row['name']: index for index, row in enumerate(class_rows)}

    main_stats = relabel_main(args, model, supplement_model, class_rows, name_to_id)
    print(json.dumps({'main': main_stats}, ensure_ascii=False, indent=2), flush=True)

    if not args.skip_priority:
        priority_stats = sync_priority(Path(args.priority), Path(args.labels), name_to_id)
        print(json.dumps({'priority': priority_stats}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
