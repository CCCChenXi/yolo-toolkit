#!/usr/bin/env python
"""Merge the v16 full-page prelabels with v17 small-target prelabels.

v16 (the v15 full-page checkpoint) supplies all stable classes. The v17
bootstrap model is deliberately small and only supplies chat_info_button and
discover_button, which are frequently suppressed as background in old labels.
Everything is written with reviewed=false so it can be checked in the
annotator before it is ever used to train the next model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(APP_ROOT / 'annotator'))
import classes as CLS  # noqa: E402

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')


def imread_u(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def iou(a, b):
    ix0, iy0 = max(a['x0'], b['x0']), max(a['y0'], b['y0'])
    ix1, iy1 = min(a['x1'], b['x1']), min(a['y1'], b['y1'])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a['x1'] - a['x0']) * max(0.0, a['y1'] - a['y0'])
    bb = max(0.0, b['x1'] - b['x0']) * max(0.0, b['y1'] - b['y0'])
    return inter / max(1e-6, aa + bb - inter)


def nms(boxes, threshold=0.45):
    kept = []
    for b in sorted(boxes, key=lambda x: x['conf'], reverse=True):
        if all(iou(b, k) < threshold for k in kept):
            kept.append(b)
    return kept


def clip_box(b, w, h):
    b = dict(b)
    b['x0'] = max(0.0, min(w - 1.0, float(b['x0'])))
    b['y0'] = max(0.0, min(h - 1.0, float(b['y0'])))
    b['x1'] = max(b['x0'] + 1.0, min(float(w), float(b['x1'])))
    b['y1'] = max(b['y0'] + 1.0, min(float(h), float(b['y1'])))
    return b


def infer(model, img, conf):
    res = model.predict(img, imgsz=960, conf=conf, device=0, verbose=False)[0]
    names = getattr(model, 'names', {}) or {}
    out = []
    for b in res.boxes:
        x0, y0, x1, y1 = (float(v) for v in b.xyxy[0].tolist())
        cid = int(b.cls.item())
        out.append({
            'name': names.get(cid, str(cid)),
            'conf': float(b.conf.item()),
            'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
        })
    return out


def mapped_base(model, img, conf, name_to_id, class_names, allowed=None):
    out = []
    for b in infer(model, img, conf):
        name = b['name']
        if name not in name_to_id or (allowed is not None and name not in allowed):
            continue
        b['id'] = name_to_id[name]
        b['cls'] = name
        b['origin'] = 'prelabel'
        b['method'] = 'v16_base'
        out.append(b)
    return out


def detect_v17_small(model, img, conf):
    h, w = img.shape[:2]
    found = []
    for b in infer(model, img, conf):
        b['method'] = 'v17_full'
        found.append(b)

    if not any(b['name'] == 'chat_info_button' for b in found):
        edges = [w, w - 373, w - 333, w - 300, w - 260]
        for right in dict.fromkeys(max(120, int(min(w, r))) for r in edges):
            x0 = max(0, right - 260)
            crop = img[0:min(110, h), x0:right]
            if crop.size == 0:
                continue
            for b in infer(model, crop, max(0.15, conf)):
                if b['name'] != 'chat_info_button':
                    continue
                b['x0'] += x0; b['x1'] += x0
                b['method'] = 'v17_header_roi'
                found.append(b)

    if not any(b['name'] == 'discover_button' for b in found):
        crop_h = min(160, h)
        crop_w = min(300, w)
        for f in (0.22, 0.28, 0.33, 0.38, 0.385, 0.44):
            cy = round(h * f)
            y0 = max(0, min(h - crop_h, cy - crop_h // 2))
            crop = img[y0:y0 + crop_h, 0:crop_w]
            if crop.size == 0:
                continue
            for b in infer(model, crop, max(0.15, conf)):
                if b['name'] != 'discover_button':
                    continue
                b['y0'] += y0; b['y1'] += y0
                b['method'] = 'v17_nav_roi'
                found.append(b)

    return nms(found, 0.45)


def guess_meta(path: Path):
    text = path.as_posix().lower()
    theme = 'dark' if 'dark' in text else ('light' if 'light' in text else 'unknown')
    page = 'unknown'
    for key in ('friend_feed', 'comment_box', 'comment', 'chat', 'info', 'detail', 'menu', 'search', 'favorites', 'moments'):
        if key in text:
            page = 'comment_box' if key == 'comment' else key
            break
    return theme, page


def main() -> int:
    ap = argparse.ArgumentParser(description='v16+v17 合并预标注（全部未复核）')
    ap.add_argument('--images', default=str(APP_ROOT / 'data' / 'images' / 'v17_review'))
    ap.add_argument('--out', default=str(APP_ROOT / 'data' / 'prelabel'))
    ap.add_argument('--classes', default=str(APP_ROOT / 'data' / 'classes.json'))
    ap.add_argument('--base', required=True, help='v16 扩展类别权重')
    ap.add_argument('--legacy', required=True, help='v11 基础类别权重')
    ap.add_argument('--small', required=True, help='v17 小目标权重')
    ap.add_argument('--conf', type=float, default=0.20)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='0')
    args = ap.parse_args()

    from ultralytics import YOLO
    class_items = CLS.load_from_disk(Path(args.classes))
    class_names = [n for _, n, _ in class_items]
    name_to_id = {n: i for i, n in enumerate(class_names)}
    required = {'chat_info_button', 'discover_button', 'moment_more_button', 'chat_member_avatar'}
    if not required.issubset(name_to_id):
        raise SystemExit(f'classes.json missing: {sorted(required - set(name_to_id))}')

    base = YOLO(args.base)
    legacy = YOLO(args.legacy)
    small = YOLO(args.small)
    legacy_names = set((getattr(legacy, 'names', {}) or {}).values())
    extended_only = set((getattr(base, 'names', {}) or {}).values()) - legacy_names
    images = sorted(p for p in Path(args.images).rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        images = images[:args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    counts = {n: 0 for n in class_names}
    total_boxes = 0

    for i, src in enumerate(images, 1):
        img = imread_u(src)
        if img is None:
            print(f'skip unreadable: {src}')
            continue
        h, w = img.shape[:2]
        legacy_boxes = mapped_base(legacy, img, args.conf, name_to_id, class_names, legacy_names)
        extended_boxes = mapped_base(base, img, args.conf, name_to_id, class_names)
        small_boxes = detect_v17_small(small, img, 0.18)
        theme, page = guess_meta(src)

        # Full-window inference downsizes tiny list rows. Add two left-side tiles
        # so session/item/message classes are represented in complex layouts.
        if w > 600 and h > 400:
            for model, target, allowed, method in (
                (legacy, legacy_boxes, legacy_names, 'v11_tile'),
                (base, extended_boxes, None, 'v16_tile'),
            ):
                for tile_box in ((55, 55, min(250, w), h), (0, 0, min(445, w), h)):
                    tx0, ty0, tx1, ty1 = map(int, tile_box)
                    tile = img[ty0:ty1, tx0:tx1]
                    if tile.size == 0:
                        continue
                    for b in infer(model, tile, max(0.12, args.conf)):
                        if b['name'] not in name_to_id or (allowed is not None and b['name'] not in allowed):
                            continue
                        b['x0'] += tx0; b['x1'] += tx0
                        b['y0'] += ty0; b['y1'] += ty0
                        b['id'] = name_to_id[b['name']]
                        b['cls'] = b['name']
                        b['origin'] = 'prelabel'
                        b['method'] = method
                        target.append(b)

        # The comment state has stable input/send geometry; add them if the
        # full-window pass missed these controls.
        if page == 'comment_box' and w > 600 and h > 400:
            exists_input = any(b['cls'] == 'moment_comment_input' for b in extended_boxes)
            exists_send = any(b['cls'] == 'moment_comment_send_button' for b in extended_boxes)
            if w >= 900:
                geo = [
                    ('moment_comment_input', 29, (w - 290, 437, w - 38, 533)),
                    ('moment_comment_send_button', 30, (w - 127, 500, w - 53, 529)),
                ]
            else:
                geo = [
                    ('moment_comment_input', 29, (84, 453, min(w, 409), 551)),
                    ('moment_comment_send_button', 30, (min(w, 319), 516, min(w, 393), 542)),
                ]
            for name, cid, (x0, y0, x1, y1) in geo:
                if (name == 'moment_comment_input' and exists_input) or (name == 'moment_comment_send_button' and exists_send):
                    continue
                extended_boxes.append({
                    'cls': name, 'name': name, 'id': cid, 'conf': 0.2,
                    'x0': float(x0), 'y0': float(y0), 'x1': float(x1), 'y1': float(y1),
                    'origin': 'prelabel', 'method': 'geometry_comment_state',
                })

        # v16 detects like/comment well on the tight menu buttons, but often
        # misses them in a full screenshot. Run those two ROI checks explicitly.
        if page == 'menu' and w > 600 and h > 400:
            pr = w - 373
            for crop_box in ((pr + 135, 345, pr + 220, 384),
                             (pr + 218, 345, pr + 300, 384)):
                x0, y0, x1, y1 = crop_box
                crop = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
                if crop.size == 0:
                    continue
                for b in infer(base, crop, max(0.10, args.conf)):
                    if b['name'] not in ('moment_like_button', 'moment_comment_button'):
                        continue
                    b['x0'] += x0; b['x1'] += x0; b['y0'] += y0; b['y1'] += y0
                    b['id'] = name_to_id[b['name']]
                    b['cls'] = b['name']
                    b['origin'] = 'prelabel'
                    b['method'] = 'v16_menu_roi'
                    extended_boxes.append(b)

        # The comment/detail panel keeps the two-dot trigger at the same
        # right-edge geometry; add a low-confidence candidate when the small
        # model misses it. The human reviewer can accept or delete it.
        if page in ('detail', 'menu', 'comment_box') and w > 600 and h > 400:
            if not any(b['name'] == 'moment_more_button' for b in small_boxes):
                x0, x1 = max(0.0, w - 58.0), min(float(w), w - 29.0)
                small_boxes.append({
                    'name': 'moment_more_button', 'conf': 0.15,
                    'x0': x0, 'y0': 350.0, 'x1': x1, 'y1': 377.0,
                    'method': 'geometry_roi',
                })

        # The info panel avatar is above “查找聊天内容”; add a geometry seed
        # when the small model misses this narrow panel state.
        info_name = src.stem.lower()
        if w > 600 and ('ctx_info' in info_name or 'info_fan' in info_name):
            if not any(b['name'] == 'chat_member_avatar' for b in small_boxes):
                small_boxes.append({
                    'name': 'chat_member_avatar', 'conf': 0.18,
                    'x0': max(0.0, w - 239.0), 'y0': 98.0,
                    'x1': min(float(w), w - 201.0), 'y1': 134.0,
                    'method': 'geometry_info_panel',
                })

        # v11 owns its original classes. v16 supplies only classes absent from
        # v11, plus a per-class fallback when v11 found nothing for that class.
        present_legacy = {b['cls'] for b in legacy_boxes}
        base_boxes = list(legacy_boxes)
        base_boxes += [
            b for b in extended_boxes
            if b['cls'] in extended_only or b['cls'] not in present_legacy
        ]

        # Replace the classes whose old annotations suppressed them.
        merged = [b for b in base_boxes if b['cls'] not in ('chat_info_button', 'discover_button', 'chat_member_avatar')]
        mapped_small = []
        for b in small_boxes:
            if b['name'] not in name_to_id:
                continue
            b = clip_box(b, w, h)
            b['id'] = name_to_id[b['name']]
            b['cls'] = b['name']
            b['origin'] = 'prelabel'
            mapped_small.append(b)

        # The old model confuses header ... with moment ...; remove overlapping moment boxes.
        chat_boxes = [b for b in mapped_small if b['cls'] == 'chat_info_button']
        merged = [b for b in merged if not (
            b['cls'] == 'moment_more_button' and any(iou(b, c) > 0.10 for c in chat_boxes)
        )]
        merged.extend(mapped_small)
        merged = [clip_box(b, w, h) for b in merged]

        # Deduplicate within each class while preserving high-confidence boxes.
        final = []
        for name in class_names:
            final.extend(nms([b for b in merged if b['cls'] == name], 0.45))
        # Keep session rows uniform within each screenshot.
        session_rows = [b for b in final if b['cls'] == 'session_item']
        if len(session_rows) >= 2:
            import statistics
            sx0 = statistics.median(float(b['x0']) for b in session_rows)
            sx1 = statistics.median(float(b['x1']) for b in session_rows)
            sh = statistics.median(float(b['y1']) - float(b['y0']) for b in session_rows)
            for b in session_rows:
                cy = (float(b['y0']) + float(b['y1'])) / 2
                b['x0'] = sx0; b['x1'] = sx1
                b['y0'] = cy - sh / 2; b['y1'] = cy + sh / 2

        # Discover is the same icon geometry as WeChat, 144 px below it.
        wechat_box = next((b for b in final if b['cls'] == 'wechat_button'), None)
        if wechat_box:
            ww = float(wechat_box['x1']) - float(wechat_box['x0'])
            wh = float(wechat_box['y1']) - float(wechat_box['y0'])
            wcx = (float(wechat_box['x0']) + float(wechat_box['x1'])) / 2
            wcy = (float(wechat_box['y0']) + float(wechat_box['y1'])) / 2
            dcx, dcy = wcx + 0.5, wcy + 143.95
            final = [b for b in final if b['cls'] != 'discover_button']
            final.append({
                'cls': 'discover_button', 'id': name_to_id['discover_button'],
                'x0': dcx - ww / 2, 'y0': dcy - wh / 2,
                'x1': dcx + ww / 2, 'y1': dcy + wh / 2,
                'conf': 0.95, 'method': 'v11_relative_to_wechat',
            })

        final = [clip_box(b, w, h) for b in final]
        final.sort(key=lambda b: (b['id'], b['y0'], b['x0']))

        boxes = []
        lines = []
        for b in final:
            item = {
                'cls': b['cls'], 'id': b['id'],
                'x0': round(b['x0'], 1), 'y0': round(b['y0'], 1),
                'x1': round(b['x1'], 1), 'y1': round(b['y1'], 1),
                'origin': 'prelabel', 'conf': round(b['conf'], 2),
                'method': b['method'],
            }
            boxes.append(item)
            counts[b['cls']] += 1
            lines.append(
                f"{b['id']} {(b['x0']+b['x1'])/2/w:.6f} "
                f"{(b['y0']+b['y1'])/2/h:.6f} "
                f"{(b['x1']-b['x0'])/w:.6f} {(b['y1']-b['y0'])/h:.6f}"
            )

        rel = src.relative_to(APP_ROOT).as_posix()
        write_text(out_dir / (src.stem + '.txt'), '\n'.join(lines) + ('\n' if lines else ''))
        write_text(out_dir / (src.stem + '.json'), json.dumps({
            'image': str(src), 'size': [w, h], 'theme': theme, 'page': page,
            'tag': src.parent.name, 'reviewed': False, 'reviewed_at': '',
            'updated_at': now, 'model': 'v16_base + v17_bootstrap_chat_discover',
            'boxes': boxes,
        }, ensure_ascii=False, indent=1))
        total_boxes += len(boxes)
        if i % 25 == 0 or i == len(images):
            print(f'进度 {i}/{len(images)} · {total_boxes} 框')

    summary = {
        'images': len(images), 'boxes': total_boxes, 'reviewed': 0,
        'class_counts': counts,
        'base_model': args.base, 'legacy_model': args.legacy, 'small_model': args.small,
    }
    (out_dir / '_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('下一步：restart annotator and review every prelabel; do not train final v17 yet.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
