#!/usr/bin/env python
"""两个工具的关键路径自测（不需要真实截图、不需要模型权重）。

覆盖：
  1. 标注台：扫描 / 保存 / 读回 / txt 归一化 / 历史版本 / 类别迁移
  2. 标注台 HTTP：meta / label / ls / dirs
  3. 预标注导入：seed_labels
  4. 试炼场：真值 JSON / TXT 解析、尺寸缩放、预设分组、权重发现
  5. prelabel.py：类别名提取等纯函数

运行：
    python tools/selftest.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PASS = 0
FAIL = 0


def check(name: str, cond, extra: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {extra}")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_png(path: Path, w: int = 640, h: int = 420) -> None:
    img = np.full((h, w, 3), 246, np.uint8)
    cv2.rectangle(img, (24, 24), (180, 120), (80, 140, 240), -1)
    cv2.circle(img, (420, 220), 64, (60, 190, 130), -1)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("encode failed")
    buf.tofile(str(path))


def http(port: int, path: str, method: str = "GET", body=None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=8) as resp:
        return resp.status, resp.read()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="yt-selftest-"))
    images = tmp / "images"
    labels = tmp / "labels"
    prelabel = tmp / "prelabel"
    for d in (images, labels, prelabel):
        d.mkdir(parents=True)
    write_png(images / "demo.png")
    write_png(images / "pre.png")
    write_png(images / "txtonly.png", 320, 210)

    print("==> 加载模块")
    app = load_module("yt_annotator_app", ROOT / "annotator" / "app.py")
    print("  annotator/app.py ok")

    classes_file = tmp / "classes.json"
    app.CLS.save_to_disk([("panel", "面板")], classes_file)
    app.reload_classes(classes_file)

    print("==> 标注台数据层")
    state = app.State(
        labels_dir=labels, prelabel_dir=prelabel, raw_dir=images,
        thumbs_dir=tmp / ".thumbs", history_dir=tmp / ".history",
        classes_file=classes_file, manifest_path=tmp / "manifest.csv",
    )
    state.scan()
    check("扫描到 3 张图", len(state.order) == 3, str(state.order))

    box = {"id": 0, "x0": 10, "y0": 20, "x1": 210, "y1": 160,
           "origin": "manual", "conf": 1.0}
    saved = state.save_label("demo", {"boxes": [box], "reviewed": True})
    check("保存后 boxes=1", saved["boxes"] == 1, str(saved.get("boxes")))
    txt = (labels / "demo.txt").read_text(encoding="utf-8").strip().split()
    check("txt 有 5 列", len(txt) == 5, txt)
    cx, cy, bw, bh = (float(v) for v in txt[1:5])
    check("txt 坐标在 0~1", all(0 <= v <= 1 for v in (cx, cy, bw, bh)), txt)
    meta = json.loads((labels / "demo.json").read_text(encoding="utf-8"))
    check("json 像素坐标", meta["boxes"][0]["x0"] == 10.0, meta["boxes"][0])
    check("json reviewed", meta["reviewed"] is True, meta.get("reviewed"))

    loaded = state.load_label("demo")
    check("读回类别名", loaded["boxes"][0]["cls"] == "panel", loaded["boxes"][0])

    state.save_label("demo", {"boxes": [box], "reviewed": False})
    hist = state.list_history("demo")
    check("生成历史版本", len(hist) >= 1, str(len(hist)))

    result = state.replace_classes({
        "classes": [{"name": "button", "desc": "", "prev": "panel"}],
    })
    check("类别迁移成功", result["migrated"]["labels"]["boxes"] == 1,
          str(result.get("migrated")))
    loaded = state.load_label("demo")
    check("迁移后类名=button", loaded["boxes"][0]["cls"] == "button",
          loaded["boxes"][0])

    print("==> 预标注导入")
    # pre.png 的预标注（格式与 prelabel.py 一致）
    (prelabel / "pre.txt").write_text("0 0.300000 0.300000 0.200000 0.200000\n",
                                      encoding="utf-8")
    (prelabel / "pre.json").write_text(json.dumps({
        "image": str(images / "pre.png"), "size": [640, 420],
        "theme": "unknown", "page": "unknown", "tag": "images",
        "reviewed": False, "boxes": [{
            "cls": "button", "id": 0, "x0": 128, "y0": 84,
            "x1": 256, "y1": 168, "origin": "prelabel", "conf": 0.9,
        }],
    }, ensure_ascii=False), encoding="utf-8")
    copied = app.seed_labels(state, overwrite=False)
    check("seed 导入 1 个", copied == 1, str(copied))
    check("正式标注已生成", (labels / "pre.txt").exists())

    # 只给 txt 的样本，供试炼场测试 TXT 回退
    (labels / "txtonly.txt").write_text(
        "0 0.500000 0.500000 0.250000 0.200000\n", encoding="utf-8")

    print("==> 标注台 HTTP")
    srv = app.Server(("127.0.0.1", 0), app.Handler, state)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, body = http(port, "/api/meta")
        meta_http = json.loads(body)
        check("GET /api/meta 200", code == 200)
        check("meta 类别=button", meta_http["classes"][0]["name"] == "button",
              str(meta_http.get("classes")))

        code, body = http(port, "/api/label/demo")
        check("GET /api/label 200", code == 200)
        check("label 返回 1 个框", len(json.loads(body)["boxes"]) == 1)

        code, body = http(port, f"/api/ls?path={quote(str(images))}")
        listed = json.loads(body)
        check("GET /api/ls 列目录", listed.get("path") == str(images), listed.get("path"))

        code, body = http(port, "/api/dirs", "POST", {
            "images": str(images), "labels": str(labels),
            "prelabel": str(prelabel), "classes": str(classes_file),
        })
        check("POST /api/dirs 200", code == 200 and json.loads(body)["count"] == 3,
              body[:200])
    finally:
        srv.shutdown()
        srv.server_close()

    print("==> 试炼场")
    pg = load_module("yt_playground_server", ROOT / "playground" / "server.py")
    pg.load_gt_index(labels, images, classes_file)
    check("真值索引 3 条", len(pg._GT) == 3, str(list(pg._GT)))
    gt = pg.gt_for("demo", 320, 210)
    check("JSON 真值缩放", gt is not None and gt["boxes"][0]["x1"] == 105,
          str(gt and gt["boxes"]))
    gt_txt = pg.gt_for("txtonly", 160, 105)
    check("TXT 真值解析", gt_txt is not None and gt_txt["boxes"][0]["cls"] == "button",
          str(gt_txt))
    check("TXT 真值缩放", gt_txt is not None and gt_txt["boxes"][0]["x1"] == 100,
          str(gt_txt and gt_txt["boxes"]))

    classes = pg.load_class_names(ROOT / "data" / "classes.json")
    presets = pg.build_presets(classes)
    ids = {p["id"] for p in presets}
    group_presets = [p for p in presets if p["id"].startswith("group:")]
    covered = {name for p in group_presets for name in p["classes"]}
    expected_groups = {"group:nav", "group:chat", "group:search", "group:favorite", "group:moments", "group:friend_moments"}
    check("预设业务分组", expected_groups.issubset(ids), str(sorted(ids)))
    check("预设覆盖全部类别", covered == set(classes), f"covered={sorted(covered)} all={sorted(classes)}")

    runs = tmp / "runs" / "run-a" / "weights"
    runs.mkdir(parents=True)
    (runs / "best.pt").write_bytes(b"not-a-real-weight")
    found = pg.discover_weights([], tmp / "runs")
    check("发现权重", len(found) == 1 and "run-a" in found[0]["id"],
          str(found))

    print("==> prelabel.py 纯函数")
    pl = load_module("yt_prelabel", ROOT / "tools" / "prelabel.py")
    names = pl.model_class_names(type("M", (), {"names": {1: "b", 0: "a"}})())
    check("模型类别按 id 排序", names == ["a", "b"], str(names))
    check("相对路径", pl.rel_to_root(ROOT / "data") == "data",
          pl.rel_to_root(ROOT / "data"))

    shutil.rmtree(tmp, ignore_errors=True)
    print("=" * 52)
    print(f"通过 {PASS} 项，失败 {FAIL} 项")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
