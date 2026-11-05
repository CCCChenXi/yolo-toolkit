# 数据格式

标注台写出的东西只有三类：

```text
data/
├── images/                 原图（不复制、不改名）
├── labels/<stem>.txt       YOLO 训练格式
├── labels/<stem>.json      人读元数据（标注台 / 试炼场用）
└── classes.json            类别定义（顺序 = class_id）
```

`<stem>` 是图片文件名去掉扩展名。例如 `001.png` 对应 `001.txt` 和 `001.json`。

---

## 1. `.txt`：YOLO 标准格式

每行一个框：

```text
class_id  cx  cy  w  h
```

示例：

```text
0 0.152000 0.384000 0.210000 0.060000
1 0.060000 0.272000 0.038000 0.052000
3 0.104833 0.071452 0.164556 0.066452
```

| 字段 | 含义 | 范围 |
| --- | --- | --- |
| `class_id` | 类别 id，等于 `classes.json` 里的数组下标 | `0 ~ N-1` |
| `cx` | 框中心 x / 图片宽 | `0 ~ 1` |
| `cy` | 框中心 y / 图片高 | `0 ~ 1` |
| `w` | 框宽 / 图片宽 | `0 ~ 1` |
| `h` | 框高 / 图片高 | `0 ~ 1` |

规则：

- 没有表头；
- 一张图可以有任意多行；
- **没有框时写入空文件**（0 字节），不是不生成；
- 坐标保留 6 位小数；
- 训练时 Ultralytics 直接读这个文件，不需要转换。

---

## 2. `.json`：人读元数据

```json
{
 "image": "data/images/batch/001.png",
 "size": [1280, 860],
 "theme": "light",
 "page": "chat",
 "tag": "batch",
 "reviewed": true,
 "reviewed_at": "2026-11-05 16:20:31",
 "updated_at": "2026-11-05 16:20:31",
 "boxes": [
  {
   "cls": "msg_input",
   "id": 6,
   "x0": 82.0,
   "y0": 712.0,
   "x1": 951.0,
   "y1": 799.0,
   "origin": "manual",
   "conf": 1.0
  }
 ],
 "note": ""
}
```

| 字段 | 说明 |
| --- | --- |
| `image` | 原图相对路径（相对仓库根目录），换机器时只作参考 |
| `size` | `[宽, 高]`，原图像素 |
| `theme` / `page` / `tag` | 筛图用的主题 / 分组 / 批次，可为 `unknown` |
| `reviewed` | 是否按过「已检查」 |
| `reviewed_at` | 标记已检查的时间 |
| `updated_at` | 最后一次保存时间 |
| `boxes` | 框列表 |
| `note` | 这张图的备注 |

每个框：

| 字段 | 说明 |
| --- | --- |
| `cls` | 类别名 |
| `id` | 类别 id |
| `x0, y0, x1, y1` | **原图像素**坐标（左上 / 右下） |
| `origin` | `manual`（手工画/改过）或 `prelabel`（模型或规则预标注） |
| `conf` | 置信度；手工框固定 `1.0` |
| `method` | 仅预标注：来源方法，例如 `yolo` |

> 注意坐标口径：`.txt` 是**归一化中心点 + 宽高**，`.json` 是**像素左上/右下**。两套都保存，互不替代。

预标注生成的 JSON 还会有：

```json
"model": "runs/your-run/weights/best.pt"
```

---

## 3. `classes.json`

```json
{
 "classes": [
  { "name": "session_item", "desc": "会话列表的一行" },
  { "name": "nav_tab", "desc": "左侧导航栏图标" },
  { "name": "search_entry", "desc": "搜索框" }
 ],
 "updated_at": "2026-11-05 16:20:31"
}
```

**数组顺序就是 class_id**：

```text
session_item    → 0
nav_tab         → 1
search_entry    → 2
```

操作约束：

- 增删改名请用标注台「类别 → 管理」；
- 保存时会按**类别名**迁移已有 `.txt` / `.json`，并备份到 `data/.history/_classes-*`；
- 手改顺序而不迁移 = 让所有旧框错类，不要这么干。

`prelabel.py` 会校验模型 `names` 和这份文件是否一致，不一致直接中止。

---

## 4. 辅助文件（不参与训练）

```text
data/.history/<stem>/20261105-162031.json   每张图的历史快照（最多 30 份）
data/.history/_classes-<时间>/              类别迁移前的整份备份
data/.thumbs/<stem>.jpg                     缩略图缓存
```

可以随时删除 `.thumbs`，会自动重建；`.history` 删了就失去回滚能力。

---

## 5. 接入 Ultralytics 训练

### 5.1 目录要求

Ultralytics 默认按「图片路径里的 `images` 替换成 `labels`」找标签：

```text
dataset/
├── images/
│   ├── train/001.png
│   └── val/002.png
├── labels/
│   ├── train/001.txt
│   └── val/002.txt
└── data.yaml
```

所以：

| 图片位置 | 标签应该在哪 |
| --- | --- |
| `data/images/001.png` | `data/labels/001.txt` ✅ |
| `data/images/batch-a/001.png` | `data/labels/batch-a/001.txt` ⚠️ 需要镜像子目录 |
| `data/images/batch-a/001.png` + `data/labels/001.txt` | ❌ 训练时找不到 |

标注台的标签是**平铺**的 `data/labels/<stem>.txt`，上传图片却会放到 `data/images/<批次>/`。
如果图片在子目录里，训练前要把标签也放进同名子目录，或者把图片摊平。

### 5.2 `data.yaml`

```yaml
path: D:/dataset
train: images/train
val: images/val

names:
  0: session_item
  1: nav_tab
  2: search_entry
  3: chat_title
  4: msg_bubble_other
  5: msg_bubble_self
  6: msg_input
  7: send_button
```

`names` 的顺序必须和 `classes.json` 完全一致。

### 5.3 训练

```powershell
yolo detect train `
  data=D:/dataset/data.yaml `
  model=yolo11n.pt `
  imgsz=960 `
  epochs=100 `
  batch=8
```

UI 场景建议关掉会破坏结构的增强：

```text
mosaic=0  degrees=0  perspective=0  fliplr=0
```

### 5.4 训练完回来验收

```powershell
python playground\server.py --open --runs D:\dataset\runs --device cpu
```

试炼场会自动发现 `runs/*/weights/best.pt`，上传一张文件名与标注一致的图，
就能看到「预测 vs 人工标注」的漏检 / 误检 / P / R。

---

## 6. 常见坑

**框的位置整体偏移？**
检查是不是把 `.json` 的像素坐标当成了归一化坐标，或者反过来。

**训练时提示找不到 labels？**
看图是不是在 `images/<子目录>/` 下，而标签平铺在 `labels/` 根目录。需要镜像子目录。

**导入预标注后框全没了？**
`classes.json` 和模型 `names` 顺序不一致。`prelabel.py` 会拦一次，但如果你手工改过 `classes.json` 就会漏过。

**空标注文件要不要留？**
要。它表示「这张图确认过，确实没有目标」，训练时也是有效的负样本。

**`.json` 能删吗？**
能。训练只用 `.txt`；删掉 `.json` 会失去标注台的历史来源、`reviewed` 状态和试炼场的真值对照。
