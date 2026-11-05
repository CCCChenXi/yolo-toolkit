# 标注台（annotator）

一个本地的 YOLO 标注小站。标准库 HTTP + OpenCV，前端原生 HTML/CSS/JS，**没有 npm、没有打包、没有数据库**。

```powershell
python annotator\app.py --open
# http://127.0.0.1:8766/
```

---

## 1. 数据目录

默认都在仓库根目录的 `data/` 下，全部可以用参数改：

```text
data/
├── images/                 原图（可分子目录，子目录名 = 批次）
│   └── batch-a/
│       ├── 001.png
│       └── 002.png
├── labels/                 标注（stem 与图片一致）
│   ├── 001.txt             YOLO：class_id cx cy w h，归一化
│   └── 001.json            人读：像素坐标 / origin / conf / reviewed
├── prelabel/               可选：预标注（格式同 labels）
├── classes.json            类别定义（首次启动自动创建）
├── manifest.csv            可选：每张图的 theme / ui_page / tag
├── .history/               历史版本 + 类别迁移备份（自动）
└── .thumbs/                缩略图缓存（自动）
```

改目录：

```powershell
python annotator\app.py --images D:\dataset\images --labels D:\dataset\labels
```

> `--images` 和 `--raw` 是同一个参数；后者是旧名字，保留兼容。
> 字段级说明（txt / json / classes.json / 训练目录）见 [`data-format.md`](data-format.md)。

### 运行时切换目录（不用重启）

顶栏「文件夹」可以随时改：

```text
输入图片目录   已有图片所在目录，只读扫描，不复制
输出标注目录   标注写到哪，不存在会自动创建
预标注目录     可选，导入预标注时从这里读
类别文件       classes.json，换项目时一起换
```

每个输入框右边都有「浏览…」，点它会打开**网页内的目录浏览器**：
可以看盘符、进子目录、直接输入路径，不依赖 Windows 系统对话框，
远程桌面 / 无桌面会话下也能用。
切换后会自动重新扫描并刷新页面；图片本身不会被移动或改名。

适合：

- 图片在 D 盘、标注想放 E 盘；
- 同时维护多个数据集，不想每次重启换参数；
- 别人的数据集只读，不想往里写任何文件。

---

## 2. 第一次使用

1. 启动后点顶栏「＋ 图片」，选几张图（也可以直接拖进页面）。
2. 右栏「类别 → 管理」，把默认的 `object` 改成你的类别（可新增 / 删除 / 调顺序）。
3. 在画布上拖拽画框；按数字键切换类别。
4. 标完一张按 `R` 标记「已检查」，勾了「自动跳」会跳到下一张未检查。

类别顺序就是 YOLO 的 `class id`。**改类别请在界面里改**：保存时会按类别名把已有标注一起重映射，并先把整份标注备份到 `data/.history/_classes-<时间戳>/`。手改 `classes.json` 会让旧标注的 id 悄悄错位。

---

## 3. 预标注（可选）

预标注是「机器先粗标，人只做核对」，来源可以是规则、旧模型或别的工具。格式与正式标注完全一样：

```text
data/prelabel/001.txt
data/prelabel/001.json
```

### 用 YOLO 权重自动生成

> 不需要先标注几张。预标注是拿**已经训好的权重**批量推理，不是 few-shot；
> 只有完全没有权重时，才需要先手工标一批、训出第一版。

```powershell
python tools\prelabel.py `
  --weights runs\your-run\weights\best.pt `
  --images data\images `
  --out data\prelabel `
  --imgsz 960 --conf 0.25 --device cpu
```

产物：

- 每张图一个 `.txt`（YOLO 归一化）+ 一个 `.json`（像素坐标、`origin=prelabel`、`conf`、`method=yolo`）；
- 没有检测到目标的图也会写空文件，导入后可以明确看到「这张检查过了，是空的」；
- 已存在的预标注默认跳过，`--force` 覆盖。

类别对齐是硬要求：

- `data/classes.json` 不存在 → 按模型 `names` 自动创建；
- 存在但顺序 / 名字与模型不一致 → **直接中止，不写任何文件**。

### 导入

```powershell
# 已存在的标注不覆盖
python annotator\app.py --seed

# 覆盖已有标注
python annotator\app.py --seed-overwrite

# 用最新预标注刷新「没动过」的图（已检查 / 含手工框的跳过）
python annotator\app.py --sync-prelabel

# 只导入，不启动服务
python annotator\app.py --seed --seed-only
```

页面里更方便：顶栏「文件夹 → 导入预标注」，勾选「覆盖已有标注」或
「只刷新未检查的图」即可，导入完自动刷新。

界面上：

- **虚线框** = 预标注，还没人确认；
- **实线框** = 手工画 / 改过；
- `R` 标记已检查时，会同时把本图全部预标注确认掉（可 `Ctrl+Z` 撤回）。

没有 `data/prelabel/` 就纯手工标，其他功能不受影响。

---

## 4. 筛图与进度

左栏可以组合筛选：

```text
状态：全部 / 未检查 / 已检查 / 待确认预标注 / 有标注 / 无标注 / 低置信
类别：含某一类
主题：data/manifest.csv 的 theme，或 sidecar 里的 theme
分组：ui_page / page
批次：图片所在子目录名
关键词：文件名
```

`data/manifest.csv` 是可选的，列名：

```csv
file,theme,ui_page,tag
batch-a/001.png,light,chat,batch-a
```

缺列也能用：主题 / 分组会从 sidecar JSON 或目录名推断，显示为 `unknown`。

统计面板会给出：

- 每类实例数 / 图片数；
- 已检查 / 未检查；
- 低置信框数量；
- 按主题 / 分组 / 批次的完成度；
- 还没有任何标注的类别（训练时学不到）。

---

## 5. 快捷键

| 键 | 作用 |
| --- | --- |
| `A` / `D` | 上一张 / 下一张 |
| `← → ↑ ↓` | 微移选中框 1px；未选中时左右切图 |
| `N` | 下一张「未检查」 |
| `R` | 标记已检查（并确认本图全部预标注）/ 再按一次取消 |
| `Shift+R` | 同上 + 跳下一张 |
| `1–9 0 - = \` | 切换类别；选中框时批量改类 |
| 拖空白 | 画新框（当前类别） |
| 点框 / `Shift` 点 | 选中 / 多选；拖任一选中框 = 整组移动 |
| `B` / `H` / `M` | 画框 / 平移 / 框选 |
| `G` | 固定框大小开关（可连续铺同尺寸框） |
| `Ctrl+C / V / D` | 复制 / 粘贴 / 再复制一份 |
| `Ctrl+A` | 全选本图框 |
| `Del` | 删除选中框 |
| `Ctrl+Z` / `Ctrl+Shift+Z` | 撤回 / 重做 |
| `F` / `V` / `L` | 适应窗口 / 显隐框 / 显隐类名 |
| `Z` / `Shift+Z` | 放大到选中框 / 回到适应 |
| `Tab` | 全屏画布 |
| `?` | 全部快捷键 |

---

## 6. HTTP 接口

标注台没有鉴权，只监听 `127.0.0.1`。

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/api/meta` | 类别、目录、低置信阈值 |
| GET | `/api/images` | 图片清单 + 统计 |
| GET | `/api/stats` | 统计 |
| GET | `/api/label/<stem>` | 读一张图的标注 |
| POST | `/api/label/<stem>` | 保存标注 `{boxes, reviewed, note}` |
| GET | `/api/history/<stem>` | 历史版本列表 |
| POST | `/api/history/<stem>` | 回滚到某个版本 `{name}` |
| POST | `/api/classes` | 整份类别表 + 迁移 |
| POST | `/api/upload?batch=&name=` | body 是图片字节 |
| POST | `/api/dirs` | 切换目录 `{images, labels, prelabel?, classes?}` |
| POST | `/api/seed` | 导入预标注 `{overwrite?, sync?}` |
| GET | `/api/ls?kind=images\|labels\|prelabel\|classes&path=` | 列目录（网页目录浏览器） |
| POST | `/api/reload` | 重新扫描图片目录 + 重载类别 |
| GET | `/img/<stem>` | 原图 |
| GET | `/thumb/<stem>` | 缩略图 |

坐标一律是**原图像素**（不是归一化）。保存时服务端会做一次清洗：类 id 越界丢弃、坐标夹紧到图片内、零面积框丢弃，并返回 `dropped` 数量。

---

## 7. 实现要点

- **原子写**：先写 `.tmp` 再 `replace`，中途断电不会留下半个 JSON。
- **路径安全**：接口只接受 stem，图片必须存在于启动时扫描的索引里，拒绝路径穿越。
- **历史快照**：每次保存前给旧文件留一份，每张图最多 30 份，同一张图 60 秒内只留一份。
- **类别迁移**：按**类别名**而不是 id 对齐；删除的类别如果有框，默认**中止**并要求显式确认，避免误删。
- **缩略图**：按原图 mtime 失效，不重复解码。
- **中文路径**：用 `np.fromfile + cv2.imdecode`，绕开 Windows 上 `cv2.imread` 对非 ASCII 路径的失败。

---

## 8. 常见问题

**页面显示 0 张图？**
`data/images/` 是空的。点「＋ 图片」上传，或者用 `--images` 指到已有目录。

**改了类别，旧框错位？**
说明是手改了 `data/classes.json`。从 `data/.history/_classes-*` 恢复，然后在界面里重新保存类别。

**预标注导入后没变化？**
`--seed` 默认不覆盖已有标注；用 `--seed-overwrite` 或 `--sync-prelabel`。

**切换文件夹时提示「类别文件不存在」？**
旧版本会提示；现在不会了：文件不存在会按当前类别自动创建。
如果你填的路径没有写权限，才会退回「沿用当前类别」。

**端口被占用？**

```powershell
python annotator\app.py --port 8770
```

**图片是中文文件名，能读吗？**
能。读取和缩略图都走 `imdecode`，不依赖系统代码页。

**能多人同时标吗？**
不建议。它是单人本地工具，没有账号与并发编辑锁；两个人同时改同一张会互相覆盖。
