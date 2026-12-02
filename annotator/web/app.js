'use strict';

/* ============================================================================
 * YOLO 标注台（无构建步骤的原生 JS）
 *
 * 设计取舍
 * --------
 * - 画布用 canvas 而不是 DOM 框：一张图常有 40+ 框，DOM 更卡，且拖拽时
 *   transform 与像素坐标容易脱节；canvas 只有一份坐标真相（图片像素）。
 * - 类别颜色只是「界面辅助」，与数据无任何关系；真正的事实源是 tools/classes.py。
 * - 所有改动自动保存（650ms 防抖）。标注工具最怕「以为存了其实没存」。
 * - 预标注框画虚线：一眼看出「这些还没人确认过」。
 * ========================================================================== */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const nowMs = () => performance.now();

const PALETTE = [
  '#5b8ff9', '#61ddaa', '#93a4c4', '#f6bd16', '#9d8bff',
  '#f08a24', '#2ecc71', '#ff9d4d', '#e8684a', '#ff6d75',
  '#7cc4ff', '#b6b9c4', '#c9a227',
];

/* 键位 → class id：1..9 → 0..8，0 → 9，- → 10，= → 11，\ → 12。
   实际只用前 N 个（N = 当前类别数），多出来的键在 keydown 里会被忽略。 */
const KEY_CLASS = {
  '1': 0, '2': 1, '3': 2, '4': 3, '5': 4, '6': 5, '7': 6,
  '8': 7, '9': 8, '0': 9, '-': 10, '=': 11, '\\': 12,
};
const CLASS_KEY = Object.fromEntries(Object.entries(KEY_CLASS).map(([k, v]) => [v, k]));

const STORE = {
  autoNext: 'wv.annot.autoNext',
  lastStem: 'wv.annot.lastStem',
  curClass: 'wv.annot.curClass',
  view: 'wv.annot.view',
  fixedOn: 'wv.annot.fixedOn',
  fixedW: 'wv.annot.fixedW',
  fixedH: 'wv.annot.fixedH',
};

const S = {
  classes: [],
  images: [],
  byStem: new Map(),
  filtered: [],
  lowThr: 0.7,
  labelsDir: '',

  view: localStorage.getItem(STORE.view) === 'browse' ? 'browse' : 'annotate',
  stem: null,
  img: null, iw: 0, ih: 0,
  ready: false,
  boxes: [], sel: -1, selSet: new Set(),
  tool: ['draw', 'marquee', 'pan'].includes(localStorage.getItem('wv.annot.tool'))
    ? localStorage.getItem('wv.annot.tool') : 'draw',
  clipboard: null,
  curClass: clamp(parseInt(localStorage.getItem(STORE.curClass) || '0', 10) || 0, 0, 12),
  hidden: new Set(),
  reviewed: false,
  note: '',

  // 固定框大小：开了之后在空白处单击就放一个同尺寸的框（会话列表行很适合）
  fixed: {
    on: localStorage.getItem(STORE.fixedOn) === '1',
    w: Math.max(0, parseInt(localStorage.getItem(STORE.fixedW) || '0', 10) || 0),
    h: Math.max(0, parseInt(localStorage.getItem(STORE.fixedH) || '0', 10) || 0),
  },
  hover: null,
  marqueeHits: null,

  zoom: 1, panX: 0, panY: 0,
  showLabels: true, showBoxes: true,
  autoNext: localStorage.getItem(STORE.autoNext) !== '0',

  dirty: false, rev: 0, saveTimer: 0, savePromise: null, saveQueued: false,
  undo: [], redo: [], nudge: { t: 0, stem: '' },
  initial: null,           // 打开这张图时的标注快照（「重置本图」回这里）

  drag: null, spaceDown: false,
  loadSeq: 0,
  rowEls: new Map(),
  cardEls: new Map(),
  filters: { state: 'all', cls: 'all', theme: 'all', page: 'all', tag: 'all', q: '' },
  imagesDir: '', labelsDir: '', prelabelDir: '', classesFile: '',
};

let dpr = 1;
const cv = $('#cv');
const ctx = cv.getContext('2d');

/* ---------------------------------------------------------------- 小工具 */

function setSel(i, opts = {}) {
  if (i === undefined || i === null || i < 0) {
    S.sel = -1;
    S.selSet = new Set();
    return;
  }
  if (opts.add) {
    if (S.selSet.has(i)) {
      S.selSet.delete(i);
      if (S.sel === i) {
        const rest = [...S.selSet];
        S.sel = rest.length ? rest[rest.length - 1] : -1;
      }
      return;
    }
    S.selSet.add(i);
    S.sel = i;
    return;
  }
  if (opts.extend && S.sel >= 0) {
    S.selSet.add(S.sel);
    S.selSet.add(i);
    S.sel = i;
    return;
  }
  S.sel = i;
  S.selSet = new Set([i]);
}

function isSelected(i) {
  return i === S.sel || S.selSet.has(i);
}

function selIndices() {
  const out = [...S.selSet].filter((i) => i >= 0 && i < S.boxes.length);
  if (S.sel >= 0 && !out.includes(S.sel)) out.push(S.sel);
  return out.sort((a, b) => a - b);
}

function selBoxes() {
  return selIndices().map((i) => S.boxes[i]).filter(Boolean);
}

function toast(text, bad = false, ms = 2600) {
  const el = $('#toast');
  el.textContent = text;
  el.className = 'toast' + (bad ? ' bad' : '');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add('hidden'), ms);
}

function setSaveState(state) {
  const el = $('#saveState');
  const map = {
    saved: ['ok', '已保存'],
    saving: ['saving', '保存中…'],
    unsaved: ['unsaved', '未保存'],
    error: ['error', '保存失败'],
  };
  const [cls, text] = map[state] || map.saved;
  el.className = 'save ' + cls;
  el.textContent = text;
}

function classColor(id) { return PALETTE[id % PALETTE.length]; }
function className(id) {
  const c = S.classes.find((x) => x.id === id);
  return c ? c.name : String(id);
}

async function api(path, opts = {}) {
  const init = { method: opts.method || 'GET', headers: {} };
  if (opts.body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(opts.body);
  }
  const res = await fetch(path, init);
  let data = null;
  try { data = await res.json(); } catch (_) { /* 非 JSON */ }
  if (!res.ok) {
    const msg = (data && data.error) || `${res.status} ${res.statusText}`;
    throw new Error(msg);
  }
  return data;
}

function entryTheme(it) {
  return it.theme === 'light' ? '浅色' : it.theme === 'dark' ? '深色' : '未记录';
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}

function kbText(n) {
  if (!n) return '';
  return n >= 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
}

function chip(text, cls = '') {
  const s = document.createElement('span');
  s.className = 'chip ' + cls;
  s.textContent = text;
  return s;
}

/* ---------------------------------------------------------------- 启动 */

const scopedTag = new URLSearchParams(location.search).get('tag') || '';

function visibleImages(images) {
  return scopedTag ? images.filter((it) => it.tag === scopedTag) : images;
}

async function boot() {
  bindChrome();
  try {
    const meta = await api('/api/meta');
    S.classes = meta.classes;
    S.lowThr = meta.low_conf_threshold ?? 0.7;
    S.labelsDir = meta.labels_dir;
    S.imagesDir = meta.raw_dir || '';
    S.prelabelDir = meta.prelabel_dir || '';
    S.classesFile = meta.classes_file || '';

    const data = await api('/api/images');
    S.images = visibleImages(data.images);
    S.byStem = new Map(S.images.map((it) => [it.stem, it]));
    S.lowThr = data.low_conf_threshold ?? S.lowThr;

    buildClassFilter();
    buildFacets();
    buildClassPanel();
    bindCanvas();
    bindKeys();
    applyFilters({ keepScroll: false });
    updateBrand();

    const hashStem = decodeURIComponent(location.hash.slice(1) || '');
    const lastStem = localStorage.getItem(STORE.lastStem) || '';
    const startStem = [hashStem, lastStem, (S.filtered[0] || S.images[0] || {}).stem]
      .find((s) => s && S.byStem.has(s));
    if (startStem) await loadImage(startStem);
    setView(S.view, { silent: true });
    setTool(S.tool, { silent: true });
    syncFixedUi();
    updateProgress();
  } catch (err) {
    $('#list').innerHTML = '';
    const box = document.createElement('div');
    box.className = 'empty';
    box.textContent = '初始化失败：' + err.message;
    $('#list').appendChild(box);
    toast('初始化失败：' + err.message, true, 8000);
  }
  window.__annot = {
    S, api, loadImage, applyFilters, saveNow, refreshData,
    openUpload, openClasses, setFixed, toggleFixed, fixedPlaceAt, placeFixedBox,
  };
}

/** 重新拉一遍索引（上传 / 改类别 / 外部新增图片后调用）。 */
async function refreshData() {
  const data = await api('/api/images');
  S.classes = data.classes || S.classes;
  S.images = visibleImages(data.images);
  S.byStem = new Map(S.images.map((it) => [it.stem, it]));
  S.lowThr = data.low_conf_threshold ?? S.lowThr;
  S.labelsDir = data.labels_dir || S.labelsDir;
  S.imagesDir = data.raw_dir || S.imagesDir;
  if (S.curClass >= S.classes.length) S.curClass = 0;
  for (const id of [...S.hidden]) if (id >= S.classes.length) S.hidden.delete(id);
  buildClassFilter();
  buildFacets();
  renderCurClass();
  renderClasses();
  applyFilters({ keepScroll: false });
  updateBrand();
}

function updateBrand() {
  const sub = $('#brandSub');
  if (sub) sub.textContent = `${S.images.length} 张 · ${S.classes.length} 类`;
}

function bindChrome() {
  $('#fState').addEventListener('change', (e) => { S.filters.state = e.target.value; applyFilters(); });
  $('#fCls').addEventListener('change', (e) => { S.filters.cls = e.target.value; applyFilters(); });
  $('#fTheme').addEventListener('change', (e) => { S.filters.theme = e.target.value; applyFilters(); });
  $('#fPage').addEventListener('change', (e) => { S.filters.page = e.target.value; applyFilters(); });
  $('#fTag').addEventListener('change', (e) => { S.filters.tag = e.target.value; applyFilters(); });

  let qTimer = 0;
  $('#fQ').addEventListener('input', (e) => {
    clearTimeout(qTimer);
    qTimer = setTimeout(() => { S.filters.q = e.target.value.trim(); applyFilters(); }, 160);
  });

  $$('#viewSeg button').forEach((b) => {
    b.addEventListener('click', () => setView(b.dataset.view));
  });

  $$('#toolSeg button').forEach((b) => {
    b.addEventListener('click', () => setTool(b.dataset.tool));
  });
  $('#btnAccept').addEventListener('click', () => acceptPrelabels());
  $('#btnHistory').addEventListener('click', openHistory);

  $('#zIn').addEventListener('click', () => zoomStep(1.25));
  $('#zOut').addEventListener('click', () => zoomStep(1 / 1.25));
  $('#zFit').addEventListener('click', () => { S.zoom = 1; S.panX = 0; S.panY = 0; scheduleDraw(); });
  $('#zOne').addEventListener('click', () => zoomOneToOne());

  $('#tLabels').addEventListener('change', (e) => { S.showLabels = e.target.checked; scheduleDraw(); });
  $('#tBoxes').addEventListener('change', (e) => { S.showBoxes = e.target.checked; scheduleDraw(); });
  $('#tAutoNext').checked = S.autoNext;
  $('#tAutoNext').addEventListener('change', (e) => {
    S.autoNext = e.target.checked;
    localStorage.setItem(STORE.autoNext, S.autoNext ? '1' : '0');
  });

  $('#btnReviewed').addEventListener('click', () => toggleReviewed());
  $('#btnStats').addEventListener('click', openStats);
  $('#btnHelp').addEventListener('click', openHelp);
  $('#btnUpload').addEventListener('click', openUpload);
  $('#btnDirs').addEventListener('click', openDirs);
  $('#btnClasses').addEventListener('click', openClasses);
  $('#btnUndo').addEventListener('click', undo);
  $('#btnRedo').addEventListener('click', redo);
  $('#btnReset').addEventListener('click', resetImage);
  $('#modalClose').addEventListener('click', closeModal);
  $('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') closeModal(); });

  // 固定框大小
  $('#fixToggle').addEventListener('click', () => toggleFixed());
  $('#fixPick').addEventListener('click', pickFixedFromSelection);
  for (const id of ['#fixW', '#fixH']) {
    $(id).addEventListener('input', () => readFixedInputs(true));
    $(id).addEventListener('change', () => readFixedInputs(true));
  }

  // 拖文件到页面任何地方都不该把页面导航走（只有上传弹窗会接住）
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());

  $('#tLeft').addEventListener('click', () => document.body.classList.toggle('l-open'));
  $('#tRight').addEventListener('click', () => document.body.classList.toggle('r-open'));

  window.addEventListener('beforeunload', () => { if (S.dirty) beaconSave(); });
  window.addEventListener('resize', fitCanvas);

  if ('ResizeObserver' in window) {
    new ResizeObserver(() => fitCanvas()).observe($('#stage'));
  }
}

function buildClassFilter() {
  const sel = $('#fCls');
  const cur = S.filters.cls;
  sel.innerHTML = '';
  const all = el('option', '', '全部类别');
  all.value = 'all';
  sel.appendChild(all);
  S.classes.forEach((c) => {
    const o = el('option', '', '含 ' + c.name);
    o.value = String(c.id);
    sel.appendChild(o);
  });
  const keep = S.classes.some((c) => String(c.id) === cur);
  sel.value = keep ? cur : 'all';
  S.filters.cls = sel.value;
}

/** 把某个维度（theme / page / tag）的实际取值统计出来，按数量倒序。 */
function facetValues(key) {
  const m = new Map();
  for (const it of S.images) {
    const v = it[key] === undefined || it[key] === null ? '' : String(it[key]);
    m.set(v, (m.get(v) || 0) + 1);
  }
  return [...m.entries()].sort((a, b) =>
    b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
}

function rebuildSelect(sel, allLabel, entries, labelFn) {
  const cur = sel.value || 'all';
  sel.innerHTML = '';
  const all = el('option', '', allLabel);
  all.value = 'all';
  sel.appendChild(all);
  let kept = false;
  for (const [v, n] of entries) {
    const o = el('option', '', `${labelFn ? labelFn(v) : (v || '未记录')}（${n}）`);
    o.value = v;
    sel.appendChild(o);
    if (v === cur) kept = true;
  }
  sel.value = kept ? cur : 'all';
  return sel.value;
}

/** 主题 / 页面 / 批次都按**实际数据**生成选项 —— 换个数据集（或传新图）不用改代码。 */
function buildFacets() {
  S.filters.theme = rebuildSelect($('#fTheme'), '全部主题', facetValues('theme'),
    (v) => entryTheme({ theme: v }));
  S.filters.page = rebuildSelect($('#fPage'), '全部页面', facetValues('page'));
  S.filters.tag = rebuildSelect($('#fTag'), '全部批次', facetValues('tag'));
}

/* ---------------------------------------------------------------- 筛选 + 列表 */

function matches(it) {
  const f = S.filters;
  switch (f.state) {
    case 'unreviewed': if (it.reviewed) return false; break;
    case 'reviewed': if (!it.reviewed) return false; break;
    case 'low': if (!it.low) return false; break;
    case 'pending': if (!it.pending) return false; break;
    case 'manual': if (!it.manual) return false; break;
    case 'empty': if (!(it.has_label && it.boxes === 0)) return false; break;
    case 'unlabeled': if (it.has_label) return false; break;
    default: break;
  }
  if (f.cls !== 'all' && !(it.cls_ids || []).includes(Number(f.cls))) return false;
  if (f.theme !== 'all' && it.theme !== f.theme) return false;
  if (f.page !== 'all' && it.page !== f.page) return false;
  if (f.tag !== 'all' && it.tag !== f.tag) return false;
  if (f.q && !it.name.toLowerCase().includes(f.q.toLowerCase())) return false;
  return true;
}

function applyFilters(opts = {}) {
  S.filtered = S.images.filter(matches);
  renderList(opts);
  renderGallery();
  updateProgress();
  $('#listEmpty').classList.toggle('hidden', S.filtered.length > 0);
  if (S.view === 'browse') {
    $('#stageInfo').textContent = `${S.filtered.length} 张符合条件的图 · 点缩略图进入标注`;
  }
}

function renderList(opts = {}) {
  const list = $('#list');
  list.innerHTML = '';
  S.rowEls.clear();
  const frag = document.createDocumentFragment();
  for (const it of S.filtered) frag.appendChild(rowEl(it));
  list.appendChild(frag);
  if (opts.keepScroll !== false && S.stem) scrollRowIntoView(S.stem);
}

function rowEl(it) {
  const el = document.createElement('div');
  el.className = 'row' + (it.stem === S.stem ? ' on' : '') + (it.reviewed ? ' reviewed' : '');
  el.dataset.stem = it.stem;
  el.tabIndex = 0;
  el.setAttribute('role', 'option');
  el.setAttribute('aria-selected', it.stem === S.stem ? 'true' : 'false');

  const thumb = document.createElement('div');
  thumb.className = 'thumb';
  const img = document.createElement('img');
  img.loading = 'lazy';
  img.alt = '';
  img.src = `/thumb/${encodeURIComponent(it.stem)}?v=${it.mtime}`;
  const badge = document.createElement('span');
  badge.className = 'badge' + (it.low ? ' low' : '');
  badge.textContent = it.has_label ? String(it.boxes) : '—';
  if (it.low) badge.title = `${it.low} 个低置信度框待确认`;
  thumb.append(img, badge);

  const meta = document.createElement('div');
  meta.className = 'meta';
  const nm = document.createElement('div');
  nm.className = 'nm';
  nm.textContent = it.name.replace(/\.png$/, '');
  nm.title = it.name;
  const tags = document.createElement('div');
  tags.className = 'tags';
  tags.append(
    chip(entryTheme(it), it.theme === 'dark' ? 'dark' : it.theme === 'light' ? 'light' : ''),
    chip(it.page),
  );
  if (it.pending) tags.append(chip(`待确认 ${it.pending}`, it.low ? 'warn' : ''));
  if (!it.has_label) tags.append(chip('未导入', 'bad'));
  meta.append(nm, tags);

  const done = document.createElement('i');
  done.className = 'done';
  done.textContent = '✓';
  done.title = '已检查';

  el.append(thumb, meta, done);
  el.addEventListener('click', () => loadImage(it.stem));
  el.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); loadImage(it.stem); }
  });
  S.rowEls.set(it.stem, el);
  return el;
}

function updateRow(it) {
  const el = S.rowEls.get(it.stem);
  if (!el) return;
  el.classList.toggle('reviewed', !!it.reviewed);
  const badge = $('.badge', el);
  if (badge) {
    badge.textContent = it.has_label ? String(it.boxes) : '—';
    badge.classList.toggle('low', !!it.low);
    badge.title = it.low ? `${it.low} 个低置信度框待确认` : '';
  }
  const tags = $('.tags', el);
  if (tags) {
    const old = $('.chip.warn', tags) || [...tags.querySelectorAll('.chip')].find((c) => c.textContent.startsWith('待确认'));
    if (old) old.remove();
    if (it.pending) tags.append(chip(`待确认 ${it.pending}`, it.low ? 'warn' : ''));
  }
}

function scrollRowIntoView(stem) {
  const el = S.rowEls.get(stem);
  const list = $('#list');
  if (!el || !list) return;
  // 手工算，不用 scrollIntoView：页面本身 overflow:hidden，
  // scrollIntoView 可能去滚别的祖先容器，结果行仍然看不见。
  const lr = list.getBoundingClientRect();
  const er = el.getBoundingClientRect();
  if (er.top < lr.top) list.scrollTop += er.top - lr.top - 6;
  else if (er.bottom > lr.bottom) list.scrollTop += er.bottom - lr.bottom + 6;
}

function setActiveRow() {
  for (const [stem, el] of S.rowEls) {
    const on = stem === S.stem;
    el.classList.toggle('on', on);
    el.setAttribute('aria-selected', on ? 'true' : 'false');
  }
  scrollRowIntoView(S.stem);
}

function updateProgress() {
  const total = S.images.length;
  const reviewed = S.images.filter((it) => it.reviewed).length;
  $('#progBar').style.width = total ? `${(reviewed / total) * 100}%` : '0%';
  $('#progText').textContent = `${reviewed} / ${total} 已检查`;
}

/* ---------------------------------------------------------------- 浏览网格 */

function setView(view, opts = {}) {
  S.view = view === 'browse' ? 'browse' : 'annotate';
  localStorage.setItem(STORE.view, S.view);
  $$('#viewSeg button').forEach((b) => b.classList.toggle('on', b.dataset.view === S.view));
  $('#stage').classList.toggle('hidden', S.view !== 'annotate');
  $('#gallery').classList.toggle('hidden', S.view !== 'browse');
  $('#stageHelp').classList.toggle('hidden', S.view !== 'annotate');
  $('.zoomgrp').classList.toggle('hidden', S.view !== 'annotate');
  $('#tLabels').closest('.chk').classList.toggle('hidden', S.view !== 'annotate');
  $('#tBoxes').closest('.chk').classList.toggle('hidden', S.view !== 'annotate');
  if (S.view === 'browse') {
    renderGallery();
    $('#stageInfo').textContent = `${S.filtered.length} 张符合条件的图 · 点缩略图进入标注`;
  } else {
    fitCanvas();
    if (!opts.silent) updateStageInfo();
  }
}

function setTool(tool, opts = {}) {
  S.tool = ['draw', 'marquee', 'pan'].includes(tool) ? tool : 'draw';
  localStorage.setItem('wv.annot.tool', S.tool);
  $$('#toolSeg button').forEach((b) => b.classList.toggle('on', b.dataset.tool === S.tool));
  cv.style.cursor = S.tool === 'pan' ? 'grab' : 'crosshair';
  if (S.tool !== 'marquee' && S.marqueeHits) { S.marqueeHits = null; scheduleDraw(); }
  updateStageHint();
  if (!opts.silent) {
    toast(
      S.tool === 'pan' ? '平移模式：拖动或滚轮移动画布（按 B / M 切回）'
        : S.tool === 'marquee' ? '框选模式：拖一个矩形圈住要选的框（Shift+拖可累加，Del 批量删）'
          : '画框模式：拖空白新建（按 M 框选、H 平移）');
  }
}

/** 画布左下角那行提示：固定框 / 框选 / 默认三套文案。 */
function updateStageHint() {
  const el = $('#stageHelp');
  if (!el) return;
  if (S.fixed.on && S.tool === 'draw') {
    el.textContent = `固定 ${S.fixed.w}×${S.fixed.h}：单击放 1 个（框心=光标） · 按住往下拖铺一排 · Ctrl+单击=选已有框 · G 关闭`;
  } else if (S.tool === 'marquee') {
    el.textContent = '框选：拖矩形圈住框 · Shift+拖累加 · 点框微调 · Del 批量删';
  } else if (S.tool === 'pan') {
    el.textContent = '平移：拖动或滚轮移动画布 · 空格/中键随时可拖';
  } else {
    el.textContent = '滚轮平移 · Ctrl+滚轮缩放 · 空格/中键拖动 · 拖空白画框 · Shift+拖框选';
  }
}

function renderGallery() {
  const wrap = $('#gallery');
  wrap.innerHTML = '';
  S.cardEls.clear();
  if (!S.filtered.length) {
    const d = document.createElement('div');
    d.className = 'empty';
    d.textContent = '没有符合条件的图';
    wrap.appendChild(d);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const it of S.filtered) frag.appendChild(cardEl(it));
  wrap.appendChild(frag);
}

function cardEl(it) {
  const el = document.createElement('div');
  el.className = 'gitem' + (it.stem === S.stem ? ' on' : '') + (it.reviewed ? ' reviewed' : '');
  el.dataset.stem = it.stem;
  el.tabIndex = 0;

  const thumb = document.createElement('div');
  thumb.className = 'gthumb';
  const img = document.createElement('img');
  img.loading = 'lazy';
  img.alt = '';
  img.src = `/thumb/${encodeURIComponent(it.stem)}?v=${it.mtime}`;
  const cnt = document.createElement('span');
  cnt.className = 'gcount' + (it.low ? ' low' : '');
  cnt.textContent = it.has_label ? `${it.boxes} 框` : '未导入';
  const done = document.createElement('span');
  done.className = 'gdone';
  done.textContent = '✓';
  thumb.append(img, cnt, done);

  const meta = document.createElement('div');
  meta.className = 'gmeta';
  const name = document.createElement('div');
  name.className = 'gname';
  name.textContent = it.name.replace(/\.png$/, '');
  name.title = it.name;
  const tags = document.createElement('div');
  tags.className = 'gtags';
  tags.append(chip(entryTheme(it), it.theme === 'dark' ? 'dark' : 'light'), chip(it.page));
  meta.append(name, tags);

  el.append(thumb, meta);
  el.addEventListener('click', () => { setView('annotate'); loadImage(it.stem); });
  el.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); setView('annotate'); loadImage(it.stem); }
  });
  S.cardEls.set(it.stem, el);
  return el;
}

/* ---------------------------------------------------------------- 加载图片 */

function preload(stem) {
  const it = S.byStem.get(stem);
  if (!it) return;
  const im = new Image();
  im.src = `/img/${encodeURIComponent(stem)}?v=${it.mtime}`;
}

function preloadNeighbors() {
  const list = S.filtered.length ? S.filtered : S.images;
  const i = list.findIndex((x) => x.stem === S.stem);
  if (i < 0) return;
  if (list[i + 1]) preload(list[i + 1].stem);
  if (list[i - 1]) preload(list[i - 1].stem);
}

async function loadImage(stem) {
  if (!S.byStem.has(stem)) return;
  if (stem === S.stem && S.img) return;
  await flushSave();

  const seq = ++S.loadSeq;
  S.stem = stem;
  // ⚠️ 立刻清空并上锁：图片与标注都还没到，这期间任何编辑/保存都会把
  // 上一张的框写到新图上（会静默毁数据）。S.ready=false 期间所有编辑入口直接 return。
  S.ready = false;
  S.img = null;
  S.boxes = [];
  setSel(-1);
  S.undo = [];
  S.redo = [];
  S.initial = null;
  history.replaceState(null, '', '#' + encodeURIComponent(stem));
  localStorage.setItem(STORE.lastStem, stem);

  const it = S.byStem.get(stem);
  updateHeader();
  setActiveRow();
  highlightCard(stem);
  renderRight();
  scheduleDraw();

  const source = new Image();
  try {
    await new Promise((resolve, reject) => {
      source.onload = resolve;
      source.onerror = () => reject(new Error('图片解码失败'));
      source.src = `/img/${encodeURIComponent(stem)}?v=${it.mtime}`;
    });
  } catch (err) {
    if (seq === S.loadSeq) toast('图片加载失败：' + it.name, true);
    return;
  }
  if (seq !== S.loadSeq) return;

  S.img = source;
  S.iw = source.naturalWidth;
  S.ih = source.naturalHeight;
  fitCanvas();

  try {
    const data = await api('/api/label/' + encodeURIComponent(stem));
    if (seq !== S.loadSeq) return;
    S.boxes = (data.boxes || []).map(normalizeBox);
    S.reviewed = !!data.reviewed;
    S.note = data.note || '';
    S.initial = JSON.stringify(serializeBoxes());
    S.ready = true;
    renderAll();
    preloadNeighbors();
  } catch (err) {
    if (seq !== S.loadSeq) return;
    // 读不到标注时**保持只读**：宁可不能编辑，也不能拿空框覆盖掉已有标注。
    S.ready = false;
    renderAll();
    toast('读取标注失败（已锁定编辑）：' + err.message, true, 6000);
  }
}

function normalizeBox(b) {
  const id = Number(b.id);
  return {
    id,
    cls: className(id) || b.cls,
    x0: Number(b.x0), y0: Number(b.y0), x1: Number(b.x1), y1: Number(b.y1),
    origin: b.origin === 'prelabel' ? 'prelabel' : 'manual',
    conf: Number.isFinite(Number(b.conf)) ? Number(b.conf) : 1,
  };
}

function highlightCard(stem) {
  for (const [s, el] of S.cardEls) el.classList.toggle('on', s === stem);
}

function updateHeader() {
  const it = S.byStem.get(S.stem);
  const chips = $('#curChips');
  chips.innerHTML = '';
  if (!it) {
    $('#curName').textContent = '选择一张图开始';
    return;
  }
  $('#curName').textContent = it.name;
  $('#curName').title = it.name;
  chips.append(
    chip(entryTheme(it), it.theme === 'dark' ? 'dark' : 'light'),
    chip(it.page),
    chip(`${it.w}×${it.h}`),
  );
  if (!it.has_label) chips.append(chip('未导入标注', 'bad'));
  updateReviewedBtn();
}

function updateReviewedBtn() {
  const btn = $('#btnReviewed');
  btn.classList.toggle('is-reviewed', S.reviewed);
  $('#btnReviewedText').textContent = S.reviewed ? '已检查' : '标记已检查';
  btn.title = S.reviewed
    ? '这张图已检查（再点一次取消标记；已确认的框不会变回虚线）· R'
    : '标记这张图已检查，并**同时确认本图全部待确认的预标注**（虚线 → 实线，可 Ctrl+Z 撤回）· R';
}

function updateStageInfo() {
  if (S.view !== 'annotate') return;
  const info = $('#stageInfo');
  if (!S.stem) { info.textContent = ''; return; }
  if (!S.ready) { info.textContent = '载入标注…'; return; }
  const pending = pendingCount();
  const low = S.boxes.filter((b) => b.origin === 'prelabel' && b.conf < S.lowThr).length;
  const manual = S.boxes.filter((b) => b.origin === 'manual').length;
  const parts = [`<b>${S.boxes.length}</b> 个框`];
  if (pending) parts.push(`<span style="color:#e8bf74">${pending} 个待确认</span>`);
  if (low) parts.push(`<span style="color:#e8bf74">低置信 ${low}</span>`);
  if (manual) parts.push(`${manual} 个手工`);
  info.innerHTML = parts.join(' · ');
  $('#btnAccept').disabled = pending === 0;
}

/* ---------------------------------------------------------------- 画布绘制 */

function fitCanvas() {
  const stage = $('#stage');
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pw = Math.max(1, Math.round(w * dpr));
  const ph = Math.max(1, Math.round(h * dpr));
  if (cv.width !== pw || cv.height !== ph) {
    cv.width = pw;
    cv.height = ph;
  }
  scheduleDraw();
}

function view() {
  const stage = $('#stage');
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  const pad = 18;
  const fit = S.iw && S.ih
    ? Math.min((cw - pad * 2) / S.iw, (ch - pad * 2) / S.ih)
    : 1;
  const scale = fit * S.zoom;
  const ox = (cw - S.iw * scale) / 2 + S.panX;
  const oy = (ch - S.ih * scale) / 2 + S.panY;
  return { cw, ch, fit, scale, ox, oy };
}

let drawQueued = false;
function scheduleDraw() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => { drawQueued = false; draw(); });
}

function draw() {
  const stage = $('#stage');
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  if (!S.img || !S.iw) return;
  const V = view();

  ctx.imageSmoothingEnabled = V.scale < 1.06;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = '#080a0e';
  ctx.fillRect(V.ox, V.oy, S.iw * V.scale, S.ih * V.scale);
  ctx.drawImage(S.img, V.ox, V.oy, S.iw * V.scale, S.ih * V.scale);

  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(255,255,255,.14)';
  ctx.strokeRect(V.ox + 0.5, V.oy + 0.5, S.iw * V.scale - 1, S.ih * V.scale - 1);

  if (S.showBoxes) {
    for (let i = 0; i < S.boxes.length; i++) {
      if (S.marqueeHits && S.marqueeHits.has(i)) drawBox(V, S.boxes[i], true, true);
      else drawBox(V, S.boxes[i], i === S.sel, isSelected(i));
    }
  }
  if (S.drag && S.drag.mode === 'draw' && S.drag.rect) drawTemp(V, S.drag.rect);
  else if (S.drag && S.drag.mode === 'marquee') drawMarquee(V, S.drag.rect);
  else if (S.drag && S.drag.mode === 'fill') drawFillGhost(V, S.drag.ax, S.drag.ay, S.drag.count);
  else if (S.showBoxes && S.fixed.on && S.tool === 'draw' && S.hover) drawGhost(V);

  $('#zText').textContent = Math.round(V.scale * 100) + '%';
  $('#stageEmpty').classList.toggle('hidden', S.boxes.length > 0 || (S.drag && S.drag.mode === 'draw'));
}

function roundRectPath(x, y, w, h, r) {
  const rr = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}

function needsAttention(b) {
  return b.origin !== 'manual' && b.conf < S.lowThr;
}

function drawBox(V, b, isSel, inSel) {
  if (S.hidden.has(b.id)) return;
  const x = V.ox + b.x0 * V.scale;
  const y = V.oy + b.y0 * V.scale;
  const w = (b.x1 - b.x0) * V.scale;
  const h = (b.y1 - b.y0) * V.scale;
  if (w < 0.6 || h < 0.6) return;

  const color = classColor(b.id);
  const attn = needsAttention(b);
  const dashed = b.origin !== 'manual' && !isSel;

  ctx.save();
  ctx.setLineDash(dashed ? (attn ? [3, 2] : [6, 4]) : []);
  ctx.lineWidth = isSel ? 3.4 : inSel ? 3.2 : 2.8;
  ctx.strokeStyle = 'rgba(0,0,0,.42)';
  ctx.strokeRect(x, y, w, h);
  ctx.lineWidth = isSel ? 2 : inSel ? 1.9 : 1.4;
  ctx.strokeStyle = inSel && !isSel ? '#ffffff' : color;
  ctx.strokeRect(x, y, w, h);
  ctx.restore();

  if (isSel) drawHandles(x, y, w, h, color);

  if (S.showLabels) {
    const text = attn ? `${b.cls} ${b.conf.toFixed(2)}` : b.cls;
    ctx.font = '10px ui-monospace, Consolas, monospace';
    const tw = ctx.measureText(text).width;
    const padX = 3;
    const bh = 13;
    const bw = tw + padX * 2;
    let lx = x;
    let ly = y - bh - 1;
    if (ly < 2) ly = y + 1;
    if (lx + bw > V.cw - 2) lx = Math.max(2, V.cw - bw - 2);

    ctx.fillStyle = attn ? 'rgba(60,44,12,.92)' : 'rgba(8,10,14,.82)';
    roundRectPath(lx, ly, bw, bh, 3);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.globalAlpha = attn ? 0.9 : 0.55;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = attn ? '#ffc266' : color;
    ctx.fillText(text, lx + padX, ly + bh - 3.5);
  }
}

function drawHandles(x, y, w, h, color) {
  const pts = [
    [x, y], [x + w / 2, y], [x + w, y], [x + w, y + h / 2],
    [x + w, y + h], [x + w / 2, y + h], [x, y + h], [x, y + h / 2],
  ];
  for (const [px, py] of pts) {
    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.rect(px - 3, py - 3, 6, 6);
    ctx.fill();
    ctx.stroke();
  }
}

function drawTemp(V, r) {
  const x = V.ox + r.x0 * V.scale;
  const y = V.oy + r.y0 * V.scale;
  const w = (r.x1 - r.x0) * V.scale;
  const h = (r.y1 - r.y0) * V.scale;
  ctx.save();
  ctx.setLineDash([5, 3]);
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = '#ffffff';
  ctx.fillStyle = 'rgba(76,154,255,.12)';
  ctx.fillRect(x, y, w, h);
  ctx.strokeRect(x, y, w, h);
  ctx.restore();
}

function showDrawTip(r, e) {
  const tip = $('#drawTip');
  const stage = $('#stage').getBoundingClientRect();
  tip.textContent = `${Math.round(r.x1 - r.x0)} × ${Math.round(r.y1 - r.y0)}`;
  tip.style.left = `${e.clientX - stage.left}px`;
  tip.style.top = `${e.clientY - stage.top}px`;
  tip.classList.remove('hidden');
}

/* ---------------------------------------------------------------- 命中测试 */

function boxScreenRect(b, V) {
  return {
    x: V.ox + b.x0 * V.scale,
    y: V.oy + b.y0 * V.scale,
    w: (b.x1 - b.x0) * V.scale,
    h: (b.y1 - b.y0) * V.scale,
  };
}

function pointerPx(e) {
  const r = cv.getBoundingClientRect();
  return { mx: e.clientX - r.left, my: e.clientY - r.top };
}

function toImage(e) {
  const { mx, my } = pointerPx(e);
  const V = view();
  return { x: (mx - V.ox) / V.scale, y: (my - V.oy) / V.scale, mx, my, V };
}

/** 命中最小的那一个框 —— 头像嵌在会话行里时必须能选中头像。 */
function hitBox(ix, iy) {
  let best = -1;
  let bestArea = Infinity;
  for (let i = 0; i < S.boxes.length; i++) {
    const b = S.boxes[i];
    if (S.hidden.has(b.id)) continue;
    if (ix < b.x0 || ix > b.x1 || iy < b.y0 || iy > b.y1) continue;
    const area = (b.x1 - b.x0) * (b.y1 - b.y0);
    if (area < bestArea) { bestArea = area; best = i; }
  }
  return best;
}

function handleAt(mx, my) {
  if (S.sel < 0) return null;
  const b = S.boxes[S.sel];
  if (!b || S.hidden.has(b.id)) return null;
  const V = view();
  const p = boxScreenRect(b, V);
  const R = 7;
  const pts = {
    nw: [p.x, p.y], n: [p.x + p.w / 2, p.y], ne: [p.x + p.w, p.y],
    e: [p.x + p.w, p.y + p.h / 2], se: [p.x + p.w, p.y + p.h],
    s: [p.x + p.w / 2, p.y + p.h], sw: [p.x, p.y + p.h], w: [p.x, p.y + p.h / 2],
  };
  for (const [k, [px, py]] of Object.entries(pts)) {
    if (Math.abs(mx - px) <= R && Math.abs(my - py) <= R) return k;
  }
  return null;
}

const CURSORS = {
  nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize',
  n: 'ns-resize', s: 'ns-resize', e: 'ew-resize', w: 'ew-resize',
};

function updateCursor(e) {
  if (S.tool === 'pan') { cv.style.cursor = 'grab'; return; }
  const P = toImage(e);
  // 固定框模式下左键一定是「放框」，所以不管指到哪儿都是 copy 光标
  if (S.fixed.on && S.tool === 'draw' && S.fixed.w > 1 && S.fixed.h > 1 && !e.ctrlKey) {
    cv.style.cursor = 'copy';
    return;
  }
  const { mx, my } = pointerPx(e);
  const h = handleAt(mx, my);
  if (h) { cv.style.cursor = CURSORS[h] || 'default'; return; }
  cv.style.cursor = hitBox(P.x, P.y) >= 0 ? 'move' : 'crosshair';
}

/* ---------------------------------------------------------------- 编辑动作 */

function snapshot() {
  return {
    boxes: S.boxes.map((b) => ({ ...b })),
    sel: S.sel,
    selSet: [...S.selSet],
  };
}

function restore(snap) {
  S.boxes = snap.boxes.map((b) => ({ ...b }));
  S.sel = Math.min(snap.sel ?? -1, S.boxes.length - 1);
  if (S.sel < 0) S.sel = -1;
  S.selSet = new Set((snap.selSet || (S.sel >= 0 ? [S.sel] : []))
    .filter((i) => i >= 0 && i < S.boxes.length));
  if (S.sel >= 0) S.selSet.add(S.sel);
}

function pushUndo(snap = snapshot()) {
  S.undo.push(snap);
  if (S.undo.length > 80) S.undo.shift();
  S.redo.length = 0;
}

function markManual(b) {
  b.origin = 'manual';
  b.conf = 1;
}

function touched(opts = {}) {
  S.rev += 1;
  S.dirty = true;
  setSaveState('unsaved');
  scheduleDraw();
  scheduleSave();
  if (!opts.light) renderRight();
  updateStageInfo();
  syncOpsUi();
}

function commit(fn) {
  pushUndo();
  fn();
  touched();
}

function undo() {
  if (!S.ready) return;
  if (!S.undo.length) { toast('没有可撤销的操作'); return; }
  const cur = snapshot();
  restore(S.undo.pop());
  S.redo.push(cur);
  touched();
  toast(`已撤销（还能撤 ${S.undo.length} 步）`);
}

function redo() {
  if (!S.ready) return;
  if (!S.redo.length) { toast('没有可重做的操作'); return; }
  const cur = snapshot();
  restore(S.redo.pop());
  S.undo.push(cur);
  touched();
  toast('已重做');
}

/* ---------------------------------------------------------------- 撤回 / 重做 / 重置 */

/** 画布左上角那三个按钮的可用状态（无历史 / 无改动时置灰，避免点了没反应）。 */
function syncOpsUi() {
  const u = $('#btnUndo');
  const r = $('#btnRedo');
  const z = $('#btnReset');
  if (!u) return;
  u.disabled = !S.ready || !S.undo.length;
  r.disabled = !S.ready || !S.redo.length;
  const changed = S.ready && S.initial !== null
    && JSON.stringify(serializeBoxes()) !== S.initial;
  z.disabled = !changed;
  u.title = S.undo.length ? `撤回上一步（还能撤 ${S.undo.length} 步）· Ctrl+Z` : '没有可撤回的操作';
  r.title = S.redo.length ? '重做 · Ctrl+Shift+Z' : '没有可重做的操作';
  z.title = changed
    ? '丢掉这张图的全部改动，回到刚打开时的状态（可再 Ctrl+Z 撤回）'
    : '这张图还没有改动';
}

/** 重置本图：回到「刚打开这张图」的状态。本身也进撤销栈，所以重置错了还能撤回。 */
function resetImage() {
  if (!S.ready || S.initial === null) return;
  if (JSON.stringify(serializeBoxes()) === S.initial) { toast('这张图没有改动'); return; }
  if (!window.confirm('丢掉这张图的全部改动，回到刚打开时的状态？\n（重置本身也能用 Ctrl+Z 撤回）')) return;
  pushUndo();
  S.boxes = JSON.parse(S.initial).map(normalizeBox);
  setSel(-1);
  touched();
  renderRight();
  scheduleDraw();
  toast('已重置本图改动（Ctrl+Z 可撤回）');
}

function deleteSelected() {
  if (!S.ready) return;
  const idxs = selIndices();
  if (!idxs.length) return;
  commit(() => {
    // 从后往前删，索引不会错位
    for (const i of [...idxs].sort((a, b) => b - a)) S.boxes.splice(i, 1);
    setSel(-1);
  });
}

function setClass(id) {
  S.curClass = clamp(id, 0, S.classes.length - 1);
  localStorage.setItem(STORE.curClass, String(S.curClass));

  if (S.ready && S.sel >= 0) {
    const targets = selBoxes().filter((b) => b.id !== S.curClass);
    if (targets.length) {
      commit(() => {
        for (const b of targets) {
          b.id = S.curClass;
          b.cls = className(S.curClass);
          markManual(b);
        }
      });
      if (targets.length > 1) toast(`已把 ${targets.length} 个框改成 ${className(S.curClass)}`);
    }
  }
  renderCurClass();
  renderClasses();
}

function toggleHidden(id) {
  if (S.hidden.has(id)) S.hidden.delete(id);
  else S.hidden.add(id);
  renderClasses();
  scheduleDraw();
}

function unionOf(boxes) {
  const u = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
  for (const b of boxes) {
    u.x0 = Math.min(u.x0, b.x0);
    u.y0 = Math.min(u.y0, b.y0);
    u.x1 = Math.max(u.x1, b.x1);
    u.y1 = Math.max(u.y1, b.y1);
  }
  return u;
}

function nudge(dx, dy) {
  if (!S.ready) return false;
  const targets = selBoxes();
  if (!targets.length) return false;

  // 多选时按并集边界限制，保持相对位置
  const u = unionOf(targets);
  const mx = clamp(dx, -u.x0, Math.max(0, S.iw - u.x1));
  const my = clamp(dy, -u.y0, Math.max(0, S.ih - u.y1));
  if (mx === 0 && my === 0) return true;

  const t = nowMs();
  if (S.nudge.stem !== S.stem || t - S.nudge.t > 700) {
    pushUndo();
    S.nudge = { t, stem: S.stem };
  } else {
    S.nudge.t = t;
  }
  for (const b of targets) {
    b.x0 += mx;
    b.x1 += mx;
    b.y0 += my;
    b.y1 += my;
    markManual(b);
  }
  touched({ light: true });
  return true;
}

/* ---------------------------------------------------------------- 复制 / 批量确认 */

function copySelection() {
  const boxes = selBoxes();
  if (!boxes.length) { toast('先选中要复制的框'); return; }
  const u = unionOf(boxes);
  S.clipboard = {
    ax: u.x0,
    ay: u.y0,
    items: boxes.map((b) => ({
      id: b.id,
      x0: b.x0 - u.x0, y0: b.y0 - u.y0,
      x1: b.x1 - u.x0, y1: b.y1 - u.y0,
    })),
  };
  toast(`已复制 ${boxes.length} 个框`);
}

function pasteClipboard() {
  if (!S.ready || !S.clipboard || !S.clipboard.items.length) return;
  pushUndo();
  const start = S.boxes.length;
  const clip = S.clipboard;
  for (const it of clip.items) {
    const w = it.x1 - it.x0;
    const h = it.y1 - it.y0;
    const x0 = clamp(clip.ax + it.x0 + 12, 0, Math.max(0, S.iw - w));
    const y0 = clamp(clip.ay + it.y0 + 12, 0, Math.max(0, S.ih - h));
    S.boxes.push({
      id: it.id, cls: className(it.id),
      x0, y0, x1: x0 + w, y1: y0 + h,
      origin: 'manual', conf: 1,
    });
  }
  S.selSet = new Set();
  for (let i = start; i < S.boxes.length; i++) S.selSet.add(i);
  S.sel = S.boxes.length - 1;
  touched();
  toast(`已粘贴 ${S.clipboard.items.length} 个框`);
}

function duplicateSelection() {
  if (!selBoxes().length) { toast('先选中要复制的框'); return; }
  copySelection();
  pasteClipboard();
}

function pendingCount() {
  return S.boxes.filter((b) => b.origin === 'prelabel').length;
}

/** 只确认「选中的那些框」里的预标注 —— 框选一片后一键收口。 */
function acceptSelected() {
  if (!S.ready) return 0;
  const targets = selBoxes().filter((b) => b.origin === 'prelabel');
  if (!targets.length) {
    toast(selBoxes().length ? '选中的框都已经是确认状态' : '先框选要确认的框');
    return 0;
  }
  pushUndo();
  for (const b of targets) markManual(b);
  touched();
  toast(`已确认选中的 ${targets.length} 个框`);
  return targets.length;
}

/**
 * 把本图（或某一类）的**待确认预标注**转成已确认（虚线 → 实线，不改位置）。
 *
 * 2026-10-30 起它也被「标记已检查」复用：用户口径是「我看过了 = 这些框我认了」，
 * 所以 `R` / 顶栏「标记已检查」会先调这里再落 reviewed。传 `silent` 时不单独弹提示，
 * 由调用方合成一句（避免连弹两个 toast）。
 */
function acceptPrelabels(scope, opts = {}) {
  if (!S.ready) return 0;
  const targets = S.boxes.filter(
    (b) => b.origin === 'prelabel' && (scope === undefined || b.id === scope),
  );
  if (!targets.length) {
    if (!opts.silent) {
      toast(scope === undefined ? '本图没有待确认的预标注' : '这一类没有待确认的预标注');
    }
    return 0;
  }
  pushUndo();
  for (const b of targets) markManual(b);
  touched();
  if (!opts.silent) toast(`已确认 ${targets.length} 个框`);
  return targets.length;
}

/**
 * `Shift+R`：接受本图全部预标注 + 标已检查 + （按「自动跳」）跳下一张。
 *
 * 因为 `toggleReviewed(true)` 现在自己就会接受预标注，这里不再重复调 `acceptPrelabels`
 * （否则会连弹两个提示）。
 */
async function acceptAndNext() {
  if (!S.ready) return;
  if (!S.reviewed) { await toggleReviewed(true); return; }
  // 已检查过的图：一般没有待确认框了，直接存盘走人（别弹「本图没有待确认的预标注」这种噪音）
  acceptPrelabels(undefined, { silent: true });
  const ok = await saveNow(true);
  if (ok !== false && S.autoNext) await gotoNextUnreviewed();
}

/* ---------------------------------------------------------------- 固定框大小 */

function syncFixedUi() {
  const on = !!S.fixed.on;
  const btn = $('#fixToggle');
  if (!btn) return;
  btn.textContent = on ? '■ 固定' : '□ 固定';
  btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  $('#fixRow').classList.toggle('on', on);
  const wEl = $('#fixW');
  const hEl = $('#fixH');
  if (document.activeElement !== wEl) wEl.value = S.fixed.w || '';
  if (document.activeElement !== hEl) hEl.value = S.fixed.h || '';
  updateStageHint();
}

function readFixedInputs(autoOn) {
  const w = Math.round(Number($('#fixW').value) || 0);
  const h = Math.round(Number($('#fixH').value) || 0);
  S.fixed.w = clamp(w, 0, 20000);
  S.fixed.h = clamp(h, 0, 20000);
  localStorage.setItem(STORE.fixedW, String(S.fixed.w));
  localStorage.setItem(STORE.fixedH, String(S.fixed.h));
  // 填了宽高就默认「你想开始用固定框了」——省一次点击（G 仍可随时关）
  if (autoOn && S.fixed.w > 1 && S.fixed.h > 1 && !S.fixed.on) setFixed(true, { silent: true });
  syncFixedUi();
  scheduleDraw();
}

function setFixed(on, opts = {}) {
  if (on && !(S.fixed.w > 1 && S.fixed.h > 1)) {
    if (!opts.silent) toast('先填宽和高，或选中一个框按「取」', true);
    return false;
  }
  S.fixed.on = !!on;
  localStorage.setItem(STORE.fixedOn, S.fixed.on ? '1' : '0');
  if (S.fixed.on) {
    S.tool = 'draw';
    setTool('draw', { silent: true });
  }
  syncFixedUi();
  scheduleDraw();
  if (!opts.silent) {
    toast(S.fixed.on
      ? `固定框 ${S.fixed.w}×${S.fixed.h}：单击放一个，按住往下拖一次铺一排`
      : '已关闭固定框，恢复拖拽画框');
  }
  return true;
}

function toggleFixed() { setFixed(!S.fixed.on); }

function pickFixedFromSelection() {
  const b = selBoxes()[0];
  if (!b) { toast('先选中一个框，再点「取」', true); return; }
  S.fixed.w = Math.max(2, Math.round(b.x1 - b.x0));
  S.fixed.h = Math.max(2, Math.round(b.y1 - b.y0));
  localStorage.setItem(STORE.fixedW, String(S.fixed.w));
  localStorage.setItem(STORE.fixedH, String(S.fixed.h));
  setFixed(true, { silent: true });
  syncFixedUi();
  toast(`固定框 ${S.fixed.w}×${S.fixed.h}（取自选中的框）`);
}

/**
 * 固定框的落点：**光标 = 框心**（点哪行就框住哪行，不用自己找左上角），
 * 再夹进图内。返回左上角与最终尺寸。
 */
function fixedAnchor(ax, ay) {
  const w = Math.min(S.fixed.w, S.iw);
  const h = Math.min(S.fixed.h, S.ih);
  return {
    w, h,
    x0: clamp(Math.round(ax - w / 2), 0, Math.max(0, S.iw - w)),
    y0: clamp(Math.round(ay - h / 2), 0, Math.max(0, S.ih - h)),
  };
}

/**
 * 从光标位置往下连续铺 count 个固定尺寸的框（会话列表一行一个）。
 * 第一个框以光标为中心，其余往下一个行高叠。超出图底不再铺。整批算**一步撤销**。
 */
function fixedPlaceAt(ax, ay, count) {
  if (!S.ready) return 0;
  const a = fixedAnchor(ax, ay);
  if (!(a.w > 1 && a.h > 1)) return 0;

  const { x0, w, h } = a;
  let y = a.y0;

  pushUndo();
  const start = S.boxes.length;
  for (let i = 0; i < Math.max(1, count); i++) {
    if (y + h > S.ih + 0.5) break;
    S.boxes.push({
      id: S.curClass,
      cls: className(S.curClass),
      x0, y0: y, x1: x0 + w, y1: y + h,
      origin: 'manual',
      conf: 1,
    });
    y += h;
  }
  const added = S.boxes.length - start;
  S.selSet = new Set();
  for (let i = start; i < S.boxes.length; i++) S.selSet.add(i);
  S.sel = S.boxes.length - 1;
  touched();
  renderRight();
  scheduleDraw();
  return added;
}

/** 兼容旧调用：单个固定框。 */
function placeFixedBox(P, count) {
  return fixedPlaceAt(P.x, P.y, count || 1) > 0;
}

function fixedCountFromDrag(ay, currentY) {
  const h = Math.max(2, Math.min(S.fixed.h, S.ih || S.fixed.h));
  const dy = clamp(currentY, 0, S.ih) - ay;
  return clamp(Math.round(dy / h) + 1, 1, 200);
}

/** 光标位置的「将要放下」预览框 —— 不预览的话固定尺寸全靠脑补。 */
function drawFillGhost(V, ax, ay, count) {
  const a = fixedAnchor(ax, ay);
  if (!(a.w > 1 && a.h > 1)) return;
  const { w, h, x0 } = a;
  let y0 = a.y0;
  const sw = w * V.scale;
  const sh = h * V.scale;
  if (sw < 2 || sh < 2) return;
  const x = V.ox + x0 * V.scale;
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = classColor(S.curClass);
  for (let i = 0; i < Math.max(1, count); i++) {
    if (y0 + h > S.ih + 0.5) break;
    ctx.fillStyle = i === 0 ? 'rgba(76,154,255,.16)' : 'rgba(76,154,255,.07)';
    ctx.fillRect(x, V.oy + y0 * V.scale, sw, sh);
    ctx.strokeRect(x, V.oy + y0 * V.scale, sw, sh);
    y0 += h;
  }
  // 十字准星标出「框心 = 光标」
  const cx = V.ox + ax * V.scale;
  const cy = V.oy + ay * V.scale;
  ctx.setLineDash([]);
  ctx.strokeStyle = 'rgba(255,255,255,.55)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - 5, cy); ctx.lineTo(cx + 5, cy);
  ctx.moveTo(cx, cy - 5); ctx.lineTo(cx, cy + 5);
  ctx.stroke();
  ctx.restore();
}

function drawGhost(V) {
  if (!S.hover) return;
  drawFillGhost(V, S.hover.x, S.hover.y, 1);
}


/* ---------------------------------------------------------------- 框选（多选） */

/** 矩形与哪些框**相交**（不是要求完全框住 —— 框通常比手势大，要求全包会很难选）。 */
function boxesInRect(r) {
  const out = [];
  if (!r) return out;
  for (let i = 0; i < S.boxes.length; i++) {
    const b = S.boxes[i];
    if (S.hidden.has(b.id)) continue;
    if (b.x1 <= r.x0 || b.x0 >= r.x1 || b.y1 <= r.y0 || b.y0 >= r.y1) continue;
    out.push(i);
  }
  return out;
}

function drawMarquee(V, r) {
  if (!r) return;
  const x = V.ox + r.x0 * V.scale;
  const y = V.oy + r.y0 * V.scale;
  const w = (r.x1 - r.x0) * V.scale;
  const h = (r.y1 - r.y0) * V.scale;
  ctx.save();
  ctx.fillStyle = 'rgba(76,154,255,.12)';
  ctx.strokeStyle = '#7fc0ff';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.fillRect(x, y, w, h);
  ctx.strokeRect(x, y, w, h);
  ctx.restore();
}

/** 框选结束：把命中的框并进选择集（Shift+拖 = 累加，否则替换）。 */
function applyMarquee(d) {
  const hits = boxesInRect(d.rect);
  const base = d.additive ? [...d.baseSet] : [];
  const set = new Set(base.filter((i) => i >= 0 && i < S.boxes.length));
  for (const i of hits) set.add(i);

  S.selSet = set;
  if (hits.length) S.sel = hits[hits.length - 1];
  else if (!set.size) S.sel = -1;
  else S.sel = [...set][set.size - 1];

  S.marqueeHits = null;
  renderRight();
  scheduleDraw();

  const dragged = d.rect && (d.rect.x1 - d.rect.x0 > 2 || d.rect.y1 - d.rect.y0 > 2);
  if (!dragged) {
    if (!set.size) { S.sel = -1; renderRight(); scheduleDraw(); }
    return;
  }
  if (!set.size) {
    toast('没圈到框（拖一个矩形盖住要选的框）');
  } else if (set.size > 1) {
    toast(`已选 ${set.size} 个框 · 拖动任一框整组移动 · Del 批量删 · 数字键批量改类`, false, 3200);
  }
}

/* ---------------------------------------------------------------- 鼠标交互 */

function capturePointer(e) {
  try { cv.setPointerCapture(e.pointerId); } catch (_) { /* 合成事件没有真实指针 */ }
}

function bindCanvas() {
  cv.addEventListener('pointerdown', onPointerDown);
  cv.addEventListener('pointermove', onPointerMove);
  cv.addEventListener('pointerup', onPointerUp);
  cv.addEventListener('pointercancel', onPointerUp);
  cv.addEventListener('pointerleave', () => {
    if (!S.drag) cv.style.cursor = 'default';
    if (S.hover) { S.hover = null; scheduleDraw(); }
  });
  cv.addEventListener('pointerenter', (e) => onPointerMove(e));
  cv.addEventListener('wheel', onWheel, { passive: false });
  cv.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    if (!S.img) return;
    const P = toImage(e);
    const idx = hitBox(P.x, P.y);
    if (idx < 0) return;
    setSel(idx);
    deleteSelected();
  });
}

function onPointerDown(e) {
  if (!S.img || !S.ready) return;
  const P = toImage(e);

  if (e.button === 1 || e.altKey || S.spaceDown || (S.tool === 'pan' && e.button === 0)) {
    e.preventDefault();
    S.drag = { mode: 'pan', sx: e.clientX, sy: e.clientY, px: S.panX, py: S.panY };
    cv.classList.add('panning');
    capturePointer(e);
    return;
  }
  if (e.button !== 0) return;

  // ⚠️ 固定框模式下**左键永远是「放框」**，不再去抓已有的框。
  //    以前点到已有框就变成移动它 —— 铺会话行时几乎每次都会误抓（实测反馈）。
  //    想选/移动已有框：Ctrl+左键，或按 G 关掉固定、或用「框选」工具。
  const fixedDraw = S.fixed.on && S.tool === 'draw' && e.ctrlKey !== true;

  if (!fixedDraw) {
    const handle = handleAt(P.mx, P.my);
    if (handle) {
      e.preventDefault();
      S.drag = { mode: 'resize', handle, index: S.sel, before: snapshot() };
      capturePointer(e);
      return;
    }

    const idx = hitBox(P.x, P.y);
    if (idx >= 0) {
      e.preventDefault();
      if (e.shiftKey && S.tool === 'draw') {
        setSel(idx, { add: true });
        renderRight();
        scheduleDraw();
        return;                      // Shift 点选只改选择，不进入拖拽
      }
      if (!isSelected(idx)) setSel(idx);
      else if (idx !== S.sel) S.sel = idx;   // 已在多选里：保持多选，只换主选
      const targets = selIndices().map((i) => ({
        i, orig: { ...S.boxes[i] },
      })).filter((t) => t.orig);
      S.drag = {
        mode: 'move', targets, sx: P.x, sy: P.y,
        before: snapshot(), moved: false,
      };
      renderRight();
      capturePointer(e);
      return;
    }
  }

  // 空白处（或固定框模式下的任意位置）：先看框选，再看固定框，最后才是拖拽画新框
  e.preventDefault();
  if (!fixedDraw && (S.tool === 'marquee' || (e.shiftKey && S.tool === 'draw'))) {
    S.drag = {
      mode: 'marquee',
      sx: clamp(P.x, 0, S.iw),
      sy: clamp(P.y, 0, S.ih),
      rect: null,
      additive: S.tool === 'marquee' ? e.shiftKey : true,
      baseSet: new Set(selIndices()),
      before: snapshot(),
    };
    capturePointer(e);
    scheduleDraw();
    return;
  }
  if (S.fixed.on && S.tool === 'draw' && S.fixed.w > 1 && S.fixed.h > 1) {
    setSel(-1);
    renderRight();
    S.drag = {
      mode: 'fill',
      ax: clamp(P.x, 0, S.iw),
      ay: clamp(P.y, 0, S.ih),
      count: 1,
      before: snapshot(),
    };
    capturePointer(e);
    scheduleDraw();
    return;
  }
  setSel(-1);
  renderRight();
  S.drag = {
    mode: 'draw',
    sx: clamp(P.x, 0, S.iw),
    sy: clamp(P.y, 0, S.ih),
    before: snapshot(),
    rect: null,
  };
  capturePointer(e);
  scheduleDraw();
}

function onPointerMove(e) {
  if (!S.img) return;
  if (!S.drag) {
    if (S.fixed.on && S.tool === 'draw' && S.ready) {
      const P = toImage(e);
      S.hover = { x: P.x, y: P.y };
      scheduleDraw();
    } else if (S.hover) {
      S.hover = null;
      scheduleDraw();
    }
    updateCursor(e);
    return;
  }

  const P = toImage(e);
  const d = S.drag;

  if (d.mode === 'pan') {
    S.panX = d.px + (e.clientX - d.sx);
    S.panY = d.py + (e.clientY - d.sy);
    scheduleDraw();
    return;
  }

  if (d.mode === 'draw') {
    const x = clamp(P.x, 0, S.iw);
    const y = clamp(P.y, 0, S.ih);
    d.rect = {
      x0: Math.min(d.sx, x), y0: Math.min(d.sy, y),
      x1: Math.max(d.sx, x), y1: Math.max(d.sy, y),
    };
    showDrawTip(d.rect, e);
    scheduleDraw();
    return;
  }

  if (d.mode === 'marquee') {
    const x = clamp(P.x, 0, S.iw);
    const y = clamp(P.y, 0, S.ih);
    d.rect = {
      x0: Math.min(d.sx, x), y0: Math.min(d.sy, y),
      x1: Math.max(d.sx, x), y1: Math.max(d.sy, y),
    };
    const hits = boxesInRect(d.rect);
    S.marqueeHits = new Set(hits);
    const tip = $('#drawTip');
    const stage = $('#stage').getBoundingClientRect();
    tip.textContent = hits.length ? `将选 ${hits.length} 个框` : '框选…';
    tip.style.left = `${e.clientX - stage.left}px`;
    tip.style.top = `${e.clientY - stage.top}px`;
    tip.classList.remove('hidden');
    scheduleDraw();
    return;
  }

  if (d.mode === 'fill') {
    d.count = fixedCountFromDrag(d.ay, P.y);
    const tip = $('#drawTip');
    const stage = $('#stage').getBoundingClientRect();
    tip.textContent = `${d.count} 个 · ${Math.min(S.fixed.w, S.iw)}×${Math.min(S.fixed.h, S.ih)}`;
    tip.style.left = `${e.clientX - stage.left}px`;
    tip.style.top = `${e.clientY - stage.top}px`;
    tip.classList.remove('hidden');
    scheduleDraw();
    return;
  }

  if (d.mode === 'move') {
    const boxes = d.targets.map((t) => S.boxes[t.i]).filter(Boolean);
    if (!boxes.length) return;
    let dx = P.x - d.sx;
    let dy = P.y - d.sy;
    if (Math.abs(dx) + Math.abs(dy) > 1) d.moved = true;
    // 按整组并集夹紧，组内相对位置不变
    const u = unionOf(d.targets.map((t) => t.orig));
    dx = clamp(dx, -u.x0, Math.max(0, S.iw - u.x1));
    dy = clamp(dy, -u.y0, Math.max(0, S.ih - u.y1));
    d.targets.forEach((t) => {
      const b = S.boxes[t.i];
      if (!b) return;
      b.x0 = t.orig.x0 + dx;
      b.x1 = t.orig.x1 + dx;
      b.y0 = t.orig.y0 + dy;
      b.y1 = t.orig.y1 + dy;
    });
    scheduleDraw();
    return;
  }

  if (d.mode === 'resize') {
    const b = S.boxes[d.index];
    const o = d.before.boxes[d.index];
    if (!b || !o) return;
    let { x0, y0, x1, y1 } = o;
    const hnd = d.handle;
    if (hnd.includes('w')) x0 = clamp(P.x, 0, x1 - 2);
    if (hnd.includes('e')) x1 = clamp(P.x, x0 + 2, S.iw);
    if (hnd.includes('n')) y0 = clamp(P.y, 0, y1 - 2);
    if (hnd.includes('s')) y1 = clamp(P.y, y0 + 2, S.ih);
    if (hnd === 'n' || hnd === 's') { x0 = o.x0; x1 = o.x1; }
    if (hnd === 'e' || hnd === 'w') { y0 = o.y0; y1 = o.y1; }
    Object.assign(b, { x0, y0, x1, y1 });
    scheduleDraw();
  }
}

function onPointerUp() {
  const d = S.drag;
  S.drag = null;
  cv.classList.remove('panning');
  $('#drawTip').classList.add('hidden');
  if (!d) return;

  if (d.mode === 'marquee') {
    applyMarquee(d);
    return;
  }

  if (d.mode === 'fill') {
    const added = fixedPlaceAt(d.ax, d.ay, d.count);
    if (added > 1) {
      toast(`一次放了 ${added} 个 ${Math.min(S.fixed.w, S.iw)}×${Math.min(S.fixed.h, S.ih)} 的框`);
    } else if (!added) {
      scheduleDraw();
      renderRight();
    }
    return;
  }

  if (d.mode === 'draw') {
    const r = d.rect;
    if (r && r.x1 - r.x0 >= 3 && r.y1 - r.y0 >= 3) {
      const box = {
        id: S.curClass,
        cls: className(S.curClass),
        x0: Math.round(r.x0 * 10) / 10,
        y0: Math.round(r.y0 * 10) / 10,
        x1: Math.round(r.x1 * 10) / 10,
        y1: Math.round(r.y1 * 10) / 10,
        origin: 'manual',
        conf: 1,
      };
      S.undo.push(d.before);
      S.redo.length = 0;
      S.boxes.push(box);
      setSel(S.boxes.length - 1);
      touched();
      toast(`已加 ${box.cls} 框`);
    } else {
      scheduleDraw();
      renderRight();
    }
    return;
  }

  if (d.mode === 'move') {
    let changed = false;
    for (const t of d.targets) {
      const b = S.boxes[t.i];
      if (!b) continue;
      if (Math.abs(b.x0 - t.orig.x0) + Math.abs(b.y0 - t.orig.y0) > 0.6) changed = true;
    }
    if (changed) {
      for (const t of d.targets) {
        const b = S.boxes[t.i];
        if (b) markManual(b);
      }
      S.undo.push(d.before);
      S.redo.length = 0;
      touched();
    } else {
      scheduleDraw();
      renderRight();
    }
    return;
  }

  if (d.mode === 'resize') {
    const b = S.boxes[d.index];
    const o = d.before.boxes[d.index];
    // ⚠️ 只有**几何真的变了**才算改过。单纯点一下框只是选中，
    // 不能把它从「预标注」变成「手工确认」—— 否则回看时全都显示已确认。
    const geomChanged = !!(b && o) && (
      Math.abs(b.x0 - o.x0) + Math.abs(b.y0 - o.y0)
      + Math.abs(b.x1 - o.x1) + Math.abs(b.y1 - o.y1)
    ) > 0.6;

    if (geomChanged) {
      markManual(b);
      S.undo.push(d.before);
      S.redo.length = 0;
      touched();
    } else {
      if (b && o) Object.assign(b, {
        x0: o.x0, y0: o.y0, x1: o.x1, y1: o.y1,
        origin: o.origin, conf: o.conf,
      });
      scheduleDraw();
      renderRight();
    }
  }
}

function onWheel(e) {
  if (!S.img || S.view !== 'annotate') return;
  e.preventDefault();
  const { mx, my } = pointerPx(e);
  // Ctrl/⌘+滚轮（含触控板捏合）= 缩放；否则 = 平移
  if (e.ctrlKey || e.metaKey) {
    const V = view();
    const p = { x: (mx - V.ox) / V.scale, y: (my - V.oy) / V.scale };
    const factor = Math.exp(-e.deltaY * 0.0016);
    zoomAt(clamp(S.zoom * factor, 0.15, 14), mx, my, p);
    return;
  }
  if (e.shiftKey) {
    S.panX -= (e.deltaX || e.deltaY);
  } else {
    S.panX -= e.deltaX;
    S.panY -= e.deltaY;
  }
  scheduleDraw();
}

function zoomAt(z, mx, my, p) {
  S.zoom = z;
  const V = view();
  S.panX = mx - p.x * V.scale - (V.cw - S.iw * V.scale) / 2;
  S.panY = my - p.y * V.scale - (V.ch - S.ih * V.scale) / 2;
  scheduleDraw();
  updateStageInfo();
}

function zoomStep(f) {
  const V = view();
  const p = { x: S.iw / 2, y: S.ih / 2 };
  zoomAt(clamp(S.zoom * f, 0.15, 14), V.cw / 2, V.ch / 2, p);
}

function zoomOneToOne() {
  const V = view();
  if (!V.fit) return;
  const p = { x: S.iw / 2, y: S.ih / 2 };
  zoomAt(1 / V.fit, V.cw / 2, V.ch / 2, p);
}

/** 把选中的框（或整组）放大到充满画布 —— 核小框时不用手动滚轮。 */
function zoomToSelection() {
  const boxes = selBoxes();
  if (!boxes.length || !S.iw) { toast('先选中要看的框'); return; }
  const u = unionOf(boxes);
  const bw = Math.max(8, u.x1 - u.x0);
  const bh = Math.max(8, u.y1 - u.y0);
  const V = view();
  const pad = 48;
  const fitScale = Math.min((V.cw - pad * 2) / bw, (V.ch - pad * 2) / bh);
  const z = clamp(fitScale / V.fit, 0.15, 10);
  zoomAt(z, V.cw / 2, V.ch / 2, { x: (u.x0 + u.x1) / 2, y: (u.y0 + u.y1) / 2 });
}

/* ---------------------------------------------------------------- 键盘 */

function bindKeys() {
  window.addEventListener('keydown', (e) => {
    const t = e.target;
    if (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName)) {
      if (e.key === 'Escape') t.blur();
      return;
    }
    if (e.key === ' ') { S.spaceDown = true; e.preventDefault(); return; }

    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
    if (mod && e.key.toLowerCase() === 's') { e.preventDefault(); saveNow(true); return; }
    if (mod && e.key.toLowerCase() === 'c') { e.preventDefault(); copySelection(); return; }
    if (mod && e.key.toLowerCase() === 'v') { e.preventDefault(); pasteClipboard(); return; }
    if (mod && e.key.toLowerCase() === 'd') { e.preventDefault(); duplicateSelection(); return; }
    if (mod && e.key.toLowerCase() === 'a') {
      e.preventDefault();
      S.selSet = new Set(S.boxes.map((_, i) => i));
      S.sel = S.boxes.length - 1;
      renderRight();
      scheduleDraw();
      return;
    }
    if (mod || e.altKey) return;

    if (e.key in KEY_CLASS && KEY_CLASS[e.key] < S.classes.length) {
      e.preventDefault();
      setClass(KEY_CLASS[e.key]);
      return;
    }

    switch (e.key) {
      case 'ArrowLeft':
        if (nudge(-1, 0)) e.preventDefault(); else go(-1);
        break;
      case 'ArrowRight':
        if (nudge(1, 0)) e.preventDefault(); else go(1);
        break;
      case 'ArrowUp':
        if (nudge(0, -1)) e.preventDefault();
        break;
      case 'ArrowDown':
        if (nudge(0, 1)) e.preventDefault();
        break;
      case 'a': case 'A': go(-1); break;
      case 'd': case 'D': go(1); break;
      case 'n': case 'N': gotoNextUnreviewed(); break;
      case 'r': case 'R':
        if (e.shiftKey) acceptAndNext(); else toggleReviewed();
        break;
      case 'b': case 'B': setTool('draw'); break;
      case 'm': case 'M': setTool('marquee'); break;
      case 'h': case 'H': setTool('pan'); break;
      case 'g': case 'G': toggleFixed(); break;
      case 'f': case 'F': S.zoom = 1; S.panX = 0; S.panY = 0; scheduleDraw(); break;
      case 'z': case 'Z':
        if (e.shiftKey) { S.zoom = 1; S.panX = 0; S.panY = 0; scheduleDraw(); }
        else zoomToSelection();
        break;
      case 'v': case 'V': {
        S.showBoxes = !S.showBoxes;
        $('#tBoxes').checked = S.showBoxes;
        scheduleDraw();
        break;
      }
      case 'l': case 'L': {
        S.showLabels = !S.showLabels;
        $('#tLabels').checked = S.showLabels;
        scheduleDraw();
        break;
      }
      case 'Tab':
        e.preventDefault();
        document.body.classList.toggle('immersive');
        fitCanvas();
        break;
      case 'Delete': case 'Backspace':
        e.preventDefault();
        deleteSelected();
        break;
      case 'Escape':
        setSel(-1);
        document.body.classList.remove('l-open', 'r-open');
        closeModal();
        renderRight();
        scheduleDraw();
        break;
      case '?':
        openHelp();
        break;
      default:
        break;
    }
  });

  window.addEventListener('keyup', (e) => {
    if (e.key === ' ') S.spaceDown = false;
  });
}

/* ---------------------------------------------------------------- 导航 */

async function go(delta) {
  const list = S.filtered.length ? S.filtered : S.images;
  if (!list.length) return;
  let i = list.findIndex((it) => it.stem === S.stem);
  if (i < 0) i = 0;
  const j = clamp(i + delta, 0, list.length - 1);
  if (j === i && S.stem) {
    toast(delta > 0 ? '已经是最后一张' : '已经是第一张');
    return;
  }
  await loadImage(list[j].stem);
}

async function gotoNextUnreviewed() {
  const list = S.filtered.length ? S.filtered : S.images;
  if (!list.length) return;
  const i = list.findIndex((it) => it.stem === S.stem);
  const rotated = [...list.slice(i + 1), ...list.slice(0, Math.max(0, i + 1))];
  const next = rotated.find((it) => !it.reviewed && it.stem !== S.stem);
  if (!next) { toast('当前筛选里没有未检查的图了'); return; }
  await loadImage(next.stem);
}

/**
 * 标记 / 取消「已检查」（顶栏按钮、`R`）。
 *
 * ⚠️ 标「已检查」= **顺手把本图所有待确认的预标注一起认了**（2026-10-30 用户口径：
 * 「我看过了」就等于「这些框我认了」）。所以：
 *   - 勾上：`acceptPrelabels(silent)` → 虚线变实线（可一步 Ctrl+Z 撤回）→ 再存 `reviewed:true`；
 *   - 取消勾选：**不回滚**已确认的框（认过就是认过，变回虚线反而会让人重复核对）。
 */
async function toggleReviewed(force) {
  if (!S.stem || !S.ready) return;
  const next = force === undefined ? !S.reviewed : !!force;
  if (next === S.reviewed) return;
  const accepted = next ? acceptPrelabels(undefined, { silent: true }) : 0;
  S.reviewed = next;

  const it = S.byStem.get(S.stem);
  if (it) { it.reviewed = next; updateRow(it); updateProgress(); }
  updateReviewedBtn();
  updateHeader();
  S.rev += 1;
  S.dirty = true;
  const ok = await saveNow(true);
  if (next) {
    toast(accepted
      ? `已检查，并确认了 ${accepted} 个预标注（Ctrl+Z 可撤回）`
      : '已检查（本图没有待确认的预标注）');
  }
  // 只有真的写盘成功才跳下一张 —— 否则用户会以为「已检查」生效了，其实没存。
  if (next && S.autoNext && ok) await gotoNextUnreviewed();
}

/* ---------------------------------------------------------------- 保存 */

function serializeBoxes() {
  return S.boxes.map((b) => ({
    id: b.id, cls: b.cls,
    x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1,
    origin: b.origin, conf: b.conf,
  }));
}

function scheduleSave() {
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(() => saveNow(), 650);
}

async function saveNow(manual = false) {
  if (!S.stem || !S.ready) return;
  if (S.savePromise) { S.saveQueued = true; return S.savePromise; }
  if (!S.dirty && !manual) return;

  const stem = S.stem;
  const rev = S.rev;
  S.saving = true;
  setSaveState('saving');

  S.savePromise = (async () => {
    try {
      const saved = await api('/api/label/' + encodeURIComponent(stem), {
        method: 'POST',
        body: { boxes: serializeBoxes(), reviewed: S.reviewed, note: S.note },
      });
      if (S.stem === stem) {
        if (S.rev === rev) { S.dirty = false; setSaveState('saved'); }
        else { S.dirty = true; setSaveState('unsaved'); scheduleSave(); }
      }
      mergeSaved(saved);
      if (saved.dropped) toast(`保存时丢弃了 ${saved.dropped} 个无效框`, true);
      return true;
    } catch (err) {
      setSaveState('error');
      toast('保存失败：' + err.message, true, 5000);
      return false;
    } finally {
      S.saving = false;
      S.savePromise = null;
      if (S.saveQueued) {
        S.saveQueued = false;
        if (S.dirty) scheduleSave();
      }
    }
  })();

  return S.savePromise;
}

async function flushSave() {
  if (S.savePromise) await S.savePromise;
  if (S.dirty) await saveNow(true);
}

function mergeSaved(saved) {
  const it = S.byStem.get(saved.stem);
  if (!it) return;
  Object.assign(it, {
    boxes: Number(saved.boxes) || 0,
    low: Number(saved.low) || 0,
    pending: Number(saved.pending) || 0,
    manual: Number(saved.manual) || 0,
    cls_ids: saved.cls_ids || it.cls_ids,
    has_label: true,
    reviewed: !!saved.reviewed,
    updated_at: saved.updated_at || it.updated_at,
  });
  updateRow(it);
  updateProgress();
  highlightCard(saved.stem);
}

function beaconSave() {
  if (!S.stem) return;
  try {
    const blob = new Blob([JSON.stringify({
      boxes: serializeBoxes(), reviewed: S.reviewed, note: S.note,
    })], { type: 'application/json' });
    navigator.sendBeacon('/api/label/' + encodeURIComponent(S.stem), blob);
  } catch (_) { /* 尽力而为 */ }
}

/* ---------------------------------------------------------------- 右侧面板 */

function buildClassPanel() {
  renderCurClass();
  renderClasses();
}

function renderCurClass() {
  const box = $('#curClass');
  box.innerHTML = '';
  const c = S.classes.find((x) => x.id === S.curClass);
  if (!c) return;
  const sw = document.createElement('span');
  sw.className = 'sw';
  sw.style.background = classColor(c.id);
  const nm = document.createElement('span');
  nm.className = 'nm';
  nm.textContent = c.name;
  const key = document.createElement('kbd');
  key.textContent = CLASS_KEY[c.id] || '·';
  box.append(sw, nm, key);
  box.title = c.desc;
}

function renderClasses() {
  const wrap = $('#classes');
  wrap.innerHTML = '';
  const counts = new Map();
  const pend = new Map();
  for (const b of S.boxes) {
    counts.set(b.id, (counts.get(b.id) || 0) + 1);
    if (b.origin === 'prelabel') pend.set(b.id, (pend.get(b.id) || 0) + 1);
  }

  for (const c of S.classes) {
    const el = document.createElement('div');
    el.className = 'crow'
      + (c.id === S.curClass ? ' on' : '')
      + (S.hidden.has(c.id) ? ' off' : '')
      + (pend.get(c.id) ? ' has-pending' : '');
    el.dataset.id = String(c.id);
    el.title = `${c.name} — ${c.desc}`;

    const sw = document.createElement('span');
    sw.className = 'sw';
    sw.style.background = classColor(c.id);
    const nm = document.createElement('span');
    nm.className = 'cname';
    nm.textContent = c.name;
    const acc = document.createElement('button');
    acc.className = 'accept';
    acc.type = 'button';
    acc.textContent = '✓';
    acc.title = pend.get(c.id)
      ? `确认本图「${c.name}」的 ${pend.get(c.id)} 个待确认框（虚线 → 实线，不改位置）`
      : '这一类没有待确认的框（已全部确认）';
    acc.disabled = !pend.get(c.id);
    // 没有待确认的就**完全不显示**（不再「悬停冒出一个点了没反应的对勾」）
    if (!pend.get(c.id)) {
      acc.style.visibility = 'hidden';
      acc.tabIndex = -1;
    }
    acc.addEventListener('click', (ev) => { ev.stopPropagation(); acceptPrelabels(c.id); });
    const cnt = document.createElement('span');
    cnt.className = 'ccount';
    cnt.textContent = counts.get(c.id) ? String(counts.get(c.id)) : '';
    const key = document.createElement('span');
    key.className = 'ckey';
    key.textContent = CLASS_KEY[c.id] || '';
    const eye = document.createElement('button');
    eye.className = 'eye';
    eye.type = 'button';
    eye.textContent = S.hidden.has(c.id) ? '○' : '◉';
    eye.title = S.hidden.has(c.id) ? '显示这一类' : '隐藏这一类（只影响显示）';
    eye.addEventListener('click', (ev) => { ev.stopPropagation(); toggleHidden(c.id); });

    el.append(sw, nm, acc, cnt, key, eye);
    el.addEventListener('click', () => setClass(c.id));
    wrap.appendChild(el);
  }
}

function renderRight() {
  renderCurClass();
  renderClasses();
  renderSelBox();
  renderBoxList();
  updateStageInfo();
  updateReviewedBtn();
}

function renderSelBox() {
  const wrap = $('#selBox');
  wrap.innerHTML = '';
  const idxs = selIndices();
  if (!idxs.length) {
    wrap.className = 'selbox muted';
    wrap.textContent = '未选中（点框、Shift 点可多选）';
    return;
  }
  wrap.className = 'selbox';

  if (idxs.length > 1) {
    const head = document.createElement('div');
    head.className = 'sel-top';
    const label = document.createElement('span');
    label.style.cssText = 'flex:1 1 auto;font-size:12px;color:var(--text)';
    label.textContent = `已选 ${idxs.length} 个框`;
    const del = document.createElement('button');
    del.className = 'btn ghost danger sq';
    del.title = '删除选中的框 (Del)';
    del.textContent = '🗑';
    del.addEventListener('click', deleteSelected);
    head.append(label, del);

    const acts = document.createElement('div');
    acts.className = 'sel-acts';
    const mk = document.createElement('button');
    mk.className = 'btn ghost';
    mk.textContent = `设为 ${className(S.curClass)}`;
    mk.addEventListener('click', () => setClass(S.curClass));
    const cp = document.createElement('button');
    cp.className = 'btn ghost';
    cp.textContent = '复制';
    cp.addEventListener('click', duplicateSelection);
    acts.append(mk, cp);

    const acts2 = document.createElement('div');
    acts2.className = 'sel-acts';
    const ok = document.createElement('button');
    ok.className = 'btn ghost';
    const nPending = selBoxes().filter((b) => b.origin === 'prelabel').length;
    ok.textContent = nPending ? `确认选中（${nPending} 个待确认）` : '确认选中';
    ok.disabled = !nPending;
    ok.title = '把这些框标为「已确认」（虚线 → 实线）';
    ok.addEventListener('click', () => { acceptSelected(); renderRight(); });
    acts2.append(ok);

    const unsel = document.createElement('button');
    unsel.className = 'btn ghost';
    unsel.textContent = '取消选择';
    unsel.addEventListener('click', () => { setSel(-1); renderRight(); scheduleDraw(); });

    const hint = document.createElement('div');
    hint.className = 'muted';
    hint.style.fontSize = '10px';
    hint.textContent = '拖动任一选中框 = 整组移动；方向键微调；Del 删除';

    wrap.append(head, acts, acts2, unsel, hint);
    return;
  }

  const b = S.boxes[idxs[0]];
  if (!b) {
    wrap.className = 'selbox muted';
    wrap.textContent = '未选中（点框、Shift 点可多选）';
    return;
  }

  const top = document.createElement('div');
  top.className = 'sel-top';
  const sel = document.createElement('select');
  sel.setAttribute('aria-label', '框的类别');
  S.classes.forEach((c) => {
    const o = document.createElement('option');
    o.value = String(c.id);
    o.textContent = `${c.id} · ${c.name}`;
    sel.appendChild(o);
  });
  sel.value = String(b.id);
  sel.addEventListener('change', () => {
    const id = Number(sel.value);
    commit(() => { b.id = id; b.cls = className(id); markManual(b); });
  });
  const del = document.createElement('button');
  del.className = 'btn ghost danger sq';
  del.title = '删除这个框 (Del)';
  del.textContent = '🗑';
  del.addEventListener('click', deleteSelected);
  top.append(sel, del);

  const grid = document.createElement('div');
  grid.className = 'grid4';
  const fields = [['x0', 'x0'], ['y0', 'y0'], ['x1', 'x1'], ['y1', 'y1']];
  for (const [key, label] of fields) {
    const lab = document.createElement('label');
    lab.textContent = label;
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.step = '1';
    inp.value = String(Math.round(b[key]));
    inp.setAttribute('aria-label', label);
    inp.addEventListener('focus', () => { inp.dataset.before = JSON.stringify(S.boxes); });
    inp.addEventListener('input', () => {
      const v = Number(inp.value);
      if (!Number.isFinite(v)) return;
      const box = S.boxes[S.sel];
      if (!box) return;
      if (key === 'x0') box.x0 = clamp(v, 0, box.x1 - 2);
      if (key === 'y0') box.y0 = clamp(v, 0, box.y1 - 2);
      if (key === 'x1') box.x1 = clamp(v, box.x0 + 2, S.iw);
      if (key === 'y1') box.y1 = clamp(v, box.y0 + 2, S.ih);
      markManual(box);
      touched({ light: true });
    });
    inp.addEventListener('blur', () => {
      if (!inp.dataset.before) return;
      if (inp.dataset.before !== JSON.stringify(S.boxes)) {
        try { S.undo.push({ boxes: JSON.parse(inp.dataset.before), sel: S.sel }); } catch (_) { /* 忽略 */ }
        S.redo.length = 0;
      }
      inp.dataset.before = '';
      renderBoxList();
    });
    lab.appendChild(inp);
    grid.appendChild(lab);
  }

  const acts = document.createElement('div');
  acts.className = 'sel-acts';
  const mk = document.createElement('button');
  mk.className = 'btn ghost';
  mk.textContent = '设为当前类别';
  mk.addEventListener('click', () => setClass(S.curClass));
  const unsel = document.createElement('button');
  unsel.className = 'btn ghost';
  unsel.textContent = '取消选中';
  unsel.addEventListener('click', () => { setSel(-1); renderRight(); scheduleDraw(); });
  acts.append(mk, unsel);

  const origin = document.createElement('div');
  origin.className = 'muted';
  origin.style.fontSize = '10px';
  origin.textContent = b.origin === 'manual'
    ? '手工框（已确认）'
    : `预标注 · 置信度 ${b.conf.toFixed(2)}${b.conf < S.lowThr ? ' · 待确认' : ''}`;

  wrap.append(top, grid, acts, origin);
}

function renderBoxList() {
  const wrap = $('#boxList');
  wrap.innerHTML = '';
  $('#boxCount').textContent = S.boxes.length ? `${S.boxes.length} 个` : '';

  if (!S.boxes.length) {
    const d = document.createElement('div');
    d.className = 'empty';
    d.style.padding = '14px 8px';
    d.textContent = '还没有框';
    wrap.appendChild(d);
    return;
  }

  S.boxes.forEach((b, i) => {
    const el = document.createElement('div');
    el.className = 'bitem' + (isSelected(i) ? ' on' : '');
    el.title = '点击选中；Shift 点击多选';
    el.addEventListener('click', (ev) => {
      setSel(i, { add: ev.shiftKey });
      renderRight();
      scheduleDraw();
    });

    const sw = document.createElement('span');
    sw.className = 'sw';
    sw.style.background = classColor(b.id);
    const nm = document.createElement('span');
    nm.className = 'bn';
    nm.textContent = b.cls;
    const size = document.createElement('span');
    size.className = 'bc';
    size.textContent = `${Math.round(b.x1 - b.x0)}×${Math.round(b.y1 - b.y0)}`;
    const mark = document.createElement('span');
    mark.className = 'bq';
    if (b.origin === 'manual') { mark.textContent = '✓'; mark.style.color = '#7fd394'; }
    else if (b.conf < S.lowThr) mark.textContent = b.conf.toFixed(2);
    else mark.textContent = '';

    el.append(sw, nm, size, mark);
    wrap.appendChild(el);
  });
}

function renderAll() {
  renderRight();
  updateHeader();
  updateStageInfo();
  syncOpsUi();
  scheduleDraw();
  updateProgress();
}

/* ---------------------------------------------------------------- 弹窗 */

function openModal(title, fill) {
  $('#modalTitle').textContent = title;
  const body = $('#modalBody');
  body.innerHTML = '';
  fill(body);
  $('#modal').classList.remove('hidden');
  $('#modalClose').focus();
}

function closeModal() {
  $('#modal').classList.add('hidden');
}

/* ---------------------------------------------------------------- 文件夹 / 预标注 */

function browsePath(kind, initial) {
  return new Promise((resolve) => {
    const isFile = kind === 'classes';
    const mask = document.createElement('div');
    mask.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.55);'
      + 'z-index:90;display:flex;align-items:center;justify-content:center;padding:18px';

    const card = document.createElement('div');
    card.style.cssText = 'width:min(700px,94vw);max-height:84vh;background:#161a22;'
      + 'border:1px solid #2b3341;border-radius:12px;display:flex;flex-direction:column;'
      + 'box-shadow:0 24px 60px rgba(0,0,0,.55);overflow:hidden';

    const head = document.createElement('div');
    head.style.cssText = 'display:flex;align-items:center;gap:10px;padding:12px 14px;'
      + 'border-bottom:1px solid #262d3a';
    const title = el('b', '', isFile ? '选择类别文件' : '选择文件夹');
    title.style.cssText = 'flex:1;font-size:13px';
    const closeBtn = el('button', 'btn ghost', '✕');
    closeBtn.type = 'button';
    closeBtn.style.cssText = 'padding:2px 8px';
    head.append(title, closeBtn);

    const pathRow = document.createElement('div');
    pathRow.style.cssText = 'display:flex;gap:6px;padding:10px 14px;border-bottom:1px solid #262d3a';
    const upBtn = el('button', 'btn ghost', '↑ 上一级');
    upBtn.type = 'button';
    const pathInput = document.createElement('input');
    pathInput.type = 'text';
    pathInput.style.cssText = 'flex:1 1 auto;min-width:0';
    pathInput.setAttribute('aria-label', '当前路径');
    const goBtn = el('button', 'btn ghost', '转到');
    goBtn.type = 'button';
    pathRow.append(upBtn, pathInput, goBtn);

    const list = document.createElement('div');
    list.style.cssText = 'flex:1 1 auto;overflow:auto;padding:8px 10px;min-height:220px;max-height:52vh';

    const foot = document.createElement('div');
    foot.style.cssText = 'display:flex;gap:8px;justify-content:flex-end;align-items:center;'
      + 'padding:10px 14px;border-top:1px solid #262d3a';
    const hint = el('div', 'muted', isFile ? '双击 / 单击 .json 文件直接选中' : '单击文件夹进入');
    hint.style.cssText = 'flex:1;font-size:11px';
    const cancel = el('button', 'btn ghost', '取消');
    cancel.type = 'button';
    const pick = el('button', 'btn primary', isFile ? '选择文件' : '选择此文件夹');
    pick.type = 'button';
    pick.hidden = isFile;
    foot.append(hint, cancel, pick);

    card.append(head, pathRow, list, foot);
    mask.append(card);
    document.body.append(mask);
    pathInput.focus();

    let cur = '';

    function done(value) {
      mask.remove();
      document.removeEventListener('keydown', onKey);
      resolve(value || '');
    }
    function onKey(e) {
      if (e.key === 'Escape') { e.preventDefault(); done(''); }
    }
    document.addEventListener('keydown', onKey);
    closeBtn.addEventListener('click', () => done(''));
    cancel.addEventListener('click', () => done(''));
    mask.addEventListener('click', (e) => { if (e.target === mask) done(''); });

    const join = (base, name) => {
      const sep = base.includes('\\') ? '\\' : '/';
      return base.replace(/[\\/]+$/, '') + sep + name;
    };

    function row(icon, text, onPick, isDir) {
      const b = el('button', 'btn ghost', '');
      b.type = 'button';
      b.style.cssText = 'display:flex;width:100%;text-align:left;justify-content:flex-start;'
        + 'gap:8px;padding:7px 9px;margin:2px 0;font-size:12px';
      const ic = el('span', '', icon);
      ic.style.cssText = 'opacity:.75;width:16px;text-align:center';
      const tx = el('span', '', text);
      tx.style.cssText = 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap';
      b.append(ic, tx);
      b.addEventListener('click', onPick);
      if (!isDir) {
        b.addEventListener('dblclick', onPick);
      }
      list.append(b);
    }

    function render(r) {
      cur = r.path || '';
      pathInput.value = cur;
      list.innerHTML = '';
      if (r.roots && r.roots.length) {
        const roots = el('div');
        roots.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;padding:2px 4px 8px';
        r.roots.forEach((root) => {
          const b = el('button', 'btn ghost', root.replace(/\\$/, ''));
          b.type = 'button';
          b.style.cssText = 'padding:3px 9px;font-size:11px';
          b.addEventListener('click', () => load(root));
          roots.append(b);
        });
        list.append(roots);
      }
      if (r.parent) {
        row('↰', '..（上一级）', () => load(r.parent), true);
      }
      (r.dirs || []).forEach((name) => row('📁', name, () => load(join(cur, name)), true));
      (r.files || []).forEach((name) => row('📄', name, () => done(join(cur, name)), false));
      if (!r.dirs.length && !r.files.length) {
        const empty = el('div', 'muted', '这个目录里没有可选项');
        empty.style.cssText = 'padding:16px;font-size:12px';
        list.append(empty);
      }
    }

    async function load(p) {
      list.innerHTML = '';
      const loading = el('div', 'muted', '读取中…');
      loading.style.cssText = 'padding:16px;font-size:12px';
      list.append(loading);
      try {
        const r = await api('/api/ls?kind=' + encodeURIComponent(kind)
          + '&path=' + encodeURIComponent(p || ''));
        render(r);
      } catch (e) {
        list.innerHTML = '';
        const bad = el('div', 'muted', '读取失败：' + e.message);
        bad.style.cssText = 'padding:16px;font-size:12px;color:#ff8a8a';
        list.append(bad);
      }
    }

    upBtn.addEventListener('click', () => {
      // 从当前路径推上一级；跨盘符时 load 会回落到最近存在的目录
      const sep = cur.includes('\\') ? '\\' : '/';
      const trimmed = cur.replace(/[\\/]+$/, '');
      const i = trimmed.lastIndexOf(sep);
      if (i > 0) load(trimmed.slice(0, i));
    });
    goBtn.addEventListener('click', () => load(pathInput.value.trim()));
    pathInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); load(pathInput.value.trim()); }
    });
    pick.addEventListener('click', () => done(cur));

    load(initial || '');
  });
}

function openDirs() {
  openModal('文件夹与预标注', (body) => {
    const note = el('div', 'muted',
      '图片目录只读扫描，标注写到输出目录；不会复制或移动你的图片。'
      + '路径可以手填，也可以点「浏览」在页面里直接选目录。');
    note.style.cssText = 'font-size:11.5px;line-height:1.7;margin-bottom:14px';
    body.append(note);

    const cmd = el('div', 'mono',
      `python tools/prelabel.py --weights 你的权重.pt --images "${S.imagesDir}" --out "${S.prelabelDir}"`);
    cmd.style.cssText = 'font-size:10.5px;line-height:1.6;background:#0d1117;border:1px solid #2a3140;'
      + 'border-radius:6px;padding:7px 9px;margin-bottom:14px;user-select:all;word-break:break-all';
    cmd.title = '复制到命令行运行，完成后点下面的「导入预标注」';
    body.append(cmd);

    function field(labelText, value, kind, placeholder) {
      const wrap = el('div');
      wrap.style.cssText = 'margin-bottom:12px';
      const lab = el('div', 'muted', labelText);
      lab.style.cssText = 'font-size:11.5px;margin-bottom:5px';
      const row = el('div', 'cls-row');
      row.style.cssText = 'display:flex;gap:6px;align-items:center';
      const input = document.createElement('input');
      input.type = 'text';
      input.value = value || '';
      input.placeholder = placeholder || '';
      input.style.cssText = 'flex:1 1 auto;min-width:0';
      const browse = el('button', 'btn ghost', '浏览…');
      browse.type = 'button';
      browse.addEventListener('click', async () => {
        const picked = await browsePath(kind, input.value.trim());
        if (picked) input.value = picked;
      });
      row.append(input, browse);
      wrap.append(lab, row);
      return { wrap, input };
    }

    const img = field('输入图片目录', S.imagesDir, 'images', '例如 D:\\dataset\\images');
    const lab = field('输出标注目录', S.labelsDir, 'labels', '例如 D:\\dataset\\labels');
    const pre = field('预标注目录（可选）', S.prelabelDir, 'prelabel', '例如 D:\\dataset\\prelabel');
    const cls = field('类别文件', S.classesFile, 'classes', '例如 D:\\dataset\\classes.json');
    body.append(img.wrap, lab.wrap, pre.wrap, cls.wrap);

    const opts = el('div');
    opts.style.cssText = 'display:flex;gap:16px;flex-wrap:wrap;margin:4px 0 10px';
    const mkChk = (text, checked) => {
      const l = el('label', 'chk');
      const i = document.createElement('input');
      i.type = 'checkbox';
      i.checked = checked;
      l.append(i, document.createTextNode(' ' + text));
      return { label: l, input: i };
    };
    const overwrite = mkChk('覆盖已有标注', false);
    const sync = mkChk('只刷新未检查的图（保留手工框）', false);
    opts.append(overwrite.label, sync.label);
    body.append(opts);

    const state = el('div', 'muted', '');
    state.style.cssText = 'font-size:11px;margin-top:8px;line-height:1.6';

    const foot = el('div', 'cls-foot');
    foot.style.cssText = 'display:flex;gap:8px;justify-content:flex-end;margin-top:14px';
    const seedBtn = el('button', 'btn ghost', '导入预标注');
    seedBtn.type = 'button';
    const applyBtn = el('button', 'btn primary', '应用并重载');
    applyBtn.type = 'button';
    foot.append(seedBtn, applyBtn);
    body.append(foot);

    seedBtn.addEventListener('click', async () => {
      seedBtn.disabled = applyBtn.disabled = true;
      state.textContent = '正在导入预标注…';
      try {
        const r = await api('/api/seed', {
          method: 'POST',
          body: { overwrite: overwrite.input.checked, sync: sync.input.checked },
        });
        state.textContent = `导入 ${r.copied} 个${r.skipped ? `，跳过 ${r.skipped} 个` : ''}；`
          + `当前 ${r.labeled} / ${r.images} 张有标注。`;
        toast('预标注已导入，正在刷新…');
        setTimeout(() => location.reload(), 600);
      } catch (e) {
        state.textContent = '';
        toast('导入失败：' + e.message, true, 6000);
        seedBtn.disabled = applyBtn.disabled = false;
      }
    });

    applyBtn.addEventListener('click', async () => {
      const images = img.input.value.trim();
      const labels = lab.input.value.trim();
      if (!images || !labels) {
        toast('输入目录和输出目录都要填', true);
        return;
      }
      seedBtn.disabled = applyBtn.disabled = true;
      state.textContent = '正在扫描…';
      try {
        const r = await api('/api/dirs', {
          method: 'POST',
          body: {
            images, labels,
            prelabel: pre.input.value.trim(),
            classes: cls.input.value.trim(),
          },
        });
        state.textContent = `已切换：${r.count} 张图。正在重载…`;
        if (r.warning) {
          toast(r.warning, /失败/.test(r.warning), 5000);
        } else {
          toast(`已切换，共 ${r.count} 张图`);
        }
        setTimeout(() => location.reload(), 500);
      } catch (e) {
        state.textContent = '';
        toast('切换失败：' + e.message, true, 6000);
        seedBtn.disabled = applyBtn.disabled = false;
      }
    });
  });
}

async function uploadFiles(files, batch, listEl, stateEl) {
  const arr = [...files].filter((f) => /\.(png|jpe?g|webp|bmp)$/i.test(f.name) || (f.type || '').startsWith('image/'));
  if (!arr.length) {
    toast('没有可上传的图片（png / jpg / webp / bmp）', true);
    return { ok: 0, bad: 0 };
  }
  let ok = 0;
  let bad = 0;
  for (const f of arr) {
    const item = el('div', 'up-item');
    const st = el('span', 'st', '上传中');
    item.append(st, el('span', 'nm', f.name), el('span', 'sz', kbText(f.size)));
    listEl.appendChild(item);
    listEl.scrollTop = listEl.scrollHeight;
    try {
      const url = `/api/upload?batch=${encodeURIComponent(batch)}&name=${encodeURIComponent(f.name)}`;
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: f,
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) throw new Error((data && data.error) || `HTTP ${res.status}`);
      st.textContent = '已上传';
      item.classList.add('ok');
      item.title = data && data.stem ? `stem: ${data.stem}` : '';
      ok += 1;
    } catch (err) {
      st.textContent = '失败';
      item.classList.add('bad');
      item.title = err.message;
      bad += 1;
    }
    if (stateEl) stateEl.textContent = `已传 ${ok} 张${bad ? `，失败 ${bad} 张` : ''}…`;
  }
  return { ok, bad };
}

function openUpload() {
  const now = new Date();
  const defBatch = `up-${String(now.getMonth() + 1).padStart(2, '0')}${String(now.getDate()).padStart(2, '0')}`;

  openModal('上传图片', (body) => {
    const row = el('div', 'cls-row');
    row.style.marginBottom = '9px';
    const lab = el('span', 'muted', '批次');
    lab.style.cssText = 'font-size:11.5px;white-space:nowrap';
    const bIn = document.createElement('input');
    bIn.type = 'text';
    bIn.value = defBatch;
    bIn.style.cssText = 'flex:1 1 auto';
    bIn.setAttribute('aria-label', '批次名');
    row.append(lab, bIn);

    const hint = el('div', 'muted',
      '文件会复制到 data/images/<批次>/；也可以直接用「文件夹」按钮把整个目录挂进来（不复制）。'
      + '同名文件自动加序号，不会覆盖。');
    hint.style.cssText = 'font-size:10.5px;margin-bottom:10px;line-height:1.6';

    const drop = el('div', 'drop');
    drop.tabIndex = 0;
    drop.setAttribute('role', 'button');
    drop.append(
      el('b', '', '拖拽图片到这里，或点击选择'),
      el('small', '', 'png / jpg / webp / bmp · 单张 ≤ 32MB · 可一次多选'),
    );

    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = 'image/png,image/jpeg,image/webp,image/bmp';
    fileInput.multiple = true;
    fileInput.className = 'hidden';

    // 整个文件夹上传：浏览器会递归列出目录里的文件，uploadFiles 只挑图片。
    const dirInput = document.createElement('input');
    dirInput.type = 'file';
    dirInput.multiple = true;
    dirInput.webkitdirectory = true;
    dirInput.className = 'hidden';

    const dirBtn = el('button', 'btn ghost', '按文件夹上传…');
    dirBtn.type = 'button';
    dirBtn.style.marginTop = '8px';
    dirBtn.addEventListener('click', () => dirInput.click());

    const list = el('div', 'up-list');
    const state = el('div', 'muted', '');
    state.style.cssText = 'font-size:11.5px;margin-top:10px';

    let busy = false;
    async function take(fileList) {
      if (busy || !fileList || !fileList.length) return;
      busy = true;
      drop.classList.add('hot');
      const batch = bIn.value.trim() || defBatch;
      const res = await uploadFiles(fileList, batch, list, state);
      busy = false;
      drop.classList.remove('hot');
      if (res.ok) {
        await refreshData();
        state.textContent = `本次上传 ${res.ok} 张${res.bad ? `，失败 ${res.bad} 张` : ''} · 现在共 ${S.images.length} 张`;
      } else {
        state.textContent = '没有成功上传的图片';
      }
    }

    drop.addEventListener('click', () => fileInput.click());
    drop.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
    });
    fileInput.addEventListener('change', () => { take(fileInput.files); fileInput.value = ''; });
    dirInput.addEventListener('change', () => {
      const fs = dirInput.files;
      if (fs && fs.length) {
        const rel = fs[0].webkitRelativePath || '';
        const folder = rel.split('/')[0];
        if (folder) bIn.value = folder.slice(0, 40);
        take(fs);
      }
      dirInput.value = '';
    });
    for (const ev of ['dragenter', 'dragover']) {
      drop.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.add('hot'); });
    }
    for (const ev of ['dragleave', 'dragend']) {
      drop.addEventListener(ev, () => drop.classList.remove('hot'));
    }
    drop.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      drop.classList.remove('hot');
      take(e.dataTransfer && e.dataTransfer.files);
    });

    const foot = el('div', 'cls-foot');
    const tip = el('div', 'muted', '上传后可立刻开始标注；标注写到 data/labels/。');
    tip.style.cssText = 'font-size:10.5px';
    foot.style.marginTop = '12px';
    const spacer = el('div', 'grow');
    const close = el('button', 'btn', '完成');
    close.addEventListener('click', () => closeModal());
    foot.append(tip, spacer, close);

    body.append(row, hint, drop, dirBtn, fileInput, dirInput, list, state, foot);
  });
}

/* ---------------------------------------------------------------- 类别管理 */

async function reloadCurrent() {
  const stem = S.stem;
  if (!stem) return;
  S.stem = null;
  S.img = null;
  await loadImage(stem);
}

async function openClasses() {
  let stats = null;
  try { stats = await api('/api/stats'); } catch (_) { /* 没统计也能改类别 */ }
  const counts = (stats && stats.per_class) || {};

  openModal('管理类别', (body) => {
    const draft = S.classes.map((c) => ({ prev: c.name, name: c.name, desc: c.desc || '' }));
    const editor = el('div', 'cls-editor');

    const redraw = () => {
      editor.innerHTML = '';
      draft.forEach((it, i) => {
        const row = el('div', 'cls-row');
        row.append(el('span', 'id', String(i + 1)));
        const sw = el('span', 'sw');
        sw.style.background = classColor(i);
        row.append(sw);

        const nm = document.createElement('input');
        nm.type = 'text';
        nm.className = 'nm';
        nm.value = it.name;
        nm.setAttribute('aria-label', `第 ${i + 1} 个类别名`);
        nm.addEventListener('input', () => { it.name = nm.value.trim(); });

        const ds = document.createElement('input');
        ds.type = 'text';
        ds.className = 'ds';
        ds.value = it.desc;
        ds.placeholder = '说明（可选，只给人看）';
        ds.setAttribute('aria-label', `第 ${i + 1} 个类别说明`);
        ds.addEventListener('input', () => { it.desc = ds.value; });

        const n = it.prev ? (counts[it.prev] ? counts[it.prev].boxes : 0) : 0;
        const cnt = el('span', 'cnt', n ? `${n} 个框` : '—');
        if (n) cnt.style.color = '#e8bf74';

        const del = el('button', 'del', '✕');
        del.type = 'button';
        del.title = '删除这个类别';
        del.addEventListener('click', () => {
          if (draft.length <= 1) { toast('至少要留一个类别', true); return; }
          draft.splice(i, 1);
          redraw();
        });

        row.append(nm, ds, cnt, del);
        editor.appendChild(row);
      });
    };
    redraw();

    const add = el('button', 'btn ghost', '＋ 新增类别');
    add.addEventListener('click', () => {
      if (draft.length >= 60) { toast('最多 60 个类别', true); return; }
      draft.push({ prev: '', name: '', desc: '' });
      redraw();
      const inputs = editor.querySelectorAll('input.nm');
      const last = inputs[inputs.length - 1];
      if (last) last.focus();
    });

    const note = el('div', 'note');
    note.innerHTML = '改名字 / 调顺序都<strong>按名字同步</strong>到已有标注（不需要重标）；'
      + '删掉的类别，它名下的框会被删除。保存前会把整份标注备份到 '
      + '<span class="mono">data/.history/_classes-*</span>。<br>'
      + '类别顺序就是 YOLO 的 class id，保存后建议重新生成数据集的 yaml。';

    const foot = el('div', 'cls-foot');
    const save = el('button', 'btn primary', '保存并同步标注');
    const spacer = el('div', 'grow');
    save.addEventListener('click', async () => {
      const names = draft.map((x) => x.name);
      if (names.some((n) => !n)) { toast('类别名不能为空', true); return; }
      const lower = names.map((n) => n.toLowerCase());
      if (new Set(lower).size !== lower.length) { toast('类别名有重复', true); return; }

      const keep = new Set(names);
      // 一行的 prev 就是「这个旧类别被这一行接管了」（可能还改了名），它名下的框不会丢
      const keptPrev = new Set(draft.map((x) => x.prev).filter(Boolean));
      let lost = 0;
      for (const c of S.classes) {
        if (keep.has(c.name) || keptPrev.has(c.name)) continue;
        lost += (counts[c.name] ? counts[c.name].boxes : 0);
      }
      let allowDrop = false;
      if (lost > 0) {
        if (!window.confirm(`被删除的类别名下还有 ${lost} 个框，保存后这些框会被删除。\n（会先备份到 data/.history/）确定继续？`)) {
          return;
        }
        allowDrop = true;
      }

      save.disabled = true;
      const label = save.textContent;
      save.textContent = '保存中…（会重写全部标注）';
      try {
        await flushSave();
        const res = await api('/api/classes', {
          method: 'POST',
          body: {
            classes: draft.map(({ name, desc, prev }) => ({ name, desc, prev })),
            allow_drop: allowDrop,
          },
        });
        closeModal();
        const m = res.migrated;
        let msg = `类别已保存（${res.classes.length} 类）`;
        if (m) {
          const files = (m.labels.files || 0) + (m.prelabel.files || 0);
          const dropped = (m.labels.dropped || 0) + (m.prelabel.dropped || 0);
          msg += `，重写 ${files} 个标注文件`;
          if (dropped) msg += `，丢弃 ${dropped} 个框`;
        }
        toast(msg, false, 6000);
        await refreshData();
        await reloadCurrent();
        syncFixedUi();
      } catch (err) {
        save.disabled = false;
        save.textContent = label;
        toast('保存类别失败：' + err.message, true, 6000);
      }
    });
    foot.append(save, spacer, add);

    body.append(editor, foot, note);
  });
}

async function openHistory() {
  if (!S.stem) { toast('先选一张图'); return; }
  openModal('历史版本', (body) => { body.textContent = '加载中…'; });
  try {
    const data = await api('/api/history/' + encodeURIComponent(S.stem));
    const items = data.items || [];
    openModal(`历史版本 · ${items.length} 份`, (body) => {
      if (!items.length) {
        const d = document.createElement('div');
        d.className = 'empty';
        d.textContent = '还没有历史版本：从第二次修改开始，每次保存前会自动留一份（每分钟最多 1 份，保留 30 份）。';
        body.appendChild(d);
        return;
      }
      const list = document.createElement('div');
      list.className = 'hist-list';
      for (const it of items) {
        const row = document.createElement('div');
        row.className = 'hist-item';
        const t = document.createElement('span');
        t.className = 'ht';
        t.textContent = it.ts;
        const m = document.createElement('span');
        m.className = 'hm';
        m.textContent = `${it.boxes} 个框` +
          (it.pending ? ` · ${it.pending} 个待确认` : '') +
          (it.reviewed ? ' · 已检查' : '');
        const btn = document.createElement('button');
        btn.className = 'btn';
        btn.textContent = '恢复';
        btn.addEventListener('click', () => restoreHistory(it.name));
        row.append(t, m, btn);
        list.appendChild(row);
      }
      body.appendChild(list);
      const note = document.createElement('div');
      note.className = 'note';
      note.innerHTML = '恢复前会把**当前**内容也存一份，所以恢复错了可以再恢复回来。<br>'
        + '历史只存标注（不含图片），文件在 <span class="mono">data/.history/&lt;图片名&gt;/</span>。';
      body.appendChild(note);
    });
  } catch (err) {
    closeModal();
    toast('读取历史失败：' + err.message, true);
  }
}

async function restoreHistory(name) {
  if (!S.stem) return;
  try {
    const saved = await api('/api/history/' + encodeURIComponent(S.stem), {
      method: 'POST', body: { name },
    });
    S.boxes = (saved.box_list || []).map(normalizeBox);
    S.reviewed = !!saved.reviewed;
    setSel(-1);
    S.undo = [];
    S.redo = [];
    S.rev = 0;
    S.dirty = false;
    setSaveState('saved');
    mergeSaved(saved);
    renderAll();
    closeModal();
    toast('已恢复历史版本');
  } catch (err) {
    toast('恢复失败：' + err.message, true);
  }
}

async function openStats() {
  openModal('标注统计', (body) => { body.textContent = '加载中…'; });
  try {
    const st = await api('/api/stats');
    openModal('标注统计', (body) => renderStats(body, st));
  } catch (err) {
    toast('统计读取失败：' + err.message, true);
  }
}

function renderStats(body, st) {
  const cards = document.createElement('div');
  cards.className = 'stat-cards';
  const card = (num, label) => {
    const d = document.createElement('div');
    d.className = 'stat-card';
    const b = document.createElement('b');
    b.textContent = String(num);
    const s = document.createElement('span');
    s.textContent = label;
    d.append(b, s);
    return d;
  };
  const pct = st.images ? Math.round((st.reviewed / st.images) * 100) : 0;
  cards.append(
    card(st.images, '图片总数'),
    card(st.reviewed, `已检查（${pct}%）`),
    card(st.boxes, '框总数'),
    card(st.low_conf, '低置信待确认'),
  );
  body.appendChild(cards);

  const max = Math.max(1, ...Object.values(st.per_class).map((v) => v.boxes));

  const h = document.createElement('h4');
  h.textContent = '每类实例数（训练建议 ≥300）';
  body.appendChild(h);

  // 每类「已检查图片数」：直接用列表里的 cls_counts + reviewed 算，避免再读一遍盘
  const reviewedWith = new Map();
  for (const it of S.images) {
    if (!it.reviewed) continue;
    for (const [name, n] of Object.entries(it.cls_counts || {})) {
      if (n) reviewedWith.set(name, (reviewedWith.get(name) || 0) + 1);
    }
  }

  const tbl = document.createElement('table');
  tbl.className = 'tbl';
  tbl.innerHTML = '<thead><tr><th>类别</th><th style="text-align:right">框数</th>'
    + '<th style="text-align:right">含该类图片</th><th style="text-align:right">已检查</th>'
    + '<th style="text-align:right">还差</th><th style="width:26%">相对量</th></tr></thead>';
  const tb = document.createElement('tbody');
  Object.entries(st.per_class || {}).forEach(([name, v]) => {
    const cid = S.classes.find((c) => c.name === name);
    const tr = document.createElement('tr');
    const td0 = document.createElement('td');
    const sw = document.createElement('span');
    sw.className = 'sw';
    sw.style.background = cid ? classColor(cid.id) : '#666';
    td0.append(sw, document.createTextNode(name));
    const td1 = document.createElement('td');
    td1.className = 'num' + (v.boxes ? '' : ' zero');
    td1.textContent = v.boxes ? String(v.boxes) : '0';
    const td2 = document.createElement('td');
    td2.className = 'num' + (v.images ? '' : ' zero');
    td2.textContent = v.images ? String(v.images) : '0';
    const td3 = document.createElement('td');
    td3.className = 'num';
    td3.textContent = String(reviewedWith.get(name) || 0);
    const td4 = document.createElement('td');
    const gap = Math.max(0, 300 - v.boxes);
    td4.className = 'num' + (gap ? ' zero' : '');
    td4.textContent = gap ? String(gap) : '✓';
    const td5 = document.createElement('td');
    const bar = document.createElement('div');
    bar.className = 'mini-bar';
    const fill = document.createElement('i');
    fill.style.width = `${Math.round((v.boxes / max) * 100)}%`;
    bar.appendChild(fill);
    td5.appendChild(bar);
    tr.append(td0, td1, td2, td3, td4, td5);
    tb.appendChild(tr);
  });
  tbl.appendChild(tb);
  body.appendChild(tbl);

  const h2 = document.createElement('h4');
  h2.textContent = '分布 / 批次进度';
  body.appendChild(h2);

  const dist = document.createElement('table');
  dist.className = 'tbl';
  dist.innerHTML = '<thead><tr><th>维度</th><th style="text-align:right">图片数</th>'
    + '<th style="text-align:right">已检查</th></tr></thead>';
  const db = document.createElement('tbody');
  const addRows = (label, total, done) => {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.textContent = label;
    const td2 = document.createElement('td');
    td2.className = 'num';
    td2.textContent = String(total);
    const td3 = document.createElement('td');
    td3.className = 'num' + (done ? '' : ' zero');
    td3.textContent = String(done);
    tr.append(td, td2, td3);
    db.appendChild(tr);
  };
  const reviewedBy = (pred) => S.images.filter((it) => pred(it) && it.reviewed).length;
  Object.entries(st.by_theme || {}).forEach(([k, v]) =>
    addRows(`主题 · ${k}`, v, reviewedBy((it) => it.theme === k)));
  Object.entries(st.by_page || {}).forEach(([k, v]) =>
    addRows(`页面 · ${k}`, v, reviewedBy((it) => it.page === k)));
  const byTag = {};
  for (const it of S.images) {
    byTag[it.tag] = byTag[it.tag] || { total: 0, done: 0 };
    byTag[it.tag].total += 1;
    if (it.reviewed) byTag[it.tag].done += 1;
  }
  Object.entries(byTag).sort().forEach(([tag, v]) =>
    addRows(`批次 · ${tag}`, v.total, v.done));
  dist.appendChild(db);
  body.appendChild(dist);

  const empty = Object.entries(st.per_class || {}).filter(([, v]) => v.boxes === 0).map(([k]) => k);
  if (empty.length) {
    const note = document.createElement('div');
    note.className = 'note';
    note.innerHTML = `<b>还没有标注的类别（${empty.length}）：</b>${empty.join('、')}<br>`
      + '这些类别训练时完全学不到 —— 需要在图上补标，或确认它们确实不该出现。';
    body.appendChild(note);
  }

  const tip = document.createElement('div');
  tip.className = 'note';
  tip.innerHTML = `统计直接读当前标注目录（<span class="mono">${S.labelsDir}</span>），`
    + '写出的 txt 就是 YOLO 训练格式，可直接被训练脚本读取。';
  body.appendChild(tip);
}

function openHelp() {
  openModal('快捷键与工作流', (body) => {
    const grid = document.createElement('div');
    grid.className = 'help-grid';
    const rows = [
      ['A / D', '上一张 / 下一张'],
      ['← → ↑ ↓', '微移选中框 1px（多选整组移动）；未选中时左右切图'],
      ['N', '跳到下一张「未检查」'],
      ['R', '标记已检查（**同时确认本图全部待确认的预标注**，虚线→实线）/ 再按一次取消'],
      ['Shift + R', '同上 + 直接跳下一张（勾了「自动跳」才跳）'],
      [`1–9 0 - = \\（当前 ${S.classes.length} 类）`, '切换当前类别；选中框时改所选（多选则全改）'],
      ['拖空白', '画新框（用当前类别）'],
      ['点框 / Shift 点', '选中 / 多选；拖任一选中框 = 整组移动'],
      ['滚轮', '平移画布（Shift+滚轮 = 左右）'],
      ['Ctrl + 滚轮', '以光标为中心缩放'],
      ['空格 / 中键 + 拖', '临时平移画布'],
      ['B / H', '画框工具 / 平移工具'],
      ['M', '框选工具：在空白处拖一个矩形，圈住（相交）的框都会被选中'],
      ['Shift + 拖空白', '不用切工具也能框选；在框选工具里 Shift+拖 = 累加到已有选择'],
      ['框选后', '拖动任一选中框 = 整组移动；数字键 = 批量改类；Del = 批量删除'],
      ['G', '固定框大小 开 / 关（右栏「当前类别」下面填宽高，或选中一个框按「取」）'],
      ['单击（固定框开）', '在光标处放一个框，**框心就是光标**；点哪儿都算，不会去抓已有的框'],
      ['按住往下拖（固定框开）', '一次铺一排同尺寸的框（会话列表一行一个，整批可一次撤销）'],
      ['Ctrl + 单击（固定框开）', '临时回到常规操作：选中 / 移动已有的框'],
      ['Ctrl + C / V / D', '复制 / 粘贴 / 再复制一份（偏移 12px）'],
      ['Ctrl + A', '全选本图所有框'],
      ['Del', '删除选中的框（多选一起删）'],
      ['Ctrl+Z / Ctrl+Shift+Z', '撤回 / 重做（画布左上角也有按钮）'],
      ['⟲ 重置本图', '画布左上角：丢掉这张图的全部改动、回到刚打开时（这一步也能撤回）'],
      ['F / V / L', '适应窗口 / 显示隐藏框 / 显示隐藏类名'],
      ['Z / Shift+Z', '放大到选中的框 / 回到适应窗口'],
      ['Tab', '全屏画布（收起两侧面板）'],
      ['Esc', '取消选中 / 关闭弹窗 / 关闭窄屏抽屉'],
      ['?', '打开这个说明'],
    ];
    rows.forEach(([k, v]) => {
      const a = document.createElement('div');
      a.className = 'k';
      a.textContent = k;
      const b = document.createElement('div');
      b.className = 'v';
      b.textContent = v;
      grid.append(a, b);
    });
    body.appendChild(grid);

    const note = document.createElement('div');
    note.className = 'note';
    note.innerHTML = `
      <b>虚线框 = 预标注、还没人确认过</b>（实线框是手工画/改过的）。<br>
      「待确认」只表示置信度低，不代表一定错 —— 请按你项目的标注规范判断边界。<br><br>
      改动自动保存到 <span class="mono">data/labels/&lt;图片名&gt;.txt</span>
      （YOLO 格式，训练脚本直接读这里），同名 <span class="mono">.json</span> 记录像素坐标、
      来源、置信度与「已检查」状态。<br><br>
      <b>换数据集 / 补数据</b>：顶栏「＋ 图片」可拖拽上传（存到
      <span class="mono">data/images/&lt;批次&gt;/</span>）；右栏「类别 → 管理」可增删改类别，
      保存时会按名字把已有标注一起重映射。改完类别后记得重新生成训练 yaml。
    `;
    body.appendChild(note);
  });
}

/* ---------------------------------------------------------------- 启动 */

boot();
