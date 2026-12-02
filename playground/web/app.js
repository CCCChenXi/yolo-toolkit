'use strict';

/* YOLO 标注试炼场 —— 前端只用原生 DOM。
   分工：后端只回「压缩后的图 + 框的坐标」，画框、过滤、导出全在这里，
   所以同一个响应可以反复换阈值/开关类别而不用再跑一次推理。 */

(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    meta: null,
    modelId: '',
    conf: 0.25,
    preset: 'all',
    file: null,
    result: null,
    gt: null,
    diff: null,
    showGt: true,
    iou: 0.5,
    zoom: 'fit',
    hidden: new Set(),
    active: -1,
    busy: false,
    seq: 0,
    payload: null,
    showLabels: true,
  };

  const el = {
    drop: $('#drop'),
    file: $('#file'),
    dropMeta: $('#dropMeta'),
    model: $('#model'),
    modelHint: $('#modelHint'),
    conf: $('#conf'),
    confVal: $('#confVal'),
    presets: $('#presets'),
    presetNote: $('#presetNote'),
    samples: $('#samples'),
    stage: $('#stage'),
    inner: $('#stageInner'),
    wrap: $('#canvasWrap'),
    preview: $('#preview'),
    overlay: $('#overlay'),
    gtOverlay: $('#gtOverlay'),
    empty: $('#empty'),
    loading: $('#loading'),
    loadingText: $('#loadingText'),
    error: $('#stageError'),
    errorText: $('#stageErrorText'),
    retry: $('#btnRetry'),
    fileName: $('#fileName'),
    fileSub: $('#fileSub'),
    chipMs: $('#chipMs'),
    chipBoxes: $('#chipBoxes'),
    metaChips: $('#metaChips'),
    save: $('#btnSave'),
    json: $('#btnJson'),
    clear: $('#btnClear'),
    results: $('#resultsBody'),
    resultsSub: $('#resultsSub'),
    showAll: $('#btnShowAll'),
    jsonBox: $('#jsonBox'),
    jsonPre: $('#jsonPre'),
    jsonCount: $('#jsonCount'),
    stageHint: $('#stageHint'),
    stageMeta: $('#stageMeta'),
    labels: $('#btnLabels'),
    compare: $('#compare'),
    cmpStat: $('#cmpStat'),
    iou: $('#iou'),
    btnGt: $('#btnGt'),
    saveCmp: $('#btnSaveCmp'),
    zoom: $('#zoom'),
    compareAll: $('#btnCompareAll'),
    cmpModal: $('#cmpModal'),
    cmpBody: $('#cmpBody'),
    cmpNote: $('#cmpNote'),
    cmpClose: $('#cmpClose'),
    toast: $('#toast'),
    pick: $('#btnPick'),
  };

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));

  const clampInt = (n) => Math.max(0, Math.round(n));

  const colorOf = (box) => (box.color || (state.meta && state.meta.colors[box.cls]) || [140, 160, 190]).join(',');

  let toastTimer = 0;
  function toast(msg, kind = '') {
    el.toast.textContent = msg;
    el.toast.className = 'toast is-on' + (kind ? ` is-${kind}` : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.className = 'toast'; }, 2800);
  }

  /* ------------------------------------------------------------ 元数据 */

  async function boot() {
    bind();
    applyLabelPref();
    try {
      const res = await fetch('/api/meta', { cache: 'no-store' });
      const meta = await res.json();
      if (!meta.ok) throw new Error(meta.error || '后端没有返回元数据');
      state.meta = meta;
      state.modelId = meta.defaultModel || '';
      state.conf = Number(el.conf.value) || 0.25;
      fillMeta();
      renderPresets();
      renderSamples();
      await prepareModel();
      el.modelHint.textContent = hintFor(state.modelId);
      if (meta.warning) {
        el.modelHint.textContent = '没有可用权重';
        toast(meta.warning, 'err');
      }
    } catch (e) {
      showError(`连不上后端：${e.message}。先在命令行跑 python playground/server.py。`);
      el.modelHint.textContent = '未加载';
    }
  }

  function hintFor(id) {
    const m = (state.meta.models || []).find((x) => x.id === id);
    return m ? `${m.note} · ${m.size_mb} MB` : '';
  }

  function fillMeta() {
    const l = state.meta.limits || {};
    el.metaChips.innerHTML = [
      `<span class="chip">权重 <b>${state.meta.models.length}</b> 个</span>`,
      `<span class="chip">类别 <b>${(state.meta.classes || []).length}</b> 个</span>`,
      `<span class="chip">imgsz <b>${l.imgsz || 960}</b></span>`,
      `<span class="chip">长边上限 <b>${l.maxSide || 1600}</b></span>`,
      `<span class="chip">本机 <b>${esc(state.meta.device || 'GPU')}</b> 推理</span>`,
    ].join('');
    el.dropMeta.textContent = `PNG/JPG/WebP ≤ ${l.maxBodyMB || 8} MB · 长边超 ${l.maxSide || 1600} 压缩`;
    el.model.innerHTML = state.meta.models.length
      ? state.meta.models.map((m) => (
        `<option value="${esc(m.id)}"${m.id === state.modelId ? ' selected' : ''}>${esc(m.name)} · ${m.size_mb} MB${m.training ? '（训练中）' : ''}</option>`
      )).join('')
      : '<option value="">（没有权重）</option>';
  }

  async function prepareModel() {
    // 先让后端把权重加载起来：/api/meta 已经返回过类别，说明模型可用；
    // 这里只是给首个模型一个“已加载”的确认，失败也不阻塞上传。
    el.modelHint.textContent = hintFor(state.modelId);
  }

  /* ------------------------------------------------------------ 预设 / 示例 */

  function renderPresets() {
    // 只渲染「任务分组」预设。逐类的「只看」不放在这里 ——
    // 结果面板每类自带一个「只看」按钮，两处并存必然漂移，也把侧栏撑爆。
    const base = (state.meta.presets || []).filter((p) => !p.id.startsWith('only:'));
    el.presets.innerHTML = base.map((p) => (
      `<button type="button" class="pill${p.id === state.preset ? ' is-on' : ''}" data-preset="${esc(p.id)}" title="${esc(p.desc || '')}">${esc(p.name)}</button>`
    )).join('');
    syncPresetNote();
  }

  function syncPresetNote() {
    const p = (state.meta.presets || []).find((x) => x.id === state.preset);
    el.presetNote.textContent = !p ? '全部类别' : (p.id === 'all' ? '全部类别' : p.name);
  }

  function setPreset(id) {
    if (!id || id === state.preset) return;
    state.preset = id;
    $$('[data-preset]').forEach((b) => b.classList.toggle('is-on', b.dataset.preset === id));
    syncPresetNote();
    // 预设是服务端过滤，换预设要重跑；重新推理期间保留上一张结果。
    if (state.file) infer();
  }

  function renderSamples() {
    const list = (state.meta && state.meta.samples) || [];
    const groups = new Map();
    list.forEach((s) => {
      const name = s.group || '常用微信窗口';
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(s);
    });
    el.samples.innerHTML = [...groups.entries()].map(([group, rows]) => `
      <section class="sample-group">
        <div class="sample-group-title"><span>${esc(group)}</span><b>${rows.length}</b></div>
        <div class="samples">${rows.map((s) => (
          `<button type="button" class="sample" data-sample="${esc(s.src)}"
                   title="${esc(s.label)} · ${s.width}×${s.height}${s.boxes ? ` · ${s.boxes} 个标注框` : ' · 示例图，无标注'}">
             <img src="${esc(s.thumb)}" alt="" loading="lazy" />
             <span>${esc(s.label)}<i>${s.boxes ? `${s.boxes} 框` : '无标注'}</i></span>
           </button>`
        )).join('')}</div>
      </section>`).join('');
    $$('.sample img', el.samples).forEach((img) => {
      img.addEventListener('error', () => img.closest('.sample')?.remove());
    });
    const card = el.samples.closest('.card');
    if (card && !list.length) card.hidden = true;
  }

  async function useSample(src) {
    try {
      // 数据集示例加载**原图**（文件名对得上标注，能做真值对照）；本地示例直接用 web/ 下的图
      const res = await fetch(src);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const api = src.match(/^\/api\/sample\/(.+)$/);
      const name = api
        ? `${decodeURIComponent(api[1])}.png`
        : decodeURIComponent((src.split('/').pop() || 'sample.png'));
      handleFile(new File([blob], name, { type: blob.type || 'image/png' }));
    } catch (e) {
      toast(`示例图加载失败：${e.message}`, 'err');
    }
  }

  /* ------------------------------------------------------------ 上传 */

  function validate(file) {
    const limitMB = (state.meta && state.meta.limits && state.meta.limits.maxBodyMB) || 8;
    const okType = /^image\/(png|jpeg|webp)$/.test(file.type)
      || /\.(png|jpe?g|webp)$/i.test(file.name || '');
    if (!okType) return '只支持 PNG / JPG / WebP 图片';
    if (file.size > limitMB * 1024 * 1024) return `图片太大（${(file.size / 1048576).toFixed(1)} MB，上限 ${limitMB} MB）`;
    if (file.size < 64) return '这个文件看起来不是图片';
    return '';
  }

  function handleFile(file) {
    const problem = validate(file);
    if (problem) { toast(problem, 'err'); return; }

    state.file = file;
    state.result = null;
    state.gt = null;
    state.diff = null;
    state.payload = null;
    state.hidden.clear();
    state.active = -1;

    hideError();
    el.empty.hidden = true;
    el.inner.hidden = false;
    el.wrap.hidden = false;
    el.overlay.innerHTML = '';
    el.gtOverlay.innerHTML = '';
    el.compare.hidden = true;
    el.results.innerHTML = '<p class="results-empty">推理中…</p>';
    el.resultsSub.textContent = '推理中…';
    el.jsonBox.hidden = true;
    el.chipMs.hidden = true;
    el.chipBoxes.hidden = true;
    el.fileName.textContent = file.name || '粘贴的图片';
    el.fileSub.textContent = `${(file.size / 1024).toFixed(0)} KB · 推理中…`;
    el.stageHint.textContent = '框旁标签是类别与置信度；点框与结果行会互相高亮';

    const url = URL.createObjectURL(file);
    el.preview.src = url;
    el.preview.onload = () => { URL.revokeObjectURL(url); fitStage(); };

    infer();
  }

  function clearAll() {
    state.seq += 1;
    state.file = null;
    state.result = null;
    state.gt = null;
    state.diff = null;
    state.payload = null;
    state.hidden.clear();
    state.active = -1;
    state.showGt = true;
    setBusy(false);
    hideError();
    closeCompare();
    el.file.value = '';
    el.preview.removeAttribute('src');
    el.wrap.hidden = true;
    el.inner.hidden = true;
    el.overlay.innerHTML = '';
    el.gtOverlay.innerHTML = '';
    el.compare.hidden = true;
    el.btnGt.textContent = '标注框 开';
    el.btnGt.setAttribute('aria-pressed', 'true');
    el.empty.hidden = false;
    el.fileName.textContent = '还没有图片';
    el.fileSub.textContent = '等待上传';
    el.chipMs.hidden = true;
    el.chipBoxes.hidden = true;
    el.save.disabled = true;
    el.json.disabled = true;
    el.clear.disabled = true;
    el.resultsSub.textContent = '暂无';
    el.results.innerHTML = '<p class="results-empty">上传图片后，这里按类别列出每个框。</p>';
    el.jsonBox.hidden = true;
    el.jsonPre.textContent = '';
    el.stageHint.textContent = '拖入图片，或用示例图开始';
    el.stageMeta.textContent = '';
    el.showAll.disabled = true;
  }

  /* ------------------------------------------------------------ 推理 */

  async function infer() {
    if (!state.file) return;
    const seq = ++state.seq;
    setBusy(true);
    hideError();

    try {
      if (!state.modelId) {
        throw new Error((state.meta && state.meta.warning) || '没有可用权重');
      }
      const qs = new URLSearchParams({
        model: state.modelId,
        conf: String(state.conf),
        preset: state.preset,
        name: state.file.name || '',
        gt: 'auto',
      });
      const res = await fetch(`/api/annotate?${qs}`, { method: 'POST', body: state.file });
      const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
      if (seq !== state.seq) return;
      if (!data.ok) throw new Error(data.error || `HTTP ${res.status}`);

      state.result = data;
      state.gt = data.gt || null;
      state.showGt = Boolean(state.gt);
      state.hidden.clear();
      state.active = -1;
      renderResult();
      if (!data.boxes.length) toast('这张图没有检测到目标——试试调低置信度', 'err');
    } catch (e) {
      if (seq !== state.seq) return;
      showError(e.message);
      el.fileSub.textContent = state.file ? `${(state.file.size / 1024).toFixed(0)} KB · 推理失败` : '推理失败';
    } finally {
      if (seq === state.seq) setBusy(false);
    }
  }

  let inferTimer = 0;
  function scheduleInfer() {
    if (!state.file) return;
    clearTimeout(inferTimer);
    inferTimer = setTimeout(infer, 380);
  }

  function setBusy(on) {
    state.busy = on;
    el.loading.hidden = !on;
    el.stage.classList.toggle('is-busy', on);
    if (on) {
      el.loadingText.textContent = state.result
        ? '重新推理…'
        : '加载权重并推理（首次会慢几秒）…';
    }
    updateActions();
  }

  function updateActions() {
    const ready = Boolean(state.result) && !state.busy;
    el.save.disabled = !ready;
    el.json.disabled = !ready;
    el.clear.disabled = !state.file || state.busy;
    el.compareAll.disabled = !state.file || state.busy || (state.meta?.models?.length || 0) < 2;
  }

  function applyLabelPref() {
    let saved = null;
    try { saved = localStorage.getItem('yololab.labels'); } catch (_) { /* 隐私模式 */ }
    if (saved === '0') state.showLabels = false;
    else if (saved === '1') state.showLabels = true;
    else state.showLabels = window.innerWidth > 640;   // 手机屏太窄，标签会把图盖满
    el.overlay.classList.toggle('no-tags', !state.showLabels);
    el.gtOverlay.classList.toggle('no-tags', !state.showLabels);
    el.labels.textContent = state.showLabels ? '标签 开' : '标签 关';
    el.labels.setAttribute('aria-pressed', String(state.showLabels));
  }

  function toggleLabels() {
    state.showLabels = !state.showLabels;
    el.overlay.classList.toggle('no-tags', !state.showLabels);
    el.gtOverlay.classList.toggle('no-tags', !state.showLabels);
    el.labels.textContent = state.showLabels ? '标签 开' : '标签 关';
    el.labels.setAttribute('aria-pressed', String(state.showLabels));
    try { localStorage.setItem('yololab.labels', state.showLabels ? '1' : '0'); } catch (_) { /* ignore */ }
  }

  function showError(msg) {
    el.error.hidden = false;
    el.errorText.textContent = msg;
    el.stageHint.textContent = '先解决上面的错误，再点「重试」';
  }

  function hideError() {
    el.error.hidden = true;
    el.errorText.textContent = '';
  }

  /* ------------------------------------------------------------ 渲染 */

  async function renderResult() {
    const r = state.result;
    const bytes = state.file ? ` · ${(state.file.size / 1024).toFixed(0)} KB` : '';
    el.fileName.textContent = state.file?.name || '粘贴的图片';
    el.fileSub.textContent = `${r.origWidth}×${r.origHeight}`
      + (r.scale < 1 ? ` · 已压缩至 ${r.width}×${r.height}` : '') + bytes;

    el.chipMs.textContent = `${Math.round(r.ms)} ms`;
    el.chipMs.hidden = false;
    el.chipBoxes.hidden = false;

    el.preview.src = r.image;
    try { await el.preview.decode(); } catch (_) { /* 老浏览器没有 decode */ }
    requestAnimationFrame(fitStage);

    state.diff = computeDiff();
    el.compare.hidden = !state.gt;
    if (state.gt) {
      updateCompare();
      el.btnGt.textContent = state.showGt ? '标注框 开' : '标注框 关';
      el.btnGt.setAttribute('aria-pressed', String(state.showGt));
    }

    renderGt();
    renderBoxes();
    renderList();
    updateChips();
    updateActions();

    state.payload = {
      model: r.model,
      conf: r.conf,
      image: {
        name: state.file?.name || '',
        width: r.width,
        height: r.height,
        origWidth: r.origWidth,
        origHeight: r.origHeight,
        scale: r.scale,
      },
      boxes: r.boxes.map((b) => ({
        cls: b.cls, conf: b.conf, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1,
      })),
      gt: state.gt ? {
        name: state.gt.name,
        boxes: state.gt.boxes.map((b) => ({
          cls: b.cls, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1,
        })),
      } : null,
    };
    el.jsonPre.textContent = JSON.stringify(state.payload, null, 1);
    el.jsonCount.textContent = `${r.boxes.length} 个框`;
    el.jsonBox.hidden = false;

    el.stageHint.textContent = state.gt
      ? '虚线 = 人工标注，实线 = 预测；点「漏检」可定位没框到的目标'
      : (r.boxes.length
          ? '点框可在结果列表里定位；点结果行可高亮框；眼睛图标按类隐藏'
          : '没有框：把置信度调低再试');
    el.stageMeta.textContent = `${r.model} · imgsz ${state.meta?.limits?.imgsz || 960} · conf ${r.conf}`;
  }

  /* ------------------------------------------------------------ 真值对照 */

  function iouOf(a, b) {
    const x0 = Math.max(a.x0, b.x0);
    const y0 = Math.max(a.y0, b.y0);
    const x1 = Math.min(a.x1, b.x1);
    const y1 = Math.min(a.y1, b.y1);
    const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
    if (!inter) return 0;
    const union = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
    return union > 0 ? inter / union : 0;
  }

  function diffOf(boxes, gt) {
    if (!boxes || !gt) return null;

    // 同类才配对；按 IoU 从高到低贪心，一个框只配一次（与 COCO 的匹配口径一致）
    const pairs = [];
    boxes.forEach((p, pi) => gt.boxes.forEach((g, gi) => {
      if (p.cls !== g.cls) return;
      const v = iouOf(p, g);
      if (v >= state.iou) pairs.push([pi, gi, v]);
    }));
    pairs.sort((a, b) => b[2] - a[2]);

    const usedP = new Set();
    const usedG = new Set();
    for (const [pi, gi] of pairs) {
      if (usedP.has(pi) || usedG.has(gi)) continue;
      usedP.add(pi);
      usedG.add(gi);
    }

    const fp = [];
    const fn = [];
    boxes.forEach((_, i) => { if (!usedP.has(i)) fp.push(i); });
    gt.boxes.forEach((_, i) => { if (!usedG.has(i)) fn.push(i); });

    const per = new Map();
    const tally = (cls) => {
      if (!per.has(cls)) per.set(cls, { tp: 0, fp: 0, fn: 0 });
      return per.get(cls);
    };
    usedP.forEach((i) => { tally(boxes[i].cls).tp += 1; });
    fp.forEach((i) => { tally(boxes[i].cls).fp += 1; });
    fn.forEach((i) => { tally(gt.boxes[i].cls).fn += 1; });

    const tp = usedP.size;
    return {
      tp, fp, fn, usedP, usedG, per,
      precision: (tp + fp.length) ? tp / (tp + fp.length) : null,
      recall: (tp + fn.length) ? tp / (tp + fn.length) : null,
    };
  }

  function computeDiff() {
    return diffOf(state.result ? state.result.boxes : null, state.gt);
  }

  function updateCompare() {
    const d = state.diff;
    const gt = state.gt;
    if (!d || !gt) { el.compare.hidden = true; return; }
    const num = (v) => (v === null ? '—' : v.toFixed(2));
    el.cmpStat.innerHTML = `<span class="cmp-gt">标注 <b>${gt.boxes.length}</b> · </span>`
      + `命中 <b>${d.tp}</b>`
      + ` · <span class="miss">漏检 ${d.fn.length}</span>`
      + ` · <span class="extra">误检 ${d.fp.length}</span>`
      + `<span class="cmp-pr"> · P <b>${num(d.precision)}</b> · R <b>${num(d.recall)}</b></span>`;
    el.compare.hidden = false;
  }

  function renderGt() {
    const gt = state.gt;
    const r = state.result;
    if (!gt || !r || !state.showGt) {
      el.gtOverlay.innerHTML = '';
      return;
    }
    const miss = new Set(state.diff ? state.diff.fn : []);
    el.gtOverlay.innerHTML = gt.boxes.map((b, gi) => {
      const left = (b.x0 / r.width) * 100;
      const top = (b.y0 / r.height) * 100;
      const w = ((b.x1 - b.x0) / r.width) * 100;
      const h = ((b.y1 - b.y0) / r.height) * 100;
      const bad = miss.has(gi);
      return `<div class="gtbox${bad ? ' is-miss' : ''}" data-gi="${gi}"
        style="left:${left}%;top:${top}%;width:${w}%;height:${h}%">
        <span class="gt-tag">${bad ? '漏检 ' : ''}${esc(b.cls)}</span>
      </div>`;
    }).join('');
  }

  function toggleGt() {
    if (!state.gt) return;
    state.showGt = !state.showGt;
    el.btnGt.textContent = state.showGt ? '标注框 开' : '标注框 关';
    el.btnGt.setAttribute('aria-pressed', String(state.showGt));
    renderGt();
  }

  function renderBoxes() {
    const r = state.result;
    if (!r) { el.overlay.innerHTML = ''; return; }
    const fp = new Set(state.diff ? state.diff.fp : []);
    el.overlay.innerHTML = r.boxes.map((b, i) => {
      const c = colorOf(b);
      const left = (b.x0 / r.width) * 100;
      const top = (b.y0 / r.height) * 100;
      const w = ((b.x1 - b.x0) / r.width) * 100;
      const h = ((b.y1 - b.y0) / r.height) * 100;
      const classes = ['box'];
      if (b.y0 < 26) classes.push('is-tight');
      if (b.x1 > r.width * 0.84) classes.push('is-right');
      if (i === state.active) classes.push('is-active');
      if (fp.has(i)) classes.push('is-fp');
      const hidden = state.hidden.has(b.cls) ? ' hidden' : '';
      return `<button type="button" class="${classes.join(' ')}" data-i="${i}"${hidden}
        style="left:${left}%;top:${top}%;width:${w}%;height:${h}%;--c:${c}"
        aria-label="${esc(b.cls)}，置信度 ${b.conf}，位置 ${b.x0},${b.y0} 到 ${b.x1},${b.y1}${fp.has(i) ? '，没有对应标注' : ''}">
        <span class="box-tag">${esc(b.cls)} <i>${b.conf.toFixed(2)}</i>${fp.has(i) ? '<b class="tag-fp">FP</b>' : ''}</span>
      </button>`;
    }).join('');
  }

  const ICON_EYE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 12S6 5.8 12 5.8 21.5 12 21.5 12 18 18.2 12 18.2 2.5 12 2.5 12Z"/><circle cx="12" cy="12" r="2.7"/></svg>';
  const ICON_EYE_OFF = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3l18 18"/><path d="M10.6 6.1A9.9 9.9 0 0 1 12 6c6 0 9.5 6 9.5 6a15.6 15.6 0 0 1-3.2 3.9M6.4 8.2A15.4 15.4 0 0 0 2.5 12S6 18 12 18a9.6 9.6 0 0 0 3.5-.65"/><path d="M9.9 9.9a3 3 0 0 0 4.2 4.2"/></svg>';
  const ICON_ONLY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="7.2"/><circle cx="12" cy="12" r="2.4"/><path d="M12 2.6v2.4M12 19v2.4M2.6 12h2.4M19 12h2.4"/></svg>';

  function prText(stat) {
    const fmt = (v) => (v === null ? '—' : v.toFixed(2).replace(/^0/, ''));
    const p = stat.tp + stat.fp ? stat.tp / (stat.tp + stat.fp) : null;
    const r = stat.tp + stat.fn ? stat.tp / (stat.tp + stat.fn) : null;
    return `P ${fmt(p)} · R ${fmt(r)}`;
  }

  function renderList() {
    const r = state.result;
    if (!r) return;

    const d = state.diff;
    const fpSet = new Set(d ? d.fp : []);
    const fnRows = d ? d.fn.map((gi) => ({ gi, b: state.gt.boxes[gi] })) : [];

    let html = '';

    // 漏检排最前：这是最需要人看一眼的东西（模型没框到的目标）
    if (fnRows.length) {
      html += `<section class="det-group det-fn">
        <div class="det-group-head">
          <span class="det-dot"></span>
          <span class="det-name">漏检</span>
          <span class="det-count">${fnRows.length}</span>
        </div>
        ${fnRows.map(({ gi, b }) => `<button type="button" class="det-row fn-row" data-gi="${gi}"
          title="标注里有、预测没框到：${esc(b.cls)} (${b.x0},${b.y0}) - (${b.x1},${b.y1})">
          <span class="fn-cls">${esc(b.cls)}</span>
          <span class="det-size">${b.x1 - b.x0}×${b.y1 - b.y0}</span>
          <span class="det-pos">@${b.x0},${b.y0}</span>
        </button>`).join('')}
      </section>`;
    }

    if (!r.boxes.length) {
      html += `<p class="results-empty">${d
        ? '这张图里没有预测框。<br>把置信度调低再试。'
        : '这张图里没有检测到目标。<br>把置信度调低，或换一张图试试。'}</p>`;
      el.results.innerHTML = html;
      el.resultsSub.textContent = '0 个框' + (d ? ` · 漏检 ${d.fn.length}` : '');
      el.showAll.disabled = true;
      return;
    }

    const groups = new Map();
    r.boxes.forEach((b, i) => {
      if (!groups.has(b.cls)) groups.set(b.cls, []);
      groups.get(b.cls).push({ b, i });
    });
    const ordered = [...groups.entries()].sort((a, b) => b[1].length - a[1].length
      || a[0].localeCompare(b[0]));

    html += ordered.map(([cls, rows]) => {
      const c = colorOf(rows[0].b);
      const off = state.hidden.has(cls);
      const stat = d ? d.per.get(cls) : null;
      const body = rows.map(({ b, i }) => {
        const active = i === state.active ? ' is-active' : '';
        const bad = fpSet.has(i);
        return `<button type="button" class="det-row${active}" data-i="${i}" style="--c:${c}"
          title="${esc(cls)} · ${b.conf.toFixed(3)} · (${b.x0},${b.y0}) - (${b.x1},${b.y1})${bad ? ' · 没有对应标注（误检）' : ''}">
          <span class="det-conf">${b.conf.toFixed(2)}</span>
          <span class="det-size">${b.x1 - b.x0}×${b.y1 - b.y0}${bad ? '<b class="fp">FP</b>' : ''}</span>
          <span class="det-pos">@${b.x0},${b.y0}</span>
        </button>`;
      }).join('');

      return `<section class="det-group${off ? ' is-off' : ''}" style="--c:${c}">
        <div class="det-group-head">
          <span class="det-dot"></span>
          <span class="det-name">${esc(cls)}</span>
          <span class="det-count">${rows.length}</span>
          ${stat ? `<span class="det-pr">${prText(stat)}</span>` : ''}
          <span class="det-acts">
            <button type="button" class="icon-btn" data-eye="${esc(cls)}" aria-pressed="${!off}"
              title="${off ? '显示' : '隐藏'}这一类" aria-label="${off ? '显示' : '隐藏'} ${esc(cls)}">
              ${off ? ICON_EYE_OFF : ICON_EYE}
            </button>
            <button type="button" class="icon-btn" data-only="${esc(cls)}" title="只看这一类" aria-label="只看 ${esc(cls)}">
              ${ICON_ONLY}
            </button>
          </span>
        </div>
        ${body}
      </section>`;
    }).join('');

    el.results.innerHTML = html;
  }

  function updateChips() {
    const r = state.result;
    if (!r) return;
    const total = r.boxes.length;
    const shown = r.boxes.filter((b) => !state.hidden.has(b.cls)).length;
    const miss = state.diff ? ` · 漏检 ${state.diff.fn.length}` : '';
    el.chipBoxes.textContent = state.hidden.size ? `显示 ${shown} / ${total} 个框` : `${total} 个框`;
    el.chipBoxes.hidden = false;
    el.chipMs.hidden = false;
    el.resultsSub.textContent = total
      ? `${total} 个框 · ${new Set(r.boxes.map((b) => b.cls)).size} 类${miss}`
      : `0 个框${miss}`;
    el.showAll.disabled = state.hidden.size === 0;
  }

  /* ------------------------------------------------------------ 选中 / 过滤 */

  function setActive(i) {
    state.active = i;
    $$('.box', el.overlay).forEach((b) => b.classList.toggle('is-active', Number(b.dataset.i) === i));
    $$('.det-row[data-i]', el.results).forEach((row) => {
      const on = Number(row.dataset.i) === i;
      row.classList.toggle('is-active', on);
      if (on) row.scrollIntoView({ block: 'nearest' });
    });
    $$('.fn-row', el.results).forEach((row) => row.classList.remove('is-active'));
  }

  function showGtBox(gi) {
    if (!state.gt) return;
    if (!state.showGt) toggleGt();
    $$('.gtbox', el.gtOverlay).forEach((b) => b.classList.toggle('is-active', Number(b.dataset.gi) === gi));
    $$('.fn-row', el.results).forEach((row) => row.classList.toggle('is-active', Number(row.dataset.gi) === gi));
    const box = el.gtOverlay.querySelector(`[data-gi="${gi}"]`);
    box?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  function selectBox(i) {
    if (state.active === i) { setActive(-1); return; }
    setActive(i);
  }

  function toggleClass(cls) {
    if (state.hidden.has(cls)) state.hidden.delete(cls);
    else state.hidden.add(cls);
    renderBoxes();
    renderList();
    updateChips();
  }

  function onlyClass(cls) {
    const present = [...new Set(state.result.boxes.map((b) => b.cls))];
    const others = present.filter((c) => c !== cls);
    if (others.length && others.every((c) => state.hidden.has(c)) && !state.hidden.has(cls)) {
      state.hidden.clear();
    } else {
      state.hidden = new Set(others);
    }
    renderBoxes();
    renderList();
    updateChips();
  }

  function showAll() {
    state.hidden.clear();
    renderBoxes();
    renderList();
    updateChips();
  }

  /* ------------------------------------------------------------ 导出 */

  async function saveAnnotated(withGt = false) {
    const r = state.result;
    if (!r) return;
    const img = new Image();
    img.src = r.image;
    try { await img.decode(); } catch (_) { /* ignore */ }

    const c = document.createElement('canvas');
    c.width = r.width;
    c.height = r.height;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0, r.width, r.height);

    const fs = Math.max(11, Math.min(20, Math.round(r.width / 100)));
    ctx.font = `600 ${fs}px ui-monospace, Consolas, monospace`;
    ctx.textBaseline = 'top';
    ctx.lineWidth = 2;

    // 对照图：先画标注（虚线，漏检的用红实线），再画预测（实线），最后压一条说明
    if (withGt && state.gt) {
      const miss = new Set(state.diff ? state.diff.fn : []);
      ctx.setLineDash([Math.max(4, fs * 0.35), Math.max(3, fs * 0.25)]);
      state.gt.boxes.forEach((b, gi) => {
        if (state.hidden.has(b.cls)) return;
        const bad = miss.has(gi);
        ctx.setLineDash(bad ? [] : [Math.max(4, fs * 0.35), Math.max(3, fs * 0.25)]);
        ctx.strokeStyle = bad ? '#fb7185' : '#7dd3fc';
        ctx.lineWidth = bad ? 2 : 1.5;
        ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
      });
      ctx.setLineDash([]);
      ctx.lineWidth = 2;
    }

    r.boxes.forEach((b) => {
      if (state.hidden.has(b.cls)) return;
      const rgb = colorOf(b);
      ctx.strokeStyle = `rgb(${rgb})`;
      ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);

      const tag = `${b.cls} ${b.conf.toFixed(2)}`;
      const padX = Math.round(fs * 0.35);
      const tw = Math.min(r.width, ctx.measureText(tag).width + padX * 2);
      const th = fs + Math.round(fs * 0.36);
      // 贴右边界的框：标签往左挪，别画到画布外被裁掉
      const tx = Math.min(b.x0 - 1, r.width - tw - 1);
      let ty = b.y0 - th;
      if (ty < 0) ty = b.y0;
      if (ty + th > r.height) ty = r.height - th;
      ctx.fillStyle = `rgb(${rgb})`;
      ctx.fillRect(Math.max(0, tx), ty, tw, th);
      ctx.fillStyle = '#08101c';
      ctx.fillText(tag, Math.max(0, tx) + padX, ty + Math.round(fs * 0.16));
    });

    if (withGt && state.gt) {
      const d = state.diff;
      const pct = (v) => (v === null || v === undefined ? '—' : v.toFixed(2));
      const line = `虚线 = 标注（${state.gt.boxes.length}）  实线 = 预测（${r.boxes.length}）`
        + (d ? `  漏检 ${d.fn.length} · 误检 ${d.fp.length} · P ${pct(d.precision)} · R ${pct(d.recall)}` : '')
        + `  ${r.model} @conf ${r.conf}`;
      const capH = Math.round(fs * 1.9);
      ctx.fillStyle = 'rgba(6, 12, 22, 0.82)';
      ctx.fillRect(0, 0, r.width, capH);
      ctx.fillStyle = '#dbeafe';
      ctx.font = `600 ${Math.round(fs * 0.92)}px ui-monospace, Consolas, monospace`;
      ctx.fillText(line, Math.round(fs * 0.6), Math.round(fs * 0.5), r.width - fs);
    }

    c.toBlob((blob) => {
      if (!blob) { toast('导出失败：浏览器没有生成图片', 'err'); return; }
      const base = (state.file?.name || 'image').replace(/\.[^.]+$/, '');
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `${base}-${withGt ? 'compare' : 'annotated'}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      toast(withGt ? '已保存对照图（虚线=标注）' : '已保存标注图', 'ok');
    }, 'image/png');
  }

  async function copyJson() {
    if (!state.payload) return;
    const text = JSON.stringify(state.payload, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      toast(`已复制 ${state.payload.boxes.length} 个框的 JSON`, 'ok');
    } catch (_) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      toast(ok ? '已复制 JSON' : '复制失败：浏览器不允许访问剪贴板', ok ? 'ok' : 'err');
    }
  }

  /* ------------------------------------------------------------ 模型对比 */

  const pct = (v) => (v === null || v === undefined ? '—' : v.toFixed(2));

  function f1Of(d) {
    if (!d || d.precision === null || d.recall === null) return -1;
    const sum = d.precision + d.recall;
    return sum > 0 ? (2 * d.precision * d.recall) / sum : 0;
  }

  async function compareAll() {
    if (!state.file || state.busy) return;
    const models = state.meta?.models || [];
    const rows = [];
    el.cmpModal.hidden = false;
    el.cmpBody.innerHTML = `<p class="results-empty">依次跑 ${models.length} 个权重，第一轮要加载模型，可能要十几秒…</p>`;
    el.cmpNote.textContent = '';
    el.cmpClose.focus();

    for (const m of models) {
      try {
        const qs = new URLSearchParams({
          model: m.id,
          conf: String(state.conf),
          preset: state.preset,
          name: state.file.name || '',
          gt: 'auto',
        });
        const res = await fetch(`/api/annotate?${qs}`, { method: 'POST', body: state.file });
        const data = await res.json();
        if (!data.ok) throw new Error(data.error || `HTTP ${res.status}`);
        rows.push({ m, data, d: diffOf(data.boxes, data.gt) });
      } catch (e) {
        rows.push({ m, error: e.message });
      }
    }

    const withGt = rows.some((r) => r.d);
    const best = rows.reduce((a, b) => (f1Of(b.d) > f1Of(a.d) ? b : a), rows[0]);
    el.cmpBody.innerHTML = `<table class="cmp-table">
      <thead><tr><th>权重</th><th>框数</th><th>耗时</th>
      ${withGt ? '<th>命中</th><th>漏检</th><th>误检</th><th>P</th><th>R</th><th>F1</th>' : ''}
      </tr></thead>
      <tbody>${rows.map((r) => {
        if (r.error) {
          return `<tr><td>${esc(r.m.name)}</td>
            <td class="cmp-err" colspan="${withGt ? 8 : 2}">失败：${esc(r.error)}</td></tr>`;
        }
        const d = r.d;
        return `<tr data-model="${esc(r.m.id)}" class="${r === best && d ? 'is-best' : ''}"
          title="点这一行切到 ${esc(r.m.name)}">
          <td>${esc(r.m.name)}${r.m.training ? '<span class="cmp-badge">训练中</span>' : ''}</td>
          <td>${r.data.boxes.length}</td>
          <td>${Math.round(r.data.ms)} ms</td>
          ${withGt ? `<td>${d ? d.tp : '—'}</td>
            <td>${d ? d.fn.length : '—'}</td>
            <td>${d ? d.fp.length : '—'}</td>
            <td>${d ? pct(d.precision) : '—'}</td>
            <td>${d ? pct(d.recall) : '—'}</td>
            <td>${d && f1Of(d) >= 0 ? pct(f1Of(d)) : '—'}</td>` : ''}
        </tr>`;
      }).join('')}</tbody></table>`;
    el.cmpNote.textContent = withGt
      ? '命中 / 漏检 / 误检按当前 IoU 配对，蓝底 = F1 最高；点一行可切过去。'
      : '这张图没有标注，只能对比框数与耗时。';
  }

  function closeCompare() {
    el.cmpModal.hidden = true;
  }

  function pickModel(id) {
    if (!id || !(state.meta?.models || []).some((m) => m.id === id)) return;
    state.modelId = id;
    el.model.value = id;
    el.modelHint.textContent = hintFor(id);
    if (state.file) infer();
  }

  /* ------------------------------------------------------------ 尺寸 */

  function fitStage() {
    if (!state.result || el.wrap.hidden) return;
    const r = state.result;
    let w;
    let h;
    if (state.zoom === 'fit') {
      const pad = 34;                                // .stage-inner 的左右内边距
      const availW = Math.max(120, el.stage.clientWidth - pad);
      const availH = Math.max(120, el.stage.clientHeight - pad);
      // 小目标 ROI 通常只有几十像素，适应窗口时允许有限放大；
      // 大截图仍不放大，避免把正常控件糊成马赛克。
      const maxScale = r.width <= 320 && r.height <= 240
        ? 6
        : (r.width <= 640 && r.height <= 480 ? 2 : 1);
      const scale = Math.min(availW / r.width, availH / r.height, maxScale);
      w = r.width * scale;
      h = r.height * scale;
    } else {
      w = r.width * Number(state.zoom);
      h = r.height * Number(state.zoom);
    }
    el.wrap.style.width = `${clampInt(w)}px`;
    el.wrap.style.height = `${clampInt(h)}px`;
  }

  function setZoom(z) {
    state.zoom = z;
    $$('button', el.zoom).forEach((b) => {
      const on = b.dataset.zoom === z;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-pressed', String(on));
    });
    fitStage();
    if (z !== 'fit') {
      // 放大后把视口停在画面中心，不用手动找
      requestAnimationFrame(() => {
        el.stage.scrollLeft = Math.max(0, (el.stage.scrollWidth - el.stage.clientWidth) / 2);
        el.stage.scrollTop = Math.max(0, (el.stage.scrollHeight - el.stage.clientHeight) / 2);
      });
    }
  }

  /* ------------------------------------------------------------ 事件 */

  function bind() {
    el.file.addEventListener('change', () => {
      const f = el.file.files && el.file.files[0];
      if (f) handleFile(f);
      el.file.value = '';
    });

    el.pick?.addEventListener('click', () => el.file.click());

    let dragDepth = 0;
    document.addEventListener('dragenter', (e) => {
      if (!hasFiles(e)) return;
      dragDepth += 1;
      el.drop.classList.add('is-over');
    });
    document.addEventListener('dragleave', (e) => {
      if (!hasFiles(e)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (!dragDepth) el.drop.classList.remove('is-over');
    });
    document.addEventListener('dragover', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
    });
    document.addEventListener('drop', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth = 0;
      el.drop.classList.remove('is-over');
      const f = e.dataTransfer?.files?.[0];
      if (f) handleFile(f);
    });

    document.addEventListener('paste', (e) => {
      const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
      const file = item ? item.getAsFile() : (e.clipboardData?.files?.[0] || null);
      if (!file) return;
      e.preventDefault();
      handleFile(file);
    });

    el.model.addEventListener('change', () => {
      state.modelId = el.model.value;
      el.modelHint.textContent = hintFor(state.modelId);
      if (state.file) infer();
    });

    el.conf.addEventListener('input', () => {
      el.confVal.textContent = Number(el.conf.value).toFixed(2);
      state.conf = Number(el.conf.value);
      scheduleInfer();
    });

    el.presets.addEventListener('click', (e) => {
      const b = e.target.closest('[data-preset]');
      if (b) setPreset(b.dataset.preset);
    });

    el.samples.addEventListener('click', (e) => {
      const b = e.target.closest('[data-sample]');
      if (b) useSample(b.dataset.sample);
    });

    el.overlay.addEventListener('click', (e) => {
      const b = e.target.closest('.box');
      if (b) selectBox(Number(b.dataset.i));
    });

    el.results.addEventListener('click', (e) => {
      const eye = e.target.closest('[data-eye]');
      if (eye) { toggleClass(eye.dataset.eye); return; }
      const only = e.target.closest('[data-only]');
      if (only) { onlyClass(only.dataset.only); return; }
      const missed = e.target.closest('.fn-row');
      if (missed) { showGtBox(Number(missed.dataset.gi)); return; }
      const row = e.target.closest('.det-row');
      if (row && row.dataset.i !== undefined) selectBox(Number(row.dataset.i));
    });

    el.iou.addEventListener('change', () => {
      state.iou = Number(el.iou.value) || 0.5;
      if (!state.result || !state.gt) return;
      state.diff = computeDiff();
      updateCompare();
      renderGt();
      renderBoxes();
      renderList();
      updateChips();
    });

    el.btnGt.addEventListener('click', toggleGt);

    el.compareAll.addEventListener('click', compareAll);
    el.cmpClose.addEventListener('click', closeCompare);
    el.cmpModal.addEventListener('click', (e) => {
      if (e.target === el.cmpModal) closeCompare();
    });
    el.cmpBody.addEventListener('click', (e) => {
      const row = e.target.closest('tr[data-model]');
      if (!row) return;
      closeCompare();
      pickModel(row.dataset.model);
    });

    el.zoom.addEventListener('click', (e) => {
      const b = e.target.closest('[data-zoom]');
      if (b) setZoom(b.dataset.zoom);
    });

    el.showAll.addEventListener('click', showAll);
    el.labels.addEventListener('click', toggleLabels);
    el.save.addEventListener('click', () => saveAnnotated(false));
    el.saveCmp.addEventListener('click', () => saveAnnotated(true));
    el.json.addEventListener('click', copyJson);
    el.clear.addEventListener('click', clearAll);
    el.retry.addEventListener('click', () => (state.file ? infer() : clearAll()));

    el.preview.addEventListener('dragstart', (e) => e.preventDefault());

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !el.cmpModal.hidden) { closeCompare(); return; }
      if (e.target.closest('input, select, textarea')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === 'Escape') {
        if (state.active !== -1) setActive(-1);
        return;
      }
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        const visible = [...document.querySelectorAll('.box:not([hidden])')]
          .map((b) => Number(b.dataset.i));
        if (!visible.length) return;
        e.preventDefault();
        const at = visible.indexOf(state.active);
        const next = e.key === 'ArrowRight'
          ? visible[(at + 1 + visible.length) % visible.length]
          : visible[(at - 1 + visible.length) % visible.length];
        setActive(next);
        return;
      }
      if (e.key === 'g' || e.key === 'G') { toggleGt(); return; }
      if (e.key === 'l' || e.key === 'L') { toggleLabels(); }
    });

    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(() => {
        if (!state.result) return;
        requestAnimationFrame(fitStage);
      }).observe(el.stage);
    } else {
      window.addEventListener('resize', fitStage);
    }
  }

  function hasFiles(e) {
    const dt = e.dataTransfer;
    if (!dt) return false;
    return [...(dt.types || [])].includes('Files');
  }

  boot();
})();
