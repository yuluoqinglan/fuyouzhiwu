/* ==========================================================================
   detect.js —— 检测页交互逻辑
   单张识别 / 批量识别 / 阈值调节 / 示例图点击
   ========================================================================== */
(function () {
  const $ = (id) => document.getElementById(id);
  const drop       = $('drop');
  const fileInput  = $('file');
  const preview    = $('preview');
  const statusEl   = $('status');
  const emptyEl    = $('empty');
  const verdictEl  = $('verdict');
  const detailEl   = $('detail');
  const barsEl     = $('bars');
  const thr        = $('thr');
  const thrVal     = $('thrVal');
  const btnRun     = $('btnRun');
  const btnBatch   = $('btnBatch');
  const btnReset   = $('btnReset');

  let picked = [];          // 待识别文件
  let busy = false;

  /* ---------------------------------------------------------------- 模型信息 */
  fetch('/health').then(r => r.json()).then(info => {
    $('modeBadge').textContent =
      (info.mode === 'cascade' ? '两级级联' : '扁平 8 类') + ' · ' +
      info.model + ' · ' + info.params_m + 'M';
    $('model').textContent = info.model + ' · ' + info.params_m + 'M 参数';
    $('device').textContent = info.device.toUpperCase() + ' / ' + (info.aug_mode || 'finger');
    if (info.live_threshold) {
      thr.value = info.live_threshold;
      thrVal.textContent = Number(info.live_threshold).toFixed(2);
    }
  }).catch(() => {});

  /* ---------------------------------------------------------------- 阈值滑块 */
  thr.addEventListener('input', () => { thrVal.textContent = Number(thr.value).toFixed(2); });

  /* ---------------------------------------------------------------- 文件选择 */
  drop.addEventListener('click', () => fileInput.click());
  ['dragenter', 'dragover'].forEach(e => drop.addEventListener(e, ev => {
    ev.preventDefault(); drop.classList.add('on');
  }));
  ['dragleave', 'drop'].forEach(e => drop.addEventListener(e, ev => {
    ev.preventDefault(); drop.classList.remove('on');
  }));
  drop.addEventListener('drop', ev => {
    const fs = Array.from(ev.dataTransfer.files || []);
    if (fs.length) takeFiles(fs);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length) takeFiles(Array.from(fileInput.files));
  });

  document.querySelectorAll('.samples img').forEach(img => {
    img.addEventListener('click', () => {
      fetch('/api/sample/' + encodeURIComponent(img.dataset.name))
        .then(r => r.blob())
        .then(b => takeFiles([new File([b], img.dataset.name, { type: b.type || 'image/jpeg' })]));
    });
  });

  function takeFiles(files) {
    picked = files.filter(f => f.type.startsWith('image/') || /\.(jpe?g|png|bmp|webp)$/i.test(f.name));
    if (!picked.length) { statusEl.textContent = '请选择图片文件'; return; }
    preview.src = URL.createObjectURL(picked[0]);
    preview.style.display = 'block';
    btnRun.disabled = false;
    btnBatch.disabled = picked.length < 2;
    statusEl.textContent = picked.length === 1
      ? picked[0].name
      : '已选择 ' + picked.length + ' 张（将批量识别）';
    $('batchCard').style.display = 'none';
  }

  /* ---------------------------------------------------------------- 单张识别 */
  btnRun.addEventListener('click', () => {
    if (!picked.length || busy) return;
    runOne(picked[0]);
  });

  function runOne(file) {
    setBusy(true, '推理中…');
    emptyEl.style.display = 'none';
    const fd = new FormData();
    fd.append('file', file);
    fd.append('threshold', thr.value);

    fetch('/api/predict', { method: 'POST', body: fd })
      .then(async r => {
        if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || j.detail || ('HTTP ' + r.status)); }
        return r.json();
      })
      .then(res => {
        render(res);
        statusEl.textContent = file.name + ' · ' + res.size[0] + '×' + res.size[1] +
                               ' · ' + res.latency_ms + ' ms';
        setBusy(false);
      })
      .catch(err => { statusEl.textContent = '失败：' + err.message; setBusy(false); });
  }

  function render(res) {
    const live = res.is_live;
    verdictEl.style.display = 'block';
    verdictEl.className = 'verdict ' + (live ? 'live' : 'fake');
    $('verdictText').textContent = live ? '真人活体' : '伪造指模';
    $('verdictConf').textContent = (res.conf * 100).toFixed(1) + '%';
    $('verdictSub').textContent = live
      ? '通过活体检测，未发现伪造特征'
      : '判定材料：' + res.pred_zh + '（置信度 ' + (res.conf * 100).toFixed(2) + '%）';
    $('resMeta').textContent = '#' + (res.thumb || '').replace('.jpg', '');

    // 第一级
    if (res.stage1) {
      $('stageBox').style.display = 'block';
      $('stageText').textContent = live ? '通过 · 判为真人' : '拦截 · 判为伪造';
      $('pReal').textContent = (res.stage1.p_real * 100).toFixed(2) + '%';
      const bar = $('stageBar');
      bar.className = live ? 'ok' : 'bad';
      bar.style.width = (res.stage1.p_real * 100).toFixed(1) + '%';
    } else {
      $('stageBox').style.display = 'none';
    }

    // 第二级 Top-3
    if (!live && res.topk && res.topk.length) {
      $('barsWrap').style.display = 'block';
      barsEl.innerHTML = res.topk.map(it => `
        <div class="item">
          <div class="top"><span>${it.name_zh}</span><span>${(it.prob * 100).toFixed(2)}%</span></div>
          <div class="bar"><i class="gold" style="width:${(it.prob * 100).toFixed(1)}%"></i></div>
        </div>`).join('');
    } else {
      $('barsWrap').style.display = 'none';
    }

    $('ms').textContent = res.latency_ms + ' ms';
    detailEl.style.display = 'block';
    renderCam(res.gradcam);
  }

  /* ------------------------------------------------------------ Grad-CAM */
  function camRow(title, cam) {
    if (!cam || !cam.overlay) return '';
    return `
      <div class="camcap">${title}：<b>${cam.label || ''}</b></div>
      <div class="camrow">
        <figure><img src="${cam.gray}" alt="输入" /><figcaption>输入</figcaption></figure>
        <figure><img src="${cam.heat}" alt="热力图" /><figcaption>热力图</figcaption></figure>
        <figure><img src="${cam.overlay}" alt="叠加" /><figcaption>叠加</figcaption></figure>
      </div>`;
  }

  function renderCam(g) {
    const wrap = $('camWrap');
    if (!g || !g.available) { wrap.style.display = 'none'; return; }
    const html = camRow('第一级 · 活体检测', g.liveness) +
                 (g.material ? camRow('第二级 · 材料识别', g.material) : '');
    if (!html) { wrap.style.display = 'none'; return; }
    $('camBody').innerHTML = html;
    wrap.style.display = 'block';
  }

  /* ---------------------------------------------------------------- 批量识别 */
  btnBatch.addEventListener('click', () => {
    if (picked.length < 2 || busy) return;
    setBusy(true, '批量推理中（' + picked.length + ' 张）…');
    const fd = new FormData();
    picked.forEach(f => fd.append('files', f));
    fd.append('threshold', thr.value);

    fetch('/api/predict/batch', { method: 'POST', body: fd })
      .then(async r => {
        if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || j.detail || ('HTTP ' + r.status)); }
        return r.json();
      })
      .then(data => {
        renderBatch(data);
        statusEl.textContent = '批量完成：' + data.summary.count + ' 张，总耗时 ' +
                               data.summary.total_ms + ' ms';
        setBusy(false);
      })
      .catch(err => { statusEl.textContent = '失败：' + err.message; setBusy(false); });
  });

  function renderBatch(data) {
    const s = data.summary;
    $('batchCard').style.display = 'block';
    $('batchHint').textContent = '平均 ' + s.avg_ms + ' ms/张，总耗时 ' + s.total_ms + ' ms';
    $('sTotal').textContent = s.count;
    $('sLive').textContent = s.live;
    $('sFake').textContent = s.fake;
    $('sAvg').textContent = s.avg_ms;

    $('batchBody').innerHTML = data.results.map(r => `
      <tr>
        <td><img class="thumb" src="/uploads/${r.thumb}" alt="" /></td>
        <td style="max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"
            title="${r.filename}">${r.filename}</td>
        <td><span class="tag ${r.is_live ? 'live' : 'fake'}">${r.is_live ? '真人' : '伪造'}</span></td>
        <td>${r.pred_zh}</td>
        <td class="num">${(r.conf * 100).toFixed(2)}%</td>
        <td class="num">${r.stage1 ? (r.stage1.p_real * 100).toFixed(2) + '%' : '—'}</td>
        <td class="num">${r.latency_ms} ms</td>
      </tr>`).join('') +
      (data.errors || []).map(e => `
      <tr><td>—</td><td>${e.filename}</td>
          <td colspan="5" style="color:var(--bad)">${e.error}</td></tr>`).join('');

    if (data.results.length === 1) render(data.results[0]);
  }

  /* ---------------------------------------------------------------- 重置 */
  btnReset.addEventListener('click', () => {
    picked = []; fileInput.value = '';
    preview.style.display = 'none'; preview.src = '';
    verdictEl.style.display = 'none';
    detailEl.style.display = 'none';
    emptyEl.style.display = 'block';
    $('batchCard').style.display = 'none';
    btnRun.disabled = true; btnBatch.disabled = true;
    statusEl.textContent = '';
    $('resMeta').textContent = '';
  });

  function setBusy(flag, msg) {
    busy = flag;
    btnRun.disabled = flag || !picked.length;
    btnBatch.disabled = flag || picked.length < 2;
    if (msg) statusEl.textContent = msg;
    btnRun.textContent = flag ? '识别中…' : '开始识别';
  }

  /* ------------------------------------------------------------ 自动演示
     ?demo=<示例图文件名> 打开即自动识别，便于答辩演示与截图。 */
  const demoName = new URLSearchParams(location.search).get('demo');
  if (demoName) {
    fetch('/api/sample/' + encodeURIComponent(demoName))
      .then(r => r.blob())
      .then(b => {
        takeFiles([new File([b], demoName, { type: b.type || 'image/jpeg' })]);
        runOne(picked[0]);
      })
      .catch(() => { statusEl.textContent = '示例图加载失败：' + demoName; });
  }
})();
