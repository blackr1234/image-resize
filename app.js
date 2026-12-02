/* Image Resizer: no external libraries.
 * Sections: DOM refs → state → loading → controls → resampling → resize action. */
(() => {
  'use strict';

  const DEFAULT_W = 1280;
  const DEFAULT_H = 768;
  const $ = (id) => document.getElementById(id);

  const el = {
    drop: $('drop'), dropEmpty: $('drop-empty'), thumb: $('thumb'), file: $('file'),
    sourceMeta: $('source-meta'), sourceInfo: $('source-info'), change: $('change'),
    controls: $('controls'), w: $('w'), h: $('h'), fmt: $('fmt'), subsampling: $('subsampling'),
    q: $('q'), qv: $('qv'), qField: $('quality-field'), limits: $('limits'), go: $('go'),
    resultEmpty: $('result-empty'), out: $('out'), resultMeta: $('result-meta'),
    resultInfo: $('result-info'), download: $('download'),
  };

  const state = { bitmap: null, baseName: 'image', thumbURL: null, outURL: null, outName: '', outType: '' };

  /* ---------- Loading an image ---------- */

  async function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      alert('Please choose an image file.');
      return;
    }
    let bitmap;
    try {
      bitmap = await createImageBitmap(file); // honours EXIF orientation
    } catch {
      alert('That image could not be read.');
      return;
    }

    state.bitmap = bitmap;
    state.baseName = file.name.replace(/\.[^.]+$/, '') || 'image';

    if (state.thumbURL) URL.revokeObjectURL(state.thumbURL);
    state.thumbURL = URL.createObjectURL(file);
    el.thumb.src = state.thumbURL;
    el.thumb.hidden = false;
    el.dropEmpty.hidden = true;
    el.drop.classList.add('has-image');

    el.sourceInfo.textContent = `${file.name}: ${bitmap.width} × ${bitmap.height} px, ${formatBytes(file.size)}`;
    el.sourceMeta.hidden = false;

    // Fields can never exceed the image's own size
    el.w.max = bitmap.width;
    el.h.max = bitmap.height;
    el.w.value = Math.min(DEFAULT_W, bitmap.width);
    el.h.value = Math.min(DEFAULT_H, bitmap.height);
    el.limits.textContent =
      `Width up to ${bitmap.width}, height up to ${bitmap.height}. The aspect ratio remains the same.`;
    el.controls.hidden = false;
    el.go.hidden = false;

    resetResult();
  }

  /* ---------- Drop zone wiring ---------- */

  const openPicker = () => el.file.click();
  el.drop.addEventListener('click', openPicker);
  el.change.addEventListener('click', openPicker);
  el.drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openPicker(); }
  });
  el.file.addEventListener('change', () => {
    loadFile(el.file.files[0]);
    el.file.value = ''; // allow re-selecting the same file
  });
  ['dragenter', 'dragover'].forEach((t) =>
    el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) =>
    el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove('over'); }));
  el.drop.addEventListener('drop', (e) => loadFile(e.dataTransfer.files[0]));
  // Stop the browser navigating to a file dropped outside the zone
  ['dragover', 'drop'].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));

  /* ---------- Size and quality controls ---------- */

  function clampField(input, max) {
    if (input.value === '') return;
    let v = Math.floor(Number(input.value));
    if (!Number.isFinite(v) || v < 1) v = 1;
    input.value = Math.min(v, max);
  }
  el.w.addEventListener('input', () => state.bitmap && clampField(el.w, state.bitmap.width));
  el.h.addEventListener('input', () => state.bitmap && clampField(el.h, state.bitmap.height));

  function syncQuality() {
    el.qv.textContent = `${el.q.value}%`;
    const lossless = el.fmt.value === 'image/png';
    const isJpeg = el.fmt.value === 'image/jpeg';
    el.q.disabled = lossless;
    el.qField.classList.toggle('disabled', lossless);
    el.subsampling.disabled = !isJpeg;
    el.subsampling.closest('label').classList.toggle('disabled', !isJpeg);
  }
  el.q.addEventListener('input', syncQuality);
  el.fmt.addEventListener('change', syncQuality);
  syncQuality();

  /* ---------- Lanczos-3 resampling ---------- */

  function lanczos(x) {
    if (x === 0) return 1;
    if (x <= -3 || x >= 3) return 0;
    const p = Math.PI * x;
    return (3 * Math.sin(p) * Math.sin(p / 3)) / (p * p);
  }

  function makeWeights(srcLen, dstLen) {
    const scale = srcLen / dstLen;
    const fs = Math.max(1, scale);
    const support = 3 * fs;
    const table = [];
    for (let i = 0; i < dstLen; i++) {
      const center = (i + 0.5) * scale - 0.5;
      const idx = [], w = [];
      let sum = 0;
      for (let x = Math.floor(center - support) + 1; x <= Math.floor(center + support); x++) {
        const wt = lanczos((x - center) / fs);
        idx.push(Math.min(srcLen - 1, Math.max(0, x)));
        w.push(wt);
        sum += wt;
      }
      for (let k = 0; k < w.length; k++) w[k] /= sum;
      table.push({ idx, w });
    }
    return table;
  }

  function resample(src, sw, sh, dw, dh) {
    // Premultiply alpha so transparent pixels don't bleed colour
    const pm = new Float32Array(sw * sh * 4);
    for (let i = 0; i < pm.length; i += 4) {
      const a = src[i + 3] / 255;
      pm[i] = src[i] * a; pm[i + 1] = src[i + 1] * a; pm[i + 2] = src[i + 2] * a; pm[i + 3] = src[i + 3];
    }
    const wx = makeWeights(sw, dw);
    const wy = makeWeights(sh, dh);

    // Horizontal pass
    const tmp = new Float32Array(dw * sh * 4);
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < dw; x++) {
        const { idx, w } = wx[x];
        let r = 0, g = 0, b = 0, a = 0;
        for (let k = 0; k < idx.length; k++) {
          const p = (y * sw + idx[k]) * 4;
          r += pm[p] * w[k]; g += pm[p + 1] * w[k]; b += pm[p + 2] * w[k]; a += pm[p + 3] * w[k];
        }
        const o = (y * dw + x) * 4;
        tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b; tmp[o + 3] = a;
      }
    }

    // Vertical pass + un-premultiply
    const out = new Uint8ClampedArray(dw * dh * 4);
    for (let y = 0; y < dh; y++) {
      const { idx, w } = wy[y];
      for (let x = 0; x < dw; x++) {
        let r = 0, g = 0, b = 0, a = 0;
        for (let k = 0; k < idx.length; k++) {
          const p = (idx[k] * dw + x) * 4;
          r += tmp[p] * w[k]; g += tmp[p + 1] * w[k]; b += tmp[p + 2] * w[k]; a += tmp[p + 3] * w[k];
        }
        a = Math.min(255, Math.max(0, a));
        const inv = a > 0 ? 255 / a : 0;
        const o = (y * dw + x) * 4;
        out[o] = r * inv; out[o + 1] = g * inv; out[o + 2] = b * inv; out[o + 3] = a;
      }
    }
    return out;
  }

  /* ---------- Resize action ---------- */

  function fitSize(sw, sh, maxW, maxH) {
    const ratio = Math.min(maxW / sw, maxH / sh, 1); // never upscale
    return { w: Math.max(1, Math.round(sw * ratio)), h: Math.max(1, Math.round(sh * ratio)) };
  }

  function newCanvas(w, h) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  async function runResize() {
    const bmp = state.bitmap;
    if (!bmp) return;
    clampField(el.w, bmp.width);
    clampField(el.h, bmp.height);
    const { w: dw, h: dh } = fitSize(
      bmp.width, bmp.height,
      Number(el.w.value) || bmp.width, Number(el.h.value) || bmp.height);

    el.go.disabled = true;
    el.go.textContent = '...';
    el.go.setAttribute('aria-label', 'Resizing');
    await new Promise((r) => setTimeout(r, 30)); // let the button repaint

    try {
      const srcCanvas = newCanvas(bmp.width, bmp.height);
      const sctx = srcCanvas.getContext('2d', { willReadFrequently: true });
      sctx.drawImage(bmp, 0, 0);
      const src = sctx.getImageData(0, 0, bmp.width, bmp.height).data;

      const same = dw === bmp.width && dh === bmp.height;
      const pixels = same ? src : resample(src, bmp.width, bmp.height, dw, dh);
      const outCanvas = newCanvas(dw, dh);
      outCanvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels), dw, dh), 0, 0);

      const fmt = el.fmt.value;
      const quality = Number(el.q.value);
      let blob;
      if (fmt === 'image/jpeg') {
        // Our built-in baseline JPEG encoder explicitly controls chroma subsampling.
        blob = encodeJPEG(pixels, dw, dh, quality, el.subsampling.value);
      } else {
        blob = await new Promise((resolve, reject) => {
          outCanvas.toBlob((result) => result ? resolve(result) : reject(new Error('Image encoding failed.')),
            fmt, fmt === 'image/png' ? undefined : quality / 100);
        });
      }
      showResult(blob, dw, dh);
    } catch {
      alert('Something went wrong. The image may be too large for this browser.');
    } finally {
      el.go.disabled = false;
      el.go.textContent = 'Resize';
      el.go.setAttribute('aria-label', 'Resize image');
    }
  }
  el.go.addEventListener('click', runResize);

  /* ---------- Result display ---------- */

  function showResult(blob, w, h) {
    if (state.outURL) URL.revokeObjectURL(state.outURL);
    state.outURL = URL.createObjectURL(blob);
    const ext = { 'image/jpeg': 'jpg', 'image/webp': 'webp', 'image/png': 'png' }[blob.type] || 'png';
    const detail = blob.type === 'image/png' ? 'lossless' : blob.type === 'image/jpeg'
      ? `quality ${el.q.value}%, 4:${el.subsampling.value[1]}:${el.subsampling.value[2]}`
      : `quality ${el.q.value}%`;

    el.out.src = state.outURL;
    el.out.hidden = false;
    el.resultEmpty.hidden = true;
    el.resultInfo.textContent = `${w} × ${h} px, ${ext.toUpperCase()}, ${detail}, ${formatBytes(blob.size)}`;
    el.download.href = state.outURL;
    state.outName = `${state.baseName} (${w}x${h}).${ext}`;
    state.outType = blob.type;
    el.download.download = state.outName;
    el.resultMeta.hidden = false;
  }

  // Dragging the result out to the desktop: without this, the browser names the
  // file after the blob URL (a UUID). DownloadURL is supported by Chromium
  // browsers (Chrome, Edge, Brave, Opera); Firefox and Safari ignore it.
  el.out.addEventListener('dragstart', (e) => {
    if (!state.outURL) return;
    e.dataTransfer.setData('DownloadURL', `${state.outType}:${state.outName}:${state.outURL}`);
  });

  function resetResult() {
    if (state.outURL) URL.revokeObjectURL(state.outURL);
    state.outURL = null;
    el.out.removeAttribute('src');
    el.out.hidden = true;
    el.resultEmpty.hidden = false;
    el.resultMeta.hidden = true;
  }

  function formatBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1048576).toFixed(2)} MB`;
  }
})();
