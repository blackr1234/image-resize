/* Baseline sequential JPEG encoder with image-optimized Huffman tables.
 * Original implementation; no third-party dependencies. */
(() => {
  'use strict';

  const ZIGZAG = [
    0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,
    12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
    35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,
    58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63
  ];
  const QY = [
    16,11,10,16,24,40,51,61, 12,12,14,19,26,58,60,55,
    14,13,16,24,40,57,69,56, 14,17,22,29,51,87,80,62,
    18,22,37,56,68,109,103,77, 24,35,55,64,81,104,113,92,
    49,64,78,87,103,121,120,101, 72,92,95,98,112,100,103,99
  ];
  const QC = [
    17,18,24,47,99,99,99,99, 18,21,26,66,99,99,99,99,
    24,26,56,99,99,99,99,99, 47,66,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99
  ];
  const COS = Array.from({ length: 8 }, (_, u) =>
    Array.from({ length: 8 }, (_, x) => Math.cos(((2 * x + 1) * u * Math.PI) / 16)));

  function makeQuantTable(base, quality) {
    const q = Math.max(1, Math.min(100, Math.round(quality)));
    const scale = q < 50 ? 5000 / q : 200 - 2 * q;
    return base.map(v => Math.max(1, Math.min(255, Math.floor((v * scale + 50) / 100))));
  }

  function dctQuantize(samples, quant) {
    const horizontal = new Float64Array(64);
    const out = new Int16Array(64);
    for (let y = 0; y < 8; y++) {
      for (let u = 0; u < 8; u++) {
        let sum = 0;
        for (let x = 0; x < 8; x++) sum += samples[y * 8 + x] * COS[u][x];
        horizontal[y * 8 + u] = sum;
      }
    }
    for (let v = 0; v < 8; v++) {
      const cv = v === 0 ? Math.SQRT1_2 : 1;
      for (let u = 0; u < 8; u++) {
        let sum = 0;
        for (let y = 0; y < 8; y++) sum += horizontal[y * 8 + u] * COS[v][y];
        const cu = u === 0 ? Math.SQRT1_2 : 1;
        out[v * 8 + u] = Math.round((0.25 * cu * cv * sum) / quant[v * 8 + u]);
      }
    }
    return out;
  }

  class ByteWriter {
    constructor() { this.bytes = []; }
    byte(v) { this.bytes.push(v & 255); }
    word(v) { this.byte(v >> 8); this.byte(v); }
    marker(m) { this.byte(0xff); this.byte(m); }
    segment(marker, data) {
      this.marker(marker); this.word(data.length + 2);
      for (const b of data) this.byte(b);
    }
    result() { return new Uint8Array(this.bytes); }
  }

  class BitWriter {
    constructor(writer) { this.writer = writer; this.buffer = 0; this.count = 0; }
    put(value, length) {
      for (let i = length - 1; i >= 0; i--) {
        this.buffer = (this.buffer << 1) | ((value >> i) & 1);
        this.count++;
        if (this.count === 8) {
          const b = this.buffer & 255;
          this.writer.byte(b);
          if (b === 0xff) this.writer.byte(0);
          this.buffer = 0; this.count = 0;
        }
      }
    }
    flush() {
      if (this.count) this.put((1 << (8 - this.count)) - 1, 8 - this.count);
    }
  }

  function category(value) {
    let n = Math.abs(value), bits = 0;
    while (n) { bits++; n >>= 1; }
    return bits;
  }
  function amplitude(value, size) {
    return value >= 0 ? value : value + (1 << size) - 1;
  }

  // Build a JPEG-compliant, image-optimized canonical Huffman table.
  // A dummy symbol prevents an all-ones code, which JPEG reserves for padding.
  function makeHuffmanTable(frequencies) {
    const nodes = [];
    for (let symbol = 0; symbol < 256; symbol++) {
      if (frequencies[symbol] > 0) nodes.push({ freq: frequencies[symbol], symbol, left: null, right: null });
    }
    nodes.push({ freq: 1, symbol: 256, left: null, right: null, dummy: true });
    while (nodes.length > 1) {
      nodes.sort((a, b) => a.freq - b.freq || ((a.symbol ?? 999) - (b.symbol ?? 999)));
      const a = nodes.shift(), b = nodes.shift();
      nodes.push({ freq: a.freq + b.freq, symbol: null, left: a, right: b });
    }

    const lengths = new Array(257).fill(0);
    function walk(node, depth) {
      if (node.symbol !== null) { lengths[node.symbol] = depth; return; }
      walk(node.left, depth + 1);
      walk(node.right, depth + 1);
    }
    walk(nodes[0], 0);

    let maxLength = Math.max(...lengths);
    const counts = new Array(Math.max(17, maxLength + 1)).fill(0);
    for (const len of lengths) if (len) counts[len]++;

    // JPEG limits Huffman code lengths to 16 bits. Redistribute long codes
    // while preserving the Kraft sum, as in the JPEG encoder procedure.
    for (let len = maxLength; len > 16; len--) {
      while (counts[len] > 0) {
        let shorter = len - 2;
        while (shorter > 0 && counts[shorter] === 0) shorter--;
        if (shorter === 0 || counts[len] < 2) throw new Error('Unable to limit JPEG Huffman code lengths.');
        counts[len] -= 2;
        counts[len - 1] += 1;
        counts[shorter] -= 1;
        counts[shorter + 1] += 2;
      }
    }

    const symbols = [];
    for (let symbol = 0; symbol <= 256; symbol++) {
      if (lengths[symbol]) symbols.push({ symbol, freq: symbol === 256 ? 1 : frequencies[symbol] });
    }
    symbols.sort((a, b) => a.freq - b.freq || a.symbol - b.symbol);

    const assigned = new Map();
    let pos = 0;
    for (let len = 16; len >= 1; len--) {
      for (let n = counts[len]; n > 0; n--) {
        if (pos >= symbols.length) throw new Error('Invalid JPEG Huffman table.');
        assigned.set(symbols[pos++].symbol, len);
      }
    }
    if (pos !== symbols.length) throw new Error('Incomplete JPEG Huffman table.');

    const values = [];
    const bits = new Array(16).fill(0);
    for (let len = 1; len <= 16; len++) {
      const group = symbols.filter(s => assigned.get(s.symbol) === len && s.symbol !== 256);
      group.sort((a, b) => a.freq - b.freq || a.symbol - b.symbol);
      bits[len - 1] = group.length;
      for (const item of group) values.push(item.symbol);
    }

    const codes = new Array(256);
    let code = 0, index = 0;
    for (let len = 1; len <= 16; len++) {
      for (let n = 0; n < bits[len - 1]; n++) {
        codes[values[index++]] = { code, length: len };
        code++;
      }
      code <<= 1;
    }
    return { bits, values, codes };
  }

  function writeBlock(bit, coeffs, previousDC, dcTable, acTable) {
    const dc = coeffs[0];
    const diff = dc - previousDC;
    const dcSize = category(diff);
    const dcCode = dcTable.codes[dcSize];
    bit.put(dcCode.code, dcCode.length);
    if (dcSize) bit.put(amplitude(diff, dcSize), dcSize);

    let zeroRun = 0;
    for (let k = 1; k < 64; k++) {
      const value = coeffs[ZIGZAG[k]];
      if (value === 0) { zeroRun++; continue; }
      while (zeroRun >= 16) {
        const zrl = acTable.codes[0xf0];
        bit.put(zrl.code, zrl.length);
        zeroRun -= 16;
      }
      const size = category(value);
      if (size > 10) throw new Error('Coefficient exceeds baseline JPEG range.');
      const symbol = (zeroRun << 4) | size;
      const acCode = acTable.codes[symbol];
      bit.put(acCode.code, acCode.length);
      bit.put(amplitude(value, size), size);
      zeroRun = 0;
    }
    if (zeroRun) {
      const eob = acTable.codes[0];
      bit.put(eob.code, eob.length);
    }
    return dc;
  }

  function huffmanSegment(tables) {
    const data = [];
    for (const { id, tableClass, table } of tables) {
      data.push((tableClass << 4) | id, ...table.bits, ...table.values);
    }
    return data;
  }

  function encodeJPEG(rgba, width, height, quality = 85, subsampling = '420') {
    if (!(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) || rgba.length !== width * height * 4)
      throw new TypeError('Expected RGBA pixel data matching the image dimensions.');
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || width > 65535 || height > 65535)
      throw new RangeError('JPEG dimensions must be between 1 and 65535 pixels.');
    if (!['444', '422', '420'].includes(subsampling)) throw new RangeError('Unsupported chroma subsampling mode.');

    const hs = subsampling === '444' ? 1 : 2;
    const vs = subsampling === '420' ? 2 : 1;
    const qY = makeQuantTable(QY, quality);
    const qC = makeQuantTable(QC, quality);
    const mcuCols = Math.ceil(width / (8 * hs));
    const mcuRows = Math.ceil(height / (8 * vs));
    const block = new Float64Array(64);

    function sample(component, x, y) {
      const sx = component === 0 ? 1 : hs;
      const sy = component === 0 ? 1 : vs;
      let total = 0, count = 0;
      for (let dy = 0; dy < sy; dy++) {
        const py = Math.min(height - 1, y * sy + dy);
        for (let dx = 0; dx < sx; dx++) {
          const px = Math.min(width - 1, x * sx + dx);
          const p = (py * width + px) * 4;
          const a = rgba[p + 3] / 255;
          const r = rgba[p] * a + 255 * (1 - a);
          const g = rgba[p + 1] * a + 255 * (1 - a);
          const b = rgba[p + 2] * a + 255 * (1 - a);
          const value = component === 0
            ? 0.299 * r + 0.587 * g + 0.114 * b
            : component === 1
              ? -0.168736 * r - 0.331264 * g + 0.5 * b + 128
              : 0.5 * r - 0.418688 * g - 0.081312 * b + 128;
          total += value; count++;
        }
      }
      return total / count - 128;
    }

    function getBlock(component, bx, by) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) block[y * 8 + x] = sample(component, bx * 8 + x, by * 8 + y);
      }
      return dctQuantize(block, component === 0 ? qY : qC);
    }

    // First pass: gather symbol frequencies separately for luma and chroma.
    const frequencies = [
      { dc: new Array(256).fill(0), ac: new Array(256).fill(0) },
      { dc: new Array(256).fill(0), ac: new Array(256).fill(0) }
    ];
    function collectBlock(component, coeffs, previousDC) {
      const table = frequencies[component === 0 ? 0 : 1];
      const diff = coeffs[0] - previousDC;
      table.dc[category(diff)]++;
      let run = 0;
      for (let k = 1; k < 64; k++) {
        const value = coeffs[ZIGZAG[k]];
        if (!value) { run++; continue; }
        while (run >= 16) { table.ac[0xf0]++; run -= 16; }
        const size = category(value);
        if (size > 10) throw new Error('Coefficient exceeds baseline JPEG range.');
        table.ac[(run << 4) | size]++;
        run = 0;
      }
      if (run) table.ac[0]++;
      return coeffs[0];
    }
    function walkMCUs(callback) {
      const previous = [0, 0, 0];
      for (let my = 0; my < mcuRows; my++) {
        for (let mx = 0; mx < mcuCols; mx++) {
          for (let by = 0; by < vs; by++) {
            for (let bx = 0; bx < hs; bx++) {
              const coeffs = getBlock(0, mx * hs + bx, my * vs + by);
              previous[0] = callback(0, coeffs, previous[0]);
            }
          }
          for (let component = 1; component <= 2; component++) {
            const coeffs = getBlock(component, mx, my);
            previous[component] = callback(component, coeffs, previous[component]);
          }
        }
      }
    }
    walkMCUs(collectBlock);

    const dcY = makeHuffmanTable(frequencies[0].dc);
    const acY = makeHuffmanTable(frequencies[0].ac);
    const dcC = makeHuffmanTable(frequencies[1].dc);
    const acC = makeHuffmanTable(frequencies[1].ac);

    const writer = new ByteWriter();
    writer.marker(0xd8);
    writer.segment(0xe0, [0x4a,0x46,0x49,0x46,0,1,1,0,0,1,0,1,0,0]);

    const dqt = [0];
    for (const i of ZIGZAG) dqt.push(qY[i]);
    dqt.push(1);
    for (const i of ZIGZAG) dqt.push(qC[i]);
    writer.segment(0xdb, dqt);
    writer.segment(0xc0, [8, height >> 8, height & 255, width >> 8, width & 255,
      3, 1, (hs << 4) | vs, 0, 2, 0x11, 1, 3, 0x11, 1]);
    writer.segment(0xc4, huffmanSegment([
      { id: 0, tableClass: 0, table: dcY },
      { id: 0, tableClass: 1, table: acY },
      { id: 1, tableClass: 0, table: dcC },
      { id: 1, tableClass: 1, table: acC }
    ]));
    writer.segment(0xda, [3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);

    const bit = new BitWriter(writer);
    walkMCUs((component, coeffs, previousDC) => writeBlock(
      bit, coeffs, previousDC,
      component === 0 ? dcY : dcC,
      component === 0 ? acY : acC
    ));
    bit.flush();
    writer.marker(0xd9);
    return new Blob([writer.result()], { type: 'image/jpeg' });
  }

  window.encodeJPEG = encodeJPEG;
})();
