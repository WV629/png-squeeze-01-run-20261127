// png-squeeze: a lossless PNG optimizer in pure JS/TS (Node 22, no dependencies).
//
// Reads /input/<id>/image.png (1280x720 RGBA screenshots), writes the same image
// back as a PNG in as few bytes as possible to /output/<id>/image.png.
// Strategy: colour-type reduction (palette / grey / RGB / RGBA, with a tRNS key
// where one transparent value exists), per-row adaptive filter choice, and a
// custom DEFLATE encoder (lazy hash-chain matching, optimal length-limited
// Huffman codes per block, block splitting). Deterministic: fixed work budgets,
// no clock reads, no randomness.

import { deflateRawSync, deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateRaw } from './deflate.ts';

// ---------------------------------------------------------------- CRC / Adler

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf: Uint8Array, start = 0, end = buf.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(buf: Uint8Array): number {
  let a = 1, b = 0;
  for (let i = 0; i < buf.length; i++) {
    a = (a + buf[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------- PNG decode

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

interface Decoded { width: number; height: number; rgba: Uint8Array }

function decodePng(bytes: Uint8Array): Decoded {
  if (bytes.length < 8 || bytes[0] !== 137 || bytes[1] !== 80 || bytes[2] !== 78 || bytes[3] !== 71) {
    throw new Error('not a PNG');
  }
  let pos = 8;
  let width = 0, height = 0, bitDepth = 0, colourType = 0;
  const idat: Uint8Array[] = [];
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  while (pos + 12 <= bytes.length) {
    const len = (bytes[pos] << 24) | (bytes[pos + 1] << 16) | (bytes[pos + 2] << 8) | bytes[pos + 3];
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3];
      height = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7];
      bitDepth = data[8]; colourType = data[9];
      if (bitDepth !== 8 || data[12] !== 0) throw new Error('unsupported PNG (bit depth / interlace)');
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'PLTE') {
      plte = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  const channels = colourType === 0 ? 1 : colourType === 2 ? 3 : colourType === 3 ? 1 : colourType === 4 ? 2 : 4;
  const total = idat.reduce((s, d) => s + d.length, 0);
  const z = new Uint8Array(total);
  let off = 0;
  for (const d of idat) { z.set(d, off); off += d.length; }
  const raw = inflateSync(z);
  const stride = width * channels;
  const rgba = new Uint8Array(width * height * 4);
  const prev = new Uint8Array(stride);
  let rp = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[rp++];
    const row = raw.subarray(rp, rp + stride); rp += stride;
    const out = rgba.subarray(y * width * 4, (y + 1) * width * 4);
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? row[x - channels] : 0;
      const b = prev[x];
      const c = x >= channels ? prev[x - channels] : 0;
      let v: number;
      if (f === 0) v = row[x];
      else if (f === 1) v = row[x] + a;
      else if (f === 2) v = row[x] + b;
      else if (f === 3) v = row[x] + ((a + b) >> 1);
      else v = row[x] + paeth(a, b, c);
      row[x] = v & 255;
    }
    // Expand the unfiltered row into RGBA.
    if (colourType === 6) {
      out.set(row);
    } else if (colourType === 2) {
      for (let i = 0, d = 0; i < width; i++, d += 4) {
        out[d] = row[i * 3]; out[d + 1] = row[i * 3 + 1]; out[d + 2] = row[i * 3 + 2]; out[d + 3] = 255;
      }
    } else if (colourType === 0) {
      for (let i = 0, d = 0; i < width; i++, d += 4) {
        out[d] = out[d + 1] = out[d + 2] = row[i]; out[d + 3] = 255;
      }
    } else if (colourType === 4) {
      for (let i = 0, d = 0; i < width; i++, d += 4) {
        out[d] = out[d + 1] = out[d + 2] = row[i * 2]; out[d + 3] = row[i * 2 + 1];
      }
    } else {
      // Palette: row holds indices; PLTE gives RGB, tRNS gives alpha.
      for (let i = 0, d = 0; i < width; i++, d += 4) {
        const idx = row[i] * 3;
        out[d] = plte![idx]; out[d + 1] = plte![idx + 1]; out[d + 2] = plte![idx + 2];
        out[d + 3] = trns && row[i] < trns.length ? trns[row[i]] : 255;
      }
    }
    prev.set(row);
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------- PNG encode

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  out[0] = (data.length >>> 24) & 255; out[1] = (data.length >>> 16) & 255;
  out[2] = (data.length >>> 8) & 255; out[3] = data.length & 255;
  out[4] = type.charCodeAt(0); out[5] = type.charCodeAt(1);
  out[6] = type.charCodeAt(2); out[7] = type.charCodeAt(3);
  out.set(data, 8);
  const crc = crc32(out, 4, 8 + data.length);
  out[8 + data.length] = (crc >>> 24) & 255; out[9 + data.length] = (crc >>> 16) & 255;
  out[10 + data.length] = (crc >>> 8) & 255; out[11 + data.length] = crc & 255;
  return out;
}

function ihdr(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  d[0] = (width >>> 24) & 255; d[1] = (width >>> 16) & 255; d[2] = (width >>> 8) & 255; d[3] = width & 255;
  d[4] = (height >>> 24) & 255; d[5] = (height >>> 16) & 255; d[6] = (height >>> 8) & 255; d[7] = height & 255;
  d[8] = 8; d[9] = colourType; d[10] = 0; d[11] = 0; d[12] = 0;
  return d;
}

// ---------------------------------------------------------------- Analysis

interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: { r: number; g: number; b: number; a: number; word: number; count: number }[] | null;
  trnsKey: number | null; // single transparent colour value (grey: 0..255, rgb: 0xRRGGBB) or null
}

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  let opaque = true, grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const w = (rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | a;
      const k = counts.get(w);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(w, 1);
      } else counts.set(w, k + 1);
    }
  }
  let colours: Analysis['colours'] = null;
  if (!many) {
    colours = [...counts.entries()].map(([w, count]) => ({
      r: (w >>> 24) & 255, g: (w >>> 16) & 255, b: (w >>> 8) & 255, a: w & 255, word: w, count,
    }));
  }
  // Single transparent key: every non-opaque pixel has alpha 0 and the same
  // colour, and no opaque pixel shares that colour.
  let trnsKey: number | null = null;
  if (!opaque) {
    let key = -1, ok = true;
    for (let d = 0; d < rgba.length; d += 4) {
      const a = rgba[d + 3];
      if (a === 255) continue;
      if (a !== 0) { ok = false; break; }
      const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
      if (key === -1) key = v;
      else if (key !== v) { ok = false; break; }
    }
    if (ok && key !== -1) {
      for (let d = 0; d < rgba.length; d += 4) {
        if (rgba[d + 3] !== 255) continue;
        const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
        if (v === key) { ok = false; break; }
      }
      if (ok) trnsKey = key;
    }
  }
  return { opaque, grey, colours, trnsKey };
}

// ---------------------------------------------------------------- Filters

// Filter one row (cur, prev rows of samples, bpp bytes per pixel) with filter t
// into out (same length as cur). All arithmetic mod 256.
function filterRow(t: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (t === 0) { out.set(cur); return; }
  if (t === 1) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (i >= bpp ? cur[i - bpp] : 0)) & 255;
    return;
  }
  if (t === 2) {
    if (!prev) { out.set(cur); return; }
    for (let i = 0; i < n; i++) out[i] = (cur[i] - prev[i]) & 255;
    return;
  }
  if (t === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev ? prev[i] : 0;
      out[i] = (cur[i] - ((a + b) >> 1)) & 255;
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev ? prev[i] : 0;
    const c = i >= bpp && prev ? prev[i - bpp] : 0;
    out[i] = (cur[i] - paeth(a, b, c)) & 255;
  }
}

// Sum of absolute values of the signed bytes: the classic minimum-sum filter heuristic.
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// Choose a filter per row by minimum signed sum, writing filtered data
// (filter byte + row) into raw.
function filterMinsum(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let best = 0, bestCost = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial);
      const c = signedSum(trial);
      if (c < bestCost) { bestCost = c; best = t; }
    }
    const at = y * (stride + 1);
    raw[at] = best;
    filterRow(best, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

// Every row the same fixed filter.
function filterFixed(samples: Uint8Array, width: number, height: number, bpp: number, t: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    raw[at] = t;
    filterRow(t, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

// Fewest distinct neighbouring byte pairs per row (the pairs heuristic).
function filterPairs(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = new Uint8Array(stride);
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let best = 0, bestCost = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial);
      let n = 0;
      for (let i = 1; i < trial.length; i++) {
        const pair = (trial[i - 1] << 8) | trial[i];
        if (seen[pair] !== stamp) { seen[pair] = stamp; n++; }
      }
      stamp++;
      if (n < bestCost) { bestCost = n; best = t; }
    }
    const at = y * (stride + 1);
    raw[at] = best;
    filterRow(best, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

// Brute force per row: each of the five filters is compressed by zlib level 4
// after the 32 KiB written before it, the smallest kept. (The kit's scale
// screen uses the same trial; the reference screens this way too.)
function filterBrute(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const before = raw.subarray(Math.max(0, at - 32768), at);
    let best = 0, bestLen = Infinity;
    for (let t = 0; t < 5; t++) {
      trial[t][0] = t;
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      const opts = before.length === 0
        ? { level: 4, memLevel: 9 }
        : { level: 4, memLevel: 9, dictionary: before };
      const len = deflateSync(trial[t], opts).length;
      if (len < bestLen) { bestLen = len; best = t; }
    }
    raw[at] = best;
    filterRow(best, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

type Strategy = 0 | 1 | 2 | 3 | 4 | 'minsum' | 'pairs' | 'brute';

function filterByStrategy(samples: Uint8Array, width: number, height: number, bpp: number, s: Strategy): Uint8Array {
  if (s === 'minsum') return filterMinsum(samples, width, height, bpp);
  if (s === 'pairs') return filterPairs(samples, width, height, bpp);
  if (s === 'brute') return filterBrute(samples, width, height, bpp);
  return filterFixed(samples, width, height, bpp, s);
}

// ---------------------------------------------------------------- Representations

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
}

// Palette orderings. `order` is 'count' | 'luminance' | 'nearest'.
function paletteOrder(colours: NonNullable<Analysis['colours']>, order: string) {
  const list = [...colours];
  const lum = (c: { r: number; g: number; b: number }) => 299 * c.r + 587 * c.g + 114 * c.b;
  if (order === 'luminance') {
    list.sort((x, y) => (x.a === 255 ? 1 : 0) - (y.a === 255 ? 1 : 0)
      || (x.a !== 255 && y.a !== 255 ? x.a - y.a : 0)
      || lum(x) - lum(y) || x.word - y.word);
  } else if (order === 'nearest') {
    // Transparent entries first (short tRNS), then a greedy nearest-neighbour
    // walk in RGB space starting from the most frequent opaque colour.
    const trans = list.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a || x.word - y.word);
    const opaq = list.filter((c) => c.a === 255);
    const used = new Uint8Array(opaq.length);
    const out: typeof list = [...trans];
    let cur = -1;
    // Start at the most frequent colour.
    let best = -1, bestCount = -1;
    for (let i = 0; i < opaq.length; i++) if (opaq[i].count > bestCount) { bestCount = opaq[i].count; best = i; }
    if (best >= 0) { cur = best; used[best] = 1; out.push(opaq[best]); }
    for (let k = 1; k < opaq.length; k++) {
      const c0 = opaq[cur];
      let bi = -1, bd = Infinity;
      for (let i = 0; i < opaq.length; i++) {
        if (used[i]) continue;
        const c = opaq[i];
        const dr = c.r - c0.r, dg = c.g - c0.g, db = c.b - c0.b;
        const d = dr * dr + dg * dg + db * db - c.count * 0.0001;
        if (d < bd) { bd = d; bi = i; }
      }
      used[bi] = 1; out.push(opaq[bi]); cur = bi;
    }
    return out;
  } else {
    // count: transparent first, then by frequency.
    list.sort((x, y) => (x.a === 255 ? 1 : 0) - (y.a === 255 ? 1 : 0)
      || (x.a !== 255 && y.a !== 255 ? x.a - y.a : 0)
      || y.count - x.count || x.word - y.word);
  }
  return list;
}

function paletteForm(rgba: Uint8Array, colours: NonNullable<Analysis['colours']>, order: string): Form {
  const entries = paletteOrder(colours, order);
  const index = new Map<number, number>();
  entries.forEach((c, i) => index.set(c.word, i));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const w = (rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3];
    indices[i] = index.get(w)!;
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function samplesForm(rgba: Uint8Array, colourType: number): Form {
  const n = rgba.length >>> 2;
  const ch = colourType === 0 ? 1 : colourType === 4 ? 2 : colourType === 2 ? 3 : 4;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (colourType === 0) out[s] = rgba[d];
    else if (colourType === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else if (colourType === 2) { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
    else out.set(rgba.subarray(d, d + 4), s);
  }
  return { colourType, bpp: ch, samples: out, plte: null, trns: null };
}

function trnsKeyForm(rgba: Uint8Array, grey: boolean, key: number): Form {
  // Grey (type 0) or RGB (type 2) plus a tRNS chunk naming the one transparent value.
  const ct = grey ? 0 : 2;
  const form = samplesForm(rgba, ct);
  // tRNS: grey = 2 bytes (16-bit grey value); RGB = 6 bytes (R, G, B, 16-bit each).
  form.trns = grey
    ? Uint8Array.of(0, key & 255)
    : Uint8Array.of(0, (key >> 16) & 255, 0, (key >> 8) & 255, 0, key & 255);
  return form;
}

// ---------------------------------------------------------------- Assemble

function encodePng(width: number, height: number, form: Form, rawDeflate: Uint8Array, uncompressed: Uint8Array): Uint8Array {
  const parts: Uint8Array[] = [Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10)];
  parts.push(chunk('IHDR', ihdr(width, height, form.colourType)));
  if (form.plte) parts.push(chunk('PLTE', form.plte));
  if (form.trns) parts.push(chunk('tRNS', form.trns));
  // zlib stream: 0x78 0xda header + raw deflate + adler32 of the uncompressed data.
  const z = new Uint8Array(rawDeflate.length + 6);
  z[0] = 0x78; z[1] = 0xda;
  z.set(rawDeflate, 2);
  const ad = adler32(uncompressed);
  z[z.length - 4] = (ad >>> 24) & 255; z[z.length - 3] = (ad >>> 16) & 255;
  z[z.length - 2] = (ad >>> 8) & 255; z[z.length - 1] = ad & 255;
  parts.push(chunk('IDAT', z));
  parts.push(chunk('IEND', new Uint8Array(0)));
  const total = parts.reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

// ---------------------------------------------------------------- Per image

const SCREEN_STRATEGIES: Strategy[] = [0, 1, 2, 4, 'minsum', 'pairs'];

// Screen one form's filter strategies by zlib level 6, then try brute force
// on the winner; final-encode the best with the custom deflate and with
// zlib level 9, keeping the smaller stream.

function compressImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const a = analyse(rgba);
  const candidates: Form[] = [];
  if (a.colours) {
    for (const order of ['count', 'luminance', 'nearest']) candidates.push(paletteForm(rgba, a.colours, order));
    // A grey image with few colours is also tried in its grey channels form:
    // raw grey bytes often filter and compress better than palette indices.
    if (a.grey) candidates.push(samplesForm(rgba, a.opaque ? 0 : 4));
  } else if (a.grey) {
    if (a.trnsKey !== null) candidates.push(trnsKeyForm(rgba, true, a.trnsKey));
    candidates.push(samplesForm(rgba, a.opaque ? 0 : 4));
  } else if (a.opaque) {
    candidates.push(samplesForm(rgba, 2));
  } else {
    if (a.trnsKey !== null) candidates.push(trnsKeyForm(rgba, false, a.trnsKey));
    candidates.push(samplesForm(rgba, 6));
  }
  // Screen every form cheaply (zlib level 6 on its best strategy), then
  // final-encode only the best two forms and keep the smaller PNG.
  const screened: { form: Form; raw: Uint8Array; z6: number }[] = [];
  for (const form of candidates) {
    let bestRaw: Uint8Array | null = null;
    let bestZ6 = Infinity;
    for (const s of SCREEN_STRATEGIES) {
      const raw = filterByStrategy(form.samples, width, height, form.bpp, s);
      const z6 = deflateSync(raw, { level: 6 }).length;
      if (z6 < bestZ6) { bestZ6 = z6; bestRaw = raw; }
    }
    const overhead = (form.plte ? form.plte.length + 12 : 0) + (form.trns ? form.trns.length + 12 : 0);
    screened.push({ form, raw: bestRaw!, z6: bestZ6 + overhead });
  }
  screened.sort((x, y) => x.z6 - y.z6);
  let best: Uint8Array | null = null;
  for (const { form, raw } of screened.slice(0, 2)) {
    // Brute force on this form's data; keep it when it screens smaller.
    const rawBrute = filterBrute(form.samples, width, height, form.bpp);
    const useRaw = deflateSync(rawBrute, { level: 6 }).length < deflateSync(raw, { level: 6 }).length ? rawBrute : raw;
    const mine = deflateRaw(useRaw);
    const z9 = deflateRawSync(useRaw, { level: 9 });
    const stream = mine.length <= z9.length ? mine : new Uint8Array(z9.buffer, z9.byteOffset, z9.length);
    const png = encodePng(width, height, form, stream, useRaw);
    if (!best || png.length < best.length) best = png;
  }
  return best!;
}

// ---------------------------------------------------------------- Main

export { decodePng, analyse, paletteForm, samplesForm, trnsKeyForm, filterMinsum, filterPairs, filterBrute, filterFixed, encodePng, deflateRaw };
export { filterRow, signedSum };

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

if (process.argv[1] && process.argv[1].endsWith('main.ts')) {
  for (const id of readdirSync(I).sort()) {
    const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
    const png = compressImage(image.rgba, image.width, image.height);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'image.png'), png);
  }
}
