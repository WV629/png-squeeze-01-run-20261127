// A DEFLATE encoder in pure JS (RFC 1951), written for this entry: lazy
// hash-chain LZ77 matching, optimal length-limited Huffman codes per block,
// fixed-size block splitting, dynamic/fixed/stored choice per block.
// Deterministic: all budgets are fixed counts, no clock, no randomness.

// Length codes 257..285: base length and extra bits (RFC 1951 section 3.2.5).
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
// Distance codes 0..29: base distance and extra bits.
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Map a match length to (code, extraBits, extraValue).
function lenCode(len: number): [number, number, number] {
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  if (len === 258) return [285, 0, 0];
  return [257 + lo, LEN_EXTRA[lo], len - LEN_BASE[lo]];
}
function distCode(dist: number): [number, number, number] {
  let lo = 0, hi = 29;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (DIST_BASE[mid] <= dist) lo = mid; else hi = mid - 1; }
  return [lo, DIST_EXTRA[lo], dist - DIST_BASE[lo]];
}

// ---------------------------------------------------------------- Bit writer

class BitWriter {
  buf: Uint8Array;
  pos = 0; // bytes written
  bitbuf = 0;
  bitcnt = 0;
  constructor(capacity: number) {
    this.buf = new Uint8Array(capacity);
  }
  bits(value: number, count: number): void {
    this.bitbuf |= value << this.bitcnt;
    this.bitcnt += count;
    while (this.bitcnt >= 8) {
      this.buf[this.pos++] = this.bitbuf & 255;
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  // Huffman code: codes are stored MSB-first; emit them reversed (DEFLATE packs Huffman codes MSB first).
  huff(code: number, len: number): void {
    let v = 0;
    for (let i = 0; i < len; i++) { v = (v << 1) | ((code >> i) & 1); }
    this.bits(v, len);
  }
  align(): void {
    if (this.bitcnt > 0) {
      this.buf[this.pos++] = this.bitbuf & 255;
      this.bitbuf = 0; this.bitcnt = 0;
    }
  }
  bytes(): Uint8Array { return this.buf.subarray(0, this.pos); }
}

// ---------------------------------------------------------------- Huffman codes

// Length-limited Huffman code lengths from symbol frequencies.
// Heap-based tree build, then the classic overflow adjustment to cap lengths
// at maxBits, then canonical reassignment by frequency.
function buildLengths(freq: Uint32Array, maxBits: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  // Symbols with nonzero frequency.
  let syms: number[] = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  // Heap of (freq, depth, symOrNode). Nodes are negative ids into arrays.
  const heapF: number[] = [];
  const heapS: number[] = [];
  const heapD: number[] = [];
  const push = (f: number, s: number, d: number) => {
    heapF.push(f); heapS.push(s); heapD.push(d);
    let i = heapF.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapF[p] < heapF[i] || (heapF[p] === heapF[i] && heapD[p] <= heapD[i])) break;
      [heapF[p], heapF[i]] = [heapF[i], heapF[p]];
      [heapS[p], heapS[i]] = [heapS[i], heapS[p]];
      [heapD[p], heapD[i]] = [heapD[i], heapD[p]];
      i = p;
    }
  };
  const pop = (): [number, number, number] => {
    const f = heapF[0], s = heapS[0], d = heapD[0];
    const lf = heapF.pop()!, ls = heapS.pop()!, ld = heapD.pop()!;
    if (heapF.length > 0) {
      heapF[0] = lf; heapS[0] = ls; heapD[0] = ld;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heapF.length && (heapF[l] < heapF[m] || (heapF[l] === heapF[m] && heapD[l] < heapD[m]))) m = l;
        if (r < heapF.length && (heapF[r] < heapF[m] || (heapF[r] === heapF[m] && heapD[r] < heapD[m]))) m = r;
        if (m === i) break;
        [heapF[m], heapF[i]] = [heapF[i], heapF[m]];
        [heapS[m], heapS[i]] = [heapS[i], heapS[m]];
        [heapD[m], heapD[i]] = [heapD[i], heapD[m]];
        i = m;
      }
    }
    return [f, s, d];
  };
  // Tree nodes: children arrays; leaf node id = symbol, internal node id = n + k.
  const left = new Int32Array(2 * n);
  const right = new Int32Array(2 * n);
  let nodes = 0;
  for (const s of syms) push(freq[s], s, 0);
  while (heapF.length > 1) {
    const [f1, s1, d1] = pop();
    const [f2, s2, d2] = pop();
    const id = n + nodes++;
    left[id] = s1; right[id] = s2;
    push(f1 + f2, id, Math.max(d1, d2) + 1);
  }
  const root = heapS[0];
  // Depths by tree walk.
  const depth = new Int32Array(2 * n);
  const stack: number[] = [root];
  depth[root] = 0;
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (id < n) { lengths[id] = depth[id]; continue; }
    depth[left[id]] = depth[id] + 1;
    depth[right[id]] = depth[id] + 1;
    stack.push(left[id], right[id]);
  }
  // Cap lengths at maxBits with the classic overflow adjustment (zlib's
  // gen_bitlen): codes longer than maxBits are pulled down to maxBits, then
  // room is made by splitting a shorter code into two longer ones, one
  // maxBits code removed per split, until the Kraft sum fits.
  let overflow = 0;
  for (const s of syms) if (lengths[s] > maxBits) overflow++;
  if (overflow > 0) {
    const cnt = new Int32Array(maxBits + 1);
    for (const s of syms) cnt[Math.min(lengths[s], maxBits)]++;
    let over = overflow;
    while (over > 0) {
      let bits = maxBits - 1;
      while (bits > 0 && cnt[bits] === 0) bits--;
      if (bits === 0) break;
      cnt[bits]--;
      cnt[bits + 1] += 2;
      cnt[maxBits]--;
      over -= 2;
    }
    // Reassign: shortest lengths to the most frequent symbols.
    syms.sort((x, y) => freq[y] - freq[x] || x - y);
    let k = 0;
    for (let l = 1; l <= maxBits; l++) {
      for (let j = 0; j < cnt[l] && k < syms.length; j++) lengths[syms[k++]] = l;
    }
    while (k < syms.length) lengths[syms[k++]] = maxBits;
  }
  return lengths;
}

// Canonical Huffman codes from lengths: codes assigned in symbol order.
function buildCodes(lengths: Uint8Array): Uint32Array {
  const n = lengths.length;
  const codes = new Uint32Array(n);
  const blCount = new Int32Array(17);
  for (let i = 0; i < n; i++) blCount[lengths[i]]++;
  blCount[0] = 0;
  let code = 0;
  const next = new Int32Array(17);
  for (let b = 1; b <= 16; b++) {
    code = (code + blCount[b - 1]) << 1;
    next[b] = code;
  }
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l !== 0) codes[i] = next[l]++;
  }
  return codes;
}

// Fixed Huffman tables (RFC 1951).
const FIXED_LIT_LEN = (() => {
  const l = new Uint8Array(288);
  for (let i = 0; i < 144; i++) l[i] = 8;
  for (let i = 144; i < 256; i++) l[i] = 9;
  for (let i = 256; i < 280; i++) l[i] = 7;
  for (let i = 280; i < 288; i++) l[i] = 8;
  return l;
})();
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);

// ---------------------------------------------------------------- LZ77 tokenize

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const WINDOW = 32768;
const MIN_MATCH = 3;
const MAX_MATCH = 258;
const CHAIN_LIMIT = 1024;
const NICE_MATCH = 48;
const MAX_LAZY = 32;

interface Tokens {
  count: number;
  isMatch: Uint8Array; // 1 = match, 0 = literal
  lit: Uint8Array; // literal byte
  len: Uint16Array; // match length
  dist: Uint16Array; // match distance
  pos: Uint32Array; // input position of each token (for block splitting)
}

function hash3(d: Uint8Array, i: number): number {
  // Multiplicative hash of 3 bytes.
  const v = (d[i] << 16) ^ (d[i + 1] << 8) ^ d[i + 2];
  return ((v * 2654435761) >>> 17) & HASH_MASK;
}

function tokenize(data: Uint8Array): Tokens {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const cap = n + 16;
  const isMatch = new Uint8Array(cap);
  const lit = new Uint8Array(cap);
  const lenA = new Uint16Array(cap);
  const distA = new Uint16Array(cap);
  const posA = new Uint32Array(cap);
  let count = 0;

  const insert = (i: number): void => {
    if (i + 2 >= n) return;
    const h = hash3(data, i);
    prev[i] = head[h];
    head[h] = i;
  };

  // Longest match at position i; best length starts at `minLen` (only
  // matches longer than minLen are of interest). Returns [len, dist].
  const findMatch = (i: number, minLen: number): [number, number] => {
    let bestLen = minLen, bestDist = 0;
    if (i + 2 >= n) return [0, 0];
    const h = hash3(data, i);
    let cand = head[h];
    let chain = 0;
    const limit = i - WINDOW;
    while (cand > limit && cand >= 0 && chain < CHAIN_LIMIT) {
      chain++;
      // Quick reject: the byte at the current best length must match.
      if (bestLen > 0 && data[cand + bestLen] !== data[i + bestLen]) {
        cand = prev[cand];
        continue;
      }
      // Extend the match 4 bytes at a time.
      let l = 0;
      const maxL = Math.min(MAX_MATCH, n - i);
      while (l + 4 <= maxL) {
        const a = data[cand + l] | (data[cand + l + 1] << 8) | (data[cand + l + 2] << 16) | (data[cand + l + 3] << 24);
        const b = data[i + l] | (data[i + l + 1] << 8) | (data[i + l + 2] << 16) | (data[i + l + 3] << 24);
        if (a !== b) break;
        l += 4;
      }
      while (l < maxL && data[cand + l] === data[i + l]) l++;
      if (l > bestLen) {
        bestLen = l;
        bestDist = i - cand;
        if (l >= NICE_MATCH) break;
      }
      cand = prev[cand];
    }
    return [bestLen, bestDist];
  };

  let i = 0;
  let curLen = 0, curDist = 0;
  if (n >= 3) { [curLen, curDist] = findMatch(0, MIN_MATCH - 1); }
  while (i < n) {
    if (curLen >= MIN_MATCH && i + curLen <= n) {
      let inserted = false;
      if (curLen < MAX_LAZY && i + 1 < n) {
        // Insert i first so the match search at i+1 can use it (distance 1).
        insert(i);
        inserted = true;
        const [nLen, nDist] = findMatch(i + 1, curLen);
        if (nLen > curLen) {
          // Lazy: emit a literal, step one forward, reuse the match found.
          isMatch[count] = 0; lit[count] = data[i]; posA[count] = i; count++;
          i++;
          curLen = nLen; curDist = nDist;
          continue;
        }
      }
      // Emit the match.
      isMatch[count] = 1; lenA[count] = curLen; distA[count] = curDist; posA[count] = i; count++;
      const end = i + curLen;
      for (let j = inserted ? i + 1 : i; j < end; j++) insert(j);
      i = end;
      if (i < n && n - i >= 3) { [curLen, curDist] = findMatch(i, MIN_MATCH - 1); }
      else { curLen = 0; curDist = 0; }
    } else {
      isMatch[count] = 0; lit[count] = data[i]; posA[count] = i; count++;
      insert(i);
      i++;
      if (i < n && n - i >= 3) { [curLen, curDist] = findMatch(i, MIN_MATCH - 1); }
      else { curLen = 0; curDist = 0; }
    }
  }
  return { count, isMatch, lit, len: lenA, dist: distA, pos: posA };
}

// ---------------------------------------------------------------- Optimal parse
// Zopfli-style optimal parsing, reimplemented from the published algorithm
// (google/zopfli squeeze.c, Apache-2.0): at every position, hash-chain match
// finding returns, for each length, the SMALLEST distance achieving it
// (zopfli's sublen[]). A shortest-path DP then chooses literals vs matches
// under a bit-cost model, repeated with Huffman costs from the previous
// parse's tokens (3 iterations). The per-position match set is kept as a
// small Pareto frontier of (length, distance) pairs: a pair is kept only if
// no other pair is both longer and nearer. Long runs of one byte short-cut
// to a single distance-1 match (the cheapest possible), which also makes
// flat screenshot regions fast.

const OPT_CHAIN = 128;
const OPT_GOOD = 128; // stop the chain walk once a match this long is found
const OPT_BLOCK = 524288;
const MAXF = 6; // max Pareto frontier pairs per position
const RUN_SHORTCUT = 16; // skip the chain walk when a run of >= this many identical bytes starts here

interface Frontier { count: Uint8Array; len: Uint16Array; dist: Uint16Array } // len/dist are m*MAXF, pairs sorted by length desc

// Run lengths (capped at 258) of identical bytes starting at each position.
function runLengths(data: Uint8Array): Uint16Array {
  const n = data.length;
  const rl = new Uint16Array(n);
  let r = 0;
  for (let i = n - 1; i >= 0; i--) {
    if (i + 1 < n && data[i] === data[i + 1]) r = Math.min(258, r + 1);
    else r = 1;
    rl[i] = r;
  }
  return rl;
}

// Pareto frontier of matches at positions [start, end).
// head/prev are the global 3-byte hash (head: HASH_SIZE, prev: Int32Array(n))
// already holding every position < start; positions in [start, end) are
// inserted as the scan advances, so matches may reach up to WINDOW bytes
// back, including into earlier blocks (valid DEFLATE window).
function computeFrontier(data: Uint8Array, start: number, end: number,
  head: Int32Array, prev: Int32Array, rl: Uint16Array): Frontier {
  const m = end - start;
  const count = new Uint8Array(m);
  const flen = new Uint16Array(m * MAXF);
  const fdist = new Uint16Array(m * MAXF);
  const n = data.length;
  // Scratch Pareto list for one position: [len, dist] pairs, len desc.
  const pl = new Int32Array(MAXF * 2);
  const insert = (i: number): void => {
    if (i + 2 >= n) return;
    const h = hash3(data, i);
    prev[i] = head[h];
    head[h] = i;
  };
  for (let i = start; i < end; i++) {
    const j = i - start;
    let np = 0;
    const rlI = rl[i];
    // A distance-1 match is only valid inside a run: the run must extend
    // BACKWARD (data[i-1] == data[i]), not merely start at i.
    if (rlI >= RUN_SHORTCUT && i > 0 && rl[i - 1] > 1) {
      pl[0] = Math.min(258, rlI, end - i); pl[1] = 1; np = 1;
    } else if (i + 2 < n) {
      const maxL = Math.min(258, end - i);
      const h = hash3(data, i);
      let cand = head[h];
      let chain = 0;
      const limit = i - WINDOW;
      while (cand > limit && cand >= 0 && chain < OPT_CHAIN) {
        chain++;
        const d = i - cand;
        // needed = LONGEST length among frontier pairs with dist <= d.
        // A match here must be LONGER than `needed` to be non-dominated
        // (some pair is at least that long and at least that near).
        let needed = -1;
        for (let p = 0; p < np; p++) {
          if (pl[p * 2 + 1] <= d && pl[p * 2] > needed) needed = pl[p * 2];
        }
        if (needed >= maxL) { cand = prev[cand]; continue; }
        // O(1) dominance test: to beat `needed` the match must reach byte
        // `needed`; if that byte differs, this candidate is dominated.
        if (needed >= 0 && data[cand + needed] !== data[i + needed]) { cand = prev[cand]; continue; }
        // Full length (4 bytes at a time, then single bytes).
        let l = 0;
        while (l + 4 <= maxL) {
          const a = data[cand + l] | (data[cand + l + 1] << 8) | (data[cand + l + 2] << 16) | (data[cand + l + 3] << 24);
          const b = data[i + l] | (data[i + l + 1] << 8) | (data[i + l + 2] << 16) | (data[i + l + 3] << 24);
          if (a !== b) break;
          l += 4;
        }
        while (l < maxL && data[cand + l] === data[i + l]) l++;
        if (l >= 3) {
          // Add (l, d) if not dominated; drop pairs it dominates.
          let dominated = false;
          for (let p = 0; p < np; p++) {
            if (pl[p * 2] >= l && pl[p * 2 + 1] <= d) { dominated = true; break; }
          }
          if (!dominated) {
            // Remove pairs dominated by (l, d).
            let w = 0;
            for (let p = 0; p < np; p++) {
              if (pl[p * 2] <= l && pl[p * 2 + 1] >= d) continue;
              pl[w * 2] = pl[p * 2]; pl[w * 2 + 1] = pl[p * 2 + 1]; w++;
            }
            np = w;
            // Insert keeping length-desc order; if full, drop the shortest.
            let pos = 0;
            while (pos < np && pl[pos * 2] >= l) pos++;
            if (np < MAXF) {
              for (let p = np; p > pos; p--) { pl[p * 2] = pl[(p - 1) * 2]; pl[p * 2 + 1] = pl[(p - 1) * 2 + 1]; }
              pl[pos * 2] = l; pl[pos * 2 + 1] = d; np++;
            } else if (pos < MAXF) {
              for (let p = MAXF - 1; p > pos; p--) { pl[p * 2] = pl[(p - 1) * 2]; pl[p * 2 + 1] = pl[(p - 1) * 2 + 1]; }
              pl[pos * 2] = l; pl[pos * 2 + 1] = d;
            }
            // else pos == MAXF and full: new pair is the shortest; drop it.
          }
        }
        // A max-length match at a distance no later candidate can beat
        // (chain distances only grow) dominates everything after it.
        // Also stop once a long-enough match is found: a longer one rarely
        // changes the parse, and the chain walk is the main cost.
        if (np > 0 && (pl[0] >= maxL || pl[0] >= OPT_GOOD)) break;
        cand = prev[cand];
      }
    }
    count[j] = np;
    for (let p = 0; p < np; p++) {
      flen[j * MAXF + p] = pl[p * 2];
      fdist[j * MAXF + p] = pl[p * 2 + 1];
    }
    insert(i);
  }
  return { count, len: flen, dist: fdist };
}

// Bit costs for a parse under code-length tables litLen/distLen.
function parseCosts(litLen: Uint8Array, distLen: Uint8Array): { litC: Float64Array; lenC: Float64Array; distC: Float64Array } {
  const litC = new Float64Array(288);
  for (let i = 0; i < 288; i++) litC[i] = litLen[i] > 0 ? litLen[i] : FIXED_LIT_LEN[i];
  const lenC = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const [code, extra] = lenCode(l);
    lenC[l] = litC[code] + extra;
  }
  const distC = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const [code, extra] = distCode(d);
    distC[d] = (distLen[code] > 0 ? distLen[code] : FIXED_DIST_LEN[code]) + extra;
  }
  return { litC, lenC, distC };
}

// Greedy parse over a frontier: at each position take the longest frontier
// match (first pair, sorted by length desc) if it is a real match, else a
// literal. Used only to seed the DP's first cost model with data-driven
// Huffman lengths (a fixed-Huffman start badly misprices skewed alphabets
// such as palette indices, where a few literals cost 1-2 bits, not 8-9).
function greedyTokens(data: Uint8Array, start: number, end: number, fr: Frontier): Tokens {
  const m = end - start;
  const cap = m + 16;
  const isMatch = new Uint8Array(cap);
  const lit = new Uint8Array(cap);
  const lenA = new Uint16Array(cap);
  const distA = new Uint16Array(cap);
  const posA = new Uint32Array(cap);
  let count = 0;
  let i = 0;
  while (i < m) {
    const np = fr.count[i];
    let L = 0, d = 0;
    if (np > 0) { L = fr.len[i * MAXF]; d = fr.dist[i * MAXF]; }
    if (L >= MIN_MATCH) {
      isMatch[count] = 1; lenA[count] = L; distA[count] = d; posA[count] = start + i; count++;
      i += L;
    } else {
      isMatch[count] = 0; lit[count] = data[start + i]; posA[count] = start + i; count++;
      i++;
    }
  }
  return { count, isMatch, lit, len: lenA, dist: distA, pos: posA };
}

// Top length of each DEFLATE length-code bucket (same code+extra-bit cost
// for every length in a bucket, so the top covers the most bytes).
const LEN_BUCKET_TOP = (() => {
  const tops: number[] = [];
  for (let k = 0; k < 29; k++) {
    const top = k === 28 ? 258 : LEN_BASE[k] + (1 << LEN_EXTRA[k]) - 1;
    tops.push(top);
  }
  return tops;
})();

// Shortest-path parse of one block under the given bit costs. Returns tokens
// in the Tokens layout (positions absolute in the original data).
// At each position the DP may take any frontier match at its full length,
// plus literals for alignment.
function optimalParse(data: Uint8Array, start: number, end: number,
  fr: Frontier, litC: Float64Array, lenC: Float64Array, distC: Float64Array): Tokens {
  const m = end - start;
  const cost = new Float64Array(m + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const prevPos = new Int32Array(m + 1);
  const mlen = new Uint16Array(m + 1);
  const mdist = new Uint16Array(m + 1);
  for (let i = 0; i < m; i++) {
    const ci = cost[i];
    if (ci === Infinity) continue;
    // Literal.
    const cl = ci + litC[data[start + i]];
    if (cl < cost[i + 1]) { cost[i + 1] = cl; prevPos[i + 1] = i; mlen[i + 1] = 0; }
    // Frontier matches. For a candidate length k the distance to use is
    // sublen[k] = the SMALLEST distance among frontier pairs whose length
    // is >= k (zopfli's sublen[]): a shorter match at a near distance is
    // far cheaper than the longest match's far distance. Candidate lengths
    // are the frontier lengths plus the longest pair's bucket tops.
    const np = fr.count[i];
    if (np > 0) {
      const Lmax = fr.len[i * MAXF];
      // Frontier lengths first (each at its sublen distance).
      for (let p = 0; p < np; p++) {
        const k = fr.len[i * MAXF + p];
        if (k < MIN_MATCH) continue;
        let dmin = 32768;
        for (let q = 0; q < np; q++) {
          const lq = fr.len[i * MAXF + q];
          if (lq >= k && fr.dist[i * MAXF + q] < dmin) dmin = fr.dist[i * MAXF + q];
        }
        const cm = ci + lenC[k] + distC[dmin];
        if (cm < cost[i + k]) { cost[i + k] = cm; prevPos[i + k] = i; mlen[i + k] = k; mdist[i + k] = dmin; }
      }
      // Bucket tops of the longest pair, at their sublen distance.
      for (let b = 0; b < 29; b++) {
        const k = LEN_BUCKET_TOP[b];
        if (k >= Lmax) break;
        if (k < MIN_MATCH) continue;
        let dmin = 32768;
        for (let q = 0; q < np; q++) {
          const lq = fr.len[i * MAXF + q];
          if (lq >= k && fr.dist[i * MAXF + q] < dmin) dmin = fr.dist[i * MAXF + q];
        }
        const cm = ci + lenC[k] + distC[dmin];
        if (cm < cost[i + k]) { cost[i + k] = cm; prevPos[i + k] = i; mlen[i + k] = k; mdist[i + k] = dmin; }
      }
    }
  }
  // Walk backpointers from m.
  const rev: { lit: number; len: number; dist: number; pos: number }[] = [];
  let i = m;
  while (i > 0) {
    const p = prevPos[i];
    if (mlen[i] === 0) rev.push({ lit: data[start + p], len: 0, dist: 0, pos: start + p });
    else rev.push({ lit: 0, len: mlen[i], dist: mdist[i], pos: start + p });
    i = p;
  }
  rev.reverse();
  const count = rev.length;
  const isMatch = new Uint8Array(count);
  const lit = new Uint8Array(count);
  const lenA = new Uint16Array(count);
  const distA = new Uint16Array(count);
  const posA = new Uint32Array(count);
  for (let k = 0; k < count; k++) {
    const r = rev[k];
    posA[k] = r.pos;
    if (r.len === 0) { isMatch[k] = 0; lit[k] = r.lit; }
    else { isMatch[k] = 1; lenA[k] = r.len; distA[k] = r.dist; }
  }
  return { count, isMatch, lit, len: lenA, dist: distA, pos: posA };
}

// Frequencies of a token range (for Huffman construction).
function tokenFreq(t: Tokens, from: number, to: number): { litFreq: Uint32Array; distFreq: Uint32Array } {
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  for (let i = from; i < to; i++) {
    if (!t.isMatch[i]) litFreq[t.lit[i]]++;
    else {
      const [lc] = lenCode(t.len[i]);
      const [dc] = distCode(t.dist[i]);
      litFreq[lc]++;
      distFreq[dc]++;
    }
  }
  litFreq[256] = 1;
  if (distFreq.every((x) => x === 0)) distFreq[0] = 1;
  return { litFreq, distFreq };
}

// Emit one block of tokens (dynamic/fixed/stored by bit cost).
function emitBlock(w: BitWriter, t: Tokens, from: number, to: number, last: boolean,
  data: Uint8Array, spanStart: number, spanEnd: number): void {
  const { litFreq, distFreq } = tokenFreq(t, from, to);
  const dynLitLen = buildLengths(litFreq, 15);
  const dynDistLen = buildLengths(distFreq, 15);
  const dynBits = 3 + dynamicHeaderBits(dynLitLen, dynDistLen) + tokenBits(t, from, to, dynLitLen, dynDistLen);
  const fixBits = 3 + tokenBits(t, from, to, FIXED_LIT_LEN, FIXED_DIST_LEN);
  const span = spanEnd - spanStart;
  const storedBits = 8 * (span + 5 * Math.ceil(span / 65535)) + 8;
  if (storedBits <= dynBits && storedBits <= fixBits) {
    let off = spanStart;
    let left = span;
    while (left > 0) {
      const take = Math.min(left, 65535);
      const isLastChunk = left - take === 0;
      w.bits(last && isLastChunk ? 1 : 0, 1);
      w.bits(0, 2);
      w.align();
      w.buf[w.pos++] = take & 255; w.buf[w.pos++] = (take >> 8) & 255;
      w.buf[w.pos++] = (~take) & 255; w.buf[w.pos++] = ((~take) >> 8) & 255;
      w.buf.set(data.subarray(off, off + take), w.pos);
      w.pos += take;
      off += take; left -= take;
    }
    return;
  }
  if (dynBits <= fixBits) {
    const dynLitCode = buildCodes(dynLitLen);
    const dynDistCode = buildCodes(dynDistLen);
    w.bits(last ? 1 : 0, 1);
    w.bits(2, 2);
    emitDynamicHeader(w, dynLitLen, dynDistLen);
    emitTokens(w, t, from, to, dynLitCode, dynLitLen, dynDistCode, dynDistLen);
  } else {
    const fixLitCode = buildCodes(FIXED_LIT_LEN);
    const fixDistCode = buildCodes(FIXED_DIST_LEN);
    w.bits(last ? 1 : 0, 1);
    w.bits(1, 2);
    emitTokens(w, t, from, to, fixLitCode, FIXED_LIT_LEN, fixDistCode, FIXED_DIST_LEN);
  }
}

export function deflateOptimal(data: Uint8Array): Uint8Array {
  if (data.length === 0) {
    const w = new BitWriter(8);
    w.bits(1, 1); w.bits(1, 2); w.huff(0, 7);
    w.align();
    return w.bytes();
  }
  const w = new BitWriter(data.length + 65536);
  const rl = runLengths(data);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(data.length).fill(-1);
  const nBlocks = Math.ceil(data.length / OPT_BLOCK);
  for (let b = 0; b < nBlocks; b++) {
    const start = b * OPT_BLOCK;
    const end = Math.min(data.length, start + OPT_BLOCK);
    const last = b === nBlocks - 1;
    const fr = computeFrontier(data, start, end, head, prev, rl);
    // Iteration 1: costs from a greedy parse over the frontier (data-driven,
    // not fixed Huffman); iteration 2: costs from the first DP parse.
    const g = greedyTokens(data, start, end, fr);
    const gf = tokenFreq(g, 0, g.count);
    const gLitLen = buildLengths(gf.litFreq, 15);
    const gDistLen = buildLengths(gf.distFreq, 15);
    let { litC, lenC, distC } = parseCosts(gLitLen, gDistLen);
    let tokens = optimalParse(data, start, end, fr, litC, lenC, distC);
    for (let iter = 0; iter < 1; iter++) {
      const { litFreq, distFreq } = tokenFreq(tokens, 0, tokens.count);
      const litLen = buildLengths(litFreq, 15);
      const distLen = buildLengths(distFreq, 15);
      ({ litC, lenC, distC } = parseCosts(litLen, distLen));
      tokens = optimalParse(data, start, end, fr, litC, lenC, distC);
    }
    emitBlock(w, tokens, 0, tokens.count, last, data, start, end);
  }
  w.align();
  return w.bytes();
}

const BLOCK_INPUT = 524288; // input bytes per deflate block
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// RLE-encode a run of code lengths (the dynamic header's alphabet) into
// items [symbol, extra]: 16 = repeat previous 3-6, 17 = repeat 0 3-10,
// 18 = repeat 0 11-138.
function rleCodeLengths(all: number[]): [number, number][] {
  const items: [number, number][] = [];
  let k = 0;
  while (k < all.length) {
    const v = all[k];
    let run = 1;
    while (k + run < all.length && all[k + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); items.push([18, take - 11]); r -= take; }
      if (r >= 3) { items.push([17, r - 3]); r = 0; }
      while (r > 0) { items.push([0, 0]); r--; }
    } else {
      items.push([v, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); items.push([16, take - 3]); r -= take; }
      while (r > 0) { items.push([v, 0]); r--; }
    }
    k += run;
  }
  return items;
}

// Bit cost of emitting the dynamic header (excluding the 3-bit block header).
function dynamicHeaderBits(litLen: Uint8Array, distLen: Uint8Array): number {
  let hlit = 29;
  while (hlit > 0 && litLen[256 + hlit] === 0) hlit--;
  hlit += 257;
  let hdist = 29;
  while (hdist > 0 && distLen[hdist] === 0) hdist--;
  hdist += 1;
  const all: number[] = [];
  for (let i = 0; i < hlit; i++) all.push(litLen[i]);
  for (let i = 0; i < hdist; i++) all.push(distLen[i]);
  const items = rleCodeLengths(all);
  const clFreq = new Uint32Array(19);
  for (const [s] of items) clFreq[s]++;
  const clLen = buildLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 5 + 5 + 4 + hclen * 3;
  for (const [s] of items) bits += clLen[s];
  for (const [s] of items) bits += s === 16 ? 2 : s === 17 ? 3 : s === 18 ? 7 : 0;
  return bits;
}

function emitDynamicHeader(w: BitWriter, litLen: Uint8Array, distLen: Uint8Array): void {
  let hlit = 29;
  while (hlit > 0 && litLen[256 + hlit] === 0) hlit--;
  hlit += 257;
  let hdist = 29;
  while (hdist > 0 && distLen[hdist] === 0) hdist--;
  hdist += 1;
  const all: number[] = [];
  for (let i = 0; i < hlit; i++) all.push(litLen[i]);
  for (let i = 0; i < hdist; i++) all.push(distLen[i]);
  const items = rleCodeLengths(all);
  const clFreq = new Uint32Array(19);
  for (const [s] of items) clFreq[s]++;
  const clLen = buildLengths(clFreq, 7);
  const clCode = buildCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  w.bits(hlit - 257, 5);
  w.bits(hdist - 1, 5);
  w.bits(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) w.bits(clLen[CL_ORDER[i]], 3);
  for (const [s, e] of items) {
    w.huff(clCode[s], clLen[s]);
    if (s === 16) w.bits(e, 2);
    else if (s === 17) w.bits(e, 3);
    else if (s === 18) w.bits(e, 7);
  }
}

// Emit one block's tokens with the given literal/length and distance codes.
function emitTokens(w: BitWriter, t: Tokens, from: number, to: number,
  litCodes: Uint32Array, litLen: Uint8Array, distCodes: Uint32Array, distLen: Uint8Array): void {
  for (let i = from; i < to; i++) {
    if (!t.isMatch[i]) {
      w.huff(litCodes[t.lit[i]], litLen[t.lit[i]]);
    } else {
      const [lc, le, lv] = lenCode(t.len[i]);
      w.huff(litCodes[lc], litLen[lc]);
      if (le) w.bits(lv, le);
      const [dc, de, dv] = distCode(t.dist[i]);
      w.huff(distCodes[dc], distLen[dc]);
      if (de) w.bits(dv, de);
    }
  }
  w.huff(litCodes[256], litLen[256]);
}

// Token bit cost under a pair of code-length tables (excluding block header
// and end-of-block is included via freq[256] = 1).
function tokenBits(t: Tokens, from: number, to: number, litLen: Uint8Array, distLen: Uint8Array): number {
  let bits = litLen[256];
  for (let i = from; i < to; i++) {
    if (!t.isMatch[i]) bits += litLen[t.lit[i]];
    else {
      const [lc, le] = lenCode(t.len[i]);
      const [dc, de] = distCode(t.dist[i]);
      bits += litLen[lc] + le + distLen[dc] + de;
    }
  }
  return bits;
}

export function deflateLazy(data: Uint8Array): Uint8Array {
  if (data.length === 0) {
    // One empty fixed block.
    const w = new BitWriter(8);
    w.bits(1, 1); w.bits(1, 2); w.huff(0, 7); // BFINAL=1, BTYPE=01, end-of-block code 0 (7 bits)
    w.align();
    return w.bytes();
  }
  const t = tokenize(data);
  // Block boundaries by input position.
  const bounds: [number, number][] = [];
  let start = 0;
  for (let i = 0; i < t.count; i++) {
    if (t.pos[i] - t.pos[start] >= BLOCK_INPUT && i > start) {
      bounds.push([start, i]);
      start = i;
    }
  }
  bounds.push([start, t.count]);

  const w = new BitWriter(data.length + 65536);
  for (let b = 0; b < bounds.length; b++) {
    const [from, to] = bounds[b];
    const last = b === bounds.length - 1;
    // Frequencies for this block.
    const litFreq = new Uint32Array(288);
    const distFreq = new Uint32Array(30);
    for (let i = from; i < to; i++) {
      if (!t.isMatch[i]) litFreq[t.lit[i]]++;
      else {
        const [lc] = lenCode(t.len[i]);
        const [dc] = distCode(t.dist[i]);
        litFreq[lc]++;
        distFreq[dc]++;
      }
    }
    litFreq[256] = 1;
    if (distFreq.every((x) => x === 0)) distFreq[0] = 1;
    const dynLitLen = buildLengths(litFreq, 15);
    const dynDistLen = buildLengths(distFreq, 15);
    const dynBits = 3 + dynamicHeaderBits(dynLitLen, dynDistLen) + tokenBits(t, from, to, dynLitLen, dynDistLen);
    const fixBits = 3 + tokenBits(t, from, to, FIXED_LIT_LEN, FIXED_DIST_LEN);
    // Stored cost: raw bytes of this block's input span.
    const spanStart = t.pos[from];
    const spanEnd = to < t.count ? t.pos[to] : data.length;
    const span = spanEnd - spanStart;
    const storedBits = 8 * (span + 5 * Math.ceil(span / 65535)) + 8; // +alignment slack
    if (storedBits <= dynBits && storedBits <= fixBits) {
      // Each <=64KiB chunk is its own stored block with its own 3-bit header.
      let off = spanStart;
      let left = span;
      while (left > 0) {
        const take = Math.min(left, 65535);
        const isLastChunk = left - take === 0;
        w.bits(last && isLastChunk ? 1 : 0, 1);
        w.bits(0, 2);
        w.align();
        w.buf[w.pos++] = take & 255; w.buf[w.pos++] = (take >> 8) & 255;
        w.buf[w.pos++] = (~take) & 255; w.buf[w.pos++] = ((~take) >> 8) & 255;
        w.buf.set(data.subarray(off, off + take), w.pos);
        w.pos += take;
        off += take; left -= take;
      }
      continue;
    }
    if (dynBits <= fixBits) {
      const dynLitCode = buildCodes(dynLitLen);
      const dynDistCode = buildCodes(dynDistLen);
      w.bits(last ? 1 : 0, 1);
      w.bits(2, 2);
      emitDynamicHeader(w, dynLitLen, dynDistLen);
      emitTokens(w, t, from, to, dynLitCode, dynLitLen, dynDistCode, dynDistLen);
    } else {
      const fixLitCode = buildCodes(FIXED_LIT_LEN);
      const fixDistCode = buildCodes(FIXED_DIST_LEN);
      w.bits(last ? 1 : 0, 1);
      w.bits(1, 2);
      emitTokens(w, t, from, to, fixLitCode, FIXED_LIT_LEN, fixDistCode, FIXED_DIST_LEN);
    }
  }
  w.align();
  return w.bytes();
}


// The entry's deflate: optimal parsing.
export function deflateRaw(data: Uint8Array): Uint8Array {
  return deflateOptimal(data);
}


