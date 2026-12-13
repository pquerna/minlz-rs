// Benchmarks and differentially checks MinLZ SIMD blocks in V8 over WebAssembly.
//
// Usage:
//   node bench/wasm/run.mjs                 measure, prints METRIC lines
//   node bench/wasm/run.mjs --verify        run the wasm self-check, exit 1 on failure
//   node bench/wasm/run.mjs --golden write  write bench/wasm/golden.json (hashes only)
//   node bench/wasm/run.mjs --golden check  compare encodings against golden.json
//
// The corpus is a directory of `*.blocks` files, each a run of big-endian u32 length followed by
// that many bytes. Default /tmp/s3-codec; override with MINLZ_WASM_CORPUS. Only hashes are
// written to the repository.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(here, 'target/wasm32-unknown-unknown/release/minlz_wasm_bench.wasm');
const goldenPath = path.join(here, 'golden.json');
const corpusDir = process.env.MINLZ_WASM_CORPUS || '/tmp/s3-codec';

const ERR = {
  1: 'encode failed',
  2: 'decoded_len failed',
  3: 'decode failed',
  4: 'cold decoded_len failed',
  5: 'cold decode failed',
};

function die(msg) {
  console.error(`ERROR: ${msg}`);
  process.exit(1);
}

const phases = {load: 0, copy: 0, encode: 0, decode: 0, cold: 0, verify: 0};

function instantiate() {
  const bytes = fs.readFileSync(wasmPath);
  const start = performance.now();
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, {});
  phases.load = performance.now() - start;
  return {bytes: bytes.length, e: inst.exports, mem: inst.exports.memory};
}

function parseCorpus() {
  const names = fs
    .readdirSync(corpusDir)
    .filter((f) => f.endsWith('.blocks'))
    .sort();
  if (names.length === 0) die(`no *.blocks in ${corpusDir}`);
  const files = [];
  let total = 0;
  for (const name of names) {
    const buf = fs.readFileSync(path.join(corpusDir, name));
    const blocks = [];
    let p = 0;
    while (p < buf.length) {
      if (p + 4 > buf.length) die(`${name}: truncated length at ${p}`);
      const len = buf.readUInt32BE(p);
      p += 4;
      if (p + len > buf.length) die(`${name}: block overruns at ${p}`);
      blocks.push({off: p, len});
      p += len;
    }
    files.push({name, buf, blocks, bytes: blocks.reduce((a, b) => a + b.len, 0)});
    total += blocks.length;
  }
  return {files, total};
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

const mbps = (bytes, ms) => bytes / 1e6 / (ms / 1e3);

function main() {
  const args = process.argv.slice(2);
  const verify = args.includes('--verify');
  const goldenAt = args.indexOf('--golden');
  const goldenMode = goldenAt >= 0 ? args[goldenAt + 1] : null;

  if (!fs.existsSync(wasmPath)) die(`missing ${wasmPath}; run cargo build first`);
  const {bytes: wasmBytes, e, mem} = instantiate();

  const {files, total} = parseCorpus();

  // One source buffer for the whole corpus, filled straight through the module's memory.
  let start = performance.now();
  // The buffer holds whole files, length prefixes included; the metrics count block bytes.
  const bufBytes = files.reduce((a, f) => a + f.buf.length, 0);
  const srcBytes = files.reduce((a, f) => a + f.bytes, 0);
  const desc = new Uint32Array(2 * total);
  let di = 0;
  let at = 0;
  for (const f of files) {
    f.srcBase = at;
    f.first = di / 2;
    for (const b of f.blocks) {
      desc[di++] = b.off + at;
      desc[di++] = b.len;
    }
    at += f.buf.length;
  }
  const srcPtr = e.mlz_src_reserve(bufBytes);
  const dptr = e.mlz_alloc(desc.byteLength);
  const view = new Uint8Array(mem.buffer, srcPtr, bufBytes);
  for (const f of files) view.set(f.buf, f.srcBase);
  new Uint8Array(mem.buffer, dptr, desc.byteLength).set(new Uint8Array(desc.buffer));
  e.mlz_src_commit(bufBytes);
  e.mlz_set_desc(dptr, total);
  phases.copy = performance.now() - start;

  if (verify) {
    const vstart = performance.now();
    const r = e.mlz_selftest();
    phases.verify = performance.now() - vstart;
    const ok = r === 0;
    console.log(`selftest ${ok ? 'ok' : 'FAILED'} code=0x${(r >>> 0).toString(16)} in ${phases.verify.toFixed(0)} ms`);
    if (!ok) process.exit(1);
  }

  // Per-file block ranges in the descriptor order (the files, in sorted order).
  let first = 0;
  for (const f of files) {
    f.first = first;
    first += f.blocks.length;
  }
  const indexOf = () => new Uint32Array(mem.buffer, e.mlz_index_ptr(), 2 * total);

  const checkError = (code, phase) => {
    const err = e.mlz_error();
    if (err !== 0) die(`${ERR[err] || `error ${err}`} in ${phase} (returned ${code})`);
  };

  if (verify && !goldenMode) {
    // The self-check is the whole task.
    console.error(`phases ms: load ${phases.load.toFixed(0)} copy ${phases.copy.toFixed(0)} verify ${phases.verify.toFixed(0)}`);
    return;
  }

  function encodeAt(level, reps) {
    const times = [];
    let ret = 0;
    let index = null;
    for (let r = 0; r < reps; r++) {
      const s = performance.now();
      ret = e.mlz_encode(level, 1);
      times.push(performance.now() - s);
      index = indexOf();
    }
    checkError(ret, `encode level ${level}`);
    for (const f of files) {
      let enc = 0;
      for (let i = 0; i < f.blocks.length; i++) enc += index[2 * (f.first + i) + 1];
      f.enc = enc;
    }
    return times;
  }

  function decodeWarm(reps) {
    const times = [];
    for (let r = 0; r < reps; r++) {
      const s = performance.now();
      const ret = e.mlz_decode(1);
      times.push(performance.now() - s);
      checkError(ret, 'decode');
    }
    return times;
  }

  function decodeCold(mode, passes) {
    const times = [];
    for (let p = 0; p < passes; p++) {
      const s = performance.now();
      const ret = e.mlz_decode_cold(mode);
      times.push(performance.now() - s);
      checkError(ret, `cold decode mode ${mode}`);
    }
    return times;
  }

  function encodeFile(f, level, reps) {
    const times = [];
    for (let r = 0; r < reps; r++) {
      const s = performance.now();
      const ret = e.mlz_encode_range(level, f.first, f.blocks.length, 1);
      times.push(performance.now() - s);
      checkError(ret, `encode ${f.name}`);
    }
    return times;
  }

  function decodeFile(f, reps) {
    const times = [];
    for (let r = 0; r < reps; r++) {
      const s = performance.now();
      const ret = e.mlz_decode_range(f.first, f.blocks.length, 1);
      times.push(performance.now() - s);
      checkError(ret, `decode ${f.name}`);
    }
    return times;
  }

  if (goldenMode) {
    const hashes = {};
    for (const level of [4, 5, 6, 261]) {
      encodeAt(level, 1);
      const store = new Uint8Array(mem.buffer, e.mlz_store_ptr(), e.mlz_totals(0));
      const index = indexOf();
      for (const f of files) {
        const h = crypto.createHash('sha256');
        for (let i = 0; i < f.blocks.length; i++) {
          const off = index[2 * (f.first + i)];
          const len = index[2 * (f.first + i) + 1];
          h.update(store.subarray(off, off + len));
        }
        hashes[`${f.name}/${level}`] = h.digest('hex');
      }
    }
    if (goldenMode === 'write') {
      fs.writeFileSync(goldenPath, JSON.stringify(hashes, null, 1) + '\n');
      console.log(`wrote ${goldenPath} (${Object.keys(hashes).length} hashes)`);
      return;
    }
    if (!fs.existsSync(goldenPath)) die(`missing ${goldenPath}`);
    const want = JSON.parse(fs.readFileSync(goldenPath, 'utf8'));
    let bad = 0;
    for (const [k, v] of Object.entries(want)) {
      if (hashes[k] !== v) {
        console.error(`golden mismatch: ${k}: ${hashes[k]} != ${v}`);
        bad++;
      }
    }
    console.log(`golden ${bad === 0 ? 'ok' : 'MISMATCH'} (${Object.keys(want).length} entries)`);
    if (bad !== 0) process.exit(1);
    return;
  }

  // FastestSimd is the shipping choice for SIMD blocks. Each corpus file is measured on its own
  // and the metric is the geometric mean, so no single file dominates.
  // One stored pass first, so the per-file decodes have encodings to read.
  encodeAt(5, 1);
  start = performance.now();
  for (const f of files) {
    f.encMs = median(encodeFile(f, 5, 3));
    f.decMs = median(decodeFile(f, 5));
  }
  phases.encode = performance.now() - start;

  // Whole-corpus passes.
  start = performance.now();
  const encTimes = encodeAt(5, 3);
  const encBalTimes = encodeAt(6, 3);
  phases.encode += performance.now() - start;

  start = performance.now();
  const decTimes = decodeWarm(7);
  encodeAt(6, 1);
  const decBalTimes = decodeWarm(5);
  encodeAt(5, 1);
  phases.decode = performance.now() - start;

  start = performance.now();
  const coldFresh = decodeCold(0, 3);
  const coldClear = decodeCold(1, 3);
  phases.cold = performance.now() - start;

  const decMs = median(decTimes);
  const encMs = median(encTimes);
  const decGeo = Math.exp(files.reduce((a, f) => a + Math.log(mbps(f.bytes, f.decMs)), 0) / files.length);
  const encGeo = Math.exp(files.reduce((a, f) => a + Math.log(mbps(f.bytes, f.encMs)), 0) / files.length);
  const srcMB = srcBytes / 1e6;
  const encBytes = files.reduce((a, f) => a + f.enc, 0);

  const out = [];
  const put = (k, v, digits = 3) => out.push(`METRIC ${k}=${typeof v === 'number' ? v.toFixed(digits) : v}`);

  // Primary: geometric mean of the per-file throughputs (each a median of its passes).
  put('decode_mb_s', decGeo);
  put('encode_mb_s', encGeo);
  put('decode_all_mb_s', mbps(srcBytes, decMs));
  put('encode_all_mb_s', mbps(srcBytes, encMs));
  put('decode_balanced_mb_s', mbps(srcBytes, median(decBalTimes)));
  put('encode_balanced_mb_s', mbps(srcBytes, median(encBalTimes)));
  put('decode_cold_fresh_mb_s', mbps(srcBytes, median(coldFresh)));
  put('decode_cold_clear_mb_s', mbps(srcBytes, median(coldClear)));
  put('size_ratio', encBytes / srcBytes, 5);
  put('wasm_kb', wasmBytes / 1024, 1);
  put('corpus_mb', srcMB, 1);
  put('blocks', total, 0);
  // Per corpus file, so a change that helps one data shape and hurts another is visible.
  for (const f of files) {
    const tag = f.name.replace('.blocks', '').replace(/[^a-z0-9]/gi, '');
    put(`decode_${tag}_mb_s`, mbps(f.bytes, f.decMs));
    put(`encode_${tag}_mb_s`, mbps(f.bytes, f.encMs));
    put(`ratio_${tag}`, f.enc / f.bytes, 5);
  }

  console.log(out.join('\n'));
  console.error(
    `phases ms: load ${phases.load.toFixed(0)} copy ${phases.copy.toFixed(0)} ` +
      `encode ${phases.encode.toFixed(0)} decode ${phases.decode.toFixed(0)} ` +
      `cold ${phases.cold.toFixed(0)}` +
      (verify ? ` verify ${phases.verify.toFixed(0)}` : '') +
      `  (decode p50 ${decMs.toFixed(1)} ms over ${decTimes.length} passes)`,
  );
}

main();
