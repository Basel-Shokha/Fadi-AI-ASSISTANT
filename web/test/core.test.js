import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ftsQuery, rrf, denseSearch } from '../src/rag.js';
import { domainGate, buildMessages, renderCheckIn } from '../src/persona.js';
import { renderMarkdown } from '../src/markdown.js';
import { parseSSE } from '../src/llm-sse.js';

const persona = JSON.parse(readFileSync(new URL('../../shared/persona.json', import.meta.url)));

test('ftsQuery drops stopwords, dedupes and prefixes long terms', () => {
  assert.equal(ftsQuery('What is the best squat for the quads?'), '"best"* OR "squat"* OR "quads"*');
  assert.equal(ftsQuery('the of and'), '');
});

test('rrf fuses rankings with weights', () => {
  const fused = rrf([[1, 2, 3], [3, 1]], [1, 1]);
  assert.deepEqual(fused.map((x) => x[0]), [1, 3, 2]);
});

test('denseSearch returns 1-based rowids ordered by cosine', () => {
  const dim = 3;
  const mat = new Int8Array([127, 0, 0, 0, 127, 0, 90, 90, 0]);
  const res = denseSearch(mat, dim, new Float32Array([1, 0, 0]), 2);
  assert.deepEqual(res.map((r) => r[0]), [1, 3]);
  assert.ok(Math.abs(res[0][1] - 1) < 1e-6);
});

test('domain gate allows sports, refuses off-topic', () => {
  assert.equal(domainGate(persona, 'My hamstring hurts after sprinting').allowed, true);
  assert.equal(domainGate(persona, 'Write a python function to sort a list').allowed, false);
  assert.equal(domainGate(persona, 'Who should I vote for in the next election?').allowed, false);
  assert.equal(domainGate(persona, 'thanks!').allowed, true);
  assert.equal(domainGate(persona, 'Tell me something interesting about the medieval period please').allowed, false);
  assert.equal(domainGate(persona, 'It started about two weeks ago after a long weekend', null, 0.62, true).allowed, true);
  assert.equal(domainGate(persona, 'Can you explain how to train my python code to run faster').allowed, true); // mixed -> model decides
});

test('python and js domain gates agree on shared fixtures', () => {
  const fixtures = JSON.parse(readFileSync(new URL('../../tests/fixtures/domain_cases.json', import.meta.url)));
  for (const c of fixtures) assert.equal(domainGate(persona, c.text).allowed, c.allowed, c.text);
});

test('buildMessages injects check-in and context', () => {
  const msgs = buildMessages(persona, 'q', [{ citation: 'Doe (2020)', text: 'evidence' }], [], { soreness: 7, split: 'PPL' });
  assert.equal(msgs[0].role, 'system');
  assert.match(msgs[0].content, /muscle soreness 7\/10; training split: PPL/);
  assert.match(msgs[0].content, /\[1\] Doe \(2020\)\nevidence/);
  assert.equal(renderCheckIn({}), '');
});

test('markdown escapes HTML and renders lists/citations', () => {
  const html = renderMarkdown('<script>x</script>\n\n- **bold** [2]\n- item');
  assert.ok(!html.includes('<script>'));
  assert.match(html, /<ul><li><strong>bold<\/strong> <span class="cite" data-ref="2">\[2\]<\/span><\/li><li>item<\/li><\/ul>/);
});

test('parseSSE yields deltas until [DONE]', async () => {
  const enc = new TextEncoder();
  const body = new ReadableStream({
    start(c) {
      c.enqueue(enc.encode('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"del'));
      c.enqueue(enc.encode('ta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n'));
      c.close();
    },
  });
  let s = '';
  for await (const d of parseSSE(body)) s += d;
  assert.equal(s, 'Hello');
});

test('assessment mode trigger matches python fixtures', async () => {
  const { needsAssessment } = await import('../src/persona.js');
  const cases = JSON.parse(readFileSync(new URL('../../tests/fixtures/assessment_cases.json', import.meta.url)));
  for (const c of cases) assert.equal(needsAssessment(persona, c.text), c.assess, c.text);
  assert.equal(needsAssessment(persona, 'My knees hurt', [{ role: 'user', content: 'hey' }]), true);
  assert.equal(needsAssessment(persona, 'my knee still hurts', [{ role: 'user', content: 'My knees hurt' }]), false);
  assert.match(buildMessages(persona, 'My knees hurt after squats', [])[0].content, /ASSESSMENT MODE/);
});

test('gunzip decodes python gzip output', async () => {
  const { gzipSync } = await import('node:zlib');
  const { gunzip } = await import('../src/kb-gzip.js');
  const data = new TextEncoder().encode('Fadi '.repeat(1000));
  assert.deepEqual(await gunzip(gzipSync(data)), data);
});

test('gunzip passes through already-decoded bytes', async () => {
  const { gunzip } = await import('../src/kb-gzip.js');
  const plain = new Uint8Array([83, 81, 76, 105]);
  assert.deepEqual(await gunzip(plain), plain);
});

test('ftsQuery keeps the letter after "vitamin" (parity with python)', () => {
  assert.equal(ftsQuery('foods high in vitamin D'), '"foods"* OR "high"* OR "vitamin"* OR "d"');
  assert.equal(ftsQuery('a d e'), '');
});

test('model URL mapping strips resolve/main and ignores other URLs', async () => {
  const { mapModelUrl } = await import('../src/weights-fetch.js');
  const m = { virtualUrl: 'https://fadi-model.invalid/fadi-v1' };
  assert.deepEqual(mapModelUrl('https://fadi-model.invalid/fadi-v1/resolve/main/params_shard_3.bin', m), { file: 'params_shard_3.bin' });
  assert.deepEqual(mapModelUrl('https://fadi-model.invalid/fadi-v1/mlc-chat-config.json', m), { file: 'mlc-chat-config.json' });
  assert.equal(mapModelUrl('https://raw.githubusercontent.com/x/y.wasm', m), null);
});

test('split weight files are re-joined in order into one stream', async () => {
  const { joinedResponse } = await import('../src/weights-fetch.js');
  const parts = { 'a.part0': new Uint8Array([1, 2, 3]), 'a.part1': new Uint8Array([4, 5]) };
  const fakeFetch = async (url) => new Response(parts[url.split('/').pop()]);
  const split = { bytes: 5, parts: [{ file: 'a.part0' }, { file: 'a.part1' }] };
  const r = joinedResponse(split, 'https://h/', fakeFetch);
  assert.equal(r.headers.get('Content-Length'), '5');
  assert.deepEqual(new Uint8Array(await r.arrayBuffer()), new Uint8Array([1, 2, 3, 4, 5]));
});
