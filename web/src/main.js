import persona from '../../shared/persona.json';
import { loadKnowledgeBase } from './kb.js';
import { Embedder } from './embedder.js';
import { Retriever } from './rag.js';
import { domainGate, buildMessages, isSymptomMessage, needsAssessment } from './persona.js';
import { BrowserLLM, LocalLLM, BROWSER_MODELS, DEFAULT_BROWSER_MODEL, CUSTOM_MODEL_ID, webgpuAvailable } from './llm.js';
import { renderMarkdown, escapeHtml } from './markdown.js';

const $ = (s) => document.querySelector(s);
const DATA_URL = new URL('./data', document.baseURI).href.replace(/\/$/, '');

// ---------- persistent settings (per device; storage may be unavailable) ----------
const store = {
  get(k, d) { try { const v = localStorage.getItem('fadi.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('fadi.' + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

const state = {
  kb: null, retriever: null, embedder: null,
  mode: store.get('mode', 'browser'),
  browserLLM: new BrowserLLM(), localLLM: null, activeLLM: null,
  history: [], busy: false,
};

// ---------- check-in sidebar ----------
const checkinForm = $('#checkin');
function readCheckIn() {
  const f = new FormData(checkinForm);
  const c = {};
  for (const [k, v] of f.entries()) {
    const el = checkinForm.elements[k];
    if (el.type === 'range' && el.dataset.unset === '1') continue;
    if (v !== '') c[k] = el.type === 'number' || el.type === 'range' ? Number(v) : v;
  }
  return c;
}
function writeCheckIn(c) {
  for (const el of checkinForm.elements) {
    if (!el.name) continue;
    if (c[el.name] !== undefined) { el.value = c[el.name]; if (el.type === 'range') el.dataset.unset = '0'; }
    else if (el.type === 'range') { el.value = 0; el.dataset.unset = '1'; }
    else el.value = '';
  }
  for (const n of ['soreness', 'fatigue']) $(`#${n}-out`).textContent = c[n] ?? '–';
}
checkinForm.addEventListener('input', (e) => {
  if (e.target.type === 'range') { e.target.dataset.unset = '0'; $(`#${e.target.name}-out`).textContent = e.target.value; }
  store.set('checkin', readCheckIn());
  $('#checkin-status').textContent = 'Saved · the assistant adapts to this';
});
$('#checkin-clear').onclick = () => { writeCheckIn({}); store.set('checkin', {}); $('#checkin-status').textContent = 'Cleared'; };
writeCheckIn(store.get('checkin', {}));

// ---------- engine settings ----------
const modelSelect = $('#model-select');
const customBase = $('#custom-base');
function fillModelSelect() {
  const custom = store.get('custom', null);
  modelSelect.innerHTML = BROWSER_MODELS.map((m) => `<option value="${m.id}">${m.label}</option>`).join('') +
    (custom?.url ? `<option value="${CUSTOM_MODEL_ID}">Custom: Fadi Haddad fine-tune</option>` : '');
  modelSelect.value = store.get('browserModel', custom?.url ? CUSTOM_MODEL_ID : DEFAULT_BROWSER_MODEL);
  if (!modelSelect.value) modelSelect.value = DEFAULT_BROWSER_MODEL;
  customBase.innerHTML = BROWSER_MODELS.map((m) => `<option value="${m.id}">${m.id}</option>`).join('');
  if (custom) { $('#custom-url').value = custom.url || ''; customBase.value = custom.baseModelId; $('#custom-lib').value = custom.libUrl || ''; }
  else customBase.value = 'Qwen2.5-3B-Instruct-q4f16_1-MLC';
}
fillModelSelect();
modelSelect.onchange = () => store.set('browserModel', modelSelect.value);
$('#custom-save').onclick = () => {
  const url = $('#custom-url').value.trim();
  store.set('custom', url ? { url, baseModelId: customBase.value, libUrl: $('#custom-lib').value.trim() } : null);
  if (url) store.set('browserModel', CUSTOM_MODEL_ID);
  fillModelSelect();
  setStatus('#model-status', url ? 'Custom model saved. Click "Load model".' : 'Custom model removed.');
};
$('#local-url').value = store.get('localUrl', 'http://localhost:8080');
$('#local-model').value = store.get('localModel', '');
$('#local-url').onchange = (e) => store.set('localUrl', e.target.value.trim());
$('#local-model').onchange = (e) => store.set('localModel', e.target.value.trim());

function setMode(mode) {
  state.mode = mode;
  store.set('mode', mode);
  document.querySelectorAll('.seg button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  $('#browser-settings').hidden = mode !== 'browser';
  $('#local-settings').hidden = mode !== 'local';
  $('#mode-badge').textContent = mode === 'browser' ? 'Browser' : 'Local';
  state.activeLLM = null;
  setStatus('#model-status', mode === 'browser' ? (webgpuAvailable() ? 'No model loaded' : 'WebGPU not available: use Local mode or Chrome/Edge 113+') : 'Not connected');
}
document.querySelectorAll('.seg button').forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
setMode(state.mode);

function setStatus(sel, text, cls = '') {
  const el = $(sel);
  el.textContent = text;
  el.className = 'status ' + cls;
}
function setProgress(sel, frac) {
  const el = $(sel);
  el.hidden = false;
  el.firstElementChild.style.width = `${Math.round(Math.min(1, Math.max(0, frac)) * 100)}%`;
}

async function connectLocal() {
  const llm = new LocalLLM($('#local-url').value.trim(), $('#local-model').value.trim());
  setStatus('#model-status', 'Connecting…');
  const models = await llm.ping();
  if (!llm.model || llm.model === 'local') llm.model = models[0] || 'local';
  state.localLLM = llm;
  state.activeLLM = llm;
  setStatus('#model-status', `Connected · ${llm.model}`, 'ok');
}

$('#local-test').onclick = () => connectLocal().catch((e) => setStatus('#model-status', `Connection failed: ${e.message}. Is the server running with CORS enabled?`, 'err'));

$('#load-model').onclick = async () => {
  const btn = $('#load-model');
  btn.disabled = true;
  try {
    if (state.mode === 'local') { await connectLocal(); return; }
    const id = modelSelect.value;
    setStatus('#model-status', 'Downloading model (first time only, cached afterwards)…');
    await state.browserLLM.load(id, store.get('custom', null), (p) => {
      setProgress('#model-progress', p.progress ?? 0);
      setStatus('#model-status', p.text || 'Loading…');
    });
    state.activeLLM = state.browserLLM;
    setProgress('#model-progress', 1);
    setStatus('#model-status', `Ready · ${id}`, 'ok');
  } catch (e) {
    console.error(e);
    setStatus('#model-status', `Failed: ${e.message}`, 'err');
  } finally { btn.disabled = false; }
};

// ---------- knowledge base ----------
const kbReady = (async () => {
  try {
    const kb = await loadKnowledgeBase(DATA_URL, ({ loaded, total }) => {
      setProgress('#kb-progress', loaded / total);
      setStatus('#kb-status', `Downloading knowledge base… ${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`);
    });
    state.kb = kb;
    state.embedder = new Embedder(kb.manifest);
    state.retriever = new Retriever(kb, state.embedder);
    const c = kb.manifest.counts;
    setProgress('#kb-progress', 1);
    setStatus('#kb-status', `${c.chunks.toLocaleString()} passages · ${c.papers.toLocaleString()} papers · ${c.exercises} exercises · ${c.matches.toLocaleString()} matches`, 'ok');
    // warm up the query embedder in the background
    state.embedder.init().catch((e) => console.warn('embedder unavailable, lexical search only', e));
  } catch (e) {
    console.error(e);
    setStatus('#kb-status', `Knowledge base failed to load: ${e.message}`, 'err');
  }
})();

// ---------- chat UI ----------
const messagesEl = $('#messages');

function addMessage(role, html, extraClass = '') {
  const div = document.createElement('div');
  div.className = `msg ${role} ${extraClass}`;
  div.innerHTML = `<div class="avatar">${role === 'user' ? 'You' : 'FH'}</div><div class="body">${html}</div>`;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div.querySelector('.body');
}

function sourcesHtml(hits) {
  if (!hits.length) return '';
  const items = hits.map((h) => {
    const label = escapeHtml(h.citation || h.title);
    return `<li>${h.url ? `<a href="${escapeHtml(h.url)}" target="_blank" rel="noopener">${label}</a>` : label}</li>`;
  }).join('');
  return `<details class="sources"><summary>${hits.length} sources retrieved</summary><ol>${items}</ol></details>`;
}

function evidenceOnlyAnswer(hits) {
  if (!hits.length) return 'I could not find relevant evidence in the knowledge base for that.';
  const seen = new Set();
  const unique = hits.filter((h) => !seen.has(h.title) && seen.add(h.title));
  const bullets = unique.slice(0, 5).map((h, i) => {
    const words = h.text.split(/\s+/);
    return `- **[${i + 1}] ${h.title}**: ${words.slice(0, 60).join(' ')}${words.length > 60 ? '…' : ''}`;
  });
  return `*No language model is loaded yet, so here is the most relevant evidence from the knowledge base. Load a model in the sidebar for a full coaching answer.*\n\n${bullets.join('\n')}`;
}

function greet() {
  messagesEl.innerHTML = '';
  addMessage('assistant', renderMarkdown(persona.greeting));
  $('#suggestions').hidden = false;
}
greet();

$('#new-chat').onclick = () => { state.history = []; greet(); };
$('#toggle-sidebar').onclick = () => $('#sidebar').classList.toggle('open');
document.querySelectorAll('#suggestions button').forEach((b) => (b.onclick = () => { $('#input').value = b.textContent; send(); }));

const input = $('#input');
input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(200, input.scrollHeight) + 'px'; });
input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
$('#composer').addEventListener('submit', (e) => { e.preventDefault(); send(); });
$('#stop').onclick = () => state.activeLLM?.interrupt();

async function send() {
  const text = input.value.trim();
  if (!text || state.busy) return;
  state.busy = true;
  input.value = '';
  input.style.height = 'auto';
  $('#suggestions').hidden = true;
  addMessage('user', escapeHtml(text).replace(/\n/g, '<br>'));
  const body = addMessage('assistant', '<span class="typing">Searching the evidence base</span>');
  try {
    await kbReady;
    let hits = [];
    if (state.retriever) {
      const prevUser = [...state.history].reverse().find((m) => m.role === 'user');
      const q = prevUser ? `${prevUser.content}\n${text}` : text;
      hits = await state.retriever.search(q, 6, 2, isSymptomMessage(persona, q) ? ['exercise'] : []);
    }
    const gate = domainGate(persona, text, state.retriever?.lastTopSimilarity ?? null, 0.62, state.history.length > 0);
    if (!gate.allowed) {
      body.parentElement.classList.add('refusal');
      body.innerHTML = renderMarkdown(persona.refusal);
      state.history.push({ role: 'user', content: text }, { role: 'assistant', content: persona.refusal });
      return;
    }
    if (!state.activeLLM) {
      body.innerHTML = renderMarkdown(evidenceOnlyAnswer(hits)) + sourcesHtml(hits);
      return;
    }
    const checkIn = readCheckIn();
    const assess = needsAssessment(persona, text, state.history, checkIn);
    const msgs = buildMessages(persona, text, hits, state.history.slice(-8), checkIn, 6000, assess);
    $('#send').hidden = true; $('#stop').hidden = false;
    let out = '';
    body.innerHTML = '<span class="typing"></span>';
    for await (const delta of state.activeLLM.chat(msgs, { maxTokens: assess ? 350 : undefined })) {
      out += delta;
      body.innerHTML = renderMarkdown(out) + '<span class="typing"></span>';
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
    body.innerHTML = renderMarkdown(out) + sourcesHtml(hits);
    state.history.push({ role: 'user', content: text }, { role: 'assistant', content: out });
  } catch (e) {
    console.error(e);
    body.innerHTML = `<p class="status err">${escapeHtml(e.message || String(e))}</p>`;
  } finally {
    state.busy = false;
    $('#send').hidden = false; $('#stop').hidden = true;
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }
}
