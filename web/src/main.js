import persona from '../../shared/persona.json';
import { loadKnowledgeBase } from './kb.js';
import { Embedder } from './embedder.js';
import { Retriever } from './rag.js';
import { domainGate, buildMessages, isSymptomMessage, needsAssessment, isMultiQuestion, splitQuestions, stripPastedGreeting } from './persona.js';
import { BrowserLLM, LocalLLM } from './llm.js';
import { CpuLLM } from './cpu-llm.js';
import { MODEL } from './model-config.js';
import { renderMarkdown, escapeHtml } from './markdown.js';
import { cleanAnswer } from './answer.js';

const $ = (s) => document.querySelector(s);
const DATA_URL = new URL('./data', document.baseURI).href.replace(/\/$/, '');
// Hidden developer option: ?server=http://localhost:1234 talks to our GGUF model in LM Studio / llama.cpp instead.
const PARAMS = new URLSearchParams(location.search);
const LOCAL_SERVER = PARAMS.get('server');
// Default engine: CPU (no graphics card load). ?engine=gpu uses WebGPU instead.
const USE_GPU = PARAMS.get('engine') === 'gpu';

const state = { retriever: null, llm: null, history: [], busy: false, progress: 0 };

// ---------------- loading banner ----------------
const loader = $('#loader');
function showLoading(text, frac) {
  loader.hidden = false;
  loader.classList.remove('error');
  $('#loader-text').textContent = text;
  if (frac !== undefined) $('#loader-bar').style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`;
}
function showError(html) {
  loader.hidden = false;
  loader.classList.add('error');
  $('#loader-text').innerHTML = html;
  loader.querySelector('.progress').hidden = true;
}

// ---------------- knowledge base (evidence for answers) ----------------
const kbReady = loadKnowledgeBase(DATA_URL)
  .then((kb) => {
    const embedder = new Embedder(kb.manifest);
    state.retriever = new Retriever(kb, embedder);
    embedder.init().catch((e) => console.warn('embedder unavailable, keyword search only', e));
  })
  .catch((e) => console.error('knowledge base failed to load', e));

// ---------------- our model ----------------
function friendlyLoadError(e) {
  const msg = String(e?.message || e);
  const link = `<a href="${escapeHtml(location.href.split('?')[0])}" style="color:var(--accent-2)">${escapeHtml(location.host + location.pathname)}</a>`;
  if (msg === 'NO_WEBGPU' || /compatible GPU|WebGPU/i.test(msg)) {
    return `Fadi runs on your device's graphics chip, and this browser can't do that.<br><br>
      <b>Please open ${link} on a computer in Google Chrome or Microsoft Edge.</b>`;
  }
  if (/shader-f16|f16/i.test(msg)) {
    return `This device's graphics chip is too old to run Fadi.<br><br>
      <b>Please open ${link} on a newer computer in Chrome or Edge.</b>`;
  }
  if (/memory|OOM|allocate|device lost|lost/i.test(msg)) {
    return `This device doesn't have enough graphics memory to run Fadi.<br><br>
      <b>Please open ${link} on a computer with Chrome or Edge</b> (most laptops from the last few years work).`;
  }
  return `Fadi couldn't start: ${escapeHtml(msg)}<br><br>Please reload the page. If it keeps happening, try Chrome or Edge on a computer.`;
}

const modelReady = (async () => {
  if (LOCAL_SERVER) {
    const llm = new LocalLLM(LOCAL_SERVER, '');
    const models = await llm.ping();
    llm.model = models[0] || 'local';
    state.llm = llm;
    return;
  }
  const llm = USE_GPU ? new BrowserLLM() : new CpuLLM();
  showLoading('Getting Fadi ready…', 0);
  const firstVisitHint = `first visit only, about ${MODEL.approxDownloadGB} GB`;
  await llm.load((p) => {
    state.progress = p.progress ?? 0;
    const pct = Math.round(state.progress * 100);
    if (USE_GPU) {
      const loadingWeights = /fetch|download|param/i.test(p.text || '');
      showLoading(loadingWeights ? `Downloading Fadi (${firstVisitHint}): ${pct}%` : `Starting Fadi… ${pct}%`, state.progress);
    } else if (p.phase === 'download') {
      showLoading(pct >= 100 ? 'Loading Fadi into memory…' : `Downloading Fadi (${firstVisitHint}): ${pct}%`, state.progress);
    } else {
      showLoading('Loading Fadi into memory…', 1);
    }
  });
  state.llm = llm;
})()
  .then(() => {
    loader.hidden = true;
    $('#input').focus();
    // Read the fixed instructions once in the background, so the first real question starts sooner.
    if (state.llm?.warmUp) state.warmUp = state.llm.warmUp(persona.system_prompt);
  })
  .catch((e) => { console.error(e); showError(friendlyLoadError(e)); throw e; });
modelReady.catch(() => {});

// ---------------- chat ----------------
const messagesEl = $('#messages');
function addMessage(role, html, extraClass = '') {
  const div = document.createElement('div');
  div.className = `msg ${role} ${extraClass}`;
  div.innerHTML = `<div class="avatar">${role === 'user' ? '' : 'FH'}</div><div class="body">${html}</div>`;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div.querySelector('.body');
}

const GREETING = /^\s*(hi+|hey+|hello+|yo|hiya|sup|good (morning|afternoon|evening)|salam|shalom|marhaba|ahlan)[\s!.?]*$/i;

// Natural replies for short messages the model mishandles (v1 tends to refuse them).
export function smallTalkReply(text) {
  const t = text.toLowerCase();
  if (/thank|thx|appreciate/.test(t)) return "You're welcome! Anything else about your training, recovery or nutrition?";
  if (/^(ok|okay|k|cool|nice|great|got it|alright)\b/.test(t)) return 'Great. What would you like to work on next?';
  if (/bye|see you|later|good night/.test(t)) return 'Good luck with your training! Come back any time.';
  if (GREETING.test(text)) return 'Hey again! What can I help you with today: training, an injury, nutrition or a sport?';
  return persona.help_reply;
}

export function isModelRefusal(t) {
  return /outside my area|can't help with that|I only cover sports|exclusively the Fadi Haddad/i.test(t) && t.length < 600;
}

function sourcesHtml(hits) {
  if (!hits.length) return '';
  const items = hits.map((h) => {
    const label = escapeHtml(h.citation || h.title);
    return `<li>${h.url ? `<a href="${escapeHtml(h.url)}" target="_blank" rel="noopener">${label}</a>` : label}</li>`;
  }).join('');
  return `<details class="sources"><summary>Sources (${hits.length})</summary><ol>${items}</ol></details>`;
}

function greet() {
  messagesEl.innerHTML = '';
  state.history = [];
  addMessage('assistant', renderMarkdown(persona.greeting));
}
greet();
$('#new-chat').onclick = () => { if (!state.busy) { state.greeted = false; greet(); } };

const input = $('#input');
input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(180, input.scrollHeight) + 'px'; });
input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
$('#composer').addEventListener('submit', (e) => { e.preventDefault(); send(); });
$('#stop').onclick = () => state.llm?.interrupt();

async function send() {
  const raw = input.value.trim();
  if (!raw || state.busy) return;
  const text = stripPastedGreeting(persona, raw);
  state.busy = true;
  input.value = '';
  input.style.height = 'auto';
  addMessage('user', escapeHtml(raw).replace(/\n/g, '<br>'));
  const body = addMessage('assistant', '<span class="typing"></span>');
  let out = '';
  try {
    // Evidence retrieval (skip for small talk like "hey" / "thanks").
    await kbReady;
    const inConversation = state.history.length > 0;
    let hits = [];
    const firstGate = domainGate(persona, text, null, 0.62, inConversation);
    const smallTalk = firstGate.s === 0 && text.split(/\s+/).length <= 4 && !isSymptomMessage(persona, text);
    if (state.retriever && !smallTalk) {
      const prevUser = [...state.history].reverse().find((m) => m.role === 'user');
      // A message with its own sports topic is searched alone; a bare follow-up ("it's sharp, 2 weeks")
      // is searched together with the previous question.
      const q = prevUser && firstGate.s === 0 ? `${prevUser.content}\n${text}` : text;
      if (isMultiQuestion(text)) {
        // one search per question, best 1-2 passages each, so every question has evidence
        const qs = splitQuestions(text).slice(0, 6);
        const per = qs.length > 4 ? 1 : 2;
        const seen = new Set();
        for (const sub of qs) {
          for (const h of await state.retriever.search(sub, per, 1, isSymptomMessage(persona, sub) ? ['exercise'] : [])) {
            if (!seen.has(h.id)) { seen.add(h.id); hits.push(h); }
          }
        }
      } else {
        hits = await state.retriever.search(q, USE_GPU || LOCAL_SERVER ? 5 : 3, 2, isSymptomMessage(persona, q) ? ['exercise'] : []);
      }
    }
    const gate = smallTalk ? firstGate : domainGate(persona, text, state.retriever?.lastTopSimilarity ?? null, 0.62, inConversation);
    if (GREETING.test(text) && !state.greeted) {
      // A plain "hi"/"hey" gets one quick friendly reply; everything else goes to our model.
      state.greeted = true;
      body.innerHTML = renderMarkdown(persona.small_talk);
      return;
    }
    if (!gate.allowed) {
      body.parentElement.classList.add('refusal');
      body.innerHTML = renderMarkdown(persona.refusal);
      return; // refusals are not added to the model's context

    }

    if (!state.llm) {
      body.innerHTML = '<span class="waiting">Fadi is still getting ready. Your message will be answered automatically in a moment…</span>';
      await modelReady;
    }
    if (state.warmUp) await state.warmUp;

    const multi = isMultiQuestion(text);
    const assess = !multi && needsAssessment(persona, text, state.history, {});
    const fullEngine = USE_GPU || LOCAL_SERVER;
    // Assessment turns use no evidence block (as in training) - it is shown as sources only; this also
    // removes ~450 prompt tokens, which is most of the wait on a CPU.
    const ctxHits = assess ? [] : hits;
    const ctxChars = multi ? (fullEngine ? 6000 : 3000) : (fullEngine ? 5000 : 1800);
    const maxTokens = assess ? 350 : multi ? (fullEngine ? 1500 : 1200) : 900;
    $('#send').hidden = true; $('#stop').hidden = false;
    // While the model reads the prompt (slow on a CPU), show how far it is instead of a frozen cursor.
    const showReading = (f) => { if (!out) body.innerHTML = `<span class="waiting">Fadi is reading the evidence… ${Math.round(f * 100)}%</span>`; };
    const generate = async (history) => {
      out = '';
      body.innerHTML = '<span class="typing"></span>';
      // CPU: shorter evidence block, because reading the prompt is the slow part on a CPU.
      const msgs = buildMessages(persona, text, ctxHits, history, {}, ctxChars, assess, multi);
      for await (const delta of state.llm.chat(msgs, { maxTokens, onProgress: showReading })) {
        out += delta;
        body.innerHTML = renderMarkdown(cleanAnswer(out)) + '<span class="typing"></span>';
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }
    };
    const t0 = performance.now();
    let tFirst = null;
    const firstTokenWatch = setInterval(() => { if (out && tFirst === null) tFirst = performance.now(); }, 50);
    await generate(state.history.slice(-6));
    clearInterval(firstTokenWatch);
    window.__fadiStats = [...(window.__fadiStats || []), { ttft_ms: tFirst ? Math.round(tFirst - t0) : null,
      total_ms: Math.round(performance.now() - t0), engine: state.llm.engine || 'gpu/local', timings: state.llm.stats || null, multi, assess }];
    // The model sometimes refuses a clearly sports-related question after a long conversation:
    // our own domain check says it is in scope, so answer it again without the earlier turns.
    if (isModelRefusal(out) && gate.s > 0 && state.history.length) await generate([]);
    // A short in-scope message ("can u help me", "thanks") must never get a refusal.
    if (isModelRefusal(out) && smallTalk) out = smallTalkReply(text);
    out = cleanAnswer(out);
    body.innerHTML = renderMarkdown(out || '…') + sourcesHtml(hits);
    state.history.push({ role: 'user', content: text }, { role: 'assistant', content: out });
  } catch (e) {
    console.error(e);
    if (out) {
      body.innerHTML = renderMarkdown(out);
      state.history.push({ role: 'user', content: text }, { role: 'assistant', content: out });
    } else {
      body.innerHTML = '<span class="waiting">Fadi can\'t answer on this device. See the message at the top of the page.</span>';
    }
  } finally {
    state.busy = false;
    $('#send').hidden = false; $('#stop').hidden = true;
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }
}
