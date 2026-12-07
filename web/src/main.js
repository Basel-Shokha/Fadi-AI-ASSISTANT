import personaBase from '../../shared/persona.json';
import { loadKnowledgeBase } from './kb.js';
import { Embedder } from './embedder.js';
import { Retriever } from './rag.js';
import { domainGate, buildMessages, isSymptomMessage, needsAssessment, isMultiQuestion, splitQuestions, stripPastedGreeting, asksRecentResult, RECENT_RESULT_NOTE } from './persona.js';
import { BrowserLLM, LocalLLM } from './llm.js';
import { CpuLLM } from './cpu-llm.js';
import { GeminiLLM, geminiKey } from './gemini-llm.js';
import { KB_FUNCTIONS, runKbTool } from './kb-tools.js';
import { MODELS, chooseModelKey, personaFor } from './model-config.js';
import { renderMarkdown, escapeHtml } from './markdown.js';
import { cleanAnswer } from './answer.js';

const $ = (s) => document.querySelector(s);
const DATA_URL = new URL('./data', document.baseURI).href.replace(/\/$/, '');
// Hidden developer option: ?server=http://localhost:1234 talks to our GGUF model in LM Studio / llama.cpp instead.
const PARAMS = new URLSearchParams(location.search);
const LOCAL_SERVER = PARAMS.get('server');
// Default engine: CPU (no graphics card load). ?engine=gpu uses WebGPU instead.
const USE_GPU = PARAMS.get('engine') === 'gpu';
// 3B by default; hidden ?model=1.5b loads the faster (but weaker) 1.5B.
const MODEL_KEY = USE_GPU ? '3b' : chooseModelKey({ override: PARAMS.get('model') });
const ACTIVE_MODEL = MODELS[MODEL_KEY];
// Each model gets exactly the instructions it was trained with.
const persona = personaFor(personaBase, ACTIVE_MODEL);
window.__fadiModel = { key: MODEL_KEY, id: ACTIVE_MODEL.id };

const state = { retriever: null, llm: null, history: [], busy: false, progress: 0 };

// ---------------- engine choice: Gemini (cloud, instant) or Fadi (our model, on this device) ----------------
const lsGet = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };
// Any explicit "our engine" URL option means our model; otherwise the remembered choice, default Gemini.
const OURS_FORCED = !!(LOCAL_SERVER || PARAMS.get('engine') || PARAMS.get('model'));
const GEMINI_AVAILABLE = !!geminiKey();
state.choice = OURS_FORCED || !GEMINI_AVAILABLE ? 'fadi' : (PARAMS.get('use') || lsGet('fadi-engine') || 'gemini');
if (!GEMINI_AVAILABLE) document.getElementById('engine-switch')?.setAttribute('hidden', '');
const gemini = new GeminiLLM();
// Gemini gets the improved v3 instructions (a large model follows any wording; our small models need their own).
const geminiPersona = (() => {
  const p = personaFor(personaBase, { promptSet: 'v3' });
  return { ...p, system_prompt: "Your name is Fadi (FadiGemini, the Fadi Haddad AI Assistant). Do not introduce yourself or greet unless the user asks who you are or greets you; go straight to the answer. Only if someone asks which AI or technology you run on, say honestly that you are powered by Google's Gemini together with Fadi's own sports-science knowledge base.\n\n" + p.system_prompt };
})();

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
// The knowledge base is ~95 MB (unpacked ~290 MB in memory). It loads in the background and is never waited for
// by FadiGemini; on phones / low-memory devices it is not loaded at all in FadiGemini mode.
const IS_LIGHT_DEVICE = (navigator.userAgentData?.mobile ?? /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent))
  || (navigator.deviceMemory !== undefined && navigator.deviceMemory <= 4);
let kbReady = null;
function ensureKb() {
  if (!kbReady) {
    kbReady = loadKnowledgeBase(DATA_URL)
      .then((kb) => {
        const embedder = new Embedder(kb.manifest);
        state.retriever = new Retriever(kb, embedder);
        state.kb = kb;
        embedder.init().catch((e) => console.warn('embedder unavailable, keyword search only', e));
      })
      .catch((e) => console.error('knowledge base failed to load', e));
  }
  return kbReady;
}
/** Wait for the knowledge base at most `ms` milliseconds (it keeps loading in the background). */
const kbWithin = (ms) => Promise.race([ensureKb(), new Promise((r) => setTimeout(r, ms))]);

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

let modelReady = null;
function startOurModel() {
  if (modelReady) return modelReady;
  modelReady = (async () => {
  if (LOCAL_SERVER) {
    const llm = new LocalLLM(LOCAL_SERVER, '');
    const models = await llm.ping();
    llm.model = models[0] || 'local';
    state.llm = llm;
    return;
  }
  const llm = USE_GPU ? new BrowserLLM() : new CpuLLM();
  showLoading('Getting Fadi ready…', 0);
  const firstVisitHint = `first visit only, about ${ACTIVE_MODEL.approxDownloadGB} GB`;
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
  }, ACTIVE_MODEL);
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
  return modelReady;
}
if (state.choice === 'fadi') { ensureKb(); startOurModel(); } else { loader.hidden = true; if (!IS_LIGHT_DEVICE) ensureKb(); }

function setChoice(c) {
  state.choice = c;
  lsSet('fadi-engine', c);
  document.querySelectorAll('#engine-switch button').forEach((b) => b.classList.toggle('active', b.dataset.engine === c));
  if (c === 'fadi') { ensureKb(); startOurModel(); } else loader.hidden = true;
}
document.querySelectorAll('#engine-switch button').forEach((b) => { b.onclick = () => { if (!state.busy) setChoice(b.dataset.engine); }; });
setChoice(state.choice);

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

// One Gemini call for the whole message (it handles several questions itself), grounded in our retrieved
// passages; live Google Search only for questions about recent results. Returns the answer, or null to fall back.
async function answerWithGemini(text, hits, subs, body) {
  const multi = subs.length >= 2;
  const assess = !multi && needsAssessment(geminiPersona, text, state.history, {});
  const recent = asksRecentResult(text);
  const msgs = buildMessages(geminiPersona, text, hits.slice(0, 8), state.history.slice(-10), {}, 9000, assess, multi);
  msgs[0].content += '\n\nFor exact numbers use the lookup tools: get_food_nutrients (USDA values per 100 g), get_exercise (muscles, joints, cues) and get_olympic_results (medallists 1896-2016). Never guess a number you can look up.';
  msgs[0].content += recent
    ? '\n\nFor questions about recent events or results, use Google Search (or the CONTEXT) and cite what you used; if you have no source, say you have no reliable information instead of guessing.'
    : '';
  if (!recent) msgs[0].content += '\n\nYou have a tool, search_knowledge_base. Use it only when a factual or scientific point needs evidence that the CONTEXT does not cover (then search with specific queries and cite the returned passages by number). Do not search for personal planning requests or small talk: for a request like \"make me a workout\" first ask briefly about goal, level, schedule, equipment and injuries.';
  const t0 = performance.now();
  let out = '';
  const base = Math.min(hits.length, 8);
  const searchFn = async (q, offset) => {
    if (!state.retriever && !IS_LIGHT_DEVICE) await kbWithin(8000);
    if (!state.retriever) return { text: 'Knowledge base not available on this device right now; answer from your own expertise and say the sources were not checked.', hits: [] };
    const found = (await state.retriever.search(q, 4, 2)).filter((h) => !hits.some((x) => x.id === h.id));
    const text = found.map((h, i) => `[${base + offset + i + 1}] ${h.citation || h.title}\n${h.text}`).join('\n\n');
    return { text, hits: found };
  };
  $('#send').hidden = true; $('#stop').hidden = false;
  let looked = [];
  try {
    body.innerHTML = '<span class="waiting">Fadi is thinking…</span>';
    const res = await gemini.agentAnswer(msgs, {
      searchFn, search: recent, maxTokens: multi ? 4096 : 2048,
      functions: IS_LIGHT_DEVICE && !state.kb ? [] : KB_FUNCTIONS,
      runTool: async (name, args, offset) => {
        if (!state.kb) await kbWithin(8000);
        return state.kb ? runKbTool(state.kb.db, name, args, base + offset + 1) : { text: 'Database not available right now.', hits: [] };
      },
      onRetry: () => { body.innerHTML = '<span class="waiting">Google is busy right now, retrying…</span>'; },
      onSearch: (q, tool) => {
        const what = { get_food_nutrients: 'Looking up nutrition', get_exercise: 'Looking up the exercise', get_olympic_results: 'Looking up Olympic results' }[tool] || 'Searching our database';
        body.innerHTML = `<span class="waiting">${what}: “${escapeHtml(q)}”…</span>`;
      },
    });
    out = res.text;
    looked = res.hits;
  } catch (e) {
    console.warn('Gemini failed', e);
    return null;
  }
  if (!out) return null;
  out = cleanAnswer(out);
  const web = gemini.webSources.map((w) => ({ title: w.title, citation: `Web: ${w.title}`, url: w.uri }));
  body.innerHTML = renderMarkdown(out) + sourcesHtml([...hits.slice(0, 8), ...looked, ...web]);
  state.history.push({ role: 'user', content: text }, { role: 'assistant', content: out });
  window.__fadiStats = [...(window.__fadiStats || []), { engine: 'gemini', model: gemini.lastModel,
    total_ms: Math.round(performance.now() - t0), db_searches: looked.length, multi, assess }];
  return out;
}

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
    // Our model needs the evidence; FadiGemini never waits for it (it can answer and search on its own).
    if (state.choice === 'gemini') { if (!IS_LIGHT_DEVICE) ensureKb(); } else await ensureKb();
    const inConversation = state.history.length > 0;
    let hits = [];
    const subs = [];
    const firstGate = domainGate(persona, text, null, 0.62, inConversation);
    const smallTalk = firstGate.s === 0 && text.split(/\s+/).length <= 4 && !isSymptomMessage(persona, text);
    if (state.retriever && !smallTalk) {
      const prevUser = [...state.history].reverse().find((m) => m.role === 'user');
      // A message with its own sports topic is searched alone; a bare follow-up ("it's sharp, 2 weeks")
      // is searched together with the previous question.
      const q = prevUser && firstGate.s === 0 ? `${prevUser.content}\n${text}` : text;
      if (isMultiQuestion(text)) {
        // one search per question, so every question gets its own evidence
        const seen = new Set();
        for (const sub of splitQuestions(text).slice(0, 8)) {
          const subHits = await state.retriever.search(sub, USE_GPU || LOCAL_SERVER || state.choice === 'gemini' ? 3 : 2, 1, isSymptomMessage(persona, sub) ? ['exercise'] : []);
          subs.push({ q: sub, hits: subHits });
          for (const h of subHits) if (!seen.has(h.id)) { seen.add(h.id); hits.push(h); }
        }
      } else {
        hits = await state.retriever.search(q, USE_GPU || LOCAL_SERVER || state.choice === 'gemini' ? 6 : 3, 2, isSymptomMessage(persona, q) ? ['exercise'] : []);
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

    if (state.choice === 'gemini') {
      const done = await answerWithGemini(text, hits, subs, body);
      if (done) { out = done; return; }
      // Gemini unavailable (busy / free quota / offline): use our model only if it is already loaded here,
      // otherwise don't start a surprise 1.9 GB download - tell the user instead.
      if (!state.llm) {
        body.innerHTML = renderMarkdown('FadiGemini is busy right now (the free limit is reached for the moment). Please try again in a minute, or tap **Fadi** at the top to use our model on this device.');
        return;
      }
      body.innerHTML = '<span class="waiting">FadiGemini is busy right now, so Fadi (our model) will answer instead…</span>';
    }
    if (!state.llm) {
      if (!modelReady) startOurModel();
      if (!body.textContent.includes('FadiGemini is busy')) {
        body.innerHTML = '<span class="waiting">Fadi is still getting ready. Your message will be answered automatically in a moment…</span>';
      }
      await modelReady;
    }
    if (state.warmUp) await state.warmUp;

    const multi = subs.length >= 2;
    const fullEngine = USE_GPU || LOCAL_SERVER;
    $('#send').hidden = true; $('#stop').hidden = false;
    const t0 = performance.now();
    let tFirst = null;

    // Ask the model one question and stream it into the bubble after `prefix` (earlier answers of a multi-question message).
    const answerOne = async (question, qHits, history, prefix = '') => {
      const assess = needsAssessment(persona, question, history, {});
      // Assessment turns use no evidence block (as in training; sources are still listed) - also the main CPU saving.
      const ctxHits = assess ? [] : qHits;
      const ctxChars = fullEngine ? 5000 : 1800;
      const maxTokens = assess ? 350 : multi ? (fullEngine ? 700 : 500) : 900;
      let part = '';
      const showReading = (f) => {
        if (!part) body.innerHTML = renderMarkdown(prefix) + `<span class="waiting">Fadi is reading the evidence… ${Math.round(f * 100)}%</span>`;
      };
      const run = async (hist, ctx) => {
        part = '';
        const msgs = buildMessages(persona, question, ctx, hist, {}, ctxChars, assess);
        for await (const delta of state.llm.chat(msgs, { maxTokens, onProgress: showReading })) {
          if (tFirst === null) tFirst = performance.now();
          part += delta;
          body.innerHTML = renderMarkdown(cleanAnswer(prefix + part)) + '<span class="typing"></span>';
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }
      };
      await run(history, ctxHits);
      // Our domain check says this is in scope, but the model refused (small models get thrown off by
      // earlier turns or by a passage): answer again without them.
      if (isModelRefusal(part) && (gate.s > 0 || multi)) await run([], []);
      return { part, assess };
    };

    let assessUsed = false;
    if (multi) {
      // Several questions: one focused model call per question (small models answer one question far better
      // than six at once), shown in order under headings.
      out = '';
      for (const [i, sq] of subs.entries()) {
        const head = `**${i + 1}. ${sq.q.replace(/\s+/g, ' ').trim()}**\n\n`;
        const { part, assess } = await answerOne(sq.q, sq.hits, [], out + head);
        assessUsed ||= assess;
        out += head + cleanAnswer(part) + (asksRecentResult(sq.q) ? `\n\n*${RECENT_RESULT_NOTE}*` : '') + '\n\n';
      }
    } else {
      const { part, assess } = await answerOne(text, hits, state.history.slice(-6));
      assessUsed = assess;
      out = part + (asksRecentResult(text) ? `\n\n*${RECENT_RESULT_NOTE}*` : '');
    }
    window.__fadiStats = [...(window.__fadiStats || []), { ttft_ms: tFirst ? Math.round(tFirst - t0) : null,
      total_ms: Math.round(performance.now() - t0), engine: state.llm.engine || 'gpu/local', timings: state.llm.stats || null,
      multi, questions: subs.length || 1, assess: assessUsed }];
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
