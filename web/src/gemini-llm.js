// Gemini engine: Google's Gemini API answers as Fadi, grounded in the passages our knowledge base retrieves
// for each question (sent in the system prompt with [n] citations). Streams the answer as it is written.
//
// The API key is restricted (Google Cloud console) to requests from the site's own address. A GitHub
// Actions secret GEMINI_API_KEY (exposed to the build as VITE_GEMINI_KEY) takes precedence over the default.
import { GEMINI_DEFAULT_KEY } from './gemini-key.js';

// tried in order when one is busy / rate-limited (free tier: a few requests per minute per model)
export const GEMINI_MODELS = ['gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-flash-lite-latest', 'gemini-3.1-flash-lite'];
const API = 'https://generativelanguage.googleapis.com/v1beta/models';

export function geminiKey() {
  return (import.meta.env && import.meta.env.VITE_GEMINI_KEY) || GEMINI_DEFAULT_KEY;
}

/** OpenAI-style messages -> Gemini request body (system prompt becomes systemInstruction, assistant -> model). */
export function toGeminiRequest(messages, { maxTokens = 2048, temperature = 0.4, search = false } = {}) {
  const system = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n\n');
  const contents = messages.filter((m) => m.role !== 'system').map((m) => ({
    role: m.role === 'assistant' ? 'model' : 'user',
    parts: [{ text: m.content }],
  }));
  const body = { contents, generationConfig: { temperature, maxOutputTokens: maxTokens } };
  if (system) body.systemInstruction = { parts: [{ text: system }] };
  if (search) body.tools = [{ google_search: {} }];
  return body;
}

/** Parse Gemini's SSE stream (alt=sse) into text deltas; also collects web sources when Search grounding is used. */
export async function* parseGeminiSSE(body, onSources) {
  const reader = body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line.startsWith('data:')) continue;
      let j;
      try { j = JSON.parse(line.slice(5)); } catch { continue; }
      const cand = j.candidates?.[0];
      const chunks = cand?.groundingMetadata?.groundingChunks;
      if (chunks && onSources) onSources(chunks.map((c) => c.web).filter(Boolean));
      for (const p of cand?.content?.parts || []) if (p.text && !p.thought) yield p.text;
    }
  }
}

export class GeminiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export class GeminiLLM {
  constructor() { this.ctrl = null; this.engine = 'gemini'; this.lastModel = null; this.webSources = []; }

  async *chat(messages, opts = {}) {
    let lastErr = null;
    for (const model of GEMINI_MODELS) {
      this.ctrl = new AbortController();
      this.webSources = [];
      let r;
      try {
        r = await fetch(`${API}/${model}:streamGenerateContent?alt=sse`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'x-goog-api-key': geminiKey() },
          body: JSON.stringify(toGeminiRequest(messages, { maxTokens: opts.maxTokens ?? 2048, search: !!opts.search })),
          signal: this.ctrl.signal,
        });
      } catch (e) {
        if (e.name === 'AbortError') return;
        lastErr = e;
        continue;
      }
      if (!r.ok) {
        const msg = await r.text().catch(() => '');
        lastErr = new GeminiError(r.status, msg.slice(0, 300));
        // busy / rate-limited / unavailable model -> try the next model; bad key etc. -> stop
        if ([429, 500, 503, 404].includes(r.status)) continue;
        if (r.status === 400 && opts.search) { opts = { ...opts, search: false }; continue; }
        throw lastErr;
      }
      this.lastModel = model;
      let any = false;
      for await (const d of parseGeminiSSE(r.body, (s) => { this.webSources = s; })) { any = true; yield d; }
      if (any) return;
      lastErr = new GeminiError(204, 'empty answer');
    }
    throw lastErr || new GeminiError(0, 'Gemini unavailable');
  }

  /**
   * Agentic answer: Gemini may call `search_knowledge_base` (executed in the browser against our SQLite + vector
   * index) up to `maxRounds` times, reading the results before it writes the final answer.
   * searchFn(query) -> Promise<{text: string, hits: object[]}>; onSearch(query) is called for UI status.
   * Returns { text, hits } (all passages Gemini looked at). Throws GeminiError when every model fails.
   */
  async agentAnswer(messages, { searchFn, runTool, functions = [], onSearch, onRetry, maxRounds = 2, maxTokens = 2048, search = false, passes = 3 } = {}) {
    const base = toGeminiRequest(messages, { maxTokens, search: false });
    const tools = [{ functionDeclarations: [{
      name: 'search_knowledge_base',
      description: "Search Fadi's sports-science knowledge base (31k open-access papers, anatomy textbook, exercise database, USDA foods, sports rules, Olympic and football statistics). Use it whenever the CONTEXT passages do not fully cover the question. Returns numbered passages with citations.",
      parameters: { type: 'object', properties: { query: { type: 'string', description: 'Specific search query in English' } }, required: ['query'] },
    }, ...functions] }];
    // Recent-results questions use Google Search instead of our database tool (one tool type per request).
    let activeTools = search ? [{ google_search: {} }] : tools;
    this.usedWebSearch = search;
    let lastErr = null;
    // The free tier is often "busy" (503) or briefly rate-limited (429): cycle through the models a few times with
    // growing pauses (~45 s worst case) before giving up.
    const attempts = [];
    for (let pass = 0; pass < passes; pass++) for (const m of GEMINI_MODELS) attempts.push([pass, m]);
    for (const [ai, [pass, model]] of attempts.entries()) {
      if (ai > 0) {
        onRetry?.(ai);
        await new Promise((res) => setTimeout(res, pass === 0 ? 1500 : 3000 * pass));
      }
      const contents = base.contents.map((c) => ({ ...c, parts: [...c.parts] }));
      const seen = [];
      try {
        for (let round = 0; round <= maxRounds; round++) {
          this.ctrl = new AbortController();
          const body = { ...base, contents, tools: round < maxRounds ? activeTools : undefined };
          const r = await fetch(`${API}/${model}:generateContent`, {
            method: 'POST', signal: this.ctrl.signal,
            headers: { 'Content-Type': 'application/json', 'x-goog-api-key': geminiKey() },
            body: JSON.stringify(body),
          });
          if (!r.ok) throw new GeminiError(r.status, (await r.text().catch(() => '')).slice(0, 300));
          const j = await r.json();
          const cand = j.candidates?.[0];
          const parts = cand?.content?.parts || [];
          const calls = parts.filter((p) => p.functionCall);
          const chunks = cand?.groundingMetadata?.groundingChunks;
          if (chunks) this.webSources = chunks.map((c) => c.web).filter(Boolean);
          if (!calls.length) {
            const text = parts.filter((p) => p.text && !p.thought).map((p) => p.text).join('');
            if (!text) throw new GeminiError(204, 'empty answer');
            this.lastModel = model;
            return { text, hits: seen };
          }
          contents.push({ role: 'model', parts });
          const responses = [];
          for (const c of calls) {
            const args = c.functionCall.args || {};
            const q = String(args.query || args.food || args.exercise || args.event || '').slice(0, 300);
            onSearch?.(q, c.functionCall.name);
            const res = c.functionCall.name === 'search_knowledge_base' || !runTool
              ? await searchFn(q, seen.length)
              : await runTool(c.functionCall.name, args, seen.length);
            seen.push(...res.hits);
            responses.push({ functionResponse: { name: c.functionCall.name, id: c.functionCall.id, response: { result: res.text || 'No results.' } } });
          }
          contents.push({ role: 'user', parts: responses });
        }
      } catch (e) {
        if (e.name === 'AbortError') throw e;
        lastErr = e;
        // Google Search has its own small free quota: if it fails, continue with our knowledge base only.
        if (activeTools !== tools) { activeTools = tools; this.usedWebSearch = false; }
        if (e instanceof GeminiError && ![429, 500, 503, 404, 204, 400].includes(e.status)) throw e;
      }
    }
    throw lastErr || new GeminiError(0, 'Gemini unavailable');
  }

  interrupt() { this.ctrl?.abort(); }
}
