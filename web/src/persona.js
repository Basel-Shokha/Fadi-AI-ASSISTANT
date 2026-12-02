// Persona, domain lockout and prompt assembly. Mirrors fadi_core/persona.py exactly.

function termHits(text, terms) {
  const t = ' ' + text.toLowerCase().replace(/[^a-z0-9+\-\s]/g, ' ').replace(/\s+/g, ' ') + ' ';
  let hits = 0;
  for (const term of terms) {
    if (t.includes(` ${term} `) || (!term.endsWith('s') && t.includes(` ${term}s `))) hits++;
  }
  return hits;
}

export function domainGate(persona, text, topSimilarity = null, simThreshold = 0.62, inConversation = false) {
  const s = termHits(text, persona.sports_terms);
  const o = termHits(text, persona.offtopic_terms);
  if (o && !s) return { allowed: false, s, o, reason: 'off-topic vocabulary' };
  if (s) return { allowed: true, s, o, reason: 'sports vocabulary' };
  if (inConversation && !o) return { allowed: true, s, o, reason: 'follow-up in sports conversation' };
  if (text.trim().split(/\s+/).length <= 4) return { allowed: true, s, o, reason: 'short conversational turn' };
  if (topSimilarity !== null && topSimilarity >= simThreshold)
    return { allowed: true, s, o, reason: `semantic match ${topSimilarity.toFixed(2)}` };
  return { allowed: false, s, o, reason: 'no sports signal' };
}

export function isSymptomMessage(persona, text) {
  const firstPerson = /\b(i|i'm|im|i've|ive|my|me|mine)\b/.test(text.toLowerCase());
  return firstPerson && termHits(text, persona.symptom_terms) > 0;
}

// First message describing a symptom (no history, no injury notes): force "ask diagnostic questions first".
export function needsAssessment(persona, text, history = [], checkIn = {}) {
  // Ask diagnostic questions for the first symptom of the conversation (small talk before it doesn't count).
  if (history.some((m) => m.role === 'user' && isSymptomMessage(persona, m.content))) return false;
  if (checkIn.injury) return false;
  return isSymptomMessage(persona, text);
}

export function renderCheckIn(c = {}) {
  const p = [];
  const has = (v) => v !== undefined && v !== null && v !== '';
  if (has(c.soreness)) p.push(`muscle soreness ${c.soreness}/10`);
  if (has(c.fatigue)) p.push(`fatigue ${c.fatigue}/10`);
  if (has(c.sleepHours)) p.push(`sleep ${c.sleepHours} h/night`);
  if (has(c.sleepQuality)) p.push(`sleep quality ${c.sleepQuality}/10`);
  if (has(c.split)) p.push(`training split: ${c.split}`);
  if (has(c.goal)) p.push(`goal: ${c.goal}`);
  if (has(c.injury)) p.push(`injury notes: ${c.injury}`);
  return p.join('; ');
}

export function formatContext(hits, maxChars = 6000) {
  const out = [];
  let used = 0;
  hits.forEach((h, i) => {
    const block = `[${i + 1}] ${h.citation || h.title || h.source}\n${h.text.trim()}\n`;
    if (used + block.length > maxChars) return;
    out.push(block);
    used += block.length;
  });
  return out.join('\n');
}

export function buildMessages(persona, userMsg, hits, history = [], checkIn = {}, maxContextChars = 6000, assessment = null) {
  let sys = persona.system_prompt;
  const ci = renderCheckIn(checkIn);
  if (ci) sys += '\n\nATHLETE CHECK-IN (current state, adapt every recommendation to it): ' + ci;
  const ctx = formatContext(hits, maxContextChars);
  if (ctx) sys += '\n\nCONTEXT (retrieved evidence, cite as [n]):\n' + ctx;
  if (assessment === null) assessment = needsAssessment(persona, userMsg, history, checkIn);
  if (assessment) sys += '\n\n' + persona.assessment_instruction;
  const content = assessment ? `${userMsg}\n\n${persona.assessment_reminder}` : userMsg;
  return [{ role: 'system', content: sys }, ...history, { role: 'user', content }];
}
