// Pure helpers for serving split model files (unit-tested in test/core.test.js).

/** Map a WebLLM request for our virtual model URL to the file name, or null if it is not ours. */
export function mapModelUrl(url, model) {
  const prefix = model.virtualUrl.replace(/\/+$/, '') + '/';
  if (!url.startsWith(prefix)) return null;
  const rest = url.slice(prefix.length).replace(/^resolve\/[^/]+\//, '').split(/[?#]/)[0];
  return { file: rest };
}

/** Build one streaming Response that concatenates the parts of a split file, in order. */
export function joinedResponse(split, baseUrl, fetchFn, init = {}) {
  const parts = split.parts.map((p) => p.file);
  let i = 0;
  let reader = null;
  const stream = new ReadableStream({
    async pull(controller) {
      for (;;) {
        if (!reader) {
          if (i >= parts.length) { controller.close(); return; }
          const r = await fetchFn(baseUrl + parts[i++], { signal: init.signal });
          if (!r.ok) { controller.error(new Error(`HTTP ${r.status} for ${parts[i - 1]}`)); return; }
          reader = r.body.getReader();
        }
        const { done, value } = await reader.read();
        if (done) { reader = null; continue; }
        controller.enqueue(value);
        return;
      }
    },
    cancel() { reader?.cancel(); },
  });
  return new Response(stream, { status: 200, headers: { 'Content-Length': String(split.bytes), 'Content-Type': 'application/octet-stream' } });
}
