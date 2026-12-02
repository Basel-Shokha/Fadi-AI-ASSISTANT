import { WebWorkerMLCEngineHandler } from '@mlc-ai/web-llm';
import { MODEL } from './model-config.js';
import { mapModelUrl, joinedResponse } from './weights-fetch.js';

// WebLLM (IndexedDB cache backend) downloads every model file with fetch(). Route requests for our virtual
// model URL to the real GitHub location, re-joining files that had to be split to fit GitHub's 100 MB limit.
const realFetch = self.fetch.bind(self);
let splitMap = null;

async function getSplitMap() {
  if (!splitMap) {
    const r = await realFetch(MODEL.baseUrl + 'split.json', { cache: 'no-cache' });
    splitMap = r.ok ? await r.json() : {};
  }
  return splitMap;
}

self.fetch = async (input, init) => {
  const url = typeof input === 'string' ? input : input.url;
  const mapped = mapModelUrl(url, MODEL);
  if (!mapped) return realFetch(input, init);
  const split = (await getSplitMap())[mapped.file];
  if (split) return joinedResponse(split, MODEL.baseUrl, realFetch, init);
  return realFetch(MODEL.baseUrl + mapped.file, init);
};

const handler = new WebWorkerMLCEngineHandler();
self.onmessage = (msg) => handler.onmessage(msg);
