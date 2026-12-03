// Decide how many model layers to put on the graphics chip (the rest runs on all CPU threads).
// Pure logic is separated from the browser probe so it can be unit-tested with fake adapters.

/** @param {null|{isFallback?:boolean, f16?:boolean, vendor?:string, architecture?:string}} a */
export function chooseGpuLayers(a, nLayers, { overrideLayers = null, failedBefore = false } = {}) {
  if (overrideLayers !== null && !Number.isNaN(overrideLayers)) return Math.max(0, Math.min(nLayers, overrideLayers));
  if (!a || a.isFallback || !a.f16 || failedBefore) return 0;          // no usable GPU -> CPU only
  const v = `${a.vendor || ''} ${a.architecture || ''}`.toLowerCase();
  // Intel = integrated graphics sharing system/display memory: the full-GPU path made the owner's PC glitch,
  // so Intel stays CPU-only unless ?gpu_layers=N is given (switch the default only after a confirmed test).
  if (/intel/.test(v)) return 0;
  if (/nvidia|amd|ati|apple/.test(v)) return nLayers;                 // discrete / high-bandwidth: full offload
  return 0;                                                            // unknown vendor: play safe
}

export async function probeGpu() {
  try {
    if (!('gpu' in navigator)) return null;
    const ad = await navigator.gpu.requestAdapter();
    if (!ad) return null;
    const info = ad.info || {};
    return { isFallback: !!(info.isFallbackAdapter || ad.isFallbackAdapter), f16: ad.features.has('shader-f16'),
      vendor: info.vendor || '', architecture: info.architecture || '' };
  } catch { return null; }
}
