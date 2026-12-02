// Native gzip decompression (all modern browsers and Node 18+).
// Decompress only if the bytes are still gzip (magic 1f 8b): a server may already have decoded them.
export async function gunzip(bytes) {
  if (!(bytes[0] === 0x1f && bytes[1] === 0x8b)) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
