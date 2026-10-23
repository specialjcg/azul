// Runs the network in the browser: azul-wasm searches the positions the
// server sends, with the weights the server itself plays with.
import init, { Ai } from "./pkg/azul_wasm.js";

const ai = (async () => {
  await init();
  const weights = await download("/api/model");
  return new Ai(new Uint8Array(await weights.arrayBuffer()));
})();

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
}

self.onmessage = async ({ data: request }) => {
  try {
    const position = await fetch(`/api/games/${request.game}/position`);
    // The server keeps games in memory only, so a restart forgets them.
    if (position.status === 404) throw new Error("partie introuvable, le serveur a redémarré. Lance une nouvelle partie.");
    if (!position.ok) throw new Error(`position: ${position.status}`);
    const seed = BigInt(crypto.getRandomValues(new Uint32Array(1))[0]);
    const analysis = (await ai).analyse(await position.text(), request.simulations, seed);
    self.postMessage({ request, analysis: JSON.parse(analysis) });
  } catch (error) {
    self.postMessage({ request, error: `IA du navigateur : ${error.message ?? error}` });
  }
};
