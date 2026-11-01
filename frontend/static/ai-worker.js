// Runs the network in the browser: azul-wasm searches the positions the
// server sends, with the weights the server itself plays with, one network
// for two players and another for three or four.
import init, { Ai } from "./pkg/azul_wasm.js";

const ready = init();
const networks = new Map();

function network(players) {
  const url = players === 2 ? "/api/model" : "/api/model/table";
  if (!networks.has(url)) {
    networks.set(url, (async () => {
      await ready;
      const weights = await download(url);
      return new Ai(new Uint8Array(await weights.arrayBuffer()));
    })());
  }
  return networks.get(url);
}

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
    const text = await position.text();
    const ai = await network(JSON.parse(text).player_count);
    const seed = BigInt(crypto.getRandomValues(new Uint32Array(1))[0]);
    const analysis = ai.analyse(text, request.simulations, seed);
    self.postMessage({ request, analysis: JSON.parse(analysis) });
  } catch (error) {
    self.postMessage({ request, error: `IA du navigateur : ${error.message ?? error}` });
  }
};
