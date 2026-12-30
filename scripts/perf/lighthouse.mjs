// Lighthouse (desktop preset) over the six key pages of a running Tastegraph stack.
//
// Sessions are real: the script creates two through the API (a fresh one for the swipe stage,
// and one that completed the 10 swipes / 12 pairs / grid journey for recommendations, profile
// and Lab), then writes their resume tokens into the page's localStorage the same way the web
// client does (lib/session-store.ts), with Lighthouse's storage reset disabled. The HTTP cache
// is cleared through CDP before every run, so each run is a cold load.
//
// Lighthouse is not a project dependency: install it in a scratch directory and point
// LH_NODE_MODULES at that directory's node_modules (see docs/perf.md):
//   npm i --prefix <scratch> lighthouse@12
//   LH_NODE_MODULES=<scratch>/node_modules WEB=http://localhost:53620 API=http://localhost:58620 \
//     node scripts/perf/lighthouse.mjs --out <dir> [--runs 3]
//
// Output: <dir>/<page>-<run>.report.json (full LHR) and <dir>/summary.json (median per page).
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : dflt;
};
const OUT = opt("out", "lighthouse-out");
const RUNS = Number(opt("runs", "3"));
const ONLY = opt("only", "");
const WEB = process.env.WEB || "http://localhost:3000";
const API = process.env.API || "http://localhost:8000";
const MODS = process.env.LH_NODE_MODULES;
if (!MODS) throw new Error("set LH_NODE_MODULES to a node_modules dir holding lighthouse@12");

const load = (rel) => import(pathToFileURL(path.join(MODS, rel)).href);
const { default: lighthouse } = await load("lighthouse/core/index.js");
const { default: desktopConfig } = await load("lighthouse/core/config/desktop-config.js");
const chromeLauncher = await load("chrome-launcher/dist/index.js");
const { default: puppeteer } = await load("puppeteer-core/lib/esm/puppeteer/puppeteer-core.js");

async function api(method, url, token, body, idem) {
  const headers = { "Content-Type": "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (idem) headers["Idempotency-Key"] = idem;
  const res = await fetch(`${API}${url}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${method} ${url}: ${res.status} ${await res.text()}`);
  return res.json();
}

async function newSession() {
  const created = await api("POST", "/v1/sessions", null, {});
  return { id: created.session.id, token: created.resume_token };
}

let n = 0;
async function completeJourney(s) {
  const base = `/v1/sessions/${s.id}`;
  let sel = await api("GET", `${base}/next?mode=swipe&k=3`, s.token);
  for (let i = 0; i < 10; i += 1) {
    const ev = { kind: "swipe", item_id: sel.items[0].item.id, verdict: i % 2 ? "dislike" : "like" };
    const r = await api("POST", `${base}/events?next_mode=swipe&next_k=3`, s.token,
      { event: ev, selection_id: sel.selection_id }, `lh-${(n += 1)}`);
    sel = r.next;
  }
  sel = await api("GET", `${base}/next?mode=pair&k=1`, s.token);
  for (let i = 0; i < 12; i += 1) {
    const ev = { kind: "pair", left_id: sel.items[0].item.id, right_id: sel.items[1].item.id,
      outcome: i % 3 ? "left" : "right" };
    const r = await api("POST", `${base}/events?next_mode=pair&next_k=1`, s.token,
      { event: ev, selection_id: sel.selection_id }, `lh-${(n += 1)}`);
    sel = r.next;
  }
  sel = await api("GET", `${base}/next?mode=grid&k=9`, s.token);
  const shown = sel.items.map((x) => x.item.id);
  await api("POST", `${base}/events`, s.token,
    { event: { kind: "grid", shown_ids: shown, picked_ids: [shown[0], shown[4]] },
      selection_id: sel.selection_id }, `lh-${(n += 1)}`);
}

const fresh = await newSession();
const done = await newSession();
await completeJourney(done);

const pages = [
  { name: "landing", url: `${WEB}/`, session: null },
  { name: "swipe", url: `${WEB}/s/${fresh.id}/browse`, session: fresh },
  { name: "recommendations", url: `${WEB}/s/${done.id}/recommendations`, session: done },
  { name: "profile", url: `${WEB}/s/${done.id}/profile`, session: done },
  { name: "lab", url: `${WEB}/s/${done.id}/lab`, session: done },
  { name: "evaluation", url: `${WEB}/evaluation`, session: null },
].filter((p) => !ONLY || ONLY.split(",").includes(p.name));

fs.mkdirSync(OUT, { recursive: true });
const chrome = await chromeLauncher.launch({
  chromeFlags: ["--headless=new", "--no-first-run", "--disable-extensions"],
});
const browser = await puppeteer.connect({ browserURL: `http://127.0.0.1:${chrome.port}` });
const summary = { web: WEB, api: API, runs: RUNS, lighthouse: null, pages: {} };
try {
  const page = (await browser.pages())[0] ?? (await browser.newPage());
  // Write every session's token on the web origin, as the client's saveSession() does.
  await page.goto(`${WEB}/robots.txt`).catch(() => undefined);
  const stored = [fresh, done].map((s, i) => ({ id: s.id, token: s.token, updatedAt: Date.now() - i }));
  await page.evaluate((v) => window.localStorage.setItem("tastegraph.sessions.v1", v),
    JSON.stringify(stored));
  const cdp = await page.createCDPSession();
  for (const p of pages) {
    const results = [];
    for (let r = 0; r < RUNS; r += 1) {
      // Cold HTTP cache for every run (Lighthouse's own reset is off to keep localStorage).
      await cdp.send("Network.clearBrowserCache");
      const out = await lighthouse(
        p.url,
        { port: chrome.port, output: "json", logLevel: "error", disableStorageReset: true },
        desktopConfig,
      );
      const lhr = out.lhr;
      summary.lighthouse = lhr.lighthouseVersion;
      fs.writeFileSync(path.join(OUT, `${p.name}-${r + 1}.report.json`), out.report);
      const cat = (k) => (lhr.categories[k]?.score ?? NaN) * 100;
      const audit = (k) => lhr.audits[k]?.numericValue ?? null;
      results.push({
        performance: cat("performance"),
        accessibility: cat("accessibility"),
        best_practices: cat("best-practices"),
        seo: cat("seo"),
        fcp_ms: audit("first-contentful-paint"),
        lcp_ms: audit("largest-contentful-paint"),
        tbt_ms: audit("total-blocking-time"),
        cls: audit("cumulative-layout-shift"),
        si_ms: audit("speed-index"),
        bytes: audit("total-byte-weight"),
        final_url: lhr.finalDisplayedUrl,
        runtime_error: lhr.runtimeError?.message ?? null,
      });
      console.log(p.name, r + 1, JSON.stringify(results.at(-1)));
    }
    const med = (k) => {
      const xs = results.map((x) => x[k]).filter((x) => typeof x === "number").sort((a, b) => a - b);
      return xs.length ? xs[Math.floor((xs.length - 1) / 2)] : null;
    };
    summary.pages[p.name] = {
      url: p.url.replace(WEB, ""),
      median: Object.fromEntries(
        ["performance", "accessibility", "best_practices", "seo", "fcp_ms", "lcp_ms", "tbt_ms", "cls",
          "si_ms", "bytes"].map((k) => [k, med(k)]),
      ),
      runs: results,
    };
  }
} finally {
  await browser.disconnect();
  await chrome.kill();
}
fs.writeFileSync(path.join(OUT, "summary.json"), JSON.stringify(summary, null, 1));
console.log(JSON.stringify(Object.fromEntries(Object.entries(summary.pages).map(([k, v]) => [k, v.median]))));
