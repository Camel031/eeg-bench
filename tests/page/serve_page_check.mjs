// Page check for eegbench serve over the Chrome DevTools protocol (Node 22 or later, for its WebSocket).
//
// Run from the repository root:
//   node tests/page/serve_page_check.mjs [--python PATH] [--chrome PATH] [--out DIR]
//
// It saves four small records (tests/page/make_page_records.py), starts eegbench serve on them
// and drives headless Chrome through the service page: the one-time link, every view, the
// protocol view's Controls card (a control arm, a diagnostic, and a control it has no view for), the
// run view of a regression and an identification run (two records changed in the page), start
// times in a UTC+05:30 zone, light, dark and phone width, what the page shows for an unreachable
// service, a signed-out browser, an empty results directory and a service error (those by
// answering /api/records from the protocol instead of the service), a one-time link opened from
// another site's page, and that the session credential stays out of cookies, so a server on
// another port never receives it. It then opens a written dashboard of the same records, which
// must still work without the service.
// Last, on the same browser session, it drives the configure page (the catalog, a component swap,
// a tooltip by keyboard, a sweep axis, a check, a refusal, the only-changed toggle) and the queue
// page (a tiny run to done, its progress, its record, a cancelled run, the log panel, where a poll
// leaves focus, what a poll that keeps failing says, using a reloaded page's job as a start point,
// where the actions sit at 1280 px and at phone width, and what the page does with a service that
// takes a request and never answers it). Those come last because the runs
// they submit add records to the results directory, which the checks above count exactly.
// Last of all it drives server mode, which this machine cannot run: a Unix socket whose peer the
// kernel names needs Linux, so GET /api/session, the queue listing and a start-now are answered
// from the protocol with what such a service would answer, and everything else goes on to the
// real service. Those checks read the header, what the page sends, whose job offers Cancel and
// Start now for an ordinary account and for an administrator, and where the point limit on the
// configure page comes from.
// Each check prints PASS or FAIL. The exit code is 0 when every check passes, 1 when one fails,
// and 2 when the check itself could not run (Chrome or Python missing, a DevTools error, a step
// that never finishes, the 10-minute deadline); the checks finished so far are printed either way.
// DIR must be new, empty, or left by an earlier run of this check. The four records, board.html
// and the screenshots in DIR/shots are kept; what an earlier run submitted (its records, its job
// directories and its run logs) is removed first, and Chrome's profile is removed at the end.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

function option(name, fallback) {
  const at = process.argv.indexOf(name);
  return at >= 0 && at + 1 < process.argv.length ? process.argv[at + 1] : fallback;
}

const VENV_PYTHON = [".venv/Scripts/python.exe", ".venv/bin/python"].find((path) => existsSync(path));
const PYTHON = option("--python", VENV_PYTHON || "python");
const CHROME = option("--chrome", process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe");
const OUT = resolve(option("--out", "") || mkdtempSync(join(tmpdir(), "eegbench-page-")));
const RECORD_DIR = join(OUT, "records");
const PROFILE = join(OUT, "chrome-profile");
const SHOTS = join(OUT, "shots");
const EXPECTED_RECORDS = 4;
const RECORD_NAMES = ["1_record.json", "2_record.json", "3_record.json", "4_record.json"];
const OWN_ENTRIES = new Set(["records", "chrome-profile", "shots", "board.html"]);
const STEP_MS = 60_000;

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: Boolean(ok), detail });
}
function printResults() {
  for (const result of results) {
    const detail = JSON.stringify(result.detail) ?? "";
    console.log(`${result.ok ? "PASS" : "FAIL"} ${result.name} ${detail.length > 400 ? `${detail.slice(0, 400)}...` : detail}`);
  }
  const taken = existsSync(SHOTS) ? readdirSync(SHOTS).filter((name) => name.endsWith(".png")) : [];
  if (taken.length) console.log(`screenshots in ${SHOTS}`);
}

const children = [];
let chrome = null;
function stopChildren() {
  for (const child of children) {
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}
process.on("exit", stopChildren);
const deadline = setTimeout(() => {
  console.log("ERROR the page check took longer than 10 minutes");
  printResults();
  stopChildren();
  try {
    rmSync(PROFILE, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  } catch (error) {
    console.log(`note: Chrome's profile ${PROFILE} could not be removed: ${error.message}`);
  }
  process.exit(2);
}, 600_000);

function python(args, timeout) {
  const result = spawnSync(PYTHON, args, { encoding: "utf-8", timeout });
  if (result.error) throw new Error(`${PYTHON} ${args.join(" ")} could not run: ${result.error.message}`);
  if (result.status !== 0) throw new Error(`${PYTHON} ${args.join(" ")} ended with ${result.status}: ${result.stderr}`);
  return result.stdout;
}

// What an earlier run of this check submitted through the page: its records, its job directories and its logs.
function isLeftover(name) {
  return name === "jobs" || name.endsWith(".log") || (name.endsWith(".json") && !RECORD_NAMES.includes(name));
}

// Refuse a directory that holds anything this check did not write, so it never mixes with other files.
function prepareOut() {
  if (existsSync(OUT)) {
    const foreign = readdirSync(OUT).filter((name) => !OWN_ENTRIES.has(name));
    if (foreign.length) throw new Error(`${OUT} holds ${foreign.join(", ")}; give a new or empty --out`);
  }
  const saved = existsSync(RECORD_DIR) ? readdirSync(RECORD_DIR) : [];
  const mine = saved.filter((name) => RECORD_NAMES.includes(name)).sort();
  const other = saved.filter((name) => !name.endsWith(".json") && name !== "eegbench-serve.log" && !isLeftover(name));
  if (other.length || (mine.length && JSON.stringify(mine) !== JSON.stringify(RECORD_NAMES))) {
    throw new Error(`${RECORD_DIR} holds ${saved.join(", ")}, not this check's records; give a new or empty --out`);
  }
  // an earlier run left what it submitted behind; the checks below count the records exactly, so it goes
  for (const name of saved.filter(isLeftover)) {
    rmSync(join(RECORD_DIR, name), { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
  if (mine.length !== RECORD_NAMES.length) python(["tests/page/make_page_records.py", RECORD_DIR], 300_000);
  mkdirSync(SHOTS, { recursive: true });
}

function startService() {
  const child = spawn(PYTHON, ["-m", "eegbench.cli", "serve", "--results-dir", RECORD_DIR, "--paired-n", "50"], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  children.push(child);
  let printed = "";
  return new Promise((done, fail) => {
    const timer = setTimeout(() => fail(new Error(`eegbench serve printed no link within 60 s:\n${printed}`)), 60_000);
    child.on("error", (error) => {
      clearTimeout(timer);
      fail(new Error(`eegbench serve could not start with ${PYTHON}: ${error.message}`));
    });
    child.stdout?.setEncoding("utf-8");
    child.stderr?.setEncoding("utf-8");
    child.stdout?.on("data", (chunk) => {
      printed += chunk;
      const match = /^open\s+(http:\/\/127\.0\.0\.1:\d+\/\?code=\S+)/m.exec(printed);
      if (match) {
        clearTimeout(timer);
        done(match[1]);
      }
    });
    child.stderr?.on("data", (chunk) => {
      printed += chunk;
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      fail(new Error(`eegbench serve ended with ${code}:\n${printed}`));
    });
  });
}

async function startChrome() {
  mkdirSync(PROFILE, { recursive: true });
  const portFile = join(PROFILE, "DevToolsActivePort");
  rmSync(portFile, { force: true });
  const child = spawn(CHROME, [
    "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${PROFILE}`, "--no-first-run",
    "--no-default-browser-check", "--disable-gpu", "--window-size=1280,900", "about:blank",
  ], { stdio: "ignore" });
  children.push(child);
  let failure = null;
  child.on("error", (error) => {
    failure = error;
  });
  for (let attempt = 0; attempt < 150; attempt++) {
    if (failure) throw new Error(`Chrome could not start from ${CHROME}: ${failure.message}; give its path with --chrome`);
    if (child.exitCode !== null) throw new Error(`Chrome ended with ${child.exitCode} before it opened a DevTools port`);
    if (existsSync(portFile)) {
      const port = Number(readFileSync(portFile, "utf-8").split("\n")[0]);
      if (port > 0) return { port, child };
    }
    await sleep(200);
  }
  throw new Error("Chrome opened no DevTools port within 30 s");
}

// Remove Chrome's profile once Chrome has exited; the profile is large and holds the session cookies.
async function removeProfile() {
  if (chrome && chrome.child.exitCode === null && chrome.child.signalCode === null) {
    await Promise.race([new Promise((done) => chrome.child.once("exit", done)), sleep(5000)]);
  }
  try {
    rmSync(PROFILE, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  } catch (error) {
    console.log(`note: Chrome's profile ${PROFILE} could not be removed: ${error.message}`);
  }
}

async function pageSocketUrl(port) {
  for (let attempt = 0; attempt < 75; attempt++) {
    try {
      const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(5000) })).json();
      const page = targets.find((target) => target.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch {
      // Chrome is still starting.
    }
    await sleep(200);
  }
  throw new Error("Chrome exposed no page target");
}

// A DevTools connection whose calls reject on an error reply and on a reply that never comes.
function connect(url) {
  const ws = new WebSocket(url);
  let nextId = 0;
  const pending = new Map();
  const listeners = [];
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.id !== undefined && pending.has(message.id)) {
      const settle = pending.get(message.id);
      pending.delete(message.id);
      settle(message);
      return;
    }
    for (const listener of listeners) listener(message);
  };
  const ready = new Promise((done, fail) => {
    const timer = setTimeout(() => fail(new Error(`the DevTools connection to ${url} did not open within ${STEP_MS / 1000} s`)), STEP_MS);
    timer.unref();
    ws.onopen = () => {
      clearTimeout(timer);
      done();
    };
    ws.onerror = () => fail(new Error(`the DevTools connection to ${url} failed`));
  });
  ws.onclose = () => {
    for (const settle of pending.values()) settle({ error: { message: "the DevTools connection closed" } });
    pending.clear();
  };
  return {
    ready,
    on: (listener) => listeners.push(listener),
    send(method, params = {}) {
      const id = ++nextId;
      return new Promise((done, fail) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          fail(new Error(`DevTools ${method} got no reply within ${STEP_MS / 1000} s`));
        }, STEP_MS);
        timer.unref();
        pending.set(id, (message) => {
          clearTimeout(timer);
          if (message.error) fail(new Error(`DevTools ${method} failed: ${message.error.message}`));
          else done(message);
        });
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
    close: () => ws.close(),
  };
}

const HELPERS = `
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const text = (node) => (node ? node.textContent.replace(/\\s+/g, " ").trim() : "");
  const button = (label) => $$("button").find((node) => text(node) === label);
  const settled = async (state) => { for (let i = 0; i < 150 && LOAD.state !== state; i++) await wait(100); return LOAD.state; };
  const fire = (node, kind) => node.dispatchEvent(new Event(kind, { bubbles: true }));
  const setField = (path, value) => { const node = $("[data-input='" + path + "']"); node.value = String(value); fire(node, "change"); return node.value; };
  const cell = (id, name) => text($("tr[data-job='" + id + "'] [data-cell='" + name + "']"));
  const configure = async () => {
    location.hash = "#configure";
    for (let i = 0; i < 150 && !$("#cfg-start"); i++) await wait(100);
    await wait(200);
    return Boolean($("#cfg-start"));
  };
`;

async function main() {
  prepareOut();
  const link = await startService();
  chrome = await startChrome();
  const page = connect(await pageSocketUrl(chrome.port));
  await page.ready;
  const errors = [];
  const loadWaiters = [];
  const dialogs = [];
  let interceptor = null;
  page.on((message) => {
    if (message.method === "Runtime.exceptionThrown") {
      const details = message.params.exceptionDetails;
      errors.push((details.exception && details.exception.description) || details.text);
    }
    if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") {
      errors.push(message.params.args.map((arg) => arg.value ?? arg.description).join(" "));
    }
    if (message.method === "Page.loadEventFired") {
      while (loadWaiters.length) loadWaiters.shift()();
    }
    if (message.method === "Fetch.requestPaused" && interceptor) interceptor(message.params);
    // a confirm the page asks for would block every later step, so it is answered as a person would
    if (message.method === "Page.javascriptDialogOpening") {
      dialogs.push(message.params.message);
      page.send("Page.handleJavaScriptDialog", { accept: true }).catch(() => {});
    }
  });
  await page.send("Page.enable");
  await page.send("Runtime.enable");
  await page.send("Emulation.setTimezoneOverride", { timezoneId: "Asia/Kolkata" });
  // a headless page is not the focused window, so focus() would move focus without firing a focus event
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });

  function nextLoad() {
    const loaded = new Promise((done, fail) => {
      const timer = setTimeout(() => fail(new Error(`no page load within ${STEP_MS / 1000} s`)), STEP_MS);
      timer.unref();
      loadWaiters.push(() => {
        clearTimeout(timer);
        done();
      });
    });
    loaded.catch(() => {});
    return loaded;
  }
  async function navigate(url) {
    const loaded = nextLoad();
    await page.send("Page.navigate", { url });
    await loaded;
    await sleep(300);
  }
  async function reload() {
    const loaded = nextLoad();
    await page.send("Page.reload", { ignoreCache: true });
    await loaded;
    await sleep(300);
  }
  async function evaluate(body) {
    const reply = await page.send("Runtime.evaluate", {
      expression: `(async () => { ${HELPERS} ${body} })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (reply.result.exceptionDetails) {
      const details = reply.result.exceptionDetails;
      throw new Error((details.exception && details.exception.description) || details.text);
    }
    return reply.result.result.value;
  }
  async function shot(name) {
    const reply = await page.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(SHOTS, name), Buffer.from(reply.result.data, "base64"));
  }
  // Every request the page makes to the API, paused before it is sent: what it asks for, and whether it carries
  // the session credential. The handler answers it or lets it through. This is how server mode is driven on a
  // machine that has no Unix socket to run one on.
  async function answerApi(handler) {
    const asked = [];
    interceptor = (params) => {
      const headers = params.request.headers || {};
      asked.push({
        url: new URL(params.request.url).pathname,
        method: params.request.method,
        credential: headers["X-EEGBench-Session"] ?? headers["x-eegbench-session"] ?? null,
        body: params.request.postData ?? null,
      });
      Promise.resolve(handler(params)).catch((error) => errors.push(`answering ${params.request.url} failed: ${error.message}`));
    };
    await page.send("Fetch.enable", { patterns: [{ urlPattern: "*/api/*" }] });
    return () => asked.slice();
  }
  // Let a paused request go on to the real service, with one header added: what the page no longer sends in
  // server mode is put back here, because the service answering is the local one and would refuse it without.
  function passThrough(params, extra) {
    const headers = { ...(params.request.headers || {}), ...extra };
    return page.send("Fetch.continueRequest", {
      requestId: params.requestId,
      headers: Object.keys(headers).map((name) => ({ name, value: String(headers[name]) })),
    });
  }
  async function answerRecords(answer) {
    let paused = 0;
    interceptor = (params) => {
      paused += 1;
      Promise.resolve(answer(params.requestId)).catch((error) => errors.push(`answering /api/records failed: ${error.message}`));
    };
    await page.send("Fetch.enable", { patterns: [{ urlPattern: "*/api/records*" }] });
    return () => paused;
  }
  // A service that accepts a request and then never answers it: every matching request is held, and nothing is
  // sent back. Disabling the domain afterwards lets the held requests through, which is the service recovering.
  async function holdRequests(urlPattern) {
    const held = [];
    interceptor = (params) => held.push(params.request.url);
    await page.send("Fetch.enable", { patterns: [{ urlPattern }] });
    return () => held.slice();
  }
  async function stopAnswering() {
    interceptor = null;
    await page.send("Fetch.disable");
  }
  function fulfil(requestId, status, body) {
    return page.send("Fetch.fulfillRequest", {
      requestId,
      responseCode: status,
      responseHeaders: [{ name: "Content-Type", value: "application/json; charset=utf-8" }],
      body: Buffer.from(JSON.stringify(body)).toString("base64"),
    });
  }

  await navigate(link);
  let value = await evaluate(`
    const state = await settled("ready");
    return { state, path: location.pathname, search: location.search, meta: text($("#meta")), line: text($(".count-line")), records: RECORDS.length, version: LOAD.session && LOAD.session.eegbench };
  `);
  const serviceVersion = value.version;
  check("sign-in: the one-time link loads the page and leaves the address bar", value.state === "ready" && value.path === "/" && value.search === "", value);
  check("header: names the local service and its user", /Service ?local \u00b7 \S/.test(value.meta), value);
  check("runs: every record from the service is listed", value.records === EXPECTED_RECORDS && value.line === `${EXPECTED_RECORDS} of ${EXPECTED_RECORDS} shown`, value);

  // DevTools lists HttpOnly cookies too, which document.cookie would hide
  const cookies = (await page.send("Network.getCookies", { urls: [`${new URL(link).origin}/`] })).result.cookies;
  value = await evaluate(`
    let stored = null;
    try { stored = window.localStorage.getItem("eegbench-service-credential"); } catch (e) { stored = "storage blocked"; }
    return typeof stored === "string" && stored.length > 20 ? "a credential" : stored;
  `);
  check("sign-in: the credential is kept in this origin's storage, not in a cookie", cookies.length === 0 && value === "a credential", { cookies: cookies.map((cookie) => cookie.name), stored: value });
  await navigate(link);
  value = await evaluate(`const state = await settled("ready"); return { state, path: location.pathname, records: RECORDS.length };`);
  check("sign-in: the used link in the signed-in browser still shows the records", value.state === "ready" && value.path === "/" && value.records === EXPECTED_RECORDS, value);

  value = await evaluate(`
    const heads = $$("table.runs thead th").map(text);
    const at = heads.findIndex((head) => head.startsWith("Started"));
    return { at, cells: $$("table.runs tbody tr").map((row) => text(row.children[at])) };
  `);
  check("runs: start times show the date, the seconds and the viewer's UTC offset", value.at >= 0 && value.cells.length === EXPECTED_RECORDS && value.cells.every((cell) => /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC\+05:30$/.test(cell)), value);

  value = await evaluate(`
    const expected = { "#compare": "Compare", "#sweeps": "Sweeps", "#run/r1": "Run detail", "#protocol/r1": "Protocol", "#run/r4": "Run detail", "#protocol/r4": "Protocol", "#runs": "Runs" };
    const seen = {};
    for (const hash of Object.keys(expected)) {
      location.hash = hash;
      await wait(300);
      for (let i = 0; i < 50 && text($("#app h1")) !== expected[hash]; i++) await wait(100);
      await wait(300);
      seen[hash] = {
        heading: text($("#app h1")),
        expected: expected[hash],
        problems: $$("#app .callout").map(text).filter((line) => /failed to draw|No record with id|not found/i.test(line)),
        sections: $$("#app h2").map(text),
        charts: $$("#app svg").length,
      };
    }
    return seen;
  `);
  check("views: compare, sweeps, run detail and protocol draw from the service's records", Object.values(value).every((view) => view.heading === view.expected && view.problems.length === 0) && value["#sweeps"].charts > 0 && value["#protocol/r4"].sections.includes("Verification"), value);

  const light = await evaluate(`button("Light").click(); await wait(200); return getComputedStyle(document.body).backgroundColor;`);
  await shot("runs-light.png");
  const dark = await evaluate(`button("Dark").click(); await wait(200); return getComputedStyle(document.body).backgroundColor;`);
  await shot("runs-dark.png");
  check("theme: light and dark both draw the service page", light !== dark, { light, dark });
  await evaluate(`button("System").click(); await wait(100); return true;`);
  await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  // A phone viewport widens to its content, so the page is measured against clientWidth, which stays at the device width.
  value = await evaluate(`await wait(700); return { page: document.documentElement.scrollWidth, view: document.documentElement.clientWidth };`);
  await shot("runs-phone.png");
  check("phone width: the page itself does not scroll sideways", value.page <= value.view + 1, value);
  await page.send("Emulation.clearDeviceMetricsOverride");

  // The third record carries a random-label control arm (draws 5 and 6) and the recording-id leak diagnostic
  // (no streaming-order control, so it runs once, under no control seed); the first carries no control.
  value = await evaluate(`
    const open = async (hash, selector) => {
      location.hash = hash;
      await wait(300);
      for (let i = 0; i < 50 && !$(selector); i++) await wait(100);
    };
    const card = (id) => $("[data-control-card='" + id + "']");
    // the first table of a control's card is its main one (per draw, or per control seed); details hold the rest
    const rows = (id) => (card(id) && $("table", card(id)) ? $$("tbody tr", $("table", card(id))).map((row) => $$("td", row).map(text)) : null);
    await open("#protocol/r1", "#app h2");
    const controlsHead = $$("#app h2").find((node) => text(node) === "Controls");
    const empty = controlsHead ? text(controlsHead.parentNode) : "";
    await open("#protocol/r3", "[data-control-card='random_labels']");
    const record = RECORDS.find((r) => r.id === "r3");
    return {
      empty,
      heads: $$("[data-control-card] h3").map(text),
      arm: rows("random_labels"),
      armText: text(card("random_labels")),
      leak: rows("recording_id_leak"),
      leakText: text(card("recording_id_leak")),
      draws: record ? Object.keys(record.controls.random_labels.paired.per_draw) : null,
      hasFolds: record ? "folds" in record.controls.random_labels : null,
    };
  `);
  check("controls: the protocol view shows the random-label arm per draw and the leak diagnostic per control seed",
    value.empty.includes("No control arm or diagnostic was enabled for this run.")
    && JSON.stringify(value.heads) === JSON.stringify(["random_labels · control arm, labels", "recording_id_leak · diagnostic"])
    && JSON.stringify(value.draws) === JSON.stringify(["5", "6"]) && value.hasFolds === false
    && Array.isArray(value.arm) && value.arm.length === 2 && value.arm.every((row, i) => row[0] === value.draws[i] && /^[+−]?\d/.test(row[3]))
    && value.armText.includes("Refit P") && value.armText.includes("Main − arm") && value.armText.includes("2 of 2 defined")
    && Array.isArray(value.leak) && value.leak.length === 1 && value.leak[0][0] === "no control seed"
    && value.leakText.includes("Chance"), value);
  await shot("protocol-controls.png");
  await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  value = await evaluate(`await wait(700); return { page: document.documentElement.scrollWidth, view: document.documentElement.clientWidth, card: Boolean($("[data-control-card='random_labels']")) };`);
  await shot("protocol-controls-phone.png");
  check("controls: at phone width the protocol view with the Controls card does not scroll sideways", value.card && value.page <= value.view + 1, value);
  await page.send("Emulation.clearDeviceMetricsOverride");
  value = await evaluate(`
    const record = RECORDS.find((r) => r.id === "r3");
    record.controls.future_control = { application_point: "labels", draws: [1], note: "kept as recorded" };
    location.hash = "#protocol/r1";
    await wait(300);
    location.hash = "#protocol/r3";
    for (let i = 0; i < 50 && !$("[data-control-card='future_control']"); i++) await wait(100);
    const node = $("[data-control-card='future_control']");
    const out = { head: text(node && $("h3", node)), text: text(node), cells: node ? $$("td", node).map(text) : [] };
    delete record.controls.future_control;
    location.hash = "#runs";
    await wait(300);
    return out;
  `);
  check("controls: a control this page has no view for is listed field by field",
    value.head === "future_control · control arm, labels" && value.text.includes("no view written for this control")
    && value.cells.includes("note") && value.cells.includes("kept as recorded"), value);
  // The leak diagnostic above ran under no control seed; given three, its headline accuracy is their mean.
  value = await evaluate(`
    const leak = RECORDS.find((r) => r.id === "r3").controls.recording_id_leak;
    const saved = leak.per_control_seed;
    const first = saved[Object.keys(saved)[0]];
    const headCell = async () => {
      location.hash = "#protocol/r1";
      await wait(300);
      location.hash = "#protocol/r3";
      for (let i = 0; i < 50 && !$("[data-control-card='recording_id_leak']"); i++) await wait(100);
      const node = $("[data-control-card='recording_id_leak'] .stat > div");
      return node ? [text($(".k", node)), text($(".v", node))] : null;
    };
    const one = await headCell();
    leak.per_control_seed = { "1": Object.assign({}, first, { accuracy: 0.9 }), "2": Object.assign({}, first, { accuracy: 0.2 }), "3": Object.assign({}, first, { accuracy: 0.2 }) };
    const three = await headCell();
    leak.per_control_seed = saved;
    location.hash = "#runs";
    await wait(300);
    return { one, three };
  `);
  check("controls: the leak card calls its accuracy a mean over the control seeds when it averages several",
    Array.isArray(value.one) && value.one[0] === "Accuracy"
    && Array.isArray(value.three) && value.three[0] === "Mean accuracy over 3 control seeds" && value.three[1] === "0.433", value);

  // The page's records hold no regression or identification run, so r1 and r4 are changed in the page into
  // the shape those tasks record (a regression fold whose metric is undefined; an identification summary)
  // and put back afterwards.
  value = await evaluate(`
    const cardOf = (title) => { const head = $$("#app h2").find((node) => text(node) === title); return head ? head.parentNode : null; };
    const show = async (hash, title) => {
      location.hash = "#runs";
      await wait(300);
      location.hash = hash;
      for (let i = 0; i < 50 && !cardOf(title); i++) await wait(100);
      await wait(200);
    };
    const r1 = RECORDS.find((r) => r.id === "r1");
    const saved1 = { task: r1.task, summary: r1.summary, value: r1.folds[0].value };
    const noteCount = (note) => $$("#app .note").filter((node) => text(node) === note).length;
    r1.task = Object.assign({}, r1.task, { id: "regression", metric: "mae", higher_is_better: false });
    r1.summary = Object.assign({}, r1.summary, { aggregation_note: "regression aggregation note" });
    r1.folds[0].value = null;
    await show("#run/r1", "Regression target");
    const strip = cardOf("Per-fold values");
    const toggle = strip ? $$("button", strip).find((node) => text(node) === "Table view") : null;
    if (toggle) { toggle.click(); await wait(200); }
    const panel = cardOf("Regression target");
    const regression = {
      sections: $$("#app h2").map(text),
      tablesInPanel: panel ? $$("table", panel).length : null,
      foldRows: strip ? $$("tbody tr", strip).map((row) => $$("td", row).map(text)) : [],
      folds: r1.folds.length,
      nullFold: String(r1.folds[0].fold_id),
      nullRun: String(r1.folds[0].run),
      notes: noteCount("regression aggregation note"),
    };
    r1.task = saved1.task;
    r1.summary = saved1.summary;
    r1.folds[0].value = saved1.value;
    const r4 = RECORDS.find((r) => r.id === "r4");
    const saved4 = { task: r4.task, summary: r4.summary };
    r4.task = Object.assign({}, r4.task, { id: "identification", metric: "top3", higher_is_better: true, chance: 0.6 });
    r4.summary = Object.assign({}, r4.summary, { metric: "top3", k: 3, gallery_size: 5, n_probe_units: 40, n_correct: 30, aggregation_note: "identification aggregation note" });
    await show("#run/r4", "Identification");
    const ident = {
      sections: $$("#app h2").map(text),
      hero: text($("#app .hero .metric")),
      facts: cardOf("Identification") ? $$(".stat > div", cardOf("Identification")).map((cell) => [text($(".k", cell)), text($(".v", cell))]) : [],
      names: [metricName("rank1"), metricName("top3")],
      notes: noteCount("identification aggregation note"),
    };
    r4.task = saved4.task;
    r4.summary = saved4.summary;
    location.hash = "#runs";
    await wait(300);
    return { regression, ident };
  `);
  check("run detail: a regression run lists every fold once, one without a value as n/a, and keeps no second copy of a table or of the aggregation note",
    value.regression.tablesInPanel === 0 && value.regression.notes === 1 && !value.regression.sections.includes("Confusion matrix")
    && value.regression.foldRows.length === value.regression.folds
    && value.regression.foldRows.some((row) => row[0] === value.regression.nullFold && row[1] === value.regression.nullRun && row[2] === "n/a"),
    value.regression);
  check("run detail: an identification run gets its own panel instead of an empty confusion matrix, and its metric a name",
    value.ident.sections.includes("Identification") && !value.ident.sections.includes("Confusion matrix") && value.ident.notes === 1
    && value.ident.hero.startsWith("Top-3 accuracy") && JSON.stringify(value.ident.names) === JSON.stringify(["Rank-1 accuracy", "Top-3 accuracy"])
    && value.ident.facts.some((fact) => fact[0] === "Gallery subjects" && fact[1] === "5"), value.ident);

  let tries = await answerRecords((requestId) => page.send("Fetch.failRequest", { requestId, errorReason: "ConnectionRefused" }));
  await reload();
  value = await evaluate(`const state = await settled("failed"); return { state, app: text($("#app")), meta: text($("#meta")) };`);
  check("unreachable: the page says it can't reach the service", value.app.startsWith("Can't reach the service.") && value.meta.includes("unavailable"), value);
  await shot("unreachable.png");
  // a view with charts, which a width change redraws
  await evaluate(`
    location.hash = "#compare";
    await wait(300);
    window.eegbenchAlerts = 0;
    new MutationObserver((changes) => {
      for (const change of changes) {
        for (const node of change.addedNodes) {
          if (node.nodeType === 1 && (node.matches("[role=alert]") || node.querySelector("[role=alert]"))) window.eegbenchAlerts += 1;
        }
      }
    }).observe(document.body, { childList: true, subtree: true });
    return true;
  `);
  const atInstall = tries();
  const waitingSince = Date.now();
  while (tries() < atInstall + 2 && Date.now() - waitingSince < 15_000) await sleep(100);
  check("unreachable: the page keeps trying on its own", tries() >= atInstall + 2, { atInstall, tries: tries() });
  await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await sleep(700);
  await page.send("Emulation.clearDeviceMetricsOverride");
  await sleep(700);
  const alerts = await evaluate(`return window.eegbenchAlerts;`);
  check("unreachable: neither a failing retry nor a width change announces the alert again", alerts === 0, { alerts, atInstall, tries: tries() });
  await evaluate(`location.hash = "#runs"; await wait(300); return true;`);
  await stopAnswering();
  value = await evaluate(`const state = await settled("ready"); return { state, records: RECORDS.length };`);
  check("unreachable: the records load once the service answers again", value.state === "ready" && value.records === EXPECTED_RECORDS, value);

  tries = await answerRecords((requestId) => fulfil(requestId, 401, { error: "this page needs the one-time link eegbench serve printed when it started" }));
  await reload();
  value = await evaluate(`await settled("failed"); return { app: text($("#app")), meta: text($("#meta")) };`);
  check("signed out: the page says to open the printed link and the header names no user", value.app.startsWith("This browser is not signed in to the service.") && !value.meta.includes("Service"), value);
  await shot("signed-out.png");
  const retryMs = await evaluate(`return RETRY_MS;`);
  await sleep(retryMs + 500);
  check("signed out: the page does not retry on its own", tries() === 1, { tries: tries() });
  await stopAnswering();

  await answerRecords((requestId) => fulfil(requestId, 200, {
    format: "eegbench-dashboard", version: 1, generated_utc: new Date().toISOString(), eegbench: serviceVersion,
    sources: [RECORD_DIR], unreadable: [], records: [], groups: [],
    pairs: [], clashes: [], without_folds: [], sweeps: [],
  }));
  await reload();
  value = await evaluate(`const state = await settled("ready"); return { state, app: text($("#app")) };`);
  check("empty: the page says there are no records yet and names the results directory", value.app.startsWith("No records yet.") && value.app.includes(RECORD_DIR), value);
  await shot("empty.png");
  // A shared service's results directory is empty on its first day, and the first run of all is submitted from
  // the configure page, so the two views that do not read records must open there; every other view says there
  // are none yet.
  value = await evaluate(`
    const drawn = await configure();
    const cfg = { drawn, heading: text($("#app h1")) };
    location.hash = "#queue";
    for (let i = 0; i < 150 && !$("#queue-table"); i++) await wait(100);
    await wait(200);
    const queue = { table: Boolean($("#queue-table")), heading: text($("#app h1")) };
    location.hash = "#compare";
    await wait(300);
    const other = text($("#app"));
    location.hash = "#runs";
    await wait(300);
    return { cfg, queue, other, runs: text($("#app")) };
  `);
  await shot("empty-configure.png");
  check("empty: with no records at all, Configure and Queue still open and the views that need records say there are none",
    value.cfg.drawn === true && value.cfg.heading === "Configure"
    && value.queue.table === true && value.queue.heading === "Queue"
    && value.other.startsWith("No records yet.") && value.runs.startsWith("No records yet."), value);
  await stopAnswering();

  // The accept loop answers a connection over the handler cap with a 503 that carries the service's own
  // sentence as JSON (TOO_BUSY in src/eegbench/serve/transport.py), before any request has been read. A busy
  // moment on a shared machine passes on its own, so it is not told as a service that is broken; and a 503
  // that reaches the page without a body it can read is still that same thing.
  const TOO_BUSY = "this service is already answering as many connections as it can at once; try again in a moment";
  await answerRecords((requestId) => fulfil(requestId, 503, { error: TOO_BUSY }));
  await reload();
  value = await evaluate(`await settled("failed"); return { app: text($("#app")), retry: Boolean(button("Try again")) };`);
  const busy = value;
  await shot("busy.png");
  await stopAnswering();
  await answerRecords((requestId) => page.send("Fetch.fulfillRequest", {
    requestId,
    responseCode: 503,
    responseHeaders: [{ name: "Content-Type", value: "text/plain; charset=utf-8" }],
    body: Buffer.from(TOO_BUSY).toString("base64"),
  }));
  await reload();
  value = await evaluate(`await settled("failed"); return { app: text($("#app")) };`);
  check("busy: a 503 from the handler cap is told as a busy service in the service's own words, with or without a body",
    busy.app.startsWith("The service is busy.") && busy.app.includes(TOO_BUSY) && busy.retry
    && value.app.startsWith("The service is busy.") && /as many connections as it can at once/.test(value.app)
    && !/without a readable body/.test(value.app), { json: busy, plain: value });
  await stopAnswering();

  await answerRecords((requestId) => fulfil(requestId, 500, { error: "the service failed on this request; the traceback is in the service log" }));
  await reload();
  value = await evaluate(`await settled("failed"); return { app: text($("#app")), retry: Boolean(button("Try again")) };`);
  check("service error: the page shows the service's message and a Try again button", value.app.startsWith("The service could not send the records.") && value.app.includes("traceback is in the service log") && value.retry, value);
  await shot("service-error.png");
  value = await evaluate(`
    button("Try again").focus();
    button("Try again").click();
    await wait(100);
    await settled("failed");
    await wait(300);
    const active = document.activeElement;
    return { state: LOAD.state, focused: active && active.matches(".empty[tabindex]") ? "the state card" : (active ? active.tagName : null) };
  `);
  check("service error: when Try again fails again, focus moves to the new message", value.state === "failed" && value.focused === "the state card", value);
  await stopAnswering();
  value = await evaluate(`
    button("Try again").focus();
    button("Try again").click();
    const state = await settled("ready");
    await wait(300);
    const active = document.activeElement;
    return { state, records: RECORDS.length, focused: active && active.matches("#app h1") ? "the view heading" : (active ? active.tagName : null) };
  `);
  check("service error: Try again loads the records and moves focus to the view", value.state === "ready" && value.records === EXPECTED_RECORDS && value.focused === "the view heading", value);

  // A link clicked on another site's page is a cross-site navigation; it must still sign the browser in.
  const { createServer } = await import("node:http");
  const secondLink = await startService();
  const seen = [];
  const elsewhere = createServer((request, response) => {
    seen.push({ cookie: request.headers.cookie ?? null, credential: request.headers["x-eegbench-session"] ?? null });
    response.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    response.end(`<!doctype html><title>elsewhere</title><a id="go" href="${secondLink}">open eegbench</a>`);
  });
  // A listening server keeps Node running, so it is closed on every path, a failure included.
  try {
    await new Promise((done) => elsewhere.listen(0, done));
    await navigate(`http://127.0.0.1:${elsewhere.address().port}/`);
    check("sign-in: a server on another 127.0.0.1 port receives no cookie or credential", seen.length > 0 && seen.every((request) => request.cookie === null && request.credential === null), seen);
    await navigate(`http://localhost:${elsewhere.address().port}/`);
    const arrived = nextLoad();
    await evaluate(`$("#go").click(); return true;`);
    await arrived;
    value = await evaluate(`
      const state = typeof LOAD === "undefined" ? "signed out: " + text(document.body).slice(0, 80) : await settled("ready");
      return { state, href: location.href, records: typeof RECORDS === "undefined" ? 0 : RECORDS.length };
    `);
    check("sign-in from another site: a link clicked on another site's page signs the browser in", value.state === "ready" && value.href === `${new URL(secondLink).origin}/` && value.records === EXPECTED_RECORDS, value);
  } finally {
    elsewhere.close();
    elsewhere.closeAllConnections();
  }

  const board = join(OUT, "board.html");
  python(["-m", "eegbench.cli", "dashboard", RECORD_DIR, "--out", board, "--paired-n", "50"], 300_000);
  await navigate(`${pathToFileURL(board).href}#runs`);
  value = await evaluate(`return { service: SERVICE, line: text($(".count-line")), meta: text($("#meta")) };`);
  check("written dashboard: works without the service", value.service === false && value.line === `${EXPECTED_RECORDS} of ${EXPECTED_RECORDS} shown` && !value.meta.includes("Service"), value);

  // Configure and Queue, back on the first service. They come last because the runs they submit add
  // records to the results directory, and every check above counts those records exactly.
  await navigate(`${new URL(link).origin}/#configure`);
  value = await evaluate(`
    const state = await settled("ready");
    const drawn = await configure();
    const catalog = await (await fetch("/api/catalog", { headers: { "X-EEGBench-Session": CREDENTIAL } })).json();
    const field = catalog.sections.find((section) => section.name === "dataset")
      .components.find((component) => component.id === "synthetic")
      .fields.find((one) => one.name === "n_subjects");
    const input = $("[data-input='dataset.n_subjects']");
    const info = $("[data-info='dataset.n_subjects']");
    // the pointer path here; the keyboard path is the check after this one
    info.dispatchEvent(new PointerEvent("pointermove", { bubbles: true, clientX: 30, clientY: 30 }));
    await wait(200);
    const tip = text($("#tip"));
    info.dispatchEvent(new PointerEvent("pointerleave", { bubbles: true }));
    return {
      state, drawn, heading: text($("#app h1")),
      sections: $$("#app .cfg-section").map((node) => node.getAttribute("data-section")),
      offered: catalog.sections.map((section) => section.name),
      rows: $$("#app .cfg-row").length,
      type: input && input.type, value: input && input.value,
      doc: field.doc.slice(0, 48), tip
    };
  `);
  check("configure: the sections and the fields are the ones the catalog offers",
    value.heading === "Configure" && value.drawn === true && value.rows > 40
    && JSON.stringify(value.sections) === JSON.stringify(value.offered)
    && value.type === "number" && value.value === "3" && value.tip.includes(value.doc), value);
  await shot("configure.png");

  // A dataset whose recordings have to be on the machine cannot be run by a service that passes no data root,
  // and the catalog says so for every component. The page must not offer that choice: a person who picks it can
  // only reach a refusal at the gate, and the two remedies the pipeline names are not theirs to carry out.
  value = await evaluate(`
    const catalog = await (await fetch("/api/catalog", { headers: { "X-EEGBench-Session": CREDENTIAL } })).json();
    const datasets = catalog.sections.find((section) => section.name === "dataset").components;
    const stuck = datasets.filter((one) => one.runnable === false);
    const options = $$("#cfg-c-dataset option").map((node) => ({ value: node.value, disabled: node.disabled, label: text(node) }));
    const said = text($(".cfg-section[data-section='dataset'] [data-role='not-runnable']"));
    return {
      stuck: stuck.map((one) => one.id).sort(), why: (stuck[0] || {}).why_not || "",
      runnable: datasets.filter((one) => one.runnable !== false).map((one) => one.id).sort(),
      options, said
    };
  `);
  check("configure: a dataset this service cannot run is not offered as a choice, and the page says why",
    value.stuck.length > 0 && value.runnable.length > 0
    && value.stuck.every((id) => value.options.some((one) => one.value === id && one.disabled === true && /cannot run/.test(one.label)))
    && value.runnable.every((id) => value.options.some((one) => one.value === id && one.disabled === false))
    && value.stuck.every((id) => value.said.includes(id)) && value.said.includes(value.why), value);

  value = await evaluate(`
    const info = $("[data-info='dataset.n_subjects']");
    info.focus();
    await wait(300);
    const named = info.getAttribute("aria-describedby");
    const opened = {
      focused: document.activeElement === info, open: !$("#tip").hidden, text: text($("#tip")),
      // what a person who is not looking at the screen is given: the name of a node, and what that node says
      names: named, described: text(document.getElementById(named || "no-such-node")),
      shown: named ? !document.getElementById(named).hidden : null
    };
    info.blur();
    await wait(100);
    return { opened, closed: $("#tip").hidden, namedAfter: info.getAttribute("aria-describedby") };
  `);
  check("configure: the info control opens its tooltip on keyboard focus and names the tier and the default",
    value.opened.focused === true && value.opened.open === true
    && value.opened.text.includes("T1 common ground") && value.opened.text.includes("default")
    && value.closed === true, value);
  check("configure: the tier, the default and the allowed values are the info control's accessible description",
    value.opened.names === "tip" && value.opened.shown === true
    && value.opened.described.includes("T1 common ground") && value.opened.described.includes("default")
    && value.opened.described.includes("swept") && value.namedAfter === null, value);

  value = await evaluate(`
    const rows = {};
    for (const field of ["dataset.n_subjects", "model.n_estimators", "seeds.model"]) {
      const info = $("[data-info='" + field + "']");
      if (!info) continue;
      info.focus();
      await wait(200);
      rows[field] = text($("#tip"));
      info.blur();
      await wait(50);
    }
    const tiers = {};
    for (const tier of (CFG.catalog.tiers || [])) tiers[tier.tier] = tier.doc;
    return { rows, tiers };
  `);
  // a T3 field is recorded, not compared: the page must not repeat the T2 sentence for it
  check("configure: each tier says what the service says it means, and T3 is not told it stays comparable",
    Object.keys(value.rows).length === 3
    && value.rows["dataset.n_subjects"].includes(value.tiers["1"] || value.tiers[1])
    && value.rows["model.n_estimators"].includes(value.tiers["2"] || value.tiers[2])
    && value.rows["seeds.model"].includes(value.tiers["3"] || value.tiers[3])
    && !value.rows["seeds.model"].includes("stays comparable"), value);

  value = await evaluate(`
    const queue = (LOAD.session && LOAD.session.queue) || {};
    const description = $("[data-input='run.description']");
    return {
      queue, submit: text($("[data-role='queue']")), now: Boolean($("[data-role='start-now']")),
      said: $$("#app .note").map(text).filter((line) => /start sooner/.test(line)).length,
      description: { value: description.value, placeholder: description.getAttribute("placeholder"),
        held: CFG.spec.run.description === undefined ? "absent" : JSON.stringify(CFG.spec.run.description) }
    };
  `);
  check("configure: Start now is offered only where the service says a run can start sooner",
    value.queue.start_now_starts_sooner === false && value.now === false
    && value.submit === "Start the run" && value.said === 1, value);
  check("configure: a value that is not set shows as an empty box, not as the word null",
    value.description.held === "absent" && value.description.value === ""
    && value.description.placeholder === "not set", value);

  value = await evaluate(`
    const catalog = await (await fetch("/api/catalog", { headers: { "X-EEGBench-Session": CREDENTIAL } })).json();
    const field = catalog.sections.find((section) => section.name === "dataset")
      .components.find((component) => component.id === "synthetic")
      .fields.find((one) => one.name === "n_subjects");
    // the example starts this field at 3 and the catalog's own default is 4, so an empty box has three answers
    // to tell apart: the default, the value it held, and the empty string it used to take
    const started = $("[data-input='dataset.n_subjects']").value;
    const node = $("[data-input='dataset.n_subjects']");
    node.value = "";
    fire(node, "change");
    await wait(300);
    const emptied = {
      started, fallback: String(field.default), shown: $("[data-input='dataset.n_subjects']").value,
      held: CFG.spec.dataset.n_subjects === undefined ? "absent" : JSON.stringify(CFG.spec.dataset.n_subjects)
    };
    setField("dataset.n_subjects", Number(started));
    await wait(200);
    return { emptied, back: $("[data-input='dataset.n_subjects']").value, changed: text($("#cfg-changed")) };
  `);
  check("configure: an emptied number box goes back to the field's default, not to an empty string",
    value.emptied.started === "3" && value.emptied.fallback === "4" && value.emptied.held === "absent"
    && value.emptied.shown === "4" && value.back === "3"
    && value.changed.startsWith("0 fields"), value);

  value = await evaluate(`
    const catalog = await (await fetch("/api/catalog", { headers: { "X-EEGBench-Session": CREDENTIAL } })).json();
    const model = catalog.sections.find((section) => section.name === "model");
    const defaults = {};
    for (const component of model.components) {
      for (const field of component.fields) defaults[field.path] = field.default;
    }
    const picker = $("[data-role='component'][data-section='model']");
    const before = $("[data-input='model.n_estimators']").value;
    picker.value = "cosine";
    fire(picker, "change");
    await wait(300);
    const swapped = {
      paths: $$("[data-section='model'] .cfg-row").map((node) => node.getAttribute("data-path")),
      center: $("[data-input='model.center']").selectedOptions[0].textContent
    };
    picker.value = "random_forest";
    fire(picker, "change");
    await wait(300);
    const back = $("[data-input='model.n_estimators']").value;
    $("#cfg-start").value = "example";
    fire($("#cfg-start"), "change");
    await wait(400);
    return { defaults, before, swapped, back, restored: $("[data-input='model.n_estimators']").value, changed: text($("#cfg-changed")) };
  `);
  check("configure: changing a component resets its fields to the new component's defaults",
    value.before === "60" && JSON.stringify(value.swapped.paths) === JSON.stringify(["model.center"])
    && value.swapped.center === String(value.defaults["model.center"])
    && value.back === String(value.defaults["model.n_estimators"])
    && value.restored === "60" && value.changed.startsWith("0 fields")
    && dialogs.length === 1, { ...value, dialogs });

  value = await evaluate(`
    $("[data-sweep='model.n_estimators']").click();
    await wait(200);
    $("[data-axis-input='model.n_estimators']").value = "90";
    $("[data-axis-add='model.n_estimators']").click();
    await wait(200);
    const points = text($("#cfg-points"));
    $("[data-role='check']").click();
    for (let i = 0; i < 300 && !$("#cfg-check-table"); i++) await wait(100);
    const out = {
      points, counts: text($("#cfg-check-counts")),
      statuses: $$("#cfg-check-table tbody [data-cell='status']").map(text),
      groups: $$("#cfg-check-table tbody [data-cell='group']").map(text),
      labels: $$("#cfg-check-table tbody tr td:first-child").map(text)
    };
    $("[data-axis-stop='model.n_estimators']").click();
    await wait(200);
    out.after = { points: text($("#cfg-points")), value: $("[data-input='model.n_estimators']").value, table: Boolean($("#cfg-check-table")) };
    return out;
  `);
  check("configure: a sweep value makes two points, both runnable and in one comparability group",
    value.points === "2 points" && value.counts.startsWith("2 of 2 points can run")
    && JSON.stringify(value.statuses) === JSON.stringify(["runnable", "runnable"])
    && value.groups.length === 2 && value.groups[0] === value.groups[1] && value.groups[0].length > 4
    && value.after.points === "1 point" && value.after.value === "60" && value.after.table === false, value);

  // Over the limit the service refuses the submission, and nothing on this page can raise the limit, so the page
  // must not ask a question whose yes leads nowhere: it says what the limit is and turns the buttons off.
  const askedBeforeLimit = dialogs.length;
  value = await evaluate(`
    const add = (path, from, count) => {
      $("[data-sweep='" + path + "']").click();
      for (let i = 0; i < count; i++) {
        $("[data-axis-input='" + path + "']").value = String(from + i);
        $("[data-axis-add='" + path + "']").click();
      }
    };
    add("model.n_estimators", 61, 15);
    add("dataset.seed", 1, 15);
    await wait(300);
    const buttons = $$("#app .ctl [data-role='check'], #app .ctl [data-role='queue'], #app .ctl [data-role='start-now']");
    const over = {
      points: text($("#cfg-points")), limit: text($("#cfg-limit")), hidden: $("#cfg-limit").hidden,
      labels: buttons.map(text), disabled: buttons.map((node) => node.disabled),
      describes: buttons.map((node) => node.getAttribute("aria-describedby"))
    };
    // pressing it anyway must do nothing at all: no dialog, no request, no job
    $("[data-role='queue']").click();
    await wait(800);
    over.hash = location.hash;
    over.jobs = QUEUE.jobs.length;
    over.message = text($("#cfg-message"));
    $("[data-axis-stop='dataset.seed']").click();
    await wait(100);
    $("[data-axis-stop='model.n_estimators']").click();
    await wait(300);
    const back = {
      points: text($("#cfg-points")), hidden: $("#cfg-limit").hidden,
      disabled: $("[data-role='queue']").disabled, describes: $("[data-role='queue']").getAttribute("aria-describedby")
    };
    setField("model.n_estimators", 60);
    setField("dataset.seed", 0);
    await wait(200);
    return { over, back, changed: text($("#cfg-changed")) };
  `);
  check("configure: over the point limit the page says so and turns the buttons off instead of asking",
    value.over.points === "256 points (over the limit of 200)" && value.over.hidden === false
    && /at most 200 points/.test(value.over.limit) && /256 points/.test(value.over.limit)
    && /Take values off an axis/.test(value.over.limit)
    && value.over.disabled.length >= 2 && value.over.disabled.every((one) => one === true)
    && value.over.describes.every((one) => one === "cfg-limit")
    && dialogs.length === askedBeforeLimit && value.over.hash === "#configure" && value.over.jobs === 0
    && value.back.points === "1 point" && value.back.hidden === true && value.back.disabled === false
    && value.back.describes === null && value.changed.startsWith("0 fields"),
    { ...value, askedBeforeLimit, dialogs: dialogs.length });

  value = await evaluate(`
    setField("dataset.n_subjects", 0);
    $("[data-role='check']").click();
    for (let i = 0; i < 300 && !$("#cfg-check-table"); i++) await wait(100);
    const reported = {
      counts: text($("#cfg-check-counts")),
      status: text($("#cfg-check-table tbody [data-cell='status']")),
      reason: text($("#cfg-check-table tbody tr td:nth-child(3)"))
    };
    $("[data-role='queue']").click();
    // a page that queued it anyway leaves this view, which is what this check is here to catch
    for (let i = 0; i < 300 && !text($("#cfg-message")) && location.hash === "#configure"; i++) await wait(100);
    await wait(700);
    const stopped = { hash: location.hash, message: text($("#cfg-message")), jobs: QUEUE.jobs.length };
    // the same refusal, asked for twice more: it must stay the node it is in, so it is announced once
    const first = $("#cfg-message [role='alert']");
    let added = 0;
    const watcher = new MutationObserver((changes) => {
      for (const change of changes) {
        for (const node of change.addedNodes) {
          if (node.nodeType === 1 && (node.matches("[role=alert]") || node.querySelector("[role=alert]"))) added += 1;
        }
      }
    });
    watcher.observe($("#cfg-message"), { childList: true, subtree: true });
    $("[data-role='queue']").click();
    await wait(1500);
    $("[data-role='queue']").click();
    await wait(1500);
    watcher.disconnect();
    const again = {
      added, same: Boolean(first) && $("#cfg-message [role='alert']") === first,
      connected: Boolean(first) && first.isConnected, message: text($("#cfg-message")), jobs: QUEUE.jobs.length
    };
    if ($("[data-input='dataset.n_subjects']")) setField("dataset.n_subjects", 2);
    return { reported, stopped, again };
  `);
  check("configure: a spec the pipeline refuses is reported by Check and is not queued",
    value.reported.status === "refused" && /n_subjects must be at least 1/.test(value.reported.reason)
    && value.reported.counts.startsWith("0 of 1 point can run")
    && value.stopped.hash === "#configure" && /n_subjects must be at least 1/.test(value.stopped.message)
    && value.stopped.jobs === 0, value);
  check("configure: pressing a refused button again does not announce the same refusal again",
    value.again.added === 0 && value.again.same === true && value.again.connected === true
    && /n_subjects must be at least 1/.test(value.again.message) && value.again.jobs === 0, value.again);
  await shot("configure-refused.png");

  value = await evaluate(`
    const vis = (node) => node.getClientRects().length > 0;
    const paths = (nodes) => nodes.map((node) => node.getAttribute("data-path")).sort();
    await configure();
    setField("run.name", "page check changed fields");
    setField("dataset.n_subjects", 2);
    await wait(200);
    const all = $$("#app .cfg-row").length;
    // a mark on a row that did not change must be out of sight while its row is still on the page
    const marked = paths($$("#app .cfg-row .tag.ok").filter(vis).map((node) => node.closest(".cfg-row")));
    const modes = vis($("#app [aria-label='How the axes are combined']"));
    const only = $("[data-role='only-changed']");
    only.click();
    await wait(200);
    const shown = paths($$("#app .cfg-row").filter(vis));
    const pressed = only.getAttribute("aria-pressed");
    only.click();
    await wait(200);
    return { all, marked, modes, shown, pressed, back: $$("#app .cfg-row").filter(vis).length, changed: text($("#cfg-changed")) };
  `);
  check("configure: only the changed fields are marked, and the toggle hides the rest",
    value.changed === "2 fields differ from the start point"
    && JSON.stringify(value.marked) === JSON.stringify(["dataset.n_subjects", "run.name"])
    && JSON.stringify(value.shown) === JSON.stringify(["dataset.n_subjects", "run.name"])
    && value.pressed === "true" && value.all > 40 && value.back === value.all
    && value.modes === false, value);

  // Configure holds more rows than any other view, so it is the one that would push the page sideways on a phone.
  await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  value = await evaluate(`
    await wait(900);
    const edge = document.documentElement.clientWidth;
    const past = $$("#app .cfg-row *").filter((node) => node.getBoundingClientRect().right > edge + 1);
    return {
      page: document.documentElement.scrollWidth, view: edge, over: past.length,
      widest: past.slice(0, 4).map((node) => ({ tag: node.tagName, label: text(node).slice(0, 24), right: Math.round(node.getBoundingClientRect().right) }))
    };
  `);
  await shot("configure-phone.png");
  await page.send("Emulation.clearDeviceMetricsOverride");
  await evaluate(`await wait(500); return true;`);
  check("configure: at phone width the page does not scroll sideways and no control hangs off the edge",
    value.page <= value.view + 1 && value.over === 0, value);

  // A run the page submits: the smallest synthetic experiment that still goes through the whole pipeline.
  value = await evaluate(`
    // the page polls every 2 s; this check watches what the page draws, not how often it asks
    QUEUE.fastMs = 300;
    await configure();
    setField("run.name", "page check tiny");
    setField("dataset.n_subjects", 2);
    setField("dataset.n_sessions", 2);
    setField("dataset.n_trials", 2);
    setField("dataset.epochs_per_trial", 4);
    setField("model.n_estimators", 5);
    $$("[data-path='seeds.model'] .chip button.x").slice(1).forEach((node) => node.click());
    await wait(200);
    const before = { seeds: JSON.stringify(CFG.spec.seeds.model), changed: text($("#cfg-changed")) };
    $("[data-role='queue']").click();
    for (let i = 0; i < 300 && location.hash !== "#queue"; i++) await wait(100);
    await wait(200);
    const job = QUEUE.jobs[0] || {};
    return { before, hash: location.hash, id: job.id, state: job.state, heading: text($("#app h1")) };
  `);
  const tinyId = value.id;
  const submitted = value;
  value = await evaluate(`
    const id = ${JSON.stringify(tinyId)};
    const states = [];
    const progress = [];
    for (let i = 0; i < 300; i++) {
      const state = cell(id, "state");
      const drawn = text($("[data-job-progress='" + id + "']"));
      if (state && states[states.length - 1] !== state) states.push(state);
      if (drawn && progress[progress.length - 1] !== drawn) progress.push(drawn);
      if (["done", "findings", "refused", "failed", "cancelled", "interrupted"].includes(state)) break;
      await wait(100);
    }
    for (let i = 0; i < 150 && RECORDS.length <= ${EXPECTED_RECORDS}; i++) await wait(100);
    const queue = { states, progress, record: cell(id, "record"), groups: $$("#queue-table h2").map(text), row: text($("tr[data-job='" + id + "']")) };
    location.hash = "#runs";
    await wait(600);
    return { queue, records: RECORDS.length, line: text($(".count-line")), names: $$("table.runs tbody tr").map((row) => text(row.children[1])) };
  `);
  check("queue: a tiny run reaches done, shows its progress on the way, and its record reaches Runs",
    submitted.hash === "#queue" && submitted.heading === "Queue" && Boolean(tinyId)
    && value.queue.states.includes("running") && value.queue.states[value.queue.states.length - 1] === "done"
    // the counts and the fold name can only come from the progress file the run itself writes
    && value.queue.progress.some((line) => /^\d+ of \d+ fold runs?\b/.test(line))
    && value.queue.progress.some((line) => /\bfold (?!runs?\b)\S+/.test(line))
    && /\.json$/.test(value.queue.record) && value.records === EXPECTED_RECORDS + 1
    && value.line === `${EXPECTED_RECORDS + 1} of ${EXPECTED_RECORDS + 1} shown`
    && value.names.some((name) => name.startsWith("page check tiny")), { submitted, ...value });
  const tinyRecord = value.queue.record;
  await evaluate(`location.hash = "#queue"; await wait(400); return true;`);
  await shot("queue.png");

  value = await evaluate(`
    await configure();
    setField("run.name", "page check cancel");
    for (let seed = 44; seed < 104; seed++) {
      $("[data-list-input='seeds.model']").value = String(seed);
      $("[data-list-add='seeds.model']").click();
    }
    await wait(200);
    const seeds = CFG.spec.seeds.model.length;
    // two things this page must never send on: a file for the service to read, and a field the service sets
    // itself. They are put into the working spec here, and the request the page makes is read below.
    CFG.spec.extends = "C:/no-such-directory/secret.yaml";
    cfgPut(CFG.spec, "execution.cache_dir", "C:/no-such-directory/cache");
    const sent = [];
    const plain = window.fetch;
    window.fetch = function (input, init) {
      const url = String(typeof input === "string" ? input : (input && input.url) || "");
      const body = init && typeof init.body === "string" ? JSON.parse(init.body) : null;
      if (body && body.spec && (url.endsWith("/api/jobs") || url.endsWith("/api/check"))) {
        sent.push({
          url: url.slice(url.indexOf("/api/")),
          extends: body.spec.extends === undefined ? "absent" : String(body.spec.extends),
          cache_dir: (body.spec.execution || {}).cache_dir === undefined ? "absent" : String(body.spec.execution.cache_dir)
        });
      }
      return plain.apply(window, arguments);
    };
    $("[data-role='queue']").click();
    for (let i = 0; i < 300 && location.hash !== "#queue"; i++) await wait(100);
    await wait(200);
    window.fetch = plain;
    // and what the service does with a request that does carry them, which is how both sides are pinned at once
    const ask = (spec) => plain("/api/jobs", {
      method: "POST", credentials: "omit",
      headers: { "Content-Type": "application/json", "X-EEGBench-Session": CREDENTIAL },
      body: JSON.stringify({ spec, name: "never queued" })
    }).then((answer) => answer.json().then((body) => ({ status: answer.status, error: String(body.error || "") })));
    const service = {
      extends: await ask({ extends: "C:/no-such-directory/secret.yaml", dataset: { id: "synthetic" } }),
      locked: await ask({ dataset: { id: "synthetic" }, execution: { cache_dir: "C:/no-such-directory/cache" } })
    };
    return { seeds, hash: location.hash, id: (QUEUE.jobs[0] || {}).id, sent, service, jobs: QUEUE.jobs.length };
  `);
  const cancelId = value.id;
  const many = value;
  check("configure: the page sends neither extends nor a locked field, and the service refuses both",
    value.sent.length >= 2 && value.sent.some((one) => one.url === "/api/jobs")
    && value.sent.every((one) => one.extends === "absent" && one.cache_dir === "absent")
    && value.service.extends.status === 422 && /may not use extends/.test(value.service.extends.error)
    && value.service.locked.status === 422 && /may not set execution.cache_dir/.test(value.service.locked.error),
    { sent: value.sent, service: value.service });
  const askedBeforeCancel = dialogs.length;
  value = await evaluate(`
    const id = ${JSON.stringify(cancelId)};
    const states = [];
    let clicked = false;
    for (let i = 0; i < 300; i++) {
      const state = cell(id, "state");
      if (state && states[states.length - 1] !== state) states.push(state);
      if (!clicked && state.startsWith("running")) {
        clicked = true;
        $("tr[data-job='" + id + "'] [data-action='cancel']").click();
      }
      if (["done", "findings", "refused", "failed", "cancelled", "interrupted"].includes(state)) break;
      await wait(100);
    }
    await wait(1000);
    return { states, clicked, record: cell(id, "record"), records: RECORDS.length, row: text($("tr[data-job='" + id + "']")) };
  `);
  check("queue: a running job that is cancelled ends as cancelled and leaves no record",
    many.hash === "#queue" && many.seeds > 30 && value.clicked === true
    && value.states.some((state) => state.startsWith("running"))
    && value.states[value.states.length - 1] === "cancelled"
    && value.record === "none" && value.records === EXPECTED_RECORDS + 1, { many, ...value });
  const askedToCancel = dialogs.slice(askedBeforeCancel);
  check("queue: stopping a running job is asked for first, by name",
    askedToCancel.length === 1 && /page check cancel/.test(askedToCancel[0])
    && /has been running for/.test(askedToCancel[0]) && /lost/.test(askedToCancel[0]), askedToCancel);

  // What the queue says about jobs this check would otherwise have to wait for: a sweep that saved a record for
  // every point, and each of the four ways a run can end with nothing. The rows are put in and taken out again.
  value = await evaluate(`
    location.hash = "#queue";
    await wait(400);
    if (QUEUE.timer) { clearTimeout(QUEUE.timer); QUEUE.timer = null; }
    QUEUE.round += 1;
    const held = QUEUE.jobs;
    const stamp = new Date().toISOString();
    const base = { user: "page check", submitted_utc: stamp, started_utc: stamp, ended_utc: stamp,
      exit_code: 0, message: "", record: null, progress: null, start_now: false, points_total: 1 };
    QUEUE.jobs = [
      Object.assign({}, base, { id: "aaaaaaaaaaaa", kind: "sweep", name: "a sweep of two points", state: "done", points_total: 2 }),
      Object.assign({}, base, { id: "bbbbbbbbbbbb", kind: "run", name: "stopped by a person", state: "cancelled" }),
      Object.assign({}, base, { id: "cccccccccccc", kind: "run", name: "the service would not take it", state: "refused" }),
      Object.assign({}, base, { id: "dddddddddddd", kind: "run", name: "it broke", state: "failed" }),
      Object.assign({}, base, { id: "eeeeeeeeeeee", kind: "run", name: "the machine lost it", state: "interrupted" })
    ];
    queueDraw();
    await wait(200);
    const look = (id) => {
      const node = $("tr[data-job='" + id + "'] [data-cell='state']");
      const style = getComputedStyle(node);
      return { cls: node.className, border: style.borderTopColor, dashes: style.borderTopStyle, ink: style.color };
    };
    const out = {
      sweep: cell("aaaaaaaaaaaa", "record"),
      sweepLink: text($("tr[data-job='aaaaaaaaaaaa'] [data-cell='record'] a")),
      run: cell("bbbbbbbbbbbb", "record"),
      states: { cancelled: look("bbbbbbbbbbbb"), refused: look("cccccccccccc"), failed: look("dddddddddddd"), interrupted: look("eeeeeeeeeeee") }
    };
    QUEUE.jobs = held;
    queueDraw();
    queuePoll();
    return out;
  `);
  check("queue: a finished sweep says how many points it has and where its records are, never that it saved none",
    !/none/.test(value.sweep) && /2 points/.test(value.sweep) && value.sweepLink === "see Runs"
    && value.run === "none", value);
  const looks = Object.keys(value.states).map((state) => JSON.stringify(value.states[state]));
  check("queue: the four ways a run ends with nothing do not all look the same",
    new Set(looks).size === 4, value.states);

  value = await evaluate(`
    const id = ${JSON.stringify(tinyId)};
    $("tr[data-job='" + id + "'] [data-action='log']").click();
    for (let i = 0; i < 300 && !$("[data-role='log-text']"); i++) await wait(100);
    const log = text($("[data-role='log-text']"));
    const heading = text($("#queue-log h2"));
    $("[data-role='close-log']").click();
    await wait(200);
    return { heading, log, closed: !$("[data-role='log-text']") };
  `);
  check("queue: the log panel shows what the run wrote",
    value.heading.includes("page check tiny") && value.log.includes("saved")
    && value.log.includes(tinyRecord) && value.closed === true, { heading: value.heading, closed: value.closed, log: value.log.slice(-200) });

  // Both of the panel's buttons redraw or remove the thing the focus is on. A keyboard that is dropped on the
  // document here has to cross the header, the theme buttons, the navigation and every row's actions to come
  // back, so Refresh keeps the focus it had and Close hands it to the row's own Log button.
  value = await evaluate(`
    const id = ${JSON.stringify(tinyId)};
    $("tr[data-job='" + id + "'] [data-action='log']").click();
    for (let i = 0; i < 300 && !$("[data-role='log-text']"); i++) await wait(100);
    const refresh = $("[data-role='refresh-log']");
    refresh.focus();
    const onRefresh = document.activeElement === refresh;
    refresh.click();
    for (let i = 0; i < 300 && !$("[data-role='log-text']"); i++) await wait(100);
    await wait(300);
    const held = document.activeElement;
    const afterRefresh = { role: held.getAttribute("data-role"), tag: held.tagName, replaced: held !== refresh };
    const close = $("[data-role='close-log']");
    close.focus();
    const onClose = document.activeElement === close;
    close.click();
    await wait(300);
    const back = document.activeElement;
    const afterClose = {
      action: back.getAttribute("data-action"), job: back.getAttribute("data-job"),
      tag: back.tagName, closed: !$("[data-role='log-text']")
    };
    return { onRefresh, afterRefresh, onClose, afterClose };
  `);
  check("queue: Refresh and Close of the log panel leave the keyboard where it can act, not on the document",
    value.onRefresh === true && value.afterRefresh.role === "refresh-log" && value.afterRefresh.replaced === true
    && value.onClose === true && value.afterClose.closed === true
    && value.afterClose.action === "log" && value.afterClose.job === tinyId, value);

  value = await evaluate(`
    const id = ${JSON.stringify(tinyId)};
    const at = () => $("tr[data-job='" + id + "'] [data-action='log']");
    const held = at();
    held.focus();
    const started = document.activeElement === held;
    queuePoll();
    await wait(900);
    const after = document.activeElement;
    const polled = { started, replaced: at() !== held, action: after.getAttribute("data-action"), job: after.getAttribute("data-job") };
    // and again the way a run that ends does it: the records are read again, which redraws the whole view
    const table = $("#queue-table");
    QUEUE.needRecords = true;
    queuePoll();
    for (let i = 0; i < 60 && $("#queue-table") === table; i++) await wait(100);
    await wait(300);
    const end = document.activeElement;
    return { polled, reread: { redrawn: $("#queue-table") !== table, action: end.getAttribute("data-action"), job: end.getAttribute("data-job") } };
  `);
  check("queue: a poll hands focus back to the action it redrew",
    value.polled.started === true && value.polled.replaced === true
    && value.polled.action === "log" && value.polled.job === tinyId
    && value.reread.redrawn === true && value.reread.action === "log" && value.reread.job === tinyId, value);

  // The tiny run's own spec, checked again now that its record is in the results directory. The service does not
  // run again what the directory already holds: a submission all of whose points are there is refused, not
  // queued, so the page has to say that here rather than call the point saved and leave the refusal to the press.
  value = await evaluate(`
    const id = ${JSON.stringify(tinyId)};
    $("tr[data-job='" + id + "'] [data-action='start']").click();
    for (let i = 0; i < 150 && location.hash !== "#configure"; i++) await wait(100);
    for (let i = 0; i < 150 && !$("#cfg-start"); i++) await wait(100);
    await wait(200);
    $("[data-role='check']").click();
    for (let i = 0; i < 300 && !$("#cfg-check-table"); i++) await wait(100);
    const out = {
      counts: text($("#cfg-check-counts")),
      statuses: $$("#cfg-check-table tbody [data-cell='status']").map(text),
      record: text($("#cfg-check-table tbody tr td:last-child")),
      name: CFG.spec.run.name
    };
    location.hash = "#queue";
    for (let i = 0; i < 150 && !$("#queue-table"); i++) await wait(100);
    await wait(300);
    return out;
  `);
  check("configure: a point the results directory already holds is said to be one this service will not run again",
    JSON.stringify(value.statuses) === JSON.stringify(["exists"]) && value.record === tinyRecord
    && /\b0 of 1 point can run\b/.test(value.counts) && /already in the results directory/.test(value.counts)
    && /does not run again what the results directory already holds/.test(value.counts)
    && /refused rather than queued/.test(value.counts) && !/already saved/.test(value.counts), value);

  value = await evaluate(`
    QUEUE.slowMs = 400;
    const keep = CREDENTIAL;
    CREDENTIAL = "not the credential this browser was given";
    queuePoll();
    for (let i = 0; i < 100 && !$("#queue-error [role='alert']"); i++) await wait(50);
    const first = $("#queue-error [role='alert']");
    const message = text(first);
    await wait(1600);
    const second = $("#queue-error [role='alert']");
    const kept = { same: Boolean(first) && first === second, connected: Boolean(second) && second.isConnected, rows: $$("#queue-table tbody tr").length };
    CREDENTIAL = keep;
    queuePoll();
    for (let i = 0; i < 100 && $("#queue-error [role='alert']"); i++) await wait(50);
    const cleared = !$("#queue-error [role='alert']");
    QUEUE.slowMs = 10000;
    return { message, kept, cleared, jobs: QUEUE.jobs.length };
  `);
  check("queue: a poll that keeps failing announces the same message once",
    /The queue could not be read/.test(value.message) && value.kept.same === true
    && value.kept.connected === true && value.kept.rows > 0
    && value.cleared === true && value.jobs > 0, value);

  // Use as start after a reload, on a job that left no record: the spec can only have come from the service.
  await reload();
  value = await evaluate(`
    const id = ${JSON.stringify(cancelId)};
    location.hash = "#queue";
    await settled("ready");
    for (let i = 0; i < 150 && !$("tr[data-job='" + id + "'] [data-action='start']"); i++) await wait(100);
    const at = $("tr[data-job='" + id + "'] [data-action='start']");
    const before = { held: Boolean(QUEUE.specs[id]), record: cell(id, "record"), disabled: at.disabled };
    at.click();
    for (let i = 0; i < 300 && location.hash !== "#configure"; i++) await wait(100);
    await wait(300);
    const spec = CFG.spec || {};
    return { ...before, hash: location.hash, key: CFG.startKey,
      name: spec.run && spec.run.name, seeds: ((spec.seeds && spec.seeds.model) || []).length };
  `);
  check("queue: after a reload, Use as start works for a job that left no record",
    value.held === false && value.record === "none" && value.disabled === false
    && value.hash === "#configure" && value.key === `job:${cancelId}`
    && value.name === "page check cancel" && value.seeds > 30, value);

  // Eleven columns used to push the actions off the side of the card; they must be on the screen at both widths.
  await evaluate(`location.hash = "#queue"; await wait(500); return true;`);
  await page.send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  const wide = await evaluate(`
    await wait(500);
    const scroll = $("#queue-table .scroll");
    const box = scroll.getBoundingClientRect();
    const buttons = $$("#queue-table tbody tr:first-child .q-actions button");
    const off = buttons.filter((node) => { const r = node.getBoundingClientRect(); return r.width === 0 || r.left < box.left - 1 || r.right > box.right + 1; });
    return { labels: buttons.map(text), off: off.map(text), columns: $$("#queue-table thead th").map(text),
      sideways: scroll.scrollWidth - scroll.clientWidth,
      page: document.documentElement.scrollWidth, view: document.documentElement.clientWidth };
  `);
  await shot("queue-1280.png");
  await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  const phone = await evaluate(`
    await wait(700);
    const edge = document.documentElement.clientWidth;
    const buttons = $$("#queue-table tbody tr:first-child .q-actions button");
    const off = buttons.filter((node) => { const r = node.getBoundingClientRect(); return r.width === 0 || r.left < -1 || r.right > edge + 1; });
    return { labels: buttons.map(text), off: off.map(text), page: document.documentElement.scrollWidth, view: edge };
  `);
  await shot("queue-phone.png");
  await page.send("Emulation.clearDeviceMetricsOverride");
  check("queue: every action is on the screen at 1280 px and at phone width, with no sideways scroll",
    wide.labels.includes("Log") && wide.labels.includes("Use as start") && wide.off.length === 0
    && wide.sideways <= 1 && wide.page <= wide.view + 1
    && phone.labels.length === wide.labels.length && phone.off.length === 0
    && phone.page <= phone.view + 1, { wide, phone });

  // A service that takes the request and never answers: the page gives up on its own and keeps asking.
  const heldUrls = await holdRequests("*/api/jobs*");
  value = await evaluate(`
    SERVICE_TIMEOUT_MS = 700;
    QUEUE.fastMs = 400;
    QUEUE.slowMs = 400;
    const id = ${JSON.stringify(tinyId)};
    const started = Date.now();
    $("tr[data-job='" + id + "'] [data-action='log']").click();
    let logError = "";
    for (let i = 0; i < 150 && !logError; i++) { await wait(100); logError = text($("#queue-log [role='alert']")); }
    const logMs = Date.now() - started;
    $("[data-role='close-log']").click();
    queuePoll();
    let queueError = "";
    for (let i = 0; i < 150 && !queueError; i++) { await wait(100); queueError = text($("#queue-error [role='alert']")); }
    const rows = $$("#queue-table tbody tr").length;
    return { logError, logMs, queueError, rows };
  `);
  const isPoll = (url) => /\/api\/jobs$/.test(url);
  const atError = heldUrls().filter(isPoll).length;
  // three seconds is between two and three of this check's poll rounds, so a queue that reschedules asks again
  const after = await evaluate(`
    await wait(3000);
    // an unreadable queue knows nothing about what the service holds, so it says nothing about it
    const jobs = QUEUE.jobs;
    const failed = QUEUE.error;
    QUEUE.jobs = [];
    queueDraw();
    const unknown = text($("#queue-table"));
    QUEUE.error = "";
    queueDraw();
    const empty = text($("#queue-table"));
    QUEUE.jobs = jobs;
    QUEUE.error = failed;
    queueDraw();
    return { unknown, empty, alert: Boolean($("#queue-error [role='alert']")) };
  `);
  const polls = heldUrls().filter(isPoll).length - atError;
  await stopAnswering();
  const back = await evaluate(`
    for (let i = 0; i < 150 && $("#queue-error [role='alert']"); i++) await wait(100);
    const state = { cleared: !$("#queue-error [role='alert']"), rows: $$("#queue-table tbody tr").length, jobs: QUEUE.jobs.length };
    SERVICE_TIMEOUT_MS = 30000;
    QUEUE.fastMs = 2000;
    QUEUE.slowMs = 10000;
    return state;
  `);
  check("queue: a request the service never answers is given up on, and the queue keeps asking",
    /The log could not be read/.test(value.logError) && /did not answer/.test(value.logError)
    && value.logMs < 5000 && /The queue could not be read/.test(value.queueError)
    && /did not answer/.test(value.queueError) && value.rows > 0 && after.alert === true
    && polls >= 2 && back.cleared === true && back.rows > 0,
    { logError: value.logError, logMs: value.logMs, queueError: value.queueError, rows: value.rows, alert: after.alert, polls, back });
  check("queue: a queue that could not be read does not say that nothing was submitted",
    !/No run has been submitted/.test(after.unknown) && /No run has been submitted/.test(after.empty),
    { unknown: after.unknown.slice(0, 120), empty: after.empty.slice(0, 120) });

  // Server mode, which this machine cannot run: there is no Unix socket here, and nothing but a kernel can say
  // which account is on the other end of one. So the part a Linux service plays is played from the protocol:
  // GET /api/session carries an account, a mode, the queue's limits, what this account may do and the point
  // limit, and the listing carries jobs of two accounts. Everything else goes on to the real service, with the
  // credential put back by this check, standing in for the socket that would have named the account. Every
  // request the page makes is recorded as it is paused, so what the page sends is checked, not only what it draws.
  const credential = await evaluate(`return CREDENTIAL;`);
  const serverStamp = new Date().toISOString();
  const ADA_WAITING = "a1a1a1a1a1a1";
  const BOB_WAITING = "b2b2b2b2b2b2";
  const BOB_RUNNING = "c3c3c3c3c3c3";
  const serverJob = (id, name, user, state) => ({
    id, kind: "run", name, user, state, start_now: false, submitted_utc: serverStamp,
    started_utc: state === "running" ? serverStamp : null, ended_utc: null, pid: null, exit_code: null,
    record: null, message: "", points_total: 1, progress: null,
  });
  const serverJobs = [
    serverJob(ADA_WAITING, "ada waiting", "ada", "waiting"),
    serverJob(BOB_WAITING, "bob waiting", "bob", "waiting"),
    serverJob(BOB_RUNNING, "bob running", "bob", "running"),
  ];
  // word for word what the service refuses a start-now with when the account is not one the extra slots are
  // kept for (START_NOW_REFUSED in src/eegbench/serve/app.py)
  const NO_EXTRA_SLOT = "refused: this service keeps its extra slots for named accounts, and yours is not one of "
    + "them; this job stays in the queue, or an administrator can start it now";
  const BOB_LOG = "this is what bob's run wrote";
  const session = {
    user: "ada", mode: "server", results_dir: "/srv/eegbench/runs", eegbench: serviceVersion,
    queue: { slots: 2, extra_slots: 1, start_now_starts_sooner: true },
    admin: false, may_start_now: true, sweep_points: 12,
  };
  let sessionStatus = 200;
  // A shared results directory that is still empty, and a service that cannot be reached at all: two states a
  // server-mode page is in on a real machine, driven here the same way the rest of server mode is.
  let emptyResults = false;
  let unreachable = false;
  const asked = await answerApi((params) => {
    const path = new URL(params.request.url).pathname;
    if (unreachable) return page.send("Fetch.failRequest", { requestId: params.requestId, errorReason: "ConnectionRefused" });
    if (path === "/api/session") {
      return sessionStatus === 200
        ? fulfil(params.requestId, 200, session)
        : fulfil(params.requestId, sessionStatus, { error: "this request carried no account" });
    }
    if (path === "/api/records" && emptyResults) {
      return fulfil(params.requestId, 200, {
        format: "eegbench-dashboard", version: 1, generated_utc: new Date().toISOString(), eegbench: serviceVersion,
        sources: [session.results_dir], unreadable: [], records: [], groups: [],
        pairs: [], clashes: [], without_folds: [], sweeps: [],
      });
    }
    if (path === "/api/jobs" && params.request.method === "GET") return fulfil(params.requestId, 200, { jobs: serverJobs });
    if (path === "/api/jobs/start-now") return fulfil(params.requestId, 422, { error: NO_EXTRA_SLOT });
    if (path === "/api/jobs/log") return fulfil(params.requestId, 200, { id: BOB_RUNNING, log: BOB_LOG });
    return passThrough(params, { "X-EEGBench-Session": credential });
  });
  await reload();
  value = await evaluate(`
    const state = await settled("ready");
    const meta = {};
    $$("#meta div").forEach((node) => { meta[text($("dt", node))] = text($("dd", node)); });
    let stored = "none";
    try { stored = window.localStorage.getItem("eegbench-service-credential") || "none"; } catch (e) { stored = "storage blocked"; }
    return { state, meta, all: text($("#meta")), stored, held: CREDENTIAL === null ? "none" : "a credential", mode: SERVICE_MODE };
  `);
  const header = value;
  check("server mode: the header names the account and the mode and says nothing about being signed in",
    value.state === "ready" && value.mode === "server" && value.meta.Account === "ada"
    && String(value.meta.Service).startsWith("server ") && /shared results and queue/.test(String(value.meta.Service))
    && !/sign/i.test(value.all), value);

  value = await evaluate(`
    location.hash = "#queue";
    for (let i = 0; i < 150 && !$("tr[data-job='${BOB_RUNNING}']"); i++) await wait(100);
    await wait(300);
    const acts = (id) => $$("tr[data-job='" + id + "'] .q-actions button").map((node) => node.getAttribute("data-action"));
    const rows = { mine: acts("${ADA_WAITING}"), other: acts("${BOB_WAITING}"), running: acts("${BOB_RUNNING}") };
    const who = text($("tr[data-job='${BOB_RUNNING}'] td:nth-child(3)"));
    $("tr[data-job='${BOB_RUNNING}'] [data-action='log']").click();
    for (let i = 0; i < 150 && !$("[data-role='log-text']"); i++) await wait(100);
    const log = text($("[data-role='log-text']"));
    $("[data-role='close-log']").click();
    await wait(200);
    const sooner = $("tr[data-job='${ADA_WAITING}'] [data-action='start-now']");
    const describedBy = sooner.getAttribute("aria-describedby");
    const description = describedBy ? text(document.getElementById(describedBy)) : "";
    return { rows, who, log, limits: text($("#queue-limits")), describedBy, description };
  `);
  const shared = value;
  await shot("server-queue.png");
  check("server mode: another account's job is readable and its Cancel is not offered",
    value.who === "bob" && value.log === BOB_LOG
    && JSON.stringify(value.rows.running) === JSON.stringify(["log", "start"])
    && !value.rows.other.includes("cancel") && value.rows.other.includes("log")
    && value.rows.mine.includes("cancel") && /runs 2 runs at once/.test(value.limits), value);
  // What an extra slot is and how many there are is in the limits line, and a title is not read out, so the
  // line is named as the button's description, the way the configure page names the point limit.
  check("server mode: Start now is described by the line that says how many extra slots there are",
    value.describedBy === "queue-limits" && /extra slot/.test(value.description)
    && value.description === value.limits, { describedBy: value.describedBy, description: value.description });

  value = await evaluate(`
    $("tr[data-job='${ADA_WAITING}'] [data-action='start-now']").click();
    for (let i = 0; i < 150 && !$("#queue-now [role='alert']"); i++) await wait(100);
    await wait(200);
    return { note: text($("#queue-now")), rows: $$("#queue-table tbody tr").length };
  `);
  const posts = asked().filter((one) => one.url === "/api/jobs/start-now");
  check("server mode: Start now is offered for this account's waiting job only, and sends the start-now route",
    JSON.stringify(shared.rows.mine) === JSON.stringify(["cancel", "start-now", "log", "start"])
    && !shared.rows.other.includes("start-now") && !shared.rows.running.includes("start-now")
    && posts.length === 1 && posts[0].method === "POST" && String(posts[0].body).includes(ADA_WAITING),
    { rows: shared.rows, posts });
  check("server mode: a refusal from a limit is shown in the service's own words",
    value.note.includes(NO_EXTRA_SLOT) && value.rows === serverJobs.length, value);

  const sentSoFar = asked();
  check("server mode: nothing the page sends carries the session credential, and none is kept",
    sentSoFar.length > 4 && sentSoFar.every((one) => one.credential === null)
    && header.stored === "none" && header.held === "none",
    { held: header.held, stored: header.stored, sent: sentSoFar.map((one) => `${one.method} ${one.url} ${one.credential === null ? "no credential" : "the credential"}`) });

  session.admin = true;
  value = await evaluate(`
    await loadFromService();
    await wait(400);
    const acts = (id) => $$("tr[data-job='" + id + "'] .q-actions button").map((node) => node.getAttribute("data-action"));
    return { other: acts("${BOB_WAITING}"), running: acts("${BOB_RUNNING}"), mine: acts("${ADA_WAITING}") };
  `);
  check("server mode: an administrator is offered Cancel on another account's job",
    value.running.includes("cancel") && value.other.includes("cancel")
    && value.other.includes("start-now") && value.mine.includes("cancel"), value);

  session.admin = false;
  session.may_start_now = false;
  value = await evaluate(`
    await loadFromService();
    await wait(400);
    const acts = (id) => $$("tr[data-job='" + id + "'] .q-actions button").map((node) => node.getAttribute("data-action"));
    const rows = { mine: acts("${ADA_WAITING}"), other: acts("${BOB_WAITING}") };
    const limits = text($("#queue-limits"));
    const drawn = await configure();
    return { rows, limits, drawn, now: Boolean($("[data-role='start-now']")), submit: text($("[data-role='queue']")),
      said: $$("#app .note").map(text).filter((line) => /extra slots/.test(line)) };
  `);
  check("server mode: Start now is left out where this account may not use it, and the page says why",
    value.drawn === true && value.now === false && value.submit === "Add to queue"
    && value.said.length === 1 && /waits its turn/.test(value.said[0])
    && !value.rows.mine.includes("start-now") && !value.rows.other.includes("start-now")
    && value.rows.mine.includes("cancel"), value);
  // The queue page's own line said Start now may take an extra slot, to an account that is offered Start now
  // nowhere on that page; it now says whose the extra slots are, which is what the configure page says too.
  check("server mode: the queue's limits line does not offer Start now to an account that may not use it",
    /runs 2 runs at once/.test(value.limits) && !/Start now may take/.test(value.limits)
    && /accounts it names/.test(value.limits), { limits: value.limits });

  value = await evaluate(`
    await configure();
    const add = (path, from, count) => {
      $("[data-sweep='" + path + "']").click();
      for (let i = 0; i < count; i++) {
        $("[data-axis-input='" + path + "']").value = String(from + i);
        $("[data-axis-add='" + path + "']").click();
      }
    };
    add("model.n_estimators", 61, 3);
    add("dataset.seed", 1, 3);
    await wait(400);
    const over = { limit: LOAD.session.sweep_points, points: text($("#cfg-points")), note: text($("#cfg-limit")),
      hidden: $("#cfg-limit").hidden, disabled: $("[data-role='queue']").disabled };
    $("[data-axis-stop='dataset.seed']").click();
    $("[data-axis-stop='model.n_estimators']").click();
    await wait(300);
    return { over, back: { points: text($("#cfg-points")), hidden: $("#cfg-limit").hidden } };
  `);
  await shot("server-configure.png");
  check("configure: the point limit is the one the session carries, not a number written into the page",
    value.over.limit === 12 && value.over.points === "16 points (over the limit of 12)"
    && /at most 12 points/.test(value.over.note) && value.over.hidden === false
    && value.over.disabled === true && value.back.points === "1 point" && value.back.hidden === true, value);

  // Slots with no extra slots: runs wait, and nothing can start one sooner. The two pages used to say different
  // things here, because the configure page asked whether Start now would move a run and told the answer as
  // whether a run waits at all. Both now read the same two numbers out of the same session.
  session.may_start_now = true;
  session.queue = { slots: 2, extra_slots: 0, start_now_starts_sooner: false };
  value = await evaluate(`
    location.hash = "#queue";
    await wait(200);
    await loadFromService();
    await wait(400);
    const limits = text($("#queue-limits"));
    const drawn = await configure();
    return { limits, drawn, submit: text($("[data-role='queue']")), now: Boolean($("[data-role='start-now']")),
      said: $$("#app .note").map(text).filter((line) => /start sooner|waits its turn/.test(line)) };
  `);
  check("server mode: with slots and no extra slots, Configure and Queue say the same true thing about waiting",
    /runs 2 runs at once/.test(value.limits) && /nothing may start beyond them/.test(value.limits)
    && value.drawn === true && value.now === false && value.submit === "Add to queue"
    && value.said.length === 1 && /runs 2 runs at once/.test(value.said[0])
    && /keeps no extra slots/.test(value.said[0]) && /waits its turn/.test(value.said[0]), value);

  // The first day of a shared service: the results directory is empty, and the configure page is where the
  // first run of all is submitted from.
  session.queue = { slots: 2, extra_slots: 1, start_now_starts_sooner: true };
  emptyResults = true;
  value = await evaluate(`
    location.hash = "#runs";
    await loadFromService();
    await wait(300);
    const runs = text($("#app"));
    const drawn = await configure();
    const cfg = { drawn, heading: text($("#app h1")) };
    location.hash = "#queue";
    for (let i = 0; i < 150 && !$("#queue-table"); i++) await wait(100);
    await wait(200);
    return { runs, cfg, queue: { table: Boolean($("#queue-table")), heading: text($("#app h1")) }, records: RECORDS.length };
  `);
  await shot("server-empty-configure.png");
  check("server mode: an empty shared results directory does not shut the first run out of Configure and Queue",
    value.records === 0 && value.cfg.drawn === true && value.cfg.heading === "Configure"
    && value.queue.table === true && value.queue.heading === "Queue"
    && value.runs.startsWith("No records yet."), value);
  emptyResults = false;

  // Server mode never printed a link anyone can open, so being told to open the new one is being told to do
  // something that does not exist. What is the reader's own to check is the forward their page came over.
  unreachable = true;
  value = await evaluate(`
    location.hash = "#runs";
    await loadFromService();
    await settled("failed");
    await wait(300);
    return { app: text($("#app")), mode: SERVICE_MODE };
  `);
  await shot("server-unreachable.png");
  check("server mode: an unreachable service is not told to open a link it never printed",
    value.mode === "server" && value.app.startsWith("Can't reach the service.")
    && /SSH forward/.test(value.app) && !/printed/.test(value.app) && !/eegbench serve/.test(value.app), value);
  unreachable = false;
  await evaluate(`await loadFromService(); await settled("ready"); await wait(200); return true;`);

  sessionStatus = 401;
  value = await evaluate(`
    location.hash = "#runs";
    await wait(300);
    await loadFromService();
    await settled("failed");
    await wait(300);
    return { app: text($("#app")), meta: text($("#meta")) };
  `);
  await shot("server-unidentified.png");
  check("server mode: a request the service could not put an account to is not told to open a printed link",
    value.app.startsWith("This connection was not identified.") && /SSH forward/.test(value.app)
    && !/printed/.test(value.app) && !/sign/i.test(value.app) && !value.meta.includes("Account"), value);

  // Everything the page asks for after the session waits on the mode, because what a request may carry depends
  // on it. A session that does not say which mode it is left the page reading for ever with nothing said; it is
  // now an answer that did not arrive whole, and Try again asks for it again.
  sessionStatus = 200;
  delete session.mode;
  await reload();
  value = await evaluate(`
    await settled("failed");
    await wait(300);
    const app = text($("#app"));
    const retry = Boolean(button("Try again"));
    location.hash = "#configure";
    await wait(400);
    return { app, retry, configure: text($("#app")), started: Boolean($("#cfg-start")), mode: SERVICE_MODE };
  `);
  await shot("server-no-mode.png");
  check("session: a session that does not say its mode is reported rather than waited on for ever",
    value.mode === null && value.app.startsWith("This service's answer was incomplete.")
    && /did not say whether/.test(value.app) && value.retry && value.started === false
    && value.configure.startsWith("This service's answer was incomplete."), value);

  await evaluate(`if (QUEUE.timer) { clearTimeout(QUEUE.timer); QUEUE.timer = null; } QUEUE.round += 1; return true;`);
  await stopAnswering();

  check("no script errors on any page", errors.length === 0, errors);

  page.close();
  const version = await (await fetch(`http://127.0.0.1:${chrome.port}/json/version`, { signal: AbortSignal.timeout(STEP_MS) })).json();
  const browser = connect(version.webSocketDebuggerUrl);
  await browser.ready;
  browser.send("Browser.close").catch(() => {});
  await sleep(300);
  browser.close();
}

try {
  await main();
} catch (error) {
  console.log(`ERROR ${error && error.stack ? error.stack : error}`);
  process.exitCode = 2;
}
clearTimeout(deadline);
stopChildren();
await removeProfile();
printResults();
if (process.exitCode !== 2) process.exitCode = results.length > 0 && results.every((result) => result.ok) ? 0 : 1;
