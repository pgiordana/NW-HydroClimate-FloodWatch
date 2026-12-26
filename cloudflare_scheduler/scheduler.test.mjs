import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import worker from "./src/index.js";

const config = readFileSync(new URL("./wrangler.toml", import.meta.url), "utf8");
const crons = JSON.parse(config.match(/^crons = (.+)$/m)[1]);
const env = { GITHUB_ACTIONS_TOKEN: "test" };
const example = day => ({
  issue_date: day, in_core_season: true, model_inference_performed: true,
  scientific_beta_interpretation: true,
  receptors: Array.from({length: 20}, (_, i) => ({
    receptor_id: String(i), probability_24h: 0, probability_48h: 0.1, probability_72h: 1
  }))
});

async function tick(iso, data, status = "completed", code = 204) {
  let dispatches = 0;
  let operation;
  const previous = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    if (url.startsWith("https://nw-floodwatch.pages.dev/data/latest.json?")) {
      assert.equal(init.headers.Authorization, undefined);
      return Response.json(data);
    }
    assert.ok(url.startsWith("https://api.github.com/repos/pgiordana/NW-HydroClimate-FloodWatch/actions/workflows/nw-floodwatch-daily.yml/"));
    if (url.includes("/runs?")) return Response.json({workflow_runs:[{created_at: iso, status}]});
    assert.ok(url.endsWith("/dispatches"));
    assert.equal(init.method, "POST");
    assert.deepEqual(JSON.parse(init.body), {ref:"main"});
    dispatches += 1;
    return new Response(null, {status:code});
  };
  try {
    await worker.scheduled({scheduledTime: Date.parse(iso)}, env, {waitUntil(p) {operation = p;}});
    await operation;
    return dispatches;
  } finally { globalThis.fetch = previous; }
}

for (const [day, expected] of [
  ["2026-12-26", ["09:17", "10:00", "11:30", "13:00"]],
  ["2027-03-28", ["08:17", "09:00", "10:30", "12:00"]],
  ["2027-09-10", ["08:17", "09:00", "10:30", "12:00"]],
  ["2027-10-31", ["09:17", "10:00", "11:30", "13:00"]],
]) {
  test("Exactly four Rome dispatch opportunities on " + day, async () => {
    const actual = [];
    for (const cron of crons) {
      const [m, hours, dom, month, dow] = cron.split(" ");
      assert.deepEqual([dom, month, dow], ["*", "*", "*"]);
      for (const hour of hours.split(",")) {
        const utc = hour.padStart(2, "0") + ":" + m.padStart(2, "0");
        if (await tick(day + "T" + utc + ":00Z", {})) actual.push(utc);
      }
    }
    assert.deepEqual(actual.sort(), expected);
  });
}

test("Retry a blocked or incomplete bulletin but never duplicate a pending run", async () => {
  const day = "2026-12-26";
  const iso = day + "T11:30:00Z";
  const data = example(day);
  assert.equal(await tick(iso, data), 0);
  assert.equal(await tick(iso, {...data, scientific_beta_interpretation:false}), 1);
  data.receptors[4].probability_48h = null;
  assert.equal(await tick(iso, data), 1);
  for (const s of ["queued","waiting","in_progress"]) assert.equal(await tick(iso, data, s), 0);
  await assert.rejects(tick(iso, data, "completed", 403), /403/);
  assert.equal(await tick("2027-02-01T10:00:00Z", {issue_date:"2027-02-01",in_core_season:false}), 0);
});

test("The public HTTP route cannot dispatch", async () => {
  const previous = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    assert.ok(!init.method || init.method === "GET");
    return Response.json({workflow_runs:[]});
  };
  try {
    const response = await worker.fetch(new Request("https://example.org/?check=1"), env);
    assert.equal(response.status, 200);
    assert.deepEqual((await response.json()).target_local_times, ["10:17","11:00","12:30","14:00"]);
  } finally { globalThis.fetch = previous; }
});
