/**
 * Unit tests for ds41-serve (ds41-fast) detection and metrics.
 */
import { test, mock } from "node:test";
import { strict as assert } from "node:assert";
import { LlmProbe } from "../LlmProbe.js";
import { readServerGenerationTokens } from "../LlmStreaming.js";

// Real `GET /metrics` output from ds41-serve (ds41-fast, ABI v3) after one
// non-streaming chat completion (111 prompt tokens, 4 emitted tokens).
const DS41_METRICS = `# TYPE ds41_steps_total counter
ds41_steps_total 4
# TYPE ds41_draft_tokens_total counter
ds41_draft_tokens_total 0
# TYPE ds41_accepted_tokens_total counter
ds41_accepted_tokens_total 0
# TYPE ds41_emitted_tokens_total counter
ds41_emitted_tokens_total 4
# TYPE ds41_prefill_tokens_total counter
ds41_prefill_tokens_total 111
# TYPE ds41_cached_tokens_total counter
ds41_cached_tokens_total 0
# TYPE ds41_spec_slot_steps_total counter
ds41_spec_slot_steps_total 0
# TYPE ds41_sam_accepted_total counter
ds41_sam_accepted_total 0
# TYPE ds41_prefix_cache_hits counter
ds41_prefix_cache_hits 0
# TYPE ds41_prefix_cache_misses counter
ds41_prefix_cache_misses 1
# TYPE ds41_avg_accepted_drafts_per_step gauge
ds41_avg_accepted_drafts_per_step 0.000000
# TYPE ds41_avg_emitted_tokens_per_step gauge
ds41_avg_emitted_tokens_per_step 1.000000
# TYPE ds41_active_slots gauge
ds41_active_slots 0
# TYPE ds41_slots_total gauge
ds41_slots_total 16
# TYPE ds41_queue_depth gauge
ds41_queue_depth 0
# TYPE ds41_kv_used_tokens gauge
ds41_kv_used_tokens 0
# TYPE ds41_kv_pool_tokens gauge
ds41_kv_pool_tokens 2097152
`;

// The model card of the same server (`GET /v1/models`).
const DS41_MODEL = {
  id: "deepseek-v4.1-flash-1214",
  object: "model",
  owned_by: "ds41",
  max_model_len: 1048576,
};

function advance(txt, changes) {
  let out = txt;
  for (const [name, value] of Object.entries(changes)) {
    const esc = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`^${esc} .*$`, "m");
    assert.ok(re.test(out), `fixture has no series ${name}`);
    out = out.replace(re, `${name} ${value}`);
  }
  return out;
}

/** A fake ds41-serve: /v1/models and /metrics answer; /slots and /api/tags do not exist. */
function ds41ServerFetch({ metrics, model = DS41_MODEL, requested = [] }) {
  return async (url) => {
    const u = String(url);
    requested.push(u);
    if (u.endsWith("/v1/models")) {
      return { ok: true, status: 200, json: async () => ({ object: "list", data: [model] }) };
    }
    if (u.endsWith("/metrics")) {
      const body = metrics();
      if (body == null) return { ok: false, status: 404, json: async () => ({}), text: async () => "" };
      return { ok: true, status: 200, text: async () => body };
    }
    return { ok: false, status: 404, json: async () => ({}), text: async () => "" };
  };
}

test("_detectServerType: owned_by ds41 → ds41, not ds4 or the vLLM default", async () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._fetch = ds41ServerFetch({ metrics: () => DS41_METRICS });
  await probe._detectServerType();
  assert.equal(probe.backendType, "ds41");
});

test("_detectServerType: a ds41-serve without owned_by is recognised from its ds41_* series", async () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._fetch = ds41ServerFetch({
    metrics: () => DS41_METRICS,
    model: { id: "deepseek-v4.1-flash-1214", object: "model", max_model_len: 1048576 },
  });
  await probe._detectServerType();
  assert.equal(probe.backendType, "ds41");
});

test("_detectServerType: a known ds41 lane is not re-probed for llama.cpp /slots", async () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe.backendType = "ds41";
  const requested = [];
  probe._fetch = ds41ServerFetch({ metrics: () => DS41_METRICS, requested });
  await probe._detectServerType();
  assert.equal(probe.backendType, "ds41");
  assert.equal(requested.some((u) => u.endsWith("/slots")), false);
});

test("_metricsLookLikeDs41: matches ds41 series, rejects other engines' text", () => {
  assert.equal(LlmProbe._metricsLookLikeDs41(DS41_METRICS), true);
  assert.equal(LlmProbe._metricsLookLikeDs41("vllm:generation_tokens_total 10"), false);
  assert.equal(LlmProbe._metricsLookLikeDs41("ds4_tokens_decoded_total 10"), false);
  // A same-named series from another exporter with no line start is not a match.
  assert.equal(LlmProbe._metricsLookLikeDs41("other ds41_emitted_tokens_total 1"), false);
});

test("_applyDs41Metrics: the first sample seeds the baseline, lifetime totals are not one interval's work", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics(DS41_METRICS, 1_700_000_000);
  assert.equal(probe.totalOutputTokens, 4);
  assert.equal(probe.totalPromptTokens, 111);
  assert.equal(probe.totalCachedTokens, 0);
  assert.equal(probe.generationTps, 0);
  assert.equal(probe.prefillTps, 0);
  assert.equal(probe.measurementValid, true);
});

test("_applyDs41Metrics: decode tok/s is the emitted-token delta over the interval, idle reads 0", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics(DS41_METRICS, 1_700_000_000);

  probe._applyDs41Metrics(advance(DS41_METRICS, { ds41_emitted_tokens_total: 104 }), 2);
  assert.equal(probe.generationTps, 50); // (104-4)/2
  assert.equal(probe.totalOutputTokens, 104);

  probe._applyDs41Metrics(advance(DS41_METRICS, { ds41_emitted_tokens_total: 104 }), 2);
  assert.equal(probe.generationTps, 0); // a measured zero, not an unknown
});

test("_applyDs41Metrics: the prefill split uses the computed counter, parked-prefix hits are not prefill work", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics(DS41_METRICS, 1_700_000_000);
  // 3600 prompt tokens came from the parked prefix cache, 4000 ran through prefill, over 2 s.
  probe._applyDs41Metrics(
    advance(DS41_METRICS, {
      ds41_emitted_tokens_total: 104,
      ds41_prefill_tokens_total: 4111,
      ds41_cached_tokens_total: 3600,
    }),
    2
  );
  assert.equal(probe.cachedPrefillTps, 1800); // 3600/2
  assert.equal(probe.uncachedPrefillTps, 2000); // 4000/2
  assert.equal(probe.prefillTps, 2000); // the windowed rate is the computed share alone
  assert.equal(probe.totalPromptTokens, 7711); // computed + cached
  assert.equal(probe.totalCachedTokens, 3600);
  // The hit share of the prompt: 3600 / (3600 + 4111).
  assert.ok(Math.abs(probe.prefixCacheHitRate - 3600 / 7711) < 1e-4, String(probe.prefixCacheHitRate));

  // Idle poll: both sides of the split and the windowed rate fall back to a measured 0.
  probe._applyDs41Metrics(
    advance(DS41_METRICS, {
      ds41_emitted_tokens_total: 104,
      ds41_prefill_tokens_total: 4111,
      ds41_cached_tokens_total: 3600,
    }),
    2
  );
  assert.equal(probe.cachedPrefillTps, 0);
  assert.equal(probe.uncachedPrefillTps, 0);
  assert.equal(probe.prefillTps, 0);
});

test("_applyDs41Metrics: a resident request without its first token yet reads as prefilling, then decoding", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics(advance(DS41_METRICS, { ds41_active_slots: 1, ds41_queue_depth: 2 }), 1_700_000_000);
  assert.equal(probe.requestsRunning, 1);
  assert.equal(probe.requestsWaiting, 2);
  assert.equal(probe.slotsActive, 1);
  probe._applyDs41Metrics(advance(DS41_METRICS, { ds41_active_slots: 1, ds41_queue_depth: 2 }), 2);
  assert.equal(probe.prefillActive, true); // running > 0 and no emitted delta yet
  assert.equal(probe.decodeActive, false);

  probe._applyDs41Metrics(
    advance(DS41_METRICS, { ds41_active_slots: 1, ds41_emitted_tokens_total: 24 }),
    2
  );
  assert.equal(probe.prefillActive, false);
  assert.equal(probe.decodeActive, true);
  assert.equal(probe.generationTps, 10); // (24-4)/2
});

test("_applyDs41Metrics: slots, queue, KV pool, prefix-cache counters, steps and MTP acceptance", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics(
    advance(DS41_METRICS, {
      ds41_active_slots: 3,
      ds41_queue_depth: 1,
      ds41_kv_used_tokens: 524288,
      ds41_draft_tokens_total: 125366,
      ds41_accepted_tokens_total: 68145,
      ds41_prefix_cache_hits: 7,
      ds41_prefix_cache_misses: 3,
      ds41_steps_total: 900,
    }),
    1_700_000_000
  );
  assert.equal(probe.slotsTotal, 16); // from the engine's own slots gauge
  assert.equal(probe.slotsActive, 3);
  assert.equal(probe.requestsWaiting, 1);
  assert.equal(probe.kvCacheUsage, 0.25); // 524288 / 2097152
  assert.equal(probe.kvCacheTokens, 2097152);
  assert.equal(probe.kvCacheTokensAvailable, 2097152 - 524288);
  assert.equal(probe.kvCacheUsageBasis, "pool");
  assert.equal(probe.mtpAcceptanceRate, 0.5436); // 68145 / 125366
  assert.equal(probe.mtpDraftedTotal, 125366);
  assert.equal(probe.mtpAcceptedTotal, 68145);
  assert.equal(probe.prefixCacheHitsTotal, 7);
  assert.equal(probe.prefixCacheQueriesTotal, 10);
  assert.equal(probe.decodeRoundsTotal, 900);
  // ds41-serve publishes no latency histograms or preemption counter: unreported, not 0.
  assert.equal(probe.ttftP95Seconds, null);
  assert.equal(probe.e2eP95Seconds, null);
  assert.equal(probe.itlP95Seconds, null);
  assert.equal(probe.preemptionsTotal, null);
});

test("_applyDs41Metrics: a missing pool gauge leaves KV use unmeasured, not 0%", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  const body = DS41_METRICS.split("\n")
    .filter((line) => !line.startsWith("ds41_kv_pool_tokens"))
    .join("\n");
  probe._applyDs41Metrics(body, 1_700_000_000);
  assert.equal(probe.kvCacheUsage, null);
  assert.equal(probe.kvCacheTokens, null);
});

test("_applyDs41Metrics: a body without the token counters is unmeasured, not zero", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics("ds41_slots_total 16\nds41_active_slots 2\n", 2);
  assert.equal(probe.measurementValid, false);
  assert.equal(probe.measurementError, "metrics had no ds41 token counters");
  assert.equal(probe.slotsTotal, 16); // the gauges the body carries are still read
  assert.equal(probe.slotsActive, 2);
});

test("_applyDs41Metrics: a missing cached counter clears the split instead of keeping a stale rate", () => {
  const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
  probe._applyDs41Metrics(DS41_METRICS, 1_700_000_000);
  probe._applyDs41Metrics(
    advance(DS41_METRICS, { ds41_emitted_tokens_total: 104, ds41_prefill_tokens_total: 4111, ds41_cached_tokens_total: 3600 }),
    2
  );
  assert.equal(probe.cachedPrefillTps, 1800);
  const withoutCached = DS41_METRICS.replace(/^ds41_cached_tokens_total .*$/m, "");
  probe._applyDs41Metrics(advance(withoutCached, { ds41_emitted_tokens_total: 124, ds41_prefill_tokens_total: 4211 }), 2);
  assert.equal(probe.measurementValid, true);
  assert.equal(probe.cachedPrefillTps, null);
  assert.equal(probe.uncachedPrefillTps, null);
  assert.equal(probe.prefillTps, 50); // (4211-4111)/2
  assert.equal(probe.totalPromptTokens, 4211); // no cached share reported
});

test("probe(): a ds41-serve reports its engine, slots, KV pool and live decode", async () => {
  mock.timers.enable({ apis: ["Date"], now: 1_700_000_000_000 });
  try {
    let metrics = DS41_METRICS;
    const requested = [];
    const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
    probe._fetch = ds41ServerFetch({ metrics: () => metrics, requested });

    const first = await probe.probe();
    assert.equal(first.backend, "ds41");
    assert.equal(first.modelId, "deepseek-v4.1-flash-1214");
    assert.equal(first.contextLength, 1048576);
    assert.equal(first.slotsTotal, 16);
    assert.equal(first.slotsActive, 0);
    assert.equal(first.kvCacheUsage, 0);
    assert.equal(first.kvCacheTokens, 2097152);
    assert.equal(first.generationTps, 0); // seeds the baseline
    assert.equal(first.measurementValid, true);

    mock.timers.tick(2000);
    metrics = advance(DS41_METRICS, {
      ds41_emitted_tokens_total: 104,
      ds41_prefill_tokens_total: 4111,
      ds41_cached_tokens_total: 3600,
      ds41_active_slots: 3,
      ds41_queue_depth: 1,
      ds41_kv_used_tokens: 524288,
    });
    const second = await probe.probe();
    assert.equal(second.backend, "ds41");
    assert.equal(second.generationTps, 50);
    assert.equal(second.prefillTps, 2000);
    assert.equal(second.cachedPrefillTps, 1800);
    assert.equal(second.uncachedPrefillTps, 2000);
    assert.equal(second.slotsActive, 3);
    assert.equal(second.slotsTotal, 16);
    assert.equal(second.requestsRunning, 3);
    assert.equal(second.requestsWaiting, 1);
    assert.equal(second.kvCacheUsage, 0.25);
    assert.equal(second.decodeActive, true);
    assert.equal(second.totalOutputTokens, 104);
    assert.equal(second.totalPromptTokens, 7711);
    assert.equal(second.totalCachedTokens, 3600);
  } finally {
    mock.timers.reset();
  }
});

test("probe(): a failed /metrics read is unmeasured and the server stays ds41", async () => {
  mock.timers.enable({ apis: ["Date"], now: 1_700_000_000_000 });
  try {
    let metrics = DS41_METRICS;
    const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
    probe._fetch = ds41ServerFetch({ metrics: () => metrics });
    await probe.probe();
    mock.timers.tick(2000);
    metrics = null; // the metrics endpoint is off
    const failed = await probe.probe();
    assert.equal(failed.backend, "ds41");
    assert.equal(failed.measurementValid, false);
    assert.equal(failed.generationTps, 0);
    assert.equal(failed.slotsTotal, 16); // the slots were read while the metrics were up

    // The next good scrape re-seeds; the one after measures.
    mock.timers.tick(2000);
    metrics = advance(DS41_METRICS, { ds41_emitted_tokens_total: 104 });
    assert.equal((await probe.probe()).generationTps, 0);
    mock.timers.tick(2000);
    metrics = advance(DS41_METRICS, { ds41_emitted_tokens_total: 504 });
    assert.equal((await probe.probe()).generationTps, 200);
  } finally {
    mock.timers.reset();
  }
});

test("probe(): a lane first labelled vLLM is re-labelled ds41 from owned_by and from its /metrics", async () => {
  mock.timers.enable({ apis: ["Date"], now: 1_700_000_000_000 });
  try {
    // owned_by self-heal: the probe was labelled vLLM before the card was read.
    const probe = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
    probe.backendType = "vllm";
    probe._fetch = ds41ServerFetch({ metrics: () => DS41_METRICS });
    const snap = await probe.probe();
    assert.equal(snap.backend, "ds41");
    assert.equal(snap.slotsTotal, 16);

    // Metrics signature: an older ds41-serve with no owned_by still lands on ds41.
    const legacy = new LlmProbe({ lanIp: "127.0.0.1" }, 8199);
    legacy.backendType = "vllm";
    legacy._fetch = ds41ServerFetch({
      metrics: () => DS41_METRICS,
      model: { id: "deepseek-v4.1-flash-1214", object: "model", max_model_len: 1048576 },
    });
    const legacySnap = await legacy.probe();
    assert.equal(legacySnap.backend, "ds41");
    assert.equal(legacySnap.measurementValid, true);
  } finally {
    mock.timers.reset();
  }
});

test("readServerGenerationTokens: ds41 emitted-token counter from /metrics", async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u.endsWith("/metrics")) return { ok: true, status: 200, text: async () => DS41_METRICS };
    return { ok: false, status: 404, json: async () => ({}), text: async () => "" };
  };
  try {
    assert.equal(await readServerGenerationTokens("http://127.0.0.1:8199"), 4);
  } finally {
    globalThis.fetch = realFetch;
  }
});
