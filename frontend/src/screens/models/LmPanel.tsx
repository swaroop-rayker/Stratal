// SCR-11 Language Model Try it (Generate) & Held-out BPB Evaluation (LLM-6.1, EVAL-1.7, M17-language_v1 Frame D).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { ApiError } from "../../api/client";
import { ErrorState } from "../../components/states";
import { Badge, Button, Skeleton } from "../../components/ui";

interface GenerateResult {
  version_id: string;
  device: string;
  fallback_reason: string | null;
  prompt_tokens: number;
  generated_tokens: number;
  text: string;
  tokens_per_s: number;
  load_ms: number | null;
  total_ms: number;
  stopped_by: string;
  used_kv_cache: boolean;
}

interface LmSystem {
  version_id: string;
  label: string;
  parameters: number;
  tokenizer_kind: string | null;
  vocab_size: number;
  test_loss: number;
  perplexity: number;
  bpb: number;
  tokens_per_s: number;
  peak_vram_reserved_mb: number;
  router_health: {
    num_experts: number;
    expert_entropy: number;
    dead_experts: number;
    status: string;
  } | null;
}

interface LmSample {
  index: number;
  prompt: string;
  reference: string;
  outputs: Record<string, string>;
}

interface LmReportBody {
  kind: "lm_eval";
  best_version_id: string;
  systems: LmSystem[];
  samples: LmSample[];
}

interface ReportListResponse {
  items: { id: number; kind: string; report: Record<string, unknown>; created_at: string }[];
  building: { id: string; state: string } | null;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let problem: Record<string, unknown> = { title: res.statusText, status: res.status };
    try {
      problem = (await res.json()) as Record<string, unknown>;
    } catch {
      // ignore
    }
    throw new ApiError(problem as never);
  }
  return (await res.json()) as T;
}

export function LmPanel({ versionId }: { versionId: string | null }) {
  const [prompt, setPrompt] = useState("In 1924, the observatory published a catalogue of");
  const [maxNewTokens, setMaxNewTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.95);
  const [repPenalty, setRepPenalty] = useState(1.1);
  const [seed, setSeed] = useState("");

  const gen = useMutation<GenerateResult>({
    mutationFn: () => {
      if (!versionId) throw new Error("No version selected");
      const body: Record<string, unknown> = {
        prompt,
        max_new_tokens: maxNewTokens,
        temperature,
        top_k: topK,
        top_p: topP,
        repetition_penalty: repPenalty,
      };
      if (seed.trim() !== "") body.seed = Number(seed);
      return fetchJson<GenerateResult>(`/api/v1/models/${encodeURIComponent(versionId)}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    },
  });

  return (
    <div style={{ display: "grid", gap: "var(--sp-3)" }}>
      <section className="card" aria-label="Try it — Generate">
        <h2>
          Try it — Generate
          <span className="spacer" />
          {versionId ? (
            <span className="mono" style={{ fontWeight: 400, fontSize: "var(--fs-11)", color: "var(--text-secondary)" }}>
              {versionId}
            </span>
          ) : null}
        </h2>
        {!versionId ? (
          <span className="note2">No trained version with weights on disk.</span>
        ) : (
          <div style={{ display: "grid", gap: "var(--sp-2)" }}>
            <label htmlFor="lm-prompt" className="sub">
              Prompt
            </label>
            <textarea
              id="lm-prompt"
              className="input"
              rows={2}
              style={{ width: "100%", height: "auto", padding: "var(--sp-2)" }}
              value={prompt}
              onChange={(e) => {
                setPrompt(e.target.value);
              }}
            />
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
              <label className="sub" style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                max_new_tokens
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  type="number"
                  min={1}
                  max={512}
                  value={maxNewTokens}
                  onChange={(e) => {
                    setMaxNewTokens(Number(e.target.value));
                  }}
                />
              </label>
              <label className="sub" style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                temperature
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  type="number"
                  step={0.1}
                  min={0}
                  max={2}
                  value={temperature}
                  onChange={(e) => {
                    setTemperature(Number(e.target.value));
                  }}
                />
              </label>
              <label className="sub" style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                top_k
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  type="number"
                  min={0}
                  max={200}
                  value={topK}
                  onChange={(e) => {
                    setTopK(Number(e.target.value));
                  }}
                />
              </label>
              <label className="sub" style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                top_p
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={1}
                  value={topP}
                  onChange={(e) => {
                    setTopP(Number(e.target.value));
                  }}
                />
              </label>
              <label className="sub" style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                rep_penalty
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  type="number"
                  step={0.05}
                  min={1}
                  max={2}
                  value={repPenalty}
                  onChange={(e) => {
                    setRepPenalty(Number(e.target.value));
                  }}
                />
              </label>
              <label className="sub" style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                seed
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  placeholder="optional"
                  value={seed}
                  onChange={(e) => {
                    setSeed(e.target.value);
                  }}
                />
              </label>
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <Button
                variant="primary"
                size="sm"
                disabled={!prompt.trim() || gen.isPending}
                onClick={() => {
                  gen.mutate();
                }}
              >
                {gen.isPending ? "Generating…" : "Generate"}
              </Button>
            </div>
            {gen.isError ? (
              <ErrorState error={gen.error} title="Generation failed" />
            ) : gen.data ? (
              <div>
                {gen.data.fallback_reason ? (
                  <div className="notice" role="status" style={{ marginBottom: "var(--sp-2)" }}>
                    <span>
                      <b>CPU fallback:</b> {gen.data.fallback_reason}
                    </span>
                  </div>
                ) : null}
                <div
                  style={{
                    padding: "var(--sp-3)",
                    background: "var(--surface-sunken)",
                    border: "var(--bw) solid var(--border)",
                    borderRadius: "var(--r-md)",
                    whiteSpace: "pre-wrap",
                    fontSize: "var(--fs-13)",
                  }}
                >
                  <strong style={{ color: "var(--accent)" }}>{prompt}</strong>
                  {gen.data.text}
                </div>
                <div className="sub mono" style={{ marginTop: "var(--sp-2)", display: "flex", gap: "var(--sp-2)", flexWrap: "wrap" }}>
                  <Badge tone="ok">
                    {gen.data.device.toUpperCase()}
                    {gen.data.used_kv_cache ? " · KV-cache" : ""}
                  </Badge>
                  <span>
                    {gen.data.generated_tokens} tok · {gen.data.tokens_per_s} tok/s
                  </span>
                  <span>
                    total {gen.data.total_ms} ms · {gen.data.stopped_by}
                  </span>
                </div>
              </div>
            ) : null}
          </div>
        )}
      </section>

      <LmEvalSection versionId={versionId} />
    </div>
  );
}

export function LmEvalSection({ versionId }: { versionId: string | null }) {
  const client = useQueryClient();
  const reports = useQuery<ReportListResponse>({
    queryKey: ["model-reports", versionId],
    queryFn: () =>
      fetchJson<ReportListResponse>(
        `/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/reports`,
      ),
    enabled: Boolean(versionId),
    refetchInterval: (q) => (q.state.data?.building ? 3000 : false),
  });

  const runEval = useMutation({
    mutationFn: () =>
      fetchJson(`/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/reports`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["model-reports", versionId] });
    },
  });

  const lmReport = reports.data?.items.find((r) => r.kind === "lm_eval")?.report as
    | LmReportBody
    | undefined;
  const building = reports.data?.building ?? null;

  return (
    <section className="card" aria-label="Held-out LM evaluation">
      <h2>
        Held-out LM Evaluation (BPB)
        <span className="spacer" />
        {building ? (
          <Link className="mono sub" style={{ fontWeight: 400, fontSize: "var(--fs-11)" }} to={`/jobs/${building.id}`}>
            {building.id} ({building.state})
          </Link>
        ) : null}
        {versionId ? (
          <Button
            size="sm"
            disabled={runEval.isPending || Boolean(building)}
            onClick={() => {
              runEval.mutate();
            }}
          >
            {building
              ? "Evaluating…"
              : runEval.isPending
                ? "Queueing…"
                : "Run LM evaluation"}
          </Button>
        ) : null}
      </h2>
      {reports.isPending ? (
        <Skeleton width={260} />
      ) : !lmReport ? (
        <span className="note2">
          No held-out <code>lm_eval</code> report yet. Click <b>Run LM evaluation</b> to score test NLL,
          perplexity, and tokenizer-independent bits-per-byte (BPB).
        </span>
      ) : (
        <div style={{ display: "grid", gap: "var(--sp-3)" }}>
          <table className="t" aria-label="LM evaluation comparison">
            <thead>
              <tr>
                <th>Model</th>
                <th className="r">Test BPB ↓</th>
                <th className="r">Test PPL ↓</th>
                <th className="r">Tok/s</th>
                <th>MoE Router</th>
              </tr>
            </thead>
            <tbody>
              {lmReport.systems.map((s) => (
                <tr key={s.version_id}>
                  <td>
                    <span className="mono">{s.version_id}</span>{" "}
                    {s.version_id === lmReport.best_version_id ? <Badge tone="ok">best BPB</Badge> : null}
                  </td>
                  <td className="r mono">
                    <b>{s.bpb.toFixed(4)}</b>
                  </td>
                  <td className="r mono">{s.perplexity.toFixed(2)}</td>
                  <td className="r mono">{Math.round(s.tokens_per_s)}</td>
                  <td>
                    {s.router_health ? (
                      <Badge tone={s.router_health.dead_experts > 0 ? "warn" : "ok"}>
                        H={s.router_health.expert_entropy.toFixed(2)} · {s.router_health.dead_experts} dead
                      </Badge>
                    ) : (
                      <span className="sub">dense</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {lmReport.samples.length > 0 ? (
            <div style={{ display: "grid", gap: "var(--sp-2)" }}>
              <div className="sub">
                <b>Held-out test prefix completions (greedy, seed 0)</b>
              </div>
              {lmReport.samples.slice(0, 5).map((sample) => (
                <div
                  key={sample.index}
                  style={{
                    padding: "var(--sp-2)",
                    background: "var(--surface-sunken)",
                    border: "var(--bw) solid var(--border)",
                    borderRadius: "var(--r-sm)",
                    fontSize: "var(--fs-12)",
                  }}
                >
                  <div className="mono" style={{ color: "var(--accent)" }}>
                    {sample.prompt}
                  </div>
                  <div className="sub" style={{ marginTop: 2 }}>
                    <b>Ref:</b> {sample.reference}
                  </div>
                  {Object.entries(sample.outputs).map(([vid, out]) => (
                    <div key={vid} style={{ marginTop: 2 }}>
                      <b className="mono">{vid}:</b> {out}
                    </div>
                  ))}
                </div>
              ))}
            </div>
          ) : null}
        </div>
      )}
    </section>
  );
}
