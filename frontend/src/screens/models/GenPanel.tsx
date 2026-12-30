// SCR-11 Generative Model Try it (Sample) & Evaluation Report (IMG-1.5, EVAL-1.8, M18-generative_v1 Frame D).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { ApiError } from "../../api/client";
import { ErrorState } from "../../components/states";
import { Badge, Button, Skeleton } from "../../components/ui";
import { bytes } from "../../lib/format";

interface SampleAccepted {
  generation_id: string;
  job_id: string;
  state: string;
  seed: number;
  images: number;
  sampler: string;
  model_version_id: string;
}

interface GeneratedFile {
  n: number;
  seed: number;
  bytes: number;
  sha256: string;
  url: string;
}

interface GenerationDetail {
  id: string;
  job_id: string | null;
  job_state: string | null;
  prompt: string;
  seed: number;
  images: number;
  steps: number;
  guidance: number;
  scheduler: string;
  sampler: string | null;
  class_label: string | null;
  size: number;
  model_version_id: string | null;
  files: GeneratedFile[];
  seconds: number | null;
  peak_vram_reserved_mb: number | null;
  created_at: string;
}

interface GenerationListResponse {
  items: GenerationDetail[];
}

interface GenSystem {
  version_id: string;
  gen_family: string | null;
  sampler: string;
  num_samples: number;
  clip_fid: number;
  inception_fid: number | null;
  diversity: number;
  memorization: {
    mean_nn_sim: number;
    p95_nn_sim: number;
    max_nn_sim: number;
  };
}

interface GenReportBody {
  gen_family: string | null;
  sampler: string;
  num_samples: number;
  clip_fid: number;
  inception_fid: number | null;
  diversity: number;
  memorization: {
    mean_nn_sim: number;
    p95_nn_sim: number;
    max_nn_sim: number;
  };
  systems: GenSystem[];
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

export function GenPanel({ versionId }: { versionId: string | null }) {
  const client = useQueryClient();
  const [sampler, setSampler] = useState<"gan" | "euler" | "heun" | "ddim" | "ddpm">("euler");
  const [count, setCount] = useState(4);
  const [steps, setSteps] = useState(25);
  const [guidance, setGuidance] = useState(3.5);
  const [prompt, setPrompt] = useState("");
  const [seed, setSeed] = useState("");
  const [useEma, setUseEma] = useState(true);
  const [lastGenId, setLastGenId] = useState<string | null>(null);

  const sample = useMutation<SampleAccepted>({
    mutationFn: () => {
      if (!versionId) throw new Error("No version selected");
      const body: Record<string, unknown> = {
        count,
        sampler,
        steps,
        guidance_scale: guidance,
        prompt,
        use_ema: useEma,
      };
      if (seed.trim() !== "") body.seed = Number(seed);
      return fetchJson<SampleAccepted>(`/api/v1/models/${encodeURIComponent(versionId)}/sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    },
    onSuccess: (accepted) => {
      setLastGenId(accepted.generation_id);
      void client.invalidateQueries({ queryKey: ["model-generations", versionId] });
    },
  });

  const recentGens = useQuery<GenerationListResponse>({
    queryKey: ["model-generations", versionId],
    queryFn: () =>
      fetchJson<GenerationListResponse>(
        `/api/v1/generations?model_version_id=${encodeURIComponent(versionId ?? "")}&limit=5`,
      ),
    enabled: Boolean(versionId),
  });

  const activeGenId = lastGenId ?? recentGens.data?.items[0]?.id ?? null;

  const genView = useQuery<GenerationDetail>({
    queryKey: ["generation-detail", activeGenId],
    queryFn: () => fetchJson<GenerationDetail>(`/api/v1/generations/${encodeURIComponent(activeGenId ?? "")}`),
    enabled: Boolean(activeGenId),
    refetchInterval: (query) => {
      const d = query.state.data;
      if (!d) return 1500;
      if (d.files.length > 0) return false;
      if (d.job_state === "completed" || d.job_state === "failed" || d.job_state === "cancelled") {
        return false;
      }
      return 1500;
    },
  });

  return (
    <div style={{ display: "grid", gap: "var(--sp-4)" }}>
      <section className="card" aria-label="Try it (Sample)">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--sp-2)" }}>
          <h2 style={{ margin: 0 }}>Try it (Sample)</h2>
          {versionId ? <span className="mono sub">{versionId}</span> : null}
        </div>
        {!versionId ? (
          <p className="sub">Select a trained generative version with weights on disk to sample images.</p>
        ) : (
          <div style={{ display: "grid", gap: "var(--sp-3)", minWidth: 0 }}>
            <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
              <span className="sub">Prompt or class label (optional)</span>
              <input
                className="input"
                style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                aria-label="Sampling prompt"
                value={prompt}
                onChange={(e) => { setPrompt(e.target.value); }}
                placeholder="e.g. a red bus on a city street"
              />
            </label>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">Sampler</span>
                <select
                  className="select"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  aria-label="Sampler"
                  value={sampler}
                  onChange={(e) => { setSampler(e.target.value as typeof sampler); }}
                >
                  <option value="euler">euler (Flow ODE)</option>
                  <option value="heun">heun (Flow ODE 2nd-order)</option>
                  <option value="ddim">ddim</option>
                  <option value="ddpm">ddpm</option>
                  <option value="gan">gan (single pass)</option>
                </select>
              </label>
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">Images (1–16)</span>
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  aria-label="Image count"
                  type="number"
                  min={1}
                  max={16}
                  value={count}
                  onChange={(e) => { setCount(Number(e.target.value)); }}
                />
              </label>
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">Steps</span>
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  aria-label="Sampling steps"
                  type="number"
                  min={1}
                  max={200}
                  value={steps}
                  onChange={(e) => { setSteps(Number(e.target.value)); }}
                />
              </label>
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">CFG guidance</span>
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  aria-label="CFG guidance scale"
                  type="number"
                  min={1}
                  max={15}
                  step={0.5}
                  value={guidance}
                  onChange={(e) => { setGuidance(Number(e.target.value)); }}
                />
              </label>
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">Seed (optional)</span>
                <input
                  className="input mono"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  aria-label="Sampling seed"
                  value={seed}
                  onChange={(e) => { setSeed(e.target.value); }}
                  placeholder="random"
                />
              </label>
              <label style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", marginTop: 18, minWidth: 0 }}>
                <input
                  type="checkbox"
                  checked={useEma}
                  onChange={(e) => { setUseEma(e.target.checked); }}
                />
                <span className="sub">Use EMA weights</span>
              </label>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
              <Button variant="primary" onClick={() => { sample.mutate(); }} disabled={sample.isPending}>
                {sample.isPending ? "Queueing…" : `Generate ${String(count)} sample${count === 1 ? "" : "s"}`}
              </Button>
              {genView.data?.seconds != null ? (
                <span className="mono sub">
                  {genView.data.seconds.toFixed(1)} s · {Math.round(genView.data.peak_vram_reserved_mb ?? 0)} MiB VRAM
                </span>
              ) : null}
            </div>
            {sample.isError ? (
              <ErrorState error={sample.error} title="Sampling failed" onRetry={() => { sample.mutate(); }} />
            ) : null}
            {genView.isError ? (
              <ErrorState error={genView.error} title="Could not load generated samples" />
            ) : null}
            {genView.data && genView.data.files.length > 0 ? (
              <div style={{ display: "grid", gap: "var(--sp-2)" }}>
                <div
                  className="mono sub"
                  style={{
                    display: "flex",
                    flexWrap: "wrap",
                    alignItems: "center",
                    gap: "var(--sp-2)",
                    padding: "var(--sp-2)",
                    borderRadius: "var(--r-sm)",
                    background: "var(--surface-sunken)",
                    border: "var(--bw) solid var(--border)",
                    fontSize: "var(--fs-11)",
                  }}
                >
                  <Badge>{genView.data.sampler ?? genView.data.scheduler}</Badge>
                  <span>{genView.data.files.length} img</span>
                  <span>{genView.data.size}×{genView.data.size}</span>
                  <span>{genView.data.steps} steps</span>
                  <span>CFG {genView.data.guidance}</span>
                  <span>seed {genView.data.seed}</span>
                  {genView.data.seconds !== null ? <span>{genView.data.seconds.toFixed(1)} s</span> : null}
                  {genView.data.peak_vram_reserved_mb !== null ? (
                    <span>{Math.round(genView.data.peak_vram_reserved_mb)} MiB VRAM</span>
                  ) : null}
                  {genView.data.job_id ? (
                    <Link to={`/jobs/${genView.data.job_id}`} style={{ marginLeft: "auto" }}>
                      {genView.data.job_id}
                    </Link>
                  ) : null}
                </div>
                {genView.data.prompt ? (
                  <div className="sub" style={{ fontSize: "var(--fs-12)" }}>
                    Prompt: <strong style={{ color: "var(--text-primary)" }}>{genView.data.prompt}</strong>
                  </div>
                ) : null}
                <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
                  {genView.data.files.map((im) => (
                    <figure
                      key={im.n}
                      style={{
                        margin: 0,
                        border: "var(--bw) solid var(--border)",
                        borderRadius: "var(--r-md)",
                        overflow: "hidden",
                        background: "var(--surface-sunken)",
                      }}
                    >
                      <img src={im.url} alt={`Sample seed ${String(im.seed)}`} style={{ width: "100%", display: "block" }} />
                      <figcaption
                        className="mono sub"
                        style={{
                          padding: "4px 8px",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: "var(--sp-2)",
                          fontSize: "var(--fs-11)",
                        }}
                      >
                        <span>
                          seed {im.seed} · {bytes(im.bytes)}
                        </span>
                        <a href={im.url} download={`seed-${String(im.seed)}.png`}>
                          PNG
                        </a>
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </div>
            ) : genView.data?.job_state === "failed" || genView.data?.job_state === "cancelled" ? (
              <div className="callout err" role="alert">
                <span>
                  Sampling job{" "}
                  {genView.data.job_id ? (
                    <Link className="mono" to={`/jobs/${genView.data.job_id}`}>
                      {genView.data.job_id}
                    </Link>
                  ) : (
                    <span className="mono">{genView.data.id}</span>
                  )}{" "}
                  {genView.data.job_state}. Open the job to inspect the log.
                </span>
              </div>
            ) : activeGenId ? (
              <div aria-busy="true" className="sub">
                Sampling <span className="mono">{activeGenId}</span>
                {genView.data?.job_state ? ` (${genView.data.job_state})` : "…"}
                {genView.data?.job_id ? (
                  <>
                    {" · "}
                    <Link className="mono" to={`/jobs/${genView.data.job_id}`}>
                      {genView.data.job_id}
                    </Link>
                  </>
                ) : null}
              </div>
            ) : null}
          </div>
        )}
      </section>

      <GenEvalSection versionId={versionId} />
    </div>
  );
}

export function GenEvalSection({ versionId }: { versionId: string | null }) {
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
        body: JSON.stringify({ num_samples: 500 }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["model-reports", versionId] });
    },
  });

  const latestReport = reports.data?.items.find((r) => r.kind === "gen_eval");
  const evalBody = latestReport ? (latestReport.report as unknown as GenReportBody) : null;
  const building = reports.data?.building ?? null;

  return (
    <section className="card" aria-label="Generative evaluation">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <h2 style={{ margin: 0 }}>Generative evaluation (FID)</h2>
        {versionId ? (
          <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
            {building ? (
              <Link className="mono sub" to={`/jobs/${building.id}`}>
                {building.id} ({building.state})
              </Link>
            ) : null}
            <Button
              size="sm"
              onClick={() => { runEval.mutate(); }}
              disabled={runEval.isPending || Boolean(building)}
            >
              {building ? "Evaluating…" : "Run evaluation"}
            </Button>
          </div>
        ) : null}
      </div>
      {reports.isLoading ? (
        <Skeleton width={260} height={80} />
      ) : evalBody ? (
        <div style={{ display: "grid", gap: "var(--sp-3)" }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
            <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
              <div className="sub">CLIP-FID ↓</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{evalBody.clip_fid.toFixed(2)}</div>
            </div>
            <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
              <div className="sub">Inception-v3 FID ↓</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                {evalBody.inception_fid !== null ? evalBody.inception_fid.toFixed(2) : "—"}
              </div>
            </div>
            <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
              <div className="sub">Diversity ↑</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{evalBody.diversity.toFixed(3)}</div>
            </div>
            <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
              <div className="sub">Memorization p95 ↓</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{evalBody.memorization.p95_nn_sim.toFixed(3)}</div>
            </div>
          </div>
          {latestReport ? (
            <img
              src={`/api/v1/reports/${String(latestReport.id)}/grid.jpg`}
              alt="Real test images above generated samples"
              style={{ width: "100%", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}
            />
          ) : null}
          {evalBody.systems.length > 0 ? (
            <table className="dense">
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Family</th>
                  <th className="num">CLIP-FID ↓</th>
                  <th className="num">Diversity ↑</th>
                </tr>
              </thead>
              <tbody>
                {evalBody.systems.map((s) => (
                  <tr key={s.version_id}>
                    <td className="mono">
                      {s.version_id} {s.version_id === versionId ? <Badge>this</Badge> : null}
                    </td>
                    <td>{s.gen_family ?? "gen"}</td>
                    <td className="num mono">{s.clip_fid.toFixed(2)}</td>
                    <td className="num mono">{s.diversity.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
      ) : (
        <p className="sub">No generative evaluation report yet. Run evaluation to compute CLIP-FID, diversity, and memorization.</p>
      )}
    </section>
  );
}
