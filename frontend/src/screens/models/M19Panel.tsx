// SCR-11 Dense Prediction & Multimodal Try it + Evaluation Reports
// (EVAL-1.9, REG-1.4, ADR-0033 §4, approved G2 mockup M19-dense-multimodal_v1.html).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { ApiError } from "../../api/client";
import { ErrorState } from "../../components/states";
import { Badge, Button, Skeleton } from "../../components/ui";

export type M19Task =
  | "detection"
  | "segmentation"
  | "multimodal_dual"
  | "multimodal_caption"
  | "multimodal_hybrid";

export function isM19Task(task: unknown): task is M19Task {
  return (
    task === "detection" ||
    task === "segmentation" ||
    task === "multimodal_dual" ||
    task === "multimodal_caption" ||
    task === "multimodal_hybrid"
  );
}

const CAT_COLORS = [
  "var(--cat-1)",
  "var(--cat-2)",
  "var(--cat-3)",
  "var(--cat-4)",
  "var(--cat-5)",
  "var(--cat-6)",
  "var(--cat-7)",
  "var(--cat-8)",
] as const;

interface PredictedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  class_id: number;
  label: string;
  score: number;
}

interface AreaRow {
  class_id: number;
  label: string;
  area_pct: number;
}

interface ZeroShotRow {
  label: string;
  probability: number;
  similarity: number;
}

interface RetrieveRow {
  row_key: string;
  sha256?: string;
  score: number;
  caption: string;
}

interface M19PredictResult {
  task: M19Task;
  dense_kind?: string;
  hybrid_mode?: string;
  width?: number;
  height?: number;
  boxes?: PredictedBox[];
  mask_png_b64?: string;
  class_area_pct?: AreaRow[];
  mode?: "zero_shot" | "retrieve" | "text" | "image" | "image_text";
  scores?: ZeroShotRow[];
  query?: string;
  results?: RetrieveRow[];
  caption?: string;
  text?: string;
  device?: string;
  fallback_reason?: string | null;
  total_ms?: number;
}

interface ReportSystem {
  version_id: string;
  kind: string;
  label: string;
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
      // ignore non-JSON body
    }
    throw new ApiError(problem as never);
  }
  return (await res.json()) as T;
}

function asNum(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function fmtNum(v: unknown, digits = 3): string {
  const n = asNum(v);
  return n !== null ? n.toFixed(digits) : "—";
}

function fmtPct(v: unknown): string {
  const n = asNum(v);
  return n !== null ? `${(n * 100).toFixed(1)}%` : "—";
}

export function M19Panel({
  versionId,
  task,
}: {
  versionId: string | null;
  task: M19Task;
}) {
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [imageB64, setImageB64] = useState<string | null>(null);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [nmsIou, setNmsIou] = useState(0.5);
  const [maskOpacity, setMaskOpacity] = useState(60);
  const [dualMode, setDualMode] = useState<"zero_shot" | "retrieve">("zero_shot");
  const [labelsInput, setLabelsInput] = useState("cat, dog, person, car, bicycle");
  const [queryInput, setQueryInput] = useState("");
  const [promptInput, setPromptInput] = useState("");
  const [topK, setTopK] = useState(6);
  const [maxTokens, setMaxTokens] = useState(48);
  const [temperature, setTemperature] = useState(0);
  const [seed, setSeed] = useState(0);

  const predict = useMutation<M19PredictResult>({
    mutationFn: () => {
      if (!versionId) throw new Error("No version selected");
      const body: Record<string, unknown> = {};
      if (task === "detection") {
        body.image_b64 = imageB64;
        body.conf_threshold = confThreshold;
        body.nms_iou = nmsIou;
      } else if (task === "segmentation") {
        body.image_b64 = imageB64;
      } else if (task === "multimodal_dual") {
        body.mode = dualMode;
        if (dualMode === "zero_shot") {
          body.image_b64 = imageB64;
          body.candidate_labels = labelsInput
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
        } else {
          body.query = queryInput.trim();
          body.top_k = topK;
        }
      } else if (task === "multimodal_hybrid") {
        if (imageB64) body.image_b64 = imageB64;
        if (promptInput.trim()) body.prompt = promptInput.trim();
        body.max_tokens = maxTokens;
        body.temperature = temperature;
        body.top_k = topK;
        body.seed = seed;
      } else {
        body.image_b64 = imageB64;
        body.max_tokens = maxTokens;
        body.temperature = temperature;
      }
      return fetchJson<M19PredictResult>(
        `/api/v1/models/${encodeURIComponent(versionId)}/m19-predict`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      );
    },
  });

  function onFile(file: File | null) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const url = typeof reader.result === "string" ? reader.result : null;
      setImageDataUrl(url);
      if (url && url.includes(",")) {
        setImageB64(url.slice(url.indexOf(",") + 1));
      }
    };
    reader.readAsDataURL(file);
  }

  const needsImage =
    task !== "multimodal_hybrid" && (task !== "multimodal_dual" || dualMode === "zero_shot");
  const canSubmit =
    Boolean(versionId) &&
    !predict.isPending &&
    (task === "multimodal_hybrid"
      ? Boolean(imageB64) || promptInput.trim().length > 0
      : needsImage
        ? Boolean(imageB64)
        : queryInput.trim().length > 0);
  const res = predict.data;

  const title =
    task === "detection"
      ? "Try it (Detect boxes)"
      : task === "segmentation"
        ? "Try it (Segment mask)"
        : task === "multimodal_dual"
          ? "Try it (CLIP retrieve & zero-shot)"
          : task === "multimodal_hybrid"
            ? "Try it (Text / Image / Image + Text)"
            : "Try it (Generate caption)";

  return (
    <div style={{ display: "grid", gap: "var(--sp-4)" }}>
      <section className="card" aria-label={title}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--sp-2)", flexWrap: "wrap" }}>
          <h2 style={{ margin: 0 }}>{title}</h2>
          {versionId ? <span className="mono sub">{versionId}</span> : null}
        </div>
        {!versionId ? (
          <p className="sub">Select a trained model version with weights on disk to test interactive inference.</p>
        ) : (
          <div style={{ display: "grid", gap: "var(--sp-3)" }}>
            {task === "multimodal_dual" ? (
              <div className="group-btns" role="group" aria-label="CLIP inference mode">
                <button
                  type="button"
                  className="btn sm"
                  aria-pressed={dualMode === "zero_shot"}
                  onClick={() => { setDualMode("zero_shot"); }}
                >
                  Zero-shot classify
                </button>
                <button
                  type="button"
                  className="btn sm"
                  aria-pressed={dualMode === "retrieve"}
                  onClick={() => { setDualMode("retrieve"); }}
                >
                  Retrieve test images
                </button>
              </div>
            ) : null}

            {needsImage ? (
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">Input image (PNG, JPEG, WebP)</span>
                <input
                  type="file"
                  accept="image/*"
                  aria-label="Input image"
                  style={{ width: "100%", minWidth: 0, maxWidth: "100%" }}
                  onChange={(e) => { onFile(e.target.files?.[0] ?? null); }}
                />
              </label>
            ) : null}

            {task === "detection" ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
                <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                  <span className="sub">Confidence ≥ {confThreshold.toFixed(2)}</span>
                  <input
                    type="range"
                    aria-label="Confidence threshold"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={confThreshold}
                    onChange={(e) => { setConfThreshold(Number(e.target.value)); }}
                  />
                </label>
                <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                  <span className="sub">NMS IoU {nmsIou.toFixed(2)}</span>
                  <input
                    type="range"
                    aria-label="NMS IoU threshold"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={nmsIou}
                    onChange={(e) => { setNmsIou(Number(e.target.value)); }}
                  />
                </label>
              </div>
            ) : null}

            {task === "segmentation" ? (
              <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                <span className="sub">Mask overlay opacity ({maskOpacity}%)</span>
                <input
                  type="range"
                  aria-label="Segmentation mask opacity"
                  min={0}
                  max={100}
                  value={maskOpacity}
                  onChange={(e) => { setMaskOpacity(Number(e.target.value)); }}
                />
              </label>
            ) : null}

            {task === "multimodal_dual" && dualMode === "zero_shot" ? (
              <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                <span className="sub">Candidate labels (comma-separated)</span>
                <input
                  className="input"
                  style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                  aria-label="Candidate labels"
                  value={labelsInput}
                  onChange={(e) => { setLabelsInput(e.target.value); }}
                  placeholder="cat, dog, bicycle, street scene"
                />
              </label>
            ) : null}

            {task === "multimodal_dual" && dualMode === "retrieve" ? (
              <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) 84px", gap: "var(--sp-2)" }}>
                <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                  <span className="sub">Text query</span>
                  <input
                    className="input"
                    style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                    aria-label="Retrieval text query"
                    value={queryInput}
                    onChange={(e) => { setQueryInput(e.target.value); }}
                    placeholder="e.g. a dog running on grass"
                  />
                </label>
                <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                  <span className="sub">Top-K</span>
                  <input
                    className="input mono"
                    style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                    type="number"
                    aria-label="Top-K results"
                    min={1}
                    max={20}
                    value={topK}
                    onChange={(e) => { setTopK(Number(e.target.value)); }}
                  />
                </label>
              </div>
            ) : null}

            {task === "multimodal_caption" ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
                <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                  <span className="sub">Max tokens</span>
                  <input
                    className="input mono"
                    style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                    type="number"
                    aria-label="Max caption tokens"
                    min={4}
                    max={128}
                    value={maxTokens}
                    onChange={(e) => { setMaxTokens(Number(e.target.value)); }}
                  />
                </label>
                <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                  <span className="sub">Temperature (0 = greedy)</span>
                  <input
                    className="input mono"
                    style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                    type="number"
                    aria-label="Caption temperature"
                    min={0}
                    max={2}
                    step={0.1}
                    value={temperature}
                    onChange={(e) => { setTemperature(Number(e.target.value)); }}
                  />
                </label>
              </div>
            ) : null}

            {task === "multimodal_hybrid" ? (
              <div style={{ display: "grid", gap: "var(--sp-2)", minWidth: 0 }}>
                <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                  <span className="sub">Prompt (optional when an image is attached)</span>
                  <textarea
                    className="input"
                    rows={2}
                    aria-label="Hybrid prompt"
                    style={{
                      width: "100%",
                      minWidth: 0,
                      height: "auto",
                      padding: "var(--sp-2)",
                      boxSizing: "border-box",
                      resize: "vertical",
                    }}
                    value={promptInput}
                    onChange={(e) => { setPromptInput(e.target.value); }}
                    placeholder="Ask a text question, or describe what to inspect in an attached image…"
                  />
                </label>
                <div style={{ display: "flex", alignItems: "flex-end", gap: "var(--sp-2)", flexWrap: "wrap", minWidth: 0 }}>
                  <label style={{ display: "grid", gap: "var(--sp-1)", flex: "1 1 180px", minWidth: 0 }}>
                    <span className="sub">Optional image (leave empty for text-only generation)</span>
                    <input
                      type="file"
                      accept="image/*"
                      aria-label="Optional image"
                      style={{ width: "100%", minWidth: 0, maxWidth: "100%" }}
                      onChange={(e) => { onFile(e.target.files?.[0] ?? null); }}
                    />
                  </label>
                  {imageB64 ? (
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => { setImageB64(null); setImageDataUrl(null); }}
                    >
                      Clear image
                    </Button>
                  ) : null}
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
                  <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                    <span className="sub">Max tokens</span>
                    <input
                      className="input mono"
                      style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                      type="number"
                      aria-label="Hybrid max tokens"
                      min={4}
                      max={128}
                      value={maxTokens}
                      onChange={(e) => { setMaxTokens(Number(e.target.value)); }}
                    />
                  </label>
                  <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                    <span className="sub">Temp</span>
                    <input
                      className="input mono"
                      style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                      type="number"
                      aria-label="Hybrid temperature"
                      min={0}
                      max={2}
                      step={0.1}
                      value={temperature}
                      onChange={(e) => { setTemperature(Number(e.target.value)); }}
                    />
                  </label>
                  <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                    <span className="sub">Top-k</span>
                    <input
                      className="input mono"
                      style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                      type="number"
                      aria-label="Hybrid top-k"
                      min={0}
                      max={200}
                      value={topK}
                      onChange={(e) => { setTopK(Number(e.target.value)); }}
                    />
                  </label>
                  <label style={{ display: "grid", gap: "var(--sp-1)", minWidth: 0 }}>
                    <span className="sub">Seed</span>
                    <input
                      className="input mono"
                      style={{ width: "100%", minWidth: 0, boxSizing: "border-box" }}
                      type="number"
                      aria-label="Hybrid seed"
                      min={0}
                      value={seed}
                      onChange={(e) => { setSeed(Number(e.target.value)); }}
                    />
                  </label>
                </div>
              </div>
            ) : null}

            <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
              <Button variant="primary" onClick={() => { predict.mutate(); }} disabled={!canSubmit}>
                {predict.isPending
                  ? "Running…"
                  : task === "detection"
                    ? "Run detection"
                    : task === "segmentation"
                      ? "Run segmentation"
                      : task === "multimodal_dual"
                        ? dualMode === "zero_shot"
                          ? "Classify image"
                          : "Search test split"
                        : task === "multimodal_hybrid"
                          ? "Generate"
                          : "Generate caption"}
              </Button>
              {res?.total_ms != null ? (
                <span className="mono sub">
                  {res.total_ms.toFixed(0)} ms · {res.device ?? "cpu"}
                  {res.task === "multimodal_hybrid" && res.mode
                    ? ` · ${res.mode === "image_text" ? "image+text" : res.mode}`
                    : ""}
                </span>
              ) : null}
            </div>

            {predict.isError ? (
              <ErrorState error={predict.error} title="Inference failed" onRetry={() => { predict.mutate(); }} />
            ) : null}

            {/* Detection output */}
            {res?.task === "detection" ? (
              <div style={{ display: "grid", gap: "var(--sp-2)" }}>
                {imageDataUrl ? (
                  <div
                    style={{
                      position: "relative",
                      borderRadius: "var(--r-md)",
                      overflow: "hidden",
                      border: "var(--bw) solid var(--border)",
                      background: "var(--surface-sunken)",
                    }}
                  >
                    <img src={imageDataUrl} alt="Detection input" style={{ width: "100%", display: "block" }} />
                    <svg
                      aria-label={`Predicted boxes (${String(res.boxes?.length ?? 0)})`}
                      viewBox="0 0 1000 1000"
                      preserveAspectRatio="none"
                      style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
                    >
                      {(res.boxes ?? []).map((b, i) => {
                        const color = CAT_COLORS[b.class_id % CAT_COLORS.length] ?? "var(--cat-1)";
                        const tag = `${b.label} ${Math.round(b.score * 100)}%`;
                        return (
                          <g key={i}>
                            <rect
                              x={b.x1 * 1000}
                              y={b.y1 * 1000}
                              width={Math.max(2, (b.x2 - b.x1) * 1000)}
                              height={Math.max(2, (b.y2 - b.y1) * 1000)}
                              fill="none"
                              stroke={color}
                              strokeWidth={3}
                              vectorEffect="non-scaling-stroke"
                            />
                            <rect
                              x={b.x1 * 1000}
                              y={Math.max(0, b.y1 * 1000 - 24)}
                              width={Math.min(320, tag.length * 13 + 14)}
                              height={24}
                              fill="var(--bg)"
                              fillOpacity={0.85}
                            />
                            <text
                              x={b.x1 * 1000 + 6}
                              y={Math.max(17, b.y1 * 1000 - 6)}
                              fill={color}
                              fontSize={16}
                              fontFamily="var(--font-mono)"
                            >
                              {tag}
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                  </div>
                ) : null}
                {(res.boxes ?? []).length === 0 ? (
                  <p className="sub">No boxes above confidence {confThreshold.toFixed(2)}.</p>
                ) : (
                  <table className="dense" aria-label="Detected objects">
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th className="num">Score</th>
                        <th className="num">Box (norm)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(res.boxes ?? []).slice(0, 20).map((b, i) => (
                        <tr key={i}>
                          <td>{b.label}</td>
                          <td className="num mono">{(b.score * 100).toFixed(1)}%</td>
                          <td className="num mono">
                            {b.x1.toFixed(2)}, {b.y1.toFixed(2)}, {b.x2.toFixed(2)}, {b.y2.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            ) : null}

            {/* Segmentation output */}
            {res?.task === "segmentation" && res.mask_png_b64 ? (
              <div style={{ display: "grid", gap: "var(--sp-2)" }}>
                <div
                  style={{
                    position: "relative",
                    borderRadius: "var(--r-md)",
                    overflow: "hidden",
                    border: "var(--bw) solid var(--border)",
                    background: "var(--surface-sunken)",
                  }}
                >
                  {imageDataUrl ? (
                    <img src={imageDataUrl} alt="Segmentation input" style={{ width: "100%", display: "block" }} />
                  ) : null}
                  <img
                    src={`data:image/png;base64,${res.mask_png_b64}`}
                    alt="Predicted segmentation mask"
                    style={{
                      position: imageDataUrl ? "absolute" : "static",
                      inset: 0,
                      width: "100%",
                      height: imageDataUrl ? "100%" : "auto",
                      objectFit: "fill",
                      opacity: imageDataUrl ? maskOpacity / 100 : 1,
                      display: "block",
                    }}
                  />
                </div>
                {(res.class_area_pct ?? []).length > 0 ? (
                  <table className="dense" aria-label="Predicted mask area by class">
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th className="num">Area %</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(res.class_area_pct ?? []).map((a) => (
                        <tr key={a.class_id}>
                          <td>{a.label}</td>
                          <td className="num mono">{a.area_pct.toFixed(2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : null}
              </div>
            ) : null}

            {/* CLIP Zero-shot output */}
            {res?.task === "multimodal_dual" && res.mode === "zero_shot" && res.scores ? (
              <div style={{ display: "grid", gap: "var(--sp-2)" }} aria-label="Zero-shot classification scores">
                {res.scores.map((s) => (
                  <div
                    key={s.label}
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr 120px 64px",
                      alignItems: "center",
                      gap: "var(--sp-2)",
                      fontSize: "var(--fs-12)",
                    }}
                  >
                    <span>{s.label}</span>
                    <div
                      style={{
                        height: 8,
                        background: "var(--surface-sunken)",
                        border: "var(--bw) solid var(--border)",
                        borderRadius: "var(--r-pill)",
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: `${String(Math.min(100, Math.max(0, s.probability * 100)))}%`,
                          height: "100%",
                          background: "var(--accent)",
                        }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>
                      {(s.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            ) : null}

            {/* CLIP Retrieve output */}
            {res?.task === "multimodal_dual" && res.mode === "retrieve" && res.results ? (
              res.results.length === 0 ? (
                <p className="sub">No test-split images found for retrieval.</p>
              ) : (
                <div
                  style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}
                  aria-label="Retrieved test images"
                >
                  {res.results.map((r) => (
                    <figure
                      key={r.row_key}
                      style={{
                        margin: 0,
                        borderRadius: "var(--r-md)",
                        border: "var(--bw) solid var(--border)",
                        overflow: "hidden",
                        background: "var(--surface-sunken)",
                      }}
                    >
                      {r.sha256 ? (
                        <img
                          src={`/api/v1/blobs/${r.sha256}?w=256`}
                          alt={r.caption || r.row_key}
                          style={{ width: "100%", display: "block" }}
                        />
                      ) : null}
                      <figcaption style={{ padding: "var(--sp-2)", fontSize: "var(--fs-11)", display: "grid", gap: "var(--sp-1)" }}>
                        <div style={{ display: "flex", justifyContent: "space-between", gap: "var(--sp-1)" }}>
                          <span className="mono">{r.row_key}</span>
                          <Badge>{r.score.toFixed(3)}</Badge>
                        </div>
                        {r.caption ? <span className="sub">{r.caption}</span> : null}
                      </figcaption>
                    </figure>
                  ))}
                </div>
              )
            ) : null}

            {/* Captioner output */}
            {res?.task === "multimodal_caption" && typeof res.caption === "string" ? (
              <div
                style={{
                  padding: "var(--sp-3)",
                  borderRadius: "var(--r-md)",
                  border: "var(--bw) solid var(--border)",
                  background: "var(--surface-sunken)",
                }}
              >
                <div className="sub" style={{ marginBottom: "var(--sp-1)" }}>Generated caption</div>
                <div style={{ fontSize: "var(--fs-14)", color: "var(--text-primary)" }}>{res.caption || "(empty)"}</div>
              </div>
            ) : null}

            {/* Hybrid VLM unified output */}
            {res?.task === "multimodal_hybrid" && typeof res.text === "string" ? (
              <div
                style={{
                  padding: "var(--sp-3)",
                  borderRadius: "var(--r-md)",
                  border: "var(--bw) solid var(--border)",
                  background: "var(--surface-sunken)",
                  display: "grid",
                  gap: "var(--sp-2)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--sp-2)" }}>
                  <span className="sub">Response</span>
                  {res.mode ? (
                    <Badge tone="info">
                      {res.mode === "image_text" ? "image + text" : res.mode === "image" ? "image-only" : "text-only"}
                    </Badge>
                  ) : null}
                </div>
                <div style={{ fontSize: "var(--fs-14)", color: "var(--text-primary)", whiteSpace: "pre-wrap" }}>
                  {res.text || "(empty)"}
                </div>
              </div>
            ) : null}
          </div>
        )}
      </section>

      <M19EvalSection versionId={versionId} task={task} />
    </div>
  );
}

export function M19EvalSection({
  versionId,
  task,
}: {
  versionId: string | null;
  task: M19Task;
}) {
  const client = useQueryClient();
  const [selectedOthers, setSelectedOthers] = useState<string[]>([]);
  const reportKind =
    task === "detection" || task === "segmentation"
      ? "dense_eval"
      : task === "multimodal_hybrid"
        ? "hybrid_eval"
        : "multimodal_eval";

  const reports = useQuery<ReportListResponse>({
    queryKey: ["model-reports", versionId],
    queryFn: () =>
      fetchJson<ReportListResponse>(
        `/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/reports`,
      ),
    enabled: Boolean(versionId),
    refetchInterval: (q) => (q.state.data?.building ? 3000 : false),
  });

  const systems = useQuery<ReportSystem[]>({
    queryKey: ["model-report-systems", versionId],
    queryFn: () =>
      fetchJson<ReportSystem[]>(
        `/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/report-systems`,
      ),
    enabled: Boolean(versionId),
  });

  const runEval = useMutation({
    mutationFn: () =>
      fetchJson(`/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/reports`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ others: selectedOthers }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["model-reports", versionId] });
    },
  });

  const latestReport = reports.data?.items.find((r) => r.kind === reportKind) ?? null;
  const rep = latestReport ? latestReport.report : null;
  const building = reports.data?.building ?? null;
  const comparison = Array.isArray(rep?.comparison)
    ? (rep.comparison as Record<string, unknown>[])
    : [];
  const perClassMap =
    (rep?.per_class_ap && typeof rep.per_class_ap === "object"
      ? (rep.per_class_ap as Record<string, number>)
      : rep?.per_class_iou && typeof rep.per_class_iou === "object"
        ? (rep.per_class_iou as Record<string, number>)
        : null);
  const captionSamples = Array.isArray(rep?.samples)
    ? (rep.samples as { pred?: string; ref?: string }[])
    : [];
  const textSamples = Array.isArray(rep?.text_samples)
    ? (rep.text_samples as { prompt?: string; completion?: string }[])
    : [];
  const forgettingStatus =
    typeof rep?.forgetting_status === "string" ? rep.forgetting_status : null;
  const bpbDelta = asNum(rep?.bpb_delta);

  const heading =
    task === "detection"
      ? "Detection evaluation (mAP)"
      : task === "segmentation"
        ? "Segmentation evaluation (mIoU)"
        : task === "multimodal_dual"
          ? "Retrieval evaluation (Recall@k)"
          : task === "multimodal_hybrid"
            ? "Hybrid VLM evaluation (hybrid_eval)"
            : "Captioning evaluation (BLEU / CIDEr-D)";

  function toggleOther(id: string) {
    setSelectedOthers((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }

  return (
    <section className="card" aria-label={heading}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <h2 style={{ margin: 0 }}>{heading}</h2>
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

      {systems.data && systems.data.length > 0 ? (
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "var(--sp-2)", fontSize: "var(--fs-12)" }}>
          <span className="sub">Compare with:</span>
          {systems.data.map((s) => (
            <label key={s.version_id} style={{ display: "inline-flex", alignItems: "center", gap: "var(--sp-1)" }}>
              <input
                type="checkbox"
                checked={selectedOthers.includes(s.version_id)}
                onChange={() => { toggleOther(s.version_id); }}
              />
              <span className="mono">{s.label}</span>
            </label>
          ))}
        </div>
      ) : null}

      {runEval.isError ? <ErrorState error={runEval.error} title="Evaluation could not be queued" /> : null}

      {reports.isLoading ? (
        <Skeleton width={260} height={80} />
      ) : reports.isError ? (
        <ErrorState error={reports.error} title="Reports could not be loaded" onRetry={() => void reports.refetch()} />
      ) : rep ? (
        <div style={{ display: "grid", gap: "var(--sp-3)" }}>
          {task === "detection" ? (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">mAP@[.50:.95] ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.map_50_95)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">mAP@50 ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.map_50)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">mAP@75 ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.map_75)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">AR@100 ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.ar_100)}</div>
              </div>
            </div>
          ) : task === "segmentation" ? (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">mIoU ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.miou)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">Pixel acc ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtPct(rep.pixel_accuracy)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">Macro Dice ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.macro_dice)}</div>
              </div>
            </div>
          ) : task === "multimodal_dual" ? (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">I2T R@1 / R@5 / R@10 ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-14)", fontWeight: 600 }}>
                  {fmtPct(rep.i2t_r1)} / {fmtPct(rep.i2t_r5)} / {fmtPct(rep.i2t_r10)}
                </div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">T2I R@1 / R@5 / R@10 ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-14)", fontWeight: 600 }}>
                  {fmtPct(rep.t2i_r1)} / {fmtPct(rep.t2i_r5)} / {fmtPct(rep.t2i_r10)}
                </div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">MedR (I2T / T2I) ↓</div>
                <div className="mono" style={{ fontSize: "var(--fs-14)", fontWeight: 600 }}>
                  {fmtNum(rep.i2t_medr, 1)} / {fmtNum(rep.t2i_medr, 1)}
                </div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">Pos / Neg sim</div>
                <div className="mono" style={{ fontSize: "var(--fs-14)", fontWeight: 600 }}>
                  {fmtNum(rep.pos_sim_mean)} / {fmtNum(rep.neg_sim_mean)}
                </div>
              </div>
            </div>
          ) : task === "multimodal_hybrid" ? (
            <div style={{ display: "grid", gap: "var(--sp-2)" }}>
              <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap", alignItems: "center" }}>
                {forgettingStatus ? (
                  <span
                    className="mono"
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: "var(--sp-1)",
                      padding: "2px 8px",
                      borderRadius: "var(--r-pill)",
                      fontSize: "var(--fs-11)",
                      fontWeight: 500,
                      border: "var(--bw) solid",
                      borderColor:
                        forgettingStatus === "preserved"
                          ? "var(--success)"
                          : forgettingStatus === "mild_drift"
                            ? "var(--warning)"
                            : forgettingStatus === "degraded"
                              ? "var(--danger)"
                              : "var(--border)",
                      color:
                        forgettingStatus === "preserved"
                          ? "var(--success)"
                          : forgettingStatus === "mild_drift"
                            ? "var(--warning)"
                            : forgettingStatus === "degraded"
                              ? "var(--danger)"
                              : "var(--text-secondary)",
                      background:
                        forgettingStatus === "preserved"
                          ? "var(--success-soft)"
                          : forgettingStatus === "mild_drift"
                            ? "var(--warning-soft)"
                            : forgettingStatus === "degraded"
                              ? "var(--danger-soft)"
                              : "var(--surface-sunken)",
                    }}
                  >
                    {forgettingStatus === "preserved"
                      ? "✓ Retention: preserved"
                      : forgettingStatus === "mild_drift"
                        ? "⚠ Retention: mild drift"
                        : forgettingStatus === "degraded"
                          ? "✕ Retention: degraded"
                          : "○ Retention: no baseline"}
                    {bpbDelta !== null ? ` (${bpbDelta >= 0 ? "+" : ""}${bpbDelta.toFixed(3)} BPB)` : ""}
                  </span>
                ) : null}
                {typeof rep.hybrid_mode === "string" ? (
                  <Badge>
                    {rep.hybrid_mode === "pretrained" ? "Mode B · CLIP + Qwen3" : "Mode A · Scratch"}
                  </Badge>
                ) : null}
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">Test Text BPB ↓</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.test_text_bpb, 3)}</div>
                </div>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">Text PPL ↓</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.test_text_perplexity, 2)}</div>
                </div>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">Vision BLEU ↑</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.bleu, 2)}</div>
                </div>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">CIDEr-D ↑</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.cider_d, 3)}</div>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">BLEU ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.bleu, 2)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">CIDEr-D ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.cider_d, 3)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">CLIP alignment ↑</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.clip_score, 3)}</div>
              </div>
              <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                <div className="sub">Test perplexity ↓</div>
                <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>{fmtNum(rep.perplexity, 2)}</div>
              </div>
            </div>
          )}

          {perClassMap && Object.keys(perClassMap).length > 0 ? (
            <div style={{ display: "grid", gap: "var(--sp-1)" }}>
              <div className="sub">{task === "detection" ? "Per-class AP" : "Per-class IoU"}</div>
              {Object.entries(perClassMap).slice(0, 12).map(([cls, val]) => (
                <div
                  key={cls}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "100px 1fr 56px",
                    alignItems: "center",
                    gap: "var(--sp-2)",
                    fontSize: "var(--fs-12)",
                  }}
                >
                  <span className="mono">{cls}</span>
                  <div
                    style={{
                      height: 8,
                      background: "var(--surface-sunken)",
                      border: "var(--bw) solid var(--border)",
                      borderRadius: "var(--r-pill)",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${String(Math.min(100, Math.max(0, val * 100)))}%`,
                        height: "100%",
                        background: "var(--cat-1)",
                      }}
                    />
                  </div>
                  <span className="mono" style={{ textAlign: "right" }}>{val.toFixed(3)}</span>
                </div>
              ))}
            </div>
          ) : null}

          {latestReport && typeof rep.grid === "string" ? (
            <div
              style={{
                display: "flex",
                justifyContent: "flex-start",
                padding: "var(--sp-2)",
                borderRadius: "var(--r-md)",
                border: "var(--bw) solid var(--border)",
                background: "var(--surface-sunken)",
              }}
            >
              <img
                src={`/api/v1/reports/${String(latestReport.id)}/grid.jpg`}
                alt="Held-out evaluation visual grid"
                style={{
                  maxWidth: "100%",
                  maxHeight: 320,
                  width: "auto",
                  height: "auto",
                  objectFit: "contain",
                  display: "block",
                  borderRadius: "var(--r-sm)",
                }}
              />
            </div>
          ) : null}

          {captionSamples.length > 0 ? (
            <table className="dense" aria-label="Sample generated captions">
              <thead>
                <tr>
                  <th>Predicted</th>
                  <th>Reference</th>
                </tr>
              </thead>
              <tbody>
                {captionSamples.slice(0, 6).map((s, i) => (
                  <tr key={i}>
                    <td>{s.pred ?? "—"}</td>
                    <td className="sub">{s.ref ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}

          {textSamples.length > 0 ? (
            <table className="dense" aria-label="Sample text continuations">
              <thead>
                <tr>
                  <th>Text prompt</th>
                  <th>Completion</th>
                </tr>
              </thead>
              <tbody>
                {textSamples.slice(0, 4).map((s, i) => (
                  <tr key={i}>
                    <td className="sub">{s.prompt ?? "—"}</td>
                    <td>{s.completion ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}

          {comparison.length > 0 ? (
            <table className="dense" aria-label="Model comparison">
              <thead>
                <tr>
                  <th>Version</th>
                  {task === "detection" ? (
                    <>
                      <th className="num">mAP@[.5:.95]</th>
                      <th className="num">mAP@50</th>
                    </>
                  ) : task === "segmentation" ? (
                    <>
                      <th className="num">mIoU</th>
                      <th className="num">Macro Dice</th>
                    </>
                  ) : task === "multimodal_dual" ? (
                    <>
                      <th className="num">I2T R@1</th>
                      <th className="num">T2I R@1</th>
                    </>
                  ) : task === "multimodal_hybrid" ? (
                    <>
                      <th className="num">Text BPB ↓</th>
                      <th className="num">Vision BLEU ↑</th>
                      <th className="num">CIDEr-D ↑</th>
                    </>
                  ) : (
                    <>
                      <th className="num">BLEU</th>
                      <th className="num">CIDEr-D</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {comparison.map((row) => {
                  const vid = typeof row.model_version_id === "string" ? row.model_version_id : "—";
                  return (
                    <tr key={vid}>
                      <td className="mono">
                        {vid} {vid === versionId ? <Badge>this</Badge> : null}
                      </td>
                      {task === "detection" ? (
                        <>
                          <td className="num mono">{fmtNum(row.map_50_95)}</td>
                          <td className="num mono">{fmtNum(row.map_50)}</td>
                        </>
                      ) : task === "segmentation" ? (
                        <>
                          <td className="num mono">{fmtNum(row.miou)}</td>
                          <td className="num mono">{fmtNum(row.macro_dice)}</td>
                        </>
                      ) : task === "multimodal_dual" ? (
                        <>
                          <td className="num mono">{fmtPct(row.i2t_r1)}</td>
                          <td className="num mono">{fmtPct(row.t2i_r1)}</td>
                        </>
                      ) : task === "multimodal_hybrid" ? (
                        <>
                          <td className="num mono">{fmtNum(row.test_text_bpb, 3)}</td>
                          <td className="num mono">{fmtNum(row.bleu, 2)}</td>
                          <td className="num mono">{fmtNum(row.cider_d, 3)}</td>
                        </>
                      ) : (
                        <>
                          <td className="num mono">{fmtNum(row.bleu, 2)}</td>
                          <td className="num mono">{fmtNum(row.cider_d, 3)}</td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : null}
        </div>
      ) : (
        <p className="sub">No held-out evaluation report yet. Run evaluation to score this version on the test split.</p>
      )}
    </section>
  );
}
