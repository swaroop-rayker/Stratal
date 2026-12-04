// SCR-11's before/after report of an image LoRA, in the version drawer (M14; mockup
// M14-sheets_v1 frames F and F2, G2 2026-12-04; IMG-1.3, OC-19, ADR-0026 rules 22–25). In
// SCR-06's caption-comparison look: two tiles, the interval against a dashed zero line, the
// better/same/worse counts, both distributions (base hatched, LoRA filled), then the grid.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";

import { api, call } from "../../api/client";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Button, Icon, Skeleton } from "../../components/ui";
import { count } from "../../lib/format";
import { axisOf } from "../report/CaptionReport";

interface Measure {
  pairs: number;
  base_mean: number;
  lora_mean: number;
  mean_difference: number;
  ci_low: number;
  ci_high: number;
  better: number;
  same: number;
  worse: number;
}
interface Pair { base: number; lora: number; base_photo: number; lora_photo: number }
interface Body {
  to_prompt?: Measure | null;
  to_photo?: Measure | null;
  pairs?: Pair[];
  prompts?: { index: number; caption: string }[];
  seeds?: number[];
  clip_model?: string;
}

const signed = (v: number, digits = 4) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;

/** What the interval says, in words. */
export function verdict(m: Measure, measure: "prompt" | "photo"): string {
  if (m.ci_low <= 0 && m.ci_high >= 0) return "No clear change: zero is inside the interval.";
  if (m.mean_difference > 0) return measure === "photo" ? "Closer to the dataset’s photos." : "Closer to the prompts.";
  return measure === "photo" ? "Further from the dataset’s photos." : "Further from the prompts.";
}

/** Bins of both sides' scores on one axis. */
export function bins(base: number[], lora: number[], n = 10): { edges: number[]; base: number[]; lora: number[] } {
  const all = [...base, ...lora];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const width = (hi - lo) / n || 1;
  const edges = Array.from({ length: n + 1 }, (_, i) => lo + i * width);
  const fill = (xs: number[]) => {
    const out = new Array<number>(n).fill(0);
    for (const x of xs) { const i = Math.min(n - 1, Math.floor((x - lo) / width)); out[i] = (out[i] ?? 0) + 1; }
    return out;
  };
  return { edges, base: fill(base), lora: fill(lora) };
}

function Tile({ title, m, measure }: { title: string; m: Measure; measure: "prompt" | "photo" }) {
  return (
    <div className="ir-tile">
      <span className="k">{title}</span>
      <span className="pair"><span>base</span><b>{m.base_mean.toFixed(4)}</b><span>LoRA</span><b>{m.lora_mean.toFixed(4)}</b></span>
      <span className="v">{signed(m.mean_difference)}</span>
      <span className="ci">95 % {signed(m.ci_low)} to {signed(m.ci_high)}</span>
      <span className="say">{verdict(m, measure)}</span>
    </div>
  );
}

export function ImgReport({ versionId, canBuild }: { versionId: string; canBuild: boolean }) {
  const client = useQueryClient();
  const reports = useQuery({
    queryKey: ["model-versions", versionId, "reports"],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId } } })),
    refetchInterval: (q) => (q.state.data?.building ? 5000 : false),
  });
  const build = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId } } })),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["model-versions", versionId, "reports"] }),
  });
  const [measure, setMeasure] = useState<"prompt" | "photo">("photo");
  const [big, setBig] = useState(false);
  const close = useRef<HTMLButtonElement>(null);

  if (reports.isPending) return <Skeleton width={480} height={160} />;
  if (reports.isError) return <ErrorState error={reports.error} title="The before/after report could not be loaded" onRetry={() => void reports.refetch()} />;
  const latest = reports.data.items.find((r) => r.kind === "img_compare") ?? null;
  const building = reports.data.building ?? null;
  const header = (
    <header>
      <h3>Before and after</h3>
      {latest ? <span className="sub">{count((latest.report as Body).prompts?.length)} test captions × {count((latest.report as Body).seeds?.length)} seeds · CLIP ViT-B/32 · report {latest.id}</span> : null}
      <span className="spacer" />
      {latest && canBuild && !building ? <Button size="sm" disabled={build.isPending} onClick={() => { build.mutate(); }}><Icon name="refresh" />Rebuild</Button> : null}
    </header>
  );
  if (building) {
    const stage = building.stages[0];
    const pct = stage?.total ? Math.round((100 * (stage.step ?? 0)) / stage.total) : null;
    return (
      <section className="ir" aria-label="Before and after">
        {header}
        <div className="ir-building" role="status">
          <span><span className="spinner" /> <b>{building.state === "running" ? "Building" : "Queued"}</b> · <Link className="mono" to={`/jobs/${building.id}`}>{building.id}</Link>{stage?.activity ? ` · ${stage.activity}` : ""}</span>
          <span className="progress"><i style={{ "--p": `${String(pct ?? 0)}%` } as React.CSSProperties} /></span>
          <span>{pct === null ? "About 20 min on the GPU." : `${String(pct)} %. The tiles appear when it ends.`}</span>
        </div>
      </section>
    );
  }
  if (!latest) {
    return (
      <section className="ir" aria-label="Before and after">
        <div className="state">
          <Icon name="report" />
          <b>No before/after report yet.</b>
          <p>Generates the split’s test captions with the LoRA off and on, and scores them with CLIP: about 20 min on the GPU.</p>
          {build.isError ? <ErrorState error={build.error} title="The report could not be started" /> : null}
          <Button size="sm" variant="primary" disabled={!canBuild || build.isPending} onClick={() => { build.mutate(); }}><Icon name="report" />Build</Button>
        </div>
      </section>
    );
  }
  const body = latest.report as Body;
  const m = (measure === "photo" ? body.to_photo : body.to_prompt) ?? body.to_prompt ?? null;
  const pairs = body.pairs ?? [];
  const values = (side: "base" | "lora") => pairs.map((p) => (measure === "photo" ? (side === "base" ? p.base_photo : p.lora_photo) : p[side]));
  const hist = pairs.length ? bins(values("base"), values("lora")) : null;
  const max = hist ? Math.max(1, ...hist.base, ...hist.lora) : 1;
  const axis = m ? axisOf(m.ci_low, m.ci_high) : null;
  const at = (x: number) => (axis ? `${String(((x - axis.from) / (axis.to - axis.from)) * 100)}%` : "0%");
  return (
    <section className="ir scr06" aria-label="Before and after">
      {header}
      {build.isError ? <ErrorState error={build.error} title="The report could not be started" /> : null}
      <div className="ir-tiles">
        {body.to_prompt ? <Tile title="CLIP score to the prompt" m={body.to_prompt} measure="prompt" /> : null}
        {body.to_photo ? <Tile title="CLIP score to the real photo" m={body.to_photo} measure="photo" /> : null}
      </div>
      {body.to_photo ? (
        <span className="group-btns" role="group" aria-label="Measure shown">
          <button type="button" className="btn sm" aria-pressed={measure === "prompt"} onClick={() => { setMeasure("prompt"); }}>To the prompt</button>
          <button type="button" className="btn sm" aria-pressed={measure === "photo"} onClick={() => { setMeasure("photo"); }}>To the real photo</button>
        </span>
      ) : null}
      {m && axis ? (
        <div>
          <div className="rf-ci" role="img" aria-label={`${measure === "photo" ? "To the real photo" : "To the prompt"}: ${signed(m.mean_difference)}, interval ${signed(m.ci_low)} to ${signed(m.ci_high)}; zero is ${m.ci_low <= 0 && m.ci_high >= 0 ? "inside" : "outside"} it`}>
            <span className="ax" />
            <span className="zero" style={{ left: at(0) }} />
            <span className="bar" style={{ left: at(m.ci_low), width: `${String(((m.ci_high - m.ci_low) / (axis.to - axis.from)) * 100)}%` }} />
            <span className="pt" style={{ left: at(m.mean_difference) }} />
          </div>
          <div className="rf-ax" aria-hidden="true">{axis.ticks.map((t) => <span key={t}>{Math.abs(t) < 1e-9 ? "0" : signed(t, 3)}</span>)}</div>
          <p className="ptext">{measure === "photo" ? "To the real photo." : "To the prompt."} The bar is the 95 % interval, the mark its middle, the dashed line no difference.</p>
        </div>
      ) : null}
      {m ? (
        <div className="ir-counts"><span>better <b>{count(m.better)}</b></span><span>same <b>{count(m.same)}</b></span><span>worse <b>{count(m.worse)}</b></span><span className="muted">of {count(m.pairs)} pairs</span></div>
      ) : null}
      {hist ? (
        <div>
          <div className="rf-key" aria-hidden="true"><span><i className="raw" />base</span><span><i className="ref" />LoRA</span></div>
          <div className="rf-hist" role="img" aria-label="Both distributions of the score, base and LoRA; the table follows" style={{ gridTemplateColumns: `repeat(${String(hist.base.length)}, 1fr)`, height: 96 }}>
            {hist.base.map((b, i) => (
              <div key={i} title={`${(hist.edges[i] ?? 0).toFixed(3)}–${(hist.edges[i + 1] ?? 0).toFixed(3)}: ${String(b)} base, ${String(hist.lora[i] ?? 0)} LoRA`}>
                <i className={b ? "raw" : "z"} style={{ height: `${String((b / max) * 100)}%` }} />
                <i className={hist.lora[i] ? "ref" : "z"} style={{ height: `${String(((hist.lora[i] ?? 0) / max) * 100)}%` }} />
              </div>
            ))}
          </div>
          <div className="rf-ax" aria-hidden="true"><span>{(hist.edges[0] ?? 0).toFixed(2)}</span><span>{(hist.edges[hist.edges.length - 1] ?? 0).toFixed(2)}</span></div>
          <table className="sr-only">
            <caption>Score bins</caption>
            <thead><tr><th>From</th><th>To</th><th>Base</th><th>LoRA</th></tr></thead>
            <tbody>{hist.base.map((b, i) => <tr key={i}><td>{(hist.edges[i] ?? 0).toFixed(3)}</td><td>{(hist.edges[i + 1] ?? 0).toFixed(3)}</td><td>{b}</td><td>{hist.lora[i]}</td></tr>)}</tbody>
          </table>
        </div>
      ) : null}
      <button type="button" className="ir-grid" onClick={() => { setBig(true); }} aria-label="Open the grid full size: base above, LoRA below">
        <span className="lab"><span>base</span><span>LoRA</span></span>
        <img src={`/api/v1/reports/${String(latest.id)}/grid.jpg`} alt="Eight test captions at seed 0: base above, LoRA below" loading="lazy" />
      </button>
      <p className="ptext">Each column is one test caption at its first seed. Two seeds of one prompt are not independent, so the interval is somewhat too narrow.</p>
      <Modal
        open={big}
        onOpenChange={setBig}
        title="Before and after: base above, LoRA below"
        icon={<Icon name="image" />}
        width={1080}
        initialFocus={close}
        footer={<><span className="spacer" /><Button ref={close} size="sm" variant="ghost" onClick={() => { setBig(false); }}>Close <kbd>Esc</kbd></Button></>}
      >
        <div className="gen-big">
          <img src={`/api/v1/reports/${String(latest.id)}/grid.jpg`} alt="The grid at full size" style={{ aspectRatio: "auto" }} />
          <ol className="ir-captions">{(body.prompts ?? []).slice(0, 8).map((p) => <li key={p.index}>{p.caption}</li>)}</ol>
        </div>
      </Modal>
    </section>
  );
}
