// SCR-11's translation report, in a translation adapter's version drawer (M15; M15-sheets_v1
// frame G, G2 2026-12-11; TRANS-1.2.AC1, EVAL-1.4, ADR-0028 rules 30–32). The systems' BLEU and
// chrF with the sacreBLEU signature, the difference from the base as SCR-06's interval bar
// against a dashed zero, the verdict in words with an icon (never colour alone), the
// better/same/worse counts, and examples with each system's differing words underlined.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { api, call } from "../../api/client";
import { ErrorState } from "../../components/states";
import { Modal } from "../../components/Modal";
import { Button, Icon, type IconName, Skeleton } from "../../components/ui";
import { count } from "../../lib/format";
import { scriptFont } from "../../lib/languages";
import { axisOf } from "../report/CaptionReport";

interface Interval {
  difference: number;
  low: number;
  high: number;
  verdict: "better" | "same" | "worse";
}
interface SystemScore {
  name: string;
  label: string;
  /** Absent in reports made before EVAL-1.4: the base or an adapter. */
  kind?: "base" | "adapter" | "scratch";
  version_id: string | null;
  bleu: number;
  chrf: number;
  bleu_vs_base: Interval | null;
  chrf_vs_base: Interval | null;
  better: number;
  same: number;
  worse: number;
}
interface Example {
  index: number;
  row_key: string;
  gain: number;
  source: string;
  reference: string;
  outputs: Record<string, string>;
}
export interface TranslateBody {
  pairs: number;
  base: string;
  base_revision: string;
  source_lang: string;
  target_lang: string;
  decoding: string;
  systems: SystemScore[];
  bleu_signature: string;
  chrf_signature: string;
  examples: Example[];
}

const SAY: Record<Interval["verdict"], { words: string; icon: IconName; tone: string }> = {
  better: { words: "clearly better", icon: "check", tone: "ok" },
  same: { words: "within the noise", icon: "info", tone: "" },
  worse: { words: "worse", icon: "alert", tone: "no" },
};

const signed = (v: number, digits = 2) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;

/** Which words of ``line`` are not in ``other``, by a word-level longest common subsequence:
 * the parts underlined (frame G region 4: underlined, not coloured). */
export function differing(line: string, other: string): { word: string; differs: boolean }[] {
  const a = line.split(/\s+/).filter(Boolean);
  const b = other.split(/\s+/).filter(Boolean);
  const table = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      const row = table[i] as number[];
      row[j] = a[i] === b[j] ? ((table[i + 1] as number[])[j + 1] ?? 0) + 1 : Math.max((table[i + 1] as number[])[j] ?? 0, row[j + 1] ?? 0);
    }
  }
  const out: { word: string; differs: boolean }[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length) {
    if (j < b.length && a[i] === b[j]) {
      out.push({ word: a[i] ?? "", differs: false });
      i++;
      j++;
    } else if (j < b.length && ((table[i + 1] as number[])[j] ?? 0) < ((table[i] as number[])[j + 1] ?? 0)) {
      j++;
    } else {
      out.push({ word: a[i] ?? "", differs: true });
      i++;
    }
  }
  return out;
}

function Line({ text, against, lang }: { text: string; against: string; lang: string }) {
  return (
    <span className={scriptFont(lang)} lang={lang}>
      {differing(text, against).map((w, n) => (
        <span key={n}>
          {n ? " " : null}
          {w.differs ? <u>{w.word}</u> : w.word}
        </span>
      ))}
    </span>
  );
}

/** *Add a system…* (frame G): the other models trained on this split that can join the report. */
function AddSystem({ versionId, inReport, open, onClose, onBuild }: {
  versionId: string;
  inReport: string[];
  open: boolean;
  onClose: () => void;
  onBuild: (others: string[]) => void;
}) {
  const [picked, setPicked] = useState<string[] | null>(null);
  const offered = useQuery({
    queryKey: ["model-versions", versionId, "report-systems"],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}/report-systems", { params: { path: { version_id: versionId } } })),
    enabled: open,
  });
  const items = offered.data ?? [];
  const chosen = (picked ?? inReport).filter((id) => items.some((i) => i.version_id === id));
  const close = () => { setPicked(null); onClose(); };
  return (
    <Modal
      open={open}
      onOpenChange={(o) => { if (!o) close(); }}
      title="Add a system"
      icon={<Icon name="plus" />}
      width={520}
      footer={
        <>
          <span className="spacer" />
          <Button size="sm" variant="ghost" onClick={close}>Cancel</Button>
          <Button size="sm" variant="primary" disabled={chosen.length === 0} onClick={() => { onBuild(chosen); close(); }}>Build the report</Button>
        </>
      }
    >
      {offered.isPending ? <Skeleton width={420} height={60} /> : offered.isError ? (
        <ErrorState error={offered.error} title="The models could not be listed" onRetry={() => void offered.refetch()} />
      ) : items.length === 0 ? (
        <p>No other translation model trained on this split has its weights. Train a fine-tune or a model from scratch on it first.</p>
      ) : (
        <fieldset className="m15-add">
          <legend>Compared with the base and this model, on the same test pairs. At most two.</legend>
          {items.map((i) => (
            <label key={i.version_id}>
              <input
                className="cb"
                type="checkbox"
                checked={chosen.includes(i.version_id)}
                disabled={!chosen.includes(i.version_id) && chosen.length >= 2}
                onChange={(e) => { setPicked(e.target.checked ? [...chosen, i.version_id] : chosen.filter((c) => c !== i.version_id)); }}
              />
              <span className="mono">{i.version_id}</span> {i.label}
            </label>
          ))}
        </fieldset>
      )}
    </Modal>
  );
}

const kindOf = (s: SystemScore) => s.kind ?? (s.version_id === null ? "base" : "adapter");
const WHO = { base: "Base", adapter: "LoRA", scratch: "Scratch" } as const;

/** "Scratch: 1.1 BLEU · MarianMT: 10.8 · fine-tuned: 12.0." (EVAL-1.4.AC1: both shown). */
export function reading(systems: SystemScore[]): string {
  const best = (k: "base" | "adapter" | "scratch") => {
    const found = systems.filter((s) => kindOf(s) === k).map((s) => s.bleu);
    return found.length ? Math.max(...found).toFixed(1) : null;
  };
  const tuned = best("adapter");
  return `Scratch: ${best("scratch") ?? "—"} BLEU · MarianMT: ${best("base") ?? "—"}${tuned ? ` · fine-tuned: ${tuned}` : ""}.`;
}

export function TranslateReport({ versionId, canBuild }: { versionId: string; canBuild: boolean }) {
  const client = useQueryClient();
  const [all, setAll] = useState(false);
  const [adding, setAdding] = useState(false);
  const reports = useQuery({
    queryKey: ["model-versions", versionId, "reports"],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId } } })),
    refetchInterval: (q) => (q.state.data?.building ? 5000 : false),
  });
  const build = useMutation({
    mutationFn: (others: string[]) => call(() => api.POST("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId } }, ...(others.length ? { body: { others } } : {}) })),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["model-versions", versionId, "reports"] }),
  });

  if (reports.isPending) return <Skeleton width={480} height={160} />;
  if (reports.isError) return <ErrorState error={reports.error} title="The translation report could not be loaded" onRetry={() => void reports.refetch()} />;
  const latest = reports.data.items.find((r) => r.kind === "translate_compare") ?? null;
  const building = reports.data.building ?? null;
  const body = latest ? (latest.report as unknown as TranslateBody) : null;
  const others = body ? body.systems.flatMap((s) => (s.version_id !== null && s.version_id !== versionId ? [s.version_id] : [])) : [];
  const withScratch = body?.systems.some((s) => kindOf(s) === "scratch") ?? false;
  const header = (
    <header>
      <h3>Translation report</h3>
      {latest && body ? <span className="sub">{count(body.pairs)} test pairs · sacreBLEU · report {latest.id}</span> : null}
      <span className="spacer" style={{ flex: 1 }} />
      {latest && canBuild && !building ? (
        <>
          <Button size="sm" disabled={build.isPending} onClick={() => { setAdding(true); }}><Icon name="plus" />Add a system…</Button>
          <Button size="sm" disabled={build.isPending} onClick={() => { build.mutate(others); }}><Icon name="refresh" />Rebuild</Button>
          <AddSystem versionId={versionId} inReport={others} open={adding} onClose={() => { setAdding(false); }} onBuild={(ids) => { build.mutate(ids); }} />
        </>
      ) : null}
    </header>
  );
  if (building) {
    const stage = building.stages[0];
    const pct = stage?.total ? Math.round((100 * (stage.step ?? 0)) / stage.total) : null;
    return (
      <section className="ir scr06" aria-label="Translation report">
        {header}
        <div className="ir-building" role="status">
          <span><span className="spinner" /> <b>{building.state === "running" ? "Building" : "Queued"}</b> · <Link className="mono" to={`/jobs/${building.id}`}>{building.id}</Link>{stage?.activity ? ` · ${stage.activity}` : ""}</span>
          <span className="progress"><i style={{ "--p": `${String(pct ?? 0)}%` } as React.CSSProperties} /></span>
          <span>{pct === null ? "About 2 min on the GPU." : `${String(pct)} %. The table appears when it ends.`}</span>
        </div>
      </section>
    );
  }
  if (!latest || !body) {
    return (
      <section className="ir scr06" aria-label="Translation report">
        <div className="state">
          <Icon name="report" />
          <b>No translation report yet.</b>
          <p>Translates the split’s test pairs with the base and with this model, and scores them with sacreBLEU: about 2 min on the GPU.</p>
          {build.isError ? <ErrorState error={build.error} title="The report could not be started" /> : null}
          <Button size="sm" variant="primary" disabled={!canBuild || build.isPending} onClick={() => { build.mutate([]); }}><Icon name="report" />Build</Button>
        </div>
      </section>
    );
  }
  const base = body.systems.find((s) => s.version_id === null) ?? body.systems[0];
  const newest = [...body.systems].reverse().find((s) => s.version_id !== null) ?? null;
  const interval = newest?.bleu_vs_base ?? null;
  const axis = interval ? axisOf(interval.low, interval.high) : null;
  const at = (x: number) => (axis ? `${String(((x - axis.from) / (axis.to - axis.from)) * 100)}%` : "0%");
  const shown = all ? body.examples : body.examples.slice(0, 2);
  const lang = body.target_lang;
  return (
    <section className="ir scr06" aria-label="Translation report">
      {header}
      {build.isError ? <ErrorState error={build.error} title="The report could not be started" /> : null}
      {withScratch ? <h4 className="m15-h4">Scratch against pretrained</h4> : null}
      <table className="m15-sys">
        <thead><tr><th>System</th><th style={{ textAlign: "right" }}>BLEU</th><th style={{ textAlign: "right" }}>chrF</th><th style={{ textAlign: "right" }}>BLEU vs base</th><th>Verdict</th></tr></thead>
        <tbody>
          {body.systems.map((s) => {
            const say = s.bleu_vs_base ? SAY[s.bleu_vs_base.verdict] : null;
            return (
              <tr key={s.name}>
                <td className={s.version_id ? "mono" : undefined}>{s.version_id ? `${s.version_id} · ${kindOf(s) === "scratch" ? "from scratch" : "LoRA"}` : <>{body.base} <span className="vbase">Base</span></>}</td>
                <td className="r"><b>{s.bleu.toFixed(2)}</b></td>
                <td className="r"><b>{s.chrf.toFixed(1)}</b></td>
                <td className="r">{s.bleu_vs_base ? <>{signed(s.bleu_vs_base.difference)} <span style={{ color: "var(--text-muted)" }}>({signed(s.bleu_vs_base.low)} to {signed(s.bleu_vs_base.high)})</span></> : "—"}</td>
                <td>{say ? <span className={`m15-say ${say.tone}`}><Icon name={say.icon} />{say.words}</span> : null}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {withScratch ? <p className="ptext">{reading(body.systems)} The same training pairs; pretraining is the difference.</p> : null}
      <p className="ptext mono" style={{ fontSize: "var(--fs-11)" }}>{body.bleu_signature}</p>
      {interval && axis ? (
        <div>
          <div className="rf-ci" role="img" aria-label={`BLEU difference ${signed(interval.difference)}, interval ${signed(interval.low)} to ${signed(interval.high)}; zero is ${interval.low <= 0 && interval.high >= 0 ? "inside" : "outside"} it`}>
            <span className="ax" />
            <span className="zero" style={{ left: at(0) }} />
            <span className="bar" style={{ left: at(interval.low), width: `${String(((interval.high - interval.low) / (axis.to - axis.from)) * 100)}%` }} />
            <span className="pt" style={{ left: at(interval.difference) }} />
          </div>
          <div className="rf-ax" aria-hidden="true">{axis.ticks.map((t) => <span key={t}>{Math.abs(t) < 1e-9 ? "0" : signed(t, 1)}</span>)}</div>
          <p className="ptext">BLEU, {newest && kindOf(newest) === "scratch" ? "from scratch" : "LoRA"} minus base. The bar is the 95 % interval from 1,000 paired resamples, the mark its middle, the dashed line no difference.</p>
        </div>
      ) : null}
      {newest ? (
        <div className="ir-counts"><span>better <b>{count(newest.better)}</b></span><span>same <b>{count(newest.same)}</b></span><span>worse <b>{count(newest.worse)}</b></span><span style={{ color: "var(--text-muted)" }}>of {count(body.pairs)}, by sentence chrF ±1</span></div>
      ) : null}
      {shown.map((e) => {
        const baseLine = e.outputs[base?.name ?? "base"] ?? "";
        const otherLine = newest ? e.outputs[newest.name] ?? "" : "";
        return (
          <div key={e.index} className="m15-ex">
            <div><span className="who">Source</span><span>{e.source}</span></div>
            <div><span className="who">Base</span><Line text={baseLine} against={otherLine} lang={lang} /></div>
            {body.systems.filter((s) => s.version_id !== null).map((s) => (
              <div key={s.name}><span className="who">{WHO[kindOf(s)]}</span><Line text={e.outputs[s.name] ?? ""} against={baseLine} lang={lang} /></div>
            ))}
            <div><span className="who">Reference</span><span className={scriptFont(lang)} lang={lang}>{e.reference}</span></div>
          </div>
        );
      })}
      {body.examples.length ? (
        <p className="ptext">
          Differences from the base are underlined in each system’s line. {count(body.examples.length)} examples in all: the largest gains and the largest losses by sentence chrF;{" "}
          <button type="button" className="m15-more" onClick={() => { setAll(!all); }}>{all ? "show 2" : `show all ${String(body.examples.length)}`}</button>.
        </p>
      ) : null}
    </section>
  );
}
