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

export function TranslateReport({ versionId, canBuild }: { versionId: string; canBuild: boolean }) {
  const client = useQueryClient();
  const [all, setAll] = useState(false);
  const reports = useQuery({
    queryKey: ["model-versions", versionId, "reports"],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId } } })),
    refetchInterval: (q) => (q.state.data?.building ? 5000 : false),
  });
  const build = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId } } })),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["model-versions", versionId, "reports"] }),
  });

  if (reports.isPending) return <Skeleton width={480} height={160} />;
  if (reports.isError) return <ErrorState error={reports.error} title="The translation report could not be loaded" onRetry={() => void reports.refetch()} />;
  const latest = reports.data.items.find((r) => r.kind === "translate_compare") ?? null;
  const building = reports.data.building ?? null;
  const body = latest ? (latest.report as unknown as TranslateBody) : null;
  const header = (
    <header>
      <h3>Translation report</h3>
      {latest && body ? <span className="sub">{count(body.pairs)} test pairs · sacreBLEU · report {latest.id}</span> : null}
      <span className="spacer" style={{ flex: 1 }} />
      {latest && canBuild && !building ? <Button size="sm" disabled={build.isPending} onClick={() => { build.mutate(); }}><Icon name="refresh" />Rebuild</Button> : null}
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
          <p>Translates the split’s test pairs with the base and with this adapter, and scores them with sacreBLEU: about 2 min on the GPU.</p>
          {build.isError ? <ErrorState error={build.error} title="The report could not be started" /> : null}
          <Button size="sm" variant="primary" disabled={!canBuild || build.isPending} onClick={() => { build.mutate(); }}><Icon name="report" />Build</Button>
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
      <table className="m15-sys">
        <thead><tr><th>System</th><th style={{ textAlign: "right" }}>BLEU</th><th style={{ textAlign: "right" }}>chrF</th><th style={{ textAlign: "right" }}>BLEU vs base</th><th>Verdict</th></tr></thead>
        <tbody>
          {body.systems.map((s) => {
            const say = s.bleu_vs_base ? SAY[s.bleu_vs_base.verdict] : null;
            return (
              <tr key={s.name}>
                <td className={s.version_id ? "mono" : undefined}>{s.version_id ? `${s.version_id} · LoRA` : <>{body.base} <span className="vbase">Base</span></>}</td>
                <td className="r"><b>{s.bleu.toFixed(2)}</b></td>
                <td className="r"><b>{s.chrf.toFixed(1)}</b></td>
                <td className="r">{s.bleu_vs_base ? <>{signed(s.bleu_vs_base.difference)} <span style={{ color: "var(--text-muted)" }}>({signed(s.bleu_vs_base.low)} to {signed(s.bleu_vs_base.high)})</span></> : "—"}</td>
                <td>{say ? <span className={`m15-say ${say.tone}`}><Icon name={say.icon} />{say.words}</span> : null}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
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
          <p className="ptext">BLEU, LoRA minus base. The bar is the 95 % interval from 1,000 paired resamples, the mark its middle, the dashed line no difference.</p>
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
              <div key={s.name}><span className="who">LoRA</span><Line text={e.outputs[s.name] ?? ""} against={baseLine} lang={lang} /></div>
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
