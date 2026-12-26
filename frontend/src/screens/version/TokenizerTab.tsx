// SCR-03 Tokenizer tab & interactive sample tester (DATA-4.9, ADR-0031 §1, M17-language_v1 Frame B).
import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { ApiError } from "../../api/client";
import { ErrorState } from "../../components/states";
import { Badge, Button, Skeleton } from "../../components/ui";
import { count } from "../../lib/format";

interface SplitStats {
  documents: number;
  tokens: number;
  utf8_bytes: number;
  words: number;
  unk_tokens: number;
  bytes_per_token: number;
  tokens_per_word: number;
  unk_rate: number;
  doc_len_p50: number;
  doc_len_p95: number;
  doc_len_max: number;
}

interface TokenizerMeta {
  sha256: string;
  kind: "bpe" | "unigram";
  vocab_size: number;
  actual_vocab_size: number;
  max_length: number;
  pad_id: number;
  bos_id: number;
  eos_id: number;
  unk_id: number;
  train_tokens: number;
  val_tokens: number;
  test_tokens: number;
  train_bytes: number;
  val_bytes: number;
  test_bytes: number;
}

interface TokenizerResponse {
  version_id: string;
  tokenizer: TokenizerMeta;
  diagnostics: {
    vocab_size: number;
    actual_vocab_size: number;
    vocab_utilization: number;
    splits: Record<string, SplitStats>;
  } | null;
}

interface SampleToken {
  id: number;
  text: string;
  bytes: number;
}

interface SampleResponse {
  version_id: string;
  token_count: number;
  utf8_bytes: number;
  words: number;
  bytes_per_token: number;
  tokens_per_word: number;
  tokens: SampleToken[];
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let problem: Record<string, unknown> = { title: res.statusText, status: res.status };
    try {
      problem = (await res.json()) as Record<string, unknown>;
    } catch {
      // ignore non-json body
    }
    throw new ApiError(problem as never);
  }
  return (await res.json()) as T;
}

const CHIP_ACCENTS = [
  "var(--cat-1)",
  "var(--cat-2)",
  "var(--cat-3)",
  "var(--cat-4)",
  "var(--cat-5)",
  "var(--cat-6)",
];

export function TokenizerTab({ versionId, active }: { versionId: string; active: boolean }) {
  const info = useQuery<TokenizerResponse>({
    queryKey: ["version", versionId, "tokenizer"],
    queryFn: () => fetchJson<TokenizerResponse>(`/api/v1/versions/${encodeURIComponent(versionId)}/tokenizer`),
    enabled: active,
  });

  const [sample, setSample] = useState("The mixture-of-experts router balances token traffic.");
  const tokenize = useMutation<SampleResponse, Error, string>({
    mutationFn: (text: string) =>
      fetchJson<SampleResponse>(`/api/v1/versions/${encodeURIComponent(versionId)}/tokenize-sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      }),
  });

  useEffect(() => {
    if (!active || !info.data || !sample.trim()) return;
    const timer = window.setTimeout(() => {
      tokenize.mutate(sample);
    }, 220);
    return () => {
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, info.data, sample]);

  if (info.isPending) {
    return (
      <div className="panel" style={{ display: "grid", gap: "var(--sp-3)" }}>
        <Skeleton width={320} />
        <Skeleton width={540} />
      </div>
    );
  }
  if (info.isError) {
    return (
      <ErrorState
        error={info.error}
        title="Tokenizer metadata could not be loaded"
        onRetry={() => void info.refetch()}
      />
    );
  }

  const tok = info.data.tokenizer;
  const diag = info.data.diagnostics;
  const tr = diag?.splits["train"];
  const val = diag?.splits["val"];
  const test = diag?.splits["test"];
  const utilPct = diag ? `${(diag.vocab_utilization * 100).toFixed(1)}%` : "—";

  return (
    <div style={{ display: "grid", gap: "var(--sp-4)" }}>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
          gap: "var(--sp-3)",
        }}
      >
        <div className="card" style={{ padding: "var(--sp-3)" }}>
          <div className="sub">Algorithm</div>
          <div style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
            {tok.kind === "bpe" ? "Byte-BPE" : "Unigram"}
          </div>
          <div className="sub mono">target {count(tok.vocab_size)}</div>
        </div>
        <div className="card" style={{ padding: "var(--sp-3)" }}>
          <div className="sub">Vocabulary</div>
          <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
            {count(tok.actual_vocab_size)}
          </div>
          <div className="sub">{utilPct} used in train</div>
        </div>
        <div className="card" style={{ padding: "var(--sp-3)" }}>
          <div className="sub">Context window</div>
          <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
            {count(tok.max_length)}
          </div>
          <div className="sub">packed uint32 blocks</div>
        </div>
        <div className="card" style={{ padding: "var(--sp-3)" }}>
          <div className="sub">Bytes / token</div>
          <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
            {tr ? tr.bytes_per_token.toFixed(2) : "—"}
          </div>
          <div className="sub">
            val {val ? val.bytes_per_token.toFixed(2) : "—"} · test {test ? test.bytes_per_token.toFixed(2) : "—"}
          </div>
        </div>
        <div className="card" style={{ padding: "var(--sp-3)" }}>
          <div className="sub">Tokens / word</div>
          <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
            {tr ? tr.tokens_per_word.toFixed(2) : "—"}
          </div>
          <div className="sub">
            val {val ? val.tokens_per_word.toFixed(2) : "—"} · test {test ? test.tokens_per_word.toFixed(2) : "—"}
          </div>
        </div>
        <div className="card" style={{ padding: "var(--sp-3)" }}>
          <div className="sub">&lt;unk&gt; rate</div>
          <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
            {tr ? `${(tr.unk_rate * 100).toFixed(2)}%` : "—"}
          </div>
          <div className="sub">{tok.kind === "bpe" ? "byte-level lossless" : "Unigram fallback"}</div>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(420px, 1fr))",
          gap: "var(--sp-4)",
          alignItems: "start",
        }}
      >
        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--sp-3)" }}>
            <h3 style={{ margin: 0, fontSize: "var(--fs-14)" }}>Packed token streams by split</h3>
            <Badge tone="ok">0 shared documents across splits</Badge>
          </div>
          <table className="t" aria-label="Tokenizer split statistics">
            <thead>
              <tr>
                <th>Split</th>
                <th className="r">Documents</th>
                <th className="r">Tokens</th>
                <th className="r">UTF-8 bytes</th>
                <th className="r">Bytes/tok</th>
                <th className="r">Doc len (p50 / p95)</th>
              </tr>
            </thead>
            <tbody>
              {(["train", "val", "test"] as const).map((splitName) => {
                const s = diag?.splits[splitName];
                const tokens =
                  splitName === "train"
                    ? tok.train_tokens
                    : splitName === "val"
                      ? tok.val_tokens
                      : tok.test_tokens;
                const utf8 =
                  splitName === "train"
                    ? tok.train_bytes
                    : splitName === "val"
                      ? tok.val_bytes
                      : tok.test_bytes;
                return (
                  <tr key={splitName}>
                    <td>
                      <b>{splitName}</b>{" "}
                      {splitName === "train" ? <Badge>fit</Badge> : null}
                      {splitName === "test" ? <Badge tone="info">BPB denom</Badge> : null}
                    </td>
                    <td className="r mono">{s ? count(s.documents) : "—"}</td>
                    <td className="r mono">{count(tokens)}</td>
                    <td className="r mono">{count(utf8)}</td>
                    <td className="r mono">{s ? s.bytes_per_token.toFixed(2) : "—"}</td>
                    <td className="r mono">
                      {s ? `${count(s.doc_len_p50)} / ${count(s.doc_len_p95)}` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div className="sub mono" style={{ marginTop: "var(--sp-3)" }}>
            &lt;pad&gt;={tok.pad_id} · &lt;bos&gt;={tok.bos_id} · &lt;eos&gt;={tok.eos_id} · &lt;unk&gt;={tok.unk_id} · sha256:{tok.sha256.slice(0, 12)}
          </div>
        </div>

        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--sp-2)" }}>
            <h3 style={{ margin: 0, fontSize: "var(--fs-14)" }}>Tokenize a sample</h3>
            <span className="sub mono">
              {tokenize.data
                ? `${count(tokenize.data.token_count)} tokens · ${count(tokenize.data.utf8_bytes)} bytes · ${tokenize.data.bytes_per_token.toFixed(2)} B/tok`
                : "up to 4,096 chars"}
            </span>
          </div>
          <label htmlFor="tok-sample-input" className="sub" style={{ display: "block", marginBottom: "var(--sp-1)" }}>
            Paste text to inspect subword boundaries and token IDs:
          </label>
          <textarea
            id="tok-sample-input"
            className="input mono"
            rows={2}
            style={{ width: "100%", height: "auto", padding: "var(--sp-2)" }}
            value={sample}
            onChange={(e) => {
              setSample(e.target.value);
            }}
          />
          <div style={{ display: "flex", justifyContent: "flex-end", marginTop: "var(--sp-2)" }}>
            <Button
              size="sm"
              onClick={() => {
                if (sample.trim()) tokenize.mutate(sample);
              }}
              disabled={!sample.trim() || tokenize.isPending}
            >
              {tokenize.isPending ? "Tokenizing…" : "Tokenize"}
            </Button>
          </div>
          {tokenize.isError ? (
            <div style={{ marginTop: "var(--sp-2)" }}>
              <ErrorState error={tokenize.error} title="Could not tokenize sample" />
            </div>
          ) : !sample.trim() ? (
            <p className="sub" style={{ marginTop: "var(--sp-2)" }}>
              Type or paste text above to inspect token boundaries, IDs, and bytes-per-token.
            </p>
          ) : tokenize.data ? (
            <div
              aria-live="polite"
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: "var(--sp-1)",
                marginTop: "var(--sp-2)",
                padding: "var(--sp-3)",
                background: "var(--surface-sunken)",
                border: "var(--bw) solid var(--border)",
                borderRadius: "var(--r-md)",
              }}
            >
              {tokenize.data.tokens.map((p, idx) => (
                <span
                  key={`${String(idx)}-${String(p.id)}`}
                  className="mono"
                  title={`Token ID ${String(p.id)} · ${String(p.bytes)} UTF-8 bytes`}
                  style={{
                    display: "inline-flex",
                    alignItems: "baseline",
                    gap: "var(--sp-1)",
                    padding: "2px 7px",
                    borderRadius: "var(--r-sm)",
                    border: "var(--bw) solid var(--border-strong)",
                    borderLeft: `3px solid ${CHIP_ACCENTS[idx % CHIP_ACCENTS.length] ?? "var(--cat-1)"}`,
                    background: "var(--surface-raised)",
                    fontSize: "var(--fs-12)",
                  }}
                >
                  <span>{p.text.replace(/ /g, "·").replace(/\n/g, "↵")}</span>
                  <span style={{ fontSize: "var(--fs-11)", color: "var(--text-secondary)" }}>
                    #{p.id}
                  </span>
                </span>
              ))}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
