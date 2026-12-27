// SCR-01 frame G: toasts from `job` messages on the global stream.
// Completed toasts close after 6 s; failed and stalled stay until dismissed.
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";

import type { Job } from "../api/client";
import { useFeedMessage } from "../api/stream";
import { Button, Icon } from "../components/ui";
import { bytes, duration } from "../lib/format";

interface Toast {
  key: string;
  job: Job;
}

const LOUD = new Set(["failed", "stalled"]);
const SHOWN = new Set(["completed", "failed", "stalled"]);
const AUTO_CLOSE_MS = 6000;
const DISMISSED_KEY = "stratal:dismissed_toasts";

function loadDismissed(): Set<string> {
  try {
    const raw = window.sessionStorage.getItem(DISMISSED_KEY);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? new Set(parsed.filter((x): x is string => typeof x === "string")) : new Set();
  } catch {
    return new Set();
  }
}

function saveDismissed(keys: Set<string>): void {
  try {
    window.sessionStorage.setItem(DISMISSED_KEY, JSON.stringify([...keys].slice(-200)));
  } catch {
    // ignore storage quota errors
  }
}

function seconds(job: Job): number | null {
  if (!job.started_at || !job.finished_at) return null;
  return (new Date(job.finished_at).getTime() - new Date(job.started_at).getTime()) / 1000;
}

/** What a finished purge removed, from its stage's metrics (ADR-0024). */
export function purgeSummary(job: Job): string {
  const m = (job.stages[0]?.metrics ?? {}) as Record<string, unknown>;
  const n = (key: string) => (typeof m[key] === "number" ? m[key] : 0);
  const parts = [
    ["datasets_deleted", "dataset", "datasets"],
    ["versions_deleted", "version", "versions"],
    ["jobs_deleted", "job", "jobs"],
    ["lineages_deleted", "model", "models"],
    ["model_versions_deleted", "model version", "model versions"],
    ["pretrained_removed", "downloaded model", "downloaded models"],
  ]
    .filter(([key]) => n(key as string) > 0)
    .map(([key, one, many]) => `${String(n(key as string))} ${n(key as string) === 1 ? one : many}`);
  const what = parts.length > 0 ? `Deleted ${parts.join(", ")}` : "Nothing was deleted";
  return `${what} · freed ${bytes(n("bytes_freed"))}`;
}

function failedStage(job: Job): string | null {
  return job.stages.find((s) => s.status === "failed")?.name ?? null;
}

export function Toasts() {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const seen = useRef<Set<string>>(loadDismissed());
  const navigate = useNavigate();

  const dismiss = useCallback((key: string) => {
    seen.current.add(key);
    saveDismissed(seen.current);
    setToasts((list) => list.filter((t) => t.key !== key));
  }, []);

  const onJob = useCallback((job: Job) => {
    const purging = job.kind === "purge" && job.state === "running";
    if (!SHOWN.has(job.state) && !purging) return;
    const key = `${job.id}:${job.state}:${String(job.attempt)}`;
    if (seen.current.has(key)) return;
    seen.current.add(key);
    // A purge's result replaces its "Deleting…".
    const replaced = (t: Toast) => job.kind === "purge" && t.job.id === job.id;
    setToasts((list) => [...list.filter((t) => !replaced(t)), { key, job }].slice(-4));
  }, []);
  useFeedMessage("job", onJob);

  useEffect(() => {
    // A purge's "Deleting…" closes when its result arrives, or after the usual time.
    const quiet = toasts.filter((t) => !LOUD.has(t.job.state));
    const timers = quiet.map((t) => window.setTimeout(() => { dismiss(t.key); }, AUTO_CLOSE_MS));
    return () => {
      timers.forEach((timer) => { window.clearTimeout(timer); });
    };
  }, [toasts, dismiss]);

  if (toasts.length === 0) return null;
  return (
    <div className="toasts">
      {toasts.map(({ key, job }) => {
        const loud = LOUD.has(job.state);
        const color = job.state === "completed" ? "var(--success)" : job.state === "stalled" ? "var(--state-stalled)" : "var(--danger)";
        const style = { "--c": color } as React.CSSProperties;
        if (job.kind === "purge" && !loud) {
          const done = job.state === "completed";
          return (
            <div key={key} className="toast" role="status" style={{ "--c": done ? "var(--success)" : "var(--info)" } as React.CSSProperties}>
              <Icon name={done ? "check" : "clock"} />
              <div>
                <b>{done ? purgeSummary(job) : "Deleting…"}</b>
                <span><span className="mono">{job.id}</span> · purge{done ? "" : " · running"}</span>
              </div>
              <button type="button" className="btn ghost sm x" aria-label="Dismiss" onClick={() => { dismiss(key); }}>
                <Icon name="x" />
              </button>
            </div>
          );
        }
        if (!loud) {
          return (
            <div key={key} className="toast" role="status" style={style}>
              <Icon name="check" />
              <div>
                <b>
                  <span className="mono">{job.id}</span> completed · {duration(seconds(job))}
                </b>
                {job.output_version_id ? (
                  <span>
                    Output <span className="mono">{job.output_version_id}</span>
                  </span>
                ) : null}
              </div>
              <button type="button" className="btn ghost sm x" aria-label="Dismiss" onClick={() => { dismiss(key); }}>
                <Icon name="x" />
              </button>
            </div>
          );
        }
        const stage = failedStage(job) ?? job.current_stage;
        return (
          <div key={key} className="toast" role="alert" style={style}>
            <Icon name={job.state === "stalled" ? "hourglass" : "alert"} />
            <div style={{ flex: 1, minWidth: 0 }}>
              <b>
                <span className="mono">{job.id}</span> {job.state}
                {stage ? ` in ${stage}` : ""}
              </b>
              {job.error ? (
                <span>
                  <span className="mono">{job.error.code}</span>
                  {job.error.reason ? ` · ${job.error.reason}` : ""}
                </span>
              ) : null}
              {job.error?.suggested_action ? (
                <>
                  <br />
                  <span>
                    <b style={{ display: "inline", color: "var(--text-primary)" }}>Do:</b>{" "}
                    {job.error.suggested_action}
                  </span>
                </>
              ) : null}
              <div className="acts">
                <Button
                  size="sm"
                  variant="primary"
                  onClick={() => {
                    dismiss(key);
                    void navigate(`/jobs/${job.id}`);
                  }}
                >
                  Open job
                </Button>
                <Button size="sm" variant="ghost" onClick={() => { dismiss(key); }}>
                  Dismiss
                </Button>
              </div>
            </div>
            <button
              type="button"
              className="btn ghost sm x"
              aria-label="Close notification"
              onClick={() => { dismiss(key); }}
            >
              <Icon name="x" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
