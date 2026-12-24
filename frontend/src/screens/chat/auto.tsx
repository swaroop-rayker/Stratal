// SCR-12's Auto mode (LLM-3.1, LLM-3.2; SCREENS.md v7 §3d; mockup SCR-12auto_v1, G2 approved
// 2026-12-01): the route line, fallbacks, Answer with…, an attached image, the Sources popover.
import * as Menu from "@radix-ui/react-dropdown-menu";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { Link } from "react-router";

import type { AnswerDetails, AttachedImage, ChatMode, ChatSources, RouteChoice } from "../../api/chat";
import { Button, Icon, type IconName, Kbd } from "../../components/ui";

export const MODES: { mode: ChatMode; label: string; icon: IconName }[] = [
  { mode: "auto", label: "Auto", icon: "route" },
  { mode: "llm", label: "LLM", icon: "chat" },
  { mode: "rag", label: "RAG", icon: "db" },
  { mode: "images", label: "Search images", icon: "search" },
  { mode: "generate", label: "Generate", icon: "wand" },
  { mode: "translate", label: "Translate", icon: "translate" },
  { mode: "caption", label: "Caption", icon: "caption" },
];

const ROUTE_LABEL: Record<string, string> = {
  llm: "LLM",
  rag: "RAG",
  images: "Search images",
  captioner: "Captioner",
  image_gen: "Generate",
  translator: "Translate",
  assistant: "Assistant",
};

export function routeLabel(route: string | null | undefined): string {
  return route ? (ROUTE_LABEL[route] ?? route) : "";
}

// ---------------------------------------------------------------------------- the route

function why(choice: RouteChoice, fallback: AnswerDetails["fallback"]): string {
  if (fallback && fallback.to !== "sources") return `${routeLabel(fallback.from)} failed`;
  if (choice.by === "rule") return "an image is attached";
  if (choice.by === "unavailable") return "the router is unavailable";
  return `chose in ${String(Math.round(choice.choose_ms))} ms`;
}

/** "Auto → RAG · chose in 20 ms" above an Auto answer; "Choosing…" until the route is known.
 * ``detail`` follows the route ("English → Hindi, Fast"), ``reason`` comes before the timing
 * ("Fast has no Hindi → Kannada"). */
export function RouteLine({ details, streaming, detail, reason }: {
  details: AnswerDetails;
  streaming: boolean;
  detail?: string;
  reason?: string;
}) {
  const choice = details.route;
  if (!choice) {
    return streaming ? (
      <div className="au-route" role="status">
        <Icon name="route" />
        <span>Choosing…</span>
        <i className="pulse" />
      </div>
    ) : null;
  }
  const went = details.fallback && details.fallback.to !== "sources" ? details.fallback.to : choice.route;
  const next =
    choice.runner_up && choice.runner_up_score !== null
      ? `${routeLabel(choice.route)} ${(choice.score ?? 0).toFixed(2)}, then ${routeLabel(choice.runner_up)} ${choice.runner_up_score.toFixed(2)}`
      : undefined;
  return (
    <div className="au-route" title={next}>
      <Icon name="route" />
      <span>
        Auto → <b>{routeLabel(went)}</b>
        {detail ? ` (${detail})` : null}
      </span>
      <span className="why">
        {reason ? `${reason} · ` : null}
        {why(choice, details.fallback)}
      </span>
    </div>
  );
}

/** A sentence with its job ID, if any, as a link to the job. */
function withJob(text: string): ReactNode {
  const job = /job_\d+/.exec(text)?.[0];
  if (!job) return text;
  const at = text.indexOf(job);
  return (
    <>
      {text.slice(0, at)}
      <Link className="ch-link mono" to={`/jobs/${job}`}>{job}</Link>
      {text.slice(at + job.length)}
    </>
  );
}

/** What failed and what answered instead, inside the answer (LLM-3.2). */
export function FallbackNote({ details }: { details: AnswerDetails }) {
  const { fallback, route, unanswered } = details;
  if (unanswered) {
    return (
      <Note icon="pause">
        {withJob(unanswered.detail)} These are the passages found; no answer was written.
      </Note>
    );
  }
  if (fallback) {
    return (
      <Note icon="alert">
        {fallback.code === "not_found" ? "No index could be read" : fallback.detail.replace(/\.$/, "")}, so the LLM answered without
        sources. <Link className="ch-link" to="/datasets">Datasets</Link>
      </Note>
    );
  }
  if (route?.by === "unavailable") {
    return <Note icon="alert">The router is unavailable, so the LLM answered. Pick a mode to choose yourself.</Note>;
  }
  return null;
}

function Note({ icon, children }: { icon: IconName; children: ReactNode }) {
  return (
    <div className="au-fall" role="status">
      <Icon name={icon} />
      <span>{children}</span>
    </div>
  );
}

/** The answer stopped part-way: the text stays, with the error under it. */
export function FailedPartWay({ code, detail, onRetry }: { code: string; detail: string; onRetry: () => void }) {
  return (
    <>
      <div className="au-fall bad" role="alert">
        <Icon name="alert" />
        <span>
          <b className="code">{code}</b> · {withJob(detail)}
        </span>
      </div>
      <span className="row">
        <Button size="sm" onClick={onRetry}>
          <Icon name="refresh" />
          Retry
        </Button>
      </span>
    </>
  );
}

/** Resend the message in a manual mode, when the router chose wrongly (open point 10b). */
export function AnswerWith({ onPick }: { onPick: (mode: ChatMode) => void }) {
  return (
    <Menu.Root>
      <Menu.Trigger asChild>
        <Button size="sm" variant="ghost" className="au-with">
          Answer with…
          <Icon name="down" />
        </Button>
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content className="menu-pop" align="end" side="top" sideOffset={4}>
          {MODES.slice(1).map((m, i) => (
            <Menu.Item key={m.mode} className="menu-item" onSelect={() => { onPick(m.mode); }}>
              <Icon name={m.icon} />
              {m.label}
              <Kbd>Alt {i + 2}</Kbd>
            </Menu.Item>
          ))}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  );
}

// ---------------------------------------------------------------------------- an attached image

export const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 8 * 2 ** 20;
const MAX_PIXELS = 16_000_000;
const RULE = "use JPEG, PNG or WebP, at most 8 MB and 16 megapixels.";

export interface Attached extends AttachedImage {
  name: string;
  bytes: number;
  b64: string;
  url: string;
}

/** Read and check an image in the browser, before it is sent; the API checks it again. */
export async function readImage(file: File): Promise<Attached> {
  const refuse = () => new Error(`${file.name} cannot be attached: ${RULE}`);
  if (!IMAGE_TYPES.includes(file.type) || file.size > MAX_BYTES) throw refuse();
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => { resolve(reader.result as string); };
    reader.onerror = () => { reject(refuse()); };
    reader.readAsDataURL(file);
  });
  const size = await new Promise<{ width: number; height: number }>((resolve, reject) => {
    const image = new Image();
    image.onload = () => { resolve({ width: image.naturalWidth, height: image.naturalHeight }); };
    image.onerror = () => { reject(refuse()); };
    image.src = dataUrl;
  });
  if (size.width * size.height > MAX_PIXELS) throw refuse();
  return { ...size, name: file.name, bytes: file.size, b64: dataUrl.slice(dataUrl.indexOf(",") + 1), url: dataUrl };
}

function fileSize(bytes: number): string {
  return bytes < 2 ** 20 ? `${String(Math.max(1, Math.round(bytes / 1024)))} KB` : `${(bytes / 2 ** 20).toFixed(1)} MB`;
}

export function AttachedRow({ image, error, onRemove }: { image: Attached | null; error: string | null; onRemove: () => void }) {
  if (error) {
    return (
      <div className="row">
        <span className="au-att err" role="alert">
          <Icon name="alert" />
          <span>{error}</span>
          <Button size="sm" variant="ghost" aria-label="Dismiss" onClick={onRemove}>
            <Icon name="x" />
          </Button>
        </span>
      </div>
    );
  }
  if (!image) return null;
  return (
    <div className="row">
      <span className="au-att">
        <img src={image.url} alt="" />
        <span>
          <b>{image.name}</b>
          <br />
          {image.width} × {image.height} · {fileSize(image.bytes)}
        </span>
        <Button size="sm" variant="ghost" aria-label="Remove the image" onClick={onRemove}>
          <Icon name="x" />
        </Button>
      </span>
    </div>
  );
}

/** The thumbnail kept with a question; the image itself is not stored (ADR-0025 rule 9). */
export function Thumbnail({ image }: { image: AttachedImage }) {
  const src = image.url ?? (image.thumbnail ? `data:image/jpeg;base64,${image.thumbnail}` : undefined);
  // Its size is given, so the conversation does not move when it has loaded.
  return <img className="au-thumb" src={src} width={image.width} height={image.height} alt={`The attached image, ${String(image.width)} by ${String(image.height)}`} />;
}

// ---------------------------------------------------------------------------- Sources

/** What Auto's routes use, behind one button: the latest of each is preselected. */
export function SourcesPopover({ sources, index, images, model, onIndex, onImages, onModel }: {
  sources: ChatSources | undefined;
  index: string | undefined;
  images: string | undefined;
  model: string | undefined;
  onIndex: (id: string) => void;
  onImages: (id: string) => void;
  onModel: (name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    root.current?.querySelector("select")?.focus();
    const outside = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape, true);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape, true);
    };
  }, [open]);
  return (
    <span className="au-sources" ref={root}>
      <Button ref={button} size="sm" aria-expanded={open} aria-haspopup="dialog" onClick={() => { setOpen((o) => !o); }}>
        <Icon name="sliders" />
        Sources
      </Button>
      {open ? (
        <div className="au-pop" role="dialog" aria-label="Sources for Auto">
          <label>
            Documents, for RAG
            <select value={index ?? ""} disabled={!sources?.indexes.length} onChange={(e) => { onIndex(e.target.value); }}>
              {sources?.indexes.length ? null : <option value="">No index yet</option>}
              {sources?.indexes.map((i) => (
                <option key={i.version_id} value={i.version_id}>
                  {i.dataset} · {i.version_id} · {i.chunks.toLocaleString()} chunks
                </option>
              ))}
            </select>
          </label>
          <label>
            Images, for image search
            <select value={images ?? ""} disabled={!sources?.images.length} onChange={(e) => { onImages(e.target.value); }}>
              {sources?.images.length ? null : <option value="">No labelled version yet</option>}
              {sources?.images.map((i) => (
                <option key={i.version_id} value={i.version_id}>
                  {i.dataset} · {i.version_id} · {i.stage} · {i.images.toLocaleString()}
                </option>
              ))}
            </select>
          </label>
          <label>
            Model, for the LLM, RAG and the assistant
            <select value={model ?? ""} disabled={!sources?.llms.length} onChange={(e) => { onModel(e.target.value); }}>
              {sources?.llms.length ? null : <option value="">No LLM pulled</option>}
              {sources?.llms.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.display}
                  {m.default ? " · default" : ""}
                </option>
              ))}
            </select>
          </label>
        </div>
      ) : null}
    </span>
  );
}

/** What each mode does, before the first message. */
export function EmptyChat() {
  return (
    <div className="au-start">
      <div className="state">
        <Icon name="chat" />
        <b>Ask anything. Auto picks who answers.</b>
      </div>
      <div className="au-empty">
        <div>
          <Icon name="route" />
          <span>
            <b>Auto</b> picks for you, and says what it picked.
          </span>
        </div>
        <div>
          <Icon name="chat" />
          <span>
            <b>LLM</b> answers from the model alone.
          </span>
        </div>
        <div>
          <Icon name="db" />
          <span>
            <b>RAG</b> answers from your documents, with citations.
          </span>
        </div>
        <div>
          <Icon name="search" />
          <span>
            <b>Search images</b> finds pictures in your data.
          </span>
        </div>
        <div>
          <Icon name="wand" />
          <span>
            <b>Generate</b> makes images from a description.
          </span>
        </div>
        <div>
          <Icon name="translate" />
          <span>
            <b>Translate</b> between English, Hindi, Kannada and about 200 more.
          </span>
        </div>
        <div>
          <Icon name="caption" />
          <span>
            <b>Caption</b> describes an attached image.
          </span>
        </div>
      </div>
    </div>
  );
}
