// SCR-12 chat, the phase-3 slice (SCREENS.md v5; mockup SCR-12_v1, G2 approved 2026-11-27):
// manual mode with LLM, RAG and Images. Answers stream over SSE (ADR-0021 rule 8); a RAG answer
// shows its checked citations and the sources it was given (ADR-0022 rule 7); below the owner's
// threshold it is "I don't know" (rule 8); Images shows the nearest pictures (rule 12).
// v6 (M12c): conversations by period, *Select* and bulk delete (LLM-1.2), the LLM picked
// in the composer (UI-1.1's slice); sheet M12c-controls_v1, G2 2026-11-29.
// v7 (M13): Auto mode, an attached image and fallbacks (LLM-3.1, LLM-3.2); mockup
// SCR-12auto_v1, G2 2026-12-01. Their parts are in auto.tsx.
// v8 (M14): Generate, and Auto handing picture requests to it (IMG-1.1; ADR-0026 rules 28–31);
// mockup SCR-12generate_v1, G2 2026-12-04. Its parts are in generate.tsx.
// v9 (M15): Translate and Caption, and Auto translating (TRANS-1.1, UI-1.1; ADR-0028 rules 33–34,
// Addendum A; ADR-0025 Addendum A); mockup SCR-12translate_v1, G2 2026-12-11. Its parts are in
// translate.tsx.
import * as Menu from "@radix-ui/react-dropdown-menu";
import { useQueryClient } from "@tanstack/react-query";
import { type ClipboardEvent, type DragEvent, type KeyboardEvent, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";

import {
  type AnswerDetails,
  type AttachedImage,
  type ChatEvent,
  type ChatMode,
  type ChatSources,
  type Engine,
  type GenerateSettings,
  type Language,
  type MessageOut,
  type RequestTimings,
  type SampleReference,
  type SessionSummary,
  type Source,
  type Translation,
  type TranslateSettings,
  chatKeys,
  deleteSession,
  deleteSessions,
  streamChat,
  useChatSession,
  useChatSessions,
  useChatSources,
  useSdLoras,
  useSessionGenerations,
} from "../../api/chat";
import { ApiError, api, call, type Problem, type Schemas } from "../../api/client";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Check, type Selection, useSelection } from "../../components/purge";
import { Button, Icon, Kbd, Skeleton } from "../../components/ui";
import { groupByPeriod, periodBounds, type PeriodKey } from "../../lib/periods";
import { useActiveJobs } from "../../shell/JobIndicator";
import { useCrumbs, useShortcuts } from "../../shell/hooks";
import {
  AnswerWith,
  type Attached,
  AttachedRow,
  EmptyChat,
  FailedPartWay,
  FallbackNote,
  IMAGE_TYPES,
  MODES,
  RouteLine,
  SourcesPopover,
  Thumbnail,
  readImage,
  routeLabel,
} from "./auto";
import { CheckedText, LookUps } from "./assistant";
import { FAST_LANGS, isRtl, measuredDirection, sharedScript, useLanguageTable } from "./langs";
import {
  AlternativeOffer,
  DEFAULT_SETTINGS,
  GenerateControls,
  GeneratedImages,
  type Settings,
  asRequest,
  generationFacts,
  vramPeak,
} from "./generate";
import {
  AskedBack,
  CaptionDrop,
  DEFAULT_CHOICE,
  MAX_CHARS,
  Sentences,
  type TranslateChoice,
  TranslateControls,
  TranslationBody,
  direction,
  fastCovers,
  scriptClass,
  settled,
  sourceOf,
  translatorName,
} from "./translate";

const PLACEHOLDER: Record<ChatMode, string> = {
  auto: "Ask anything, or attach an image…",
  llm: "Message the model…",
  rag: "Ask about the documents…",
  images: "Describe the images to find…",
  generate: "Describe the picture…",
  translate: "Type or paste text to translate…",
  caption: "",
};
const MODE_VALUES: ChatMode[] = ["auto", "llm", "rag", "images", "generate", "translate", "caption"];
const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
const LOADING_AFTER_MS = 1200;

type Timings = Partial<RequestTimings> & {
  display?: string;
  abstained?: boolean;
  labelled_version_id?: string;
  /** A translation's meta (ADR-0028 rule 33). */
  engine?: Engine;
  source?: Language;
  target?: Language;
  detected?: boolean;
  how?: string | null;
  job_id?: string;
  sentences?: number;
};

/** One answer, live or stored. */
interface Answer {
  key: string;
  mode: ChatMode;
  question: string;
  text: string;
  timings: Timings;
  details: AnswerDetails;
  streaming: boolean;
  problem?: Problem;
  /** The image attached to the question (Auto). */
  image?: AttachedImage;
  /** Live only: the image's data, to send it again. */
  imageB64?: string;
  /** Live only: how many answers the conversation had stored when this one was sent. */
  before?: number;
}

const seconds = (ms: number | null | undefined) =>
  ms === null || ms === undefined ? "–" : `${(ms / 1000).toFixed(ms < 1000 ? 2 : 1)} s`;

function asMode(value: string | null | undefined): ChatMode {
  return MODE_VALUES.find((m) => m === value) ?? "llm";
}

/** What answered: the mode, or in Auto the route taken. */
function kindOf(a: Answer): string | undefined {
  if (a.mode === "generate") return "image_gen";
  if (a.mode === "translate") return "translator";
  if (a.mode === "caption") return "captioner";
  if (a.mode !== "auto") return a.mode;
  if (a.details.handoff?.to === "translate") return "translator";
  return a.timings.route ?? a.details.route?.route;
}

function storedAnswers(messages: MessageOut[]): Answer[] {
  const answers: Answer[] = [];
  let question = "";
  let image: AttachedImage | undefined;
  for (const m of messages) {
    if (m.role === "user") {
      question = m.content;
      image = (m.details as { image?: AttachedImage } | null)?.image;
      continue;
    }
    const details = { ...(m.details ?? {}) } as AnswerDetails;
    if (m.citations) details.citations = m.citations as Source[];
    answers.push({
      key: `m${m.id}`,
      mode: asMode(m.mode),
      question,
      text: m.content,
      timings: { ...(m.request ?? {}), abstained: details.abstained },
      details,
      streaming: false,
      problem: details.error,
      image,
    });
  }
  return answers;
}

function shortModel(t: Timings): string {
  const name = t.model === "sd-1.5" ? "SD 1.5" : t.model === "florence-2-base" ? "Florence-2-base" : (t.model ?? "").replace(/-q4km$/, "");
  return t.revision ? `${name} · ${t.revision.slice(0, 7)}` : name;
}

// ---------------------------------------------------------------------------- the screen

export function ChatScreen() {
  const { sessionId } = useParams();
  const [search] = useSearchParams();
  const navigate = useNavigate();
  const client = useQueryClient();
  const sessions = useChatSessions();
  const [live, setLive] = useState<Answer | null>(null);
  // A stopped answer is stored when the API notices the closed stream, which can be after
  // the screen's first refetch: keep the live copy and poll until the stored one is there.
  const [awaitingStore, setAwaitingStore] = useState(false);
  const session = useChatSession(sessionId, awaitingStore);
  const sources = useChatSources();
  const languageTable = useLanguageTable();
  const active = useActiveJobs();
  const [mode, setMode] = useState<ChatMode>(search.get("index") ? "rag" : search.get("lora") ? "generate" : "auto");
  const [indexId, setIndexId] = useState<string | undefined>(search.get("index") ?? undefined);
  const [imagesId, setImagesId] = useState<string | undefined>(undefined);
  const [draft, setDraft] = useState("");
  const [loadingModel, setLoadingModel] = useState(false);
  const [railOpen, setRailOpen] = useState(false);
  const [deleting, setDeleting] = useState<SessionSummary | null>(null);
  const [selecting, setSelecting] = useState(false);
  const picked = useSelection();
  const [bulk, setBulk] = useState<Bulk | null>(null);
  const [modelName, setModelName] = useState<string | undefined>(undefined);
  const [attached, setAttached] = useState<Attached | null>(null);
  const [attachError, setAttachError] = useState<string | null>(null);
  const [dropping, setDropping] = useState(false);
  const [genCount, setGenCount] = useState(1);
  const [genSettings, setGenSettings] = useState<Settings>(() => ({ ...DEFAULT_SETTINGS, adapter_version_id: search.get("lora") ?? "" }));
  const loras = useSdLoras(mode === "generate");
  const [choice, setChoice] = useState<TranslateChoice>(DEFAULT_CHOICE);
  const [capImage, setCapImage] = useState<Attached | null>(null);
  const [capError, setCapError] = useState<string | null>(null);
  // SCR-03's Translate a sample (SCREENS.md v9 §3f): /chat?sample=<version> opens Translate
  // with a random test pair in the box; its reference is shown under the answer.
  const [sample, setSample] = useState<PairSample | null>(null);
  const [sampleLoad, setSampleLoad] = useState<SampleLoad>({ state: "idle" });
  const sampleFrom = search.get("sample");
  // SCR-11's Translate with this adapter (TRANS-1.2): /chat?adapter=mv_… opens Translate with
  // Fast, the adapter's direction and the adapter chosen.
  const adapterFrom = search.get("adapter");
  const adapterTaken = useRef<string | null>(null);
  useEffect(() => {
    if (!adapterFrom || adapterTaken.current === adapterFrom) return;
    adapterTaken.current = adapterFrom;
    void call(() => api.GET("/api/v1/model-versions/{version_id}", { params: { path: { version_id: adapterFrom } } })).then((v) => {
      const config = v.config as { source_lang?: string; target_lang?: string };
      setMode("translate");
      setChoice({ from: config.source_lang ?? null, to: config.target_lang ?? "hi", engine: "fast", adapter: adapterFrom });
      void navigate(sessionId ? `/chat/${sessionId}` : "/chat", { replace: true });
    }, () => undefined);
  }, [adapterFrom, navigate, sessionId]);
  const sampleTaken = useRef<string | null>(null);
  useEffect(() => {
    if (!sampleFrom || sampleTaken.current === sampleFrom) return;
    sampleTaken.current = sampleFrom;
    setSampleLoad({ state: "loading" });
    void loadSample(sampleFrom).then(
      (pair) => {
        setSample(pair);
        setSampleLoad({ state: "idle" });
        setMode("translate");
        const from = isLanguage(pair.languages?.source) ? pair.languages.source : null;
        const to = isLanguage(pair.languages?.target) ? pair.languages.target : "hi";
        setChoice({ from, to, engine: from && !fastCovers(from, to) ? "better" : "fast" });
        setDraft(pair.source);
        void navigate(sessionId ? `/chat/${sessionId}` : "/chat", { replace: true });
      },
      (error: unknown) => {
        setSampleLoad({ state: "failed", detail: error instanceof ApiError ? error.problem.detail : String(error) });
      },
    );
  }, [sampleFrom, navigate, sessionId]);
  const picker = useRef<HTMLInputElement>(null);
  const abort = useRef<AbortController | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useCrumbs([{ label: "Chat", to: "/chat" }, ...(session.data ? [{ label: session.data.title }] : [])]);

  const indexes = sources.data?.indexes ?? [];
  const images = sources.data?.images ?? [];
  const chosenIndex = indexId ?? indexes[0]?.version_id;
  const chosenImages = imagesId ?? images.find((i) => i.dataset.startsWith("coco"))?.version_id ?? images[0]?.version_id;
  const llms = sources.data?.llms ?? [];
  const chosenModel = modelName ?? llms.find((m) => m.default)?.name ?? llms[0]?.name;

  const answers = useMemo(() => storedAnswers(session.data?.messages ?? []), [session.data]);

  // Opening a conversation picks up where it left off: its last mode and version.
  const [resumed, setResumed] = useState<string | undefined>(undefined);
  if (session.data && resumed !== session.data.id) {
    setResumed(session.data.id);
    const last = answers[answers.length - 1];
    if (last) {
      setMode(last.mode);
      if (last.mode === "rag" && last.timings.index_version_id) setIndexId(last.timings.index_version_id);
      if (last.mode === "images" && last.details.version_id) setImagesId(last.details.version_id);
    }
  }
  // The person's own generation is not "another job" in its way (found live, G3 2026-12-04).
  const ownJob = live?.timings.job_id;
  const generating = live?.streaming === true && (live.mode === "generate" || live.details.handoff !== undefined);
  const gpuJob = (active.data?.items ?? []).find(
    (job) =>
      job.id !== ownJob &&
      !(generating && job.kind === "generate") &&
      job.stages.some((s) => s.queue === "gpu" && s.status === "running"),
  );

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [answers.length, live?.text, live?.details, live?.problem, live?.streaming]);

  const send = useCallback(
    async (text: string, as: ChatMode, image?: { image: AttachedImage; b64: string }, generate?: GenerateSettings, translate?: TranslateSettings) => {
      const message = text.trim();
      if (!message || live?.streaming) return;
      const controller = new AbortController();
      abort.current = controller;
      const turn: Answer = { key: "live", mode: as, question: message, text: "", timings: {}, details: {}, streaming: true, before: answers.length, image: image?.image, imageB64: image?.b64 };
      setLive(turn);
      setDraft("");
      setAttached(null);
      setAttachError(null);
      if (as === "caption") setCapImage(null);
      // In Auto the wait is for the model only once the router has chosen one that loads.
      let timer = as === "llm" || as === "rag" ? window.setTimeout(() => { setLoadingModel(true); }, LOADING_AFTER_MS) : 0;
      let target = sessionId;
      const update = (change: (a: Answer) => Answer) => { setLive((a) => (a ? change(a) : a)); };
      const onEvent = (event: ChatEvent) => {
        if (event.name === "route") {
          if (event.data.route === "llm" || event.data.route === "rag" || event.data.route === "assistant") {
            timer = window.setTimeout(() => { setLoadingModel(true); }, LOADING_AFTER_MS);
          }
        } else if (event.name !== "session") {
          window.clearTimeout(timer);
          setLoadingModel(false);
        }
        switch (event.name) {
          case "session":
            target = event.data.session_id;
            break;
          case "route":
            update((a) => ({ ...a, details: { ...a.details, route: event.data } }));
            break;
          case "fallback":
            update((a) => ({ ...a, details: { ...a.details, fallback: event.data } }));
            break;
          case "meta":
            update((a) => ({ ...a, timings: { ...a.timings, ...event.data } }));
            break;
          case "token":
            update((a) => ({ ...a, text: a.text + event.data.text }));
            break;
          case "citations":
          case "images":
            update((a) => ({ ...a, details: { ...a.details, ...event.data } }));
            break;
          case "tool":
            update((a) => ({ ...a, details: { ...a.details, tools: [...(a.details.tools ?? []), event.data] } }));
            break;
          case "checked":
            update((a) => ({ ...a, details: { ...a.details, unverified: event.data.unverified } }));
            break;
          case "progress":
            update((a) => ({ ...a, details: { ...a.details, progress: event.data } }));
            break;
          case "generated":
            update((a) => ({ ...a, details: { ...a.details, generation: event.data } }));
            break;
          case "handoff":
            update((a) => ({ ...a, details: { ...a.details, handoff: event.data } }));
            break;
          case "alternative":
            update((a) => ({ ...a, details: { ...a.details, alternative: event.data } }));
            break;
          case "answer": {
            const { text: translated, ...translation } = event.data;
            update((a) => ({ ...a, text: translated, details: { ...a.details, translation } }));
            break;
          }
          case "asked":
            update((a) => ({ ...a, details: { ...a.details, asked: event.data } }));
            break;
          case "sample":
            update((a) => ({ ...a, details: { ...a.details, sample: event.data } }));
            break;
          case "done":
            update((a) => ({ ...a, timings: { ...a.timings, ...event.data } }));
            break;
          case "error":
            update((a) => ({ ...a, problem: event.data }));
            break;
        }
      };
      try {
        await streamChat(
          {
            mode: as,
            message,
            session_id: sessionId,
            index_version_id: as === "rag" || as === "auto" ? chosenIndex : undefined,
            labelled_version_id: as === "images" || as === "auto" ? chosenImages : undefined,
            model: as === "images" || as === "translate" || as === "caption" ? undefined : chosenModel,
            image_b64: as === "auto" || as === "caption" ? image?.b64 : undefined,
            generate: as === "generate" ? (generate ?? asRequest(genSettings, genCount)) : undefined,
            translate: as === "translate" ? translate : undefined,
          },
          onEvent,
          controller.signal,
        );
        if (controller.signal.aborted) update((a) => ({ ...a, details: { ...a.details, stopped: true } }));
      } catch (error) {
        const problem = error instanceof ApiError ? error.problem : null;
        update((a) => ({ ...a, problem: problem ?? { status: 0, code: "internal_error", title: "Error", detail: String(error), suggested_action: null, request_id: null, errors: [] } }));
      } finally {
        window.clearTimeout(timer);
        setLoadingModel(false);
        update((a) => ({ ...a, streaming: false }));
        abort.current = null;
        await client.invalidateQueries({ queryKey: chatKeys.sessions });
        if (target && target !== sessionId) {
          void navigate(`/chat/${target}`, { replace: !sessionId });
        } else if (target) {
          await client.invalidateQueries({ queryKey: chatKeys.session(target) });
        }
      }
    },
    [answers.length, chosenImages, chosenIndex, chosenModel, client, genCount, genSettings, live?.streaming, navigate, sessionId],
  );

  // Once the conversation has stored this answer, the live copy goes. A request refused
  // before it streamed (a status on its problem) is never stored, so it stays on screen.
  const stored = live !== null && !live.streaming && answers.length > (live.before ?? 0);
  const unstorable = live !== null && !live.streaming && Boolean(live.problem?.status);
  useEffect(() => {
    if (stored) setLive(null);
  }, [stored]);
  const waiting = live !== null && !live.streaming && !stored && !unstorable;
  useEffect(() => {
    setAwaitingStore(waiting);
    if (!waiting) return;
    // The API stores within a few seconds (a stop during a model load waits for the load);
    // after 30 s stop polling and leave the live copy on screen.
    const cap = window.setTimeout(() => { setAwaitingStore(false); }, 30_000);
    return () => { window.clearTimeout(cap); };
  }, [waiting]);

  const stop = useCallback(() => abort.current?.abort(), []);

  useShortcuts(
    useMemo(
      () => ({
        "/": () => box.current?.focus(),
      }),
      [],
    ),
  );
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape" && abort.current) {
        event.preventDefault();
        stop();
      }
      if (event.altKey && ["1", "2", "3", "4", "5", "6", "7"].includes(event.key)) {
        event.preventDefault();
        const picked = MODES[Number(event.key) - 1];
        if (picked) setMode(picked.mode);
      }
      if (event.altKey && event.key.toLowerCase() === "s" && swapRef.current) {
        event.preventDefault();
        swapRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); };
  }, [stop]);

  const onBoxKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendDraft();
    }
  };

  // The sample goes with the request only while the box still holds its source unchanged.
  const sampled = sample && draft.trim() === sample.source.trim() ? sample : null;
  const translateRequest = (c: TranslateChoice): TranslateSettings => ({
    target: c.to,
    source: c.from,
    engine: c.engine,
    ...(c.engine === "fast" && c.adapter ? { adapter_version_id: c.adapter } : {}),
    ...(sampled ? { sample: { version_id: sampled.version_id, row_key: sampled.row_key } } : {}),
  });
  const sendDraft = (engine?: Engine) => {
    if (mode === "translate") {
      const c = settled(engine ? { ...choice, engine } : choice, draft);
      if (engine) setChoice(c);
      void send(draft, "translate", undefined, undefined, translateRequest(c));
      setSample(null);
      return;
    }
    if (mode === "caption") {
      if (capImage) void send(capImage.name, "caption", { image: capImage, b64: capImage.b64 });
      return;
    }
    void send(draft, mode, attached && mode === "auto" ? { image: attached, b64: attached.b64 } : undefined);
  };
  // Alt+S swaps the languages (SCREENS.md v9): the source becomes the target and back.
  const swapRef = useRef<(() => void) | null>(null);
  swapRef.current =
    mode === "translate"
      ? () => {
          const now = settled(choice, draft);
          const source = sourceOf(now, draft);
          if (source) setChoice({ ...now, from: now.to, to: source });
        }
      : null;
  const pickCaption = (file: File | null | undefined) => {
    if (!file) return;
    readImage(file).then(
      (image) => { setCapImage(image); setCapError(null); },
      (error: unknown) => { setCapImage(null); setCapError(error instanceof Error ? error.message : String(error)); },
    );
  };
  // A translation's actions (SCREENS.md v9 §3f): Swap puts it in the box, the languages
  // swapped; Try Better or Try Fast sends the question again with the other engine.
  const translationActions: TranslationActions = {
    onSwap: (a) => {
      const tr = a.details.translation;
      if (!tr) return;
      setMode("translate");
      setChoice({ ...choice, from: tr.target, to: tr.source });
      setDraft(a.text);
      box.current?.focus();
    },
    onOther: (a, engine) => {
      const tr = a.details.translation;
      const source = tr?.source ?? a.timings.source;
      const target = tr?.target ?? a.timings.target;
      if (!target) {
        // A refusal stored before any meta: the text goes back in the box with the engine set.
        setMode("translate");
        setChoice({ ...choice, engine });
        setDraft(a.question);
        box.current?.focus();
        return;
      }
      void send(tr ? tr.pairs.map((p) => p.source).join(" ") || a.question : a.question, "translate", undefined, undefined, { target, source, engine });
    },
    onInto: (a, target) => {
      const text = a.details.asked?.text ?? a.question;
      const source = sourceOf({ from: null, to: target, engine: "fast" }, text);
      void send(text, "translate", undefined, undefined, { target, engine: source && !fastCovers(source, target) ? "better" : "fast" });
    },
    onCaptionInAuto: (a) => {
      setMode("auto");
      if (a.image && a.imageB64) {
        setAttached({ ...a.image, name: a.question, bytes: Math.round((a.imageB64.length * 3) / 4), b64: a.imageB64, url: a.image.url ?? "" });
        box.current?.focus();
      } else {
        attachFor("");
      }
    },
  };

  const attach = (file: File | null | undefined) => {
    if (!file) return;
    setMode("auto");
    readImage(file).then(
      (image) => { setAttached(image); setAttachError(null); box.current?.focus(); },
      (error: unknown) => { setAttached(null); setAttachError(error instanceof Error ? error.message : String(error)); },
    );
  };
  const onPaste = (event: ClipboardEvent<HTMLElement>) => {
    const file = [...event.clipboardData.files].find((f) => f.type.startsWith("image/"));
    if (!file) return;
    event.preventDefault();
    if (mode === "caption") pickCaption(file);
    else attach(file);
  };
  const onDrag = (event: DragEvent<HTMLDivElement>) => {
    if (mode === "caption" && event.type === "drop" && event.dataTransfer.types.includes("Files")) {
      event.preventDefault();
      pickCaption(event.dataTransfer.files[0]);
      return;
    }
    if (mode !== "auto" || !event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    setDropping(event.type === "dragover");
    if (event.type === "drop") attach(event.dataTransfer.files[0]);
  };
  // An answer without its image (a stored one keeps only a thumbnail) asks for it again.
  const askAgain = (a: Answer, as: ChatMode) => {
    if (as === "translate") {
      // Translate instead (ADR-0025 Addendum A rule 5): the message in Translate's box.
      setMode("translate");
      setDraft(a.question);
      box.current?.focus();
      return;
    }
    if (as === "auto" && a.image && !a.imageB64) {
      attachFor(a.question);
      return;
    }
    void send(a.question, as, as === "auto" && a.image && a.imageB64 ? { image: a.image, b64: a.imageB64 } : undefined);
  };
  // Generate's per-image actions (SCREENS.md v8): the same settings with a new seed, or the seed
  // put in *Settings…* for the next request.
  const again = (a: Answer) => {
    const g = a.details.generation;
    void send(a.question, "generate", undefined, {
      images: g?.images.length ?? 1,
      steps: g?.steps ?? genSettings.steps,
      guidance: g?.guidance ?? genSettings.guidance,
      ...(g?.negative_prompt ? { negative_prompt: g.negative_prompt } : {}),
    });
  };
  const useSeed = (seed: number) => {
    setMode("generate");
    setGenSettings((s) => ({ ...s, seed: String(seed) }));
    box.current?.focus();
  };
  const attachFor = (question: string) => {
    setMode("auto");
    setDraft(question);
    picker.current?.click();
  };

  const ragMissing = mode === "rag" && indexes.length === 0;
  const imagesMissing = mode === "images" && images.length === 0;
  const llmMissing = (mode === "llm" || mode === "rag") && sources.isSuccess && llms.length === 0;
  const empty = !sessionId && !live;
  const streaming = live?.streaming ?? false;

  return (
    <div className="scr12">
      <aside className={railOpen ? "ch-sess open" : "ch-sess"} aria-label="Conversations">
        <Button size="sm" onClick={() => { setRailOpen(false); void navigate("/chat"); }} aria-label="New chat">
          <Icon name="plus" />
          <span className="lbl">New chat</span>
        </Button>
        <Button
          size="sm"
          aria-pressed={selecting}
          aria-label="Select conversations"
          onClick={() => {
            // At 1024 px the rail is folded: selecting needs the list, so it opens.
            if (!selecting) setRailOpen(true);
            setSelecting((on) => !on);
            picked.clear();
          }}
        >
          <Icon name="check" />
          <span className="lbl">Select</span>
        </Button>
        <Button size="sm" variant="ghost" className="ch-rail-toggle" aria-label="Conversations" aria-expanded={railOpen} onClick={() => { setRailOpen((o) => !o); }}>
          <Icon name="list" />
        </Button>
        <SessionList
          sessions={sessions.data?.items ?? []}
          loading={sessions.isLoading}
          error={sessions.error}
          current={sessionId}
          onPick={() => { setRailOpen(false); }}
          onDelete={setDeleting}
          selection={selecting ? picked : null}
          onDeleteAll={(key, label, count) => { setBulk({ kind: "period", key, label, count }); }}
        />
        {selecting && picked.size > 0 ? (
          <div className="k-sfoot" role="status">
            <b>{picked.size} selected</b>
            <span className="spacer" />
            <Button size="sm" variant="ghost" onClick={picked.clear}>Clear</Button>
            <Button size="sm" variant="danger" onClick={() => { setBulk({ kind: "ids", ids: [...picked.ids] }); }}>
              <Icon name="ban" />
              Delete…
            </Button>
          </div>
        ) : null}
      </aside>
      <div className="ch-main">
        {empty ? (
          <div className="ch-empty">
            <EmptyChat />
          </div>
        ) : (
          <div className="ch-conv" role="log" aria-live="polite" aria-relevant="additions">
            <div className="ch-col">
              {session.isLoading && sessionId ? (
                <>
                  <Skeleton width={320} height={30} />
                  <Skeleton width={760} height={72} />
                </>
              ) : session.error ? (
                <ErrorState error={session.error} title="This conversation could not be loaded" onRetry={() => void session.refetch()} />
              ) : null}
              {answers.map((a) => (
                <Turn key={a.key} answer={a} onAsk={askAgain} onAttach={attachFor} onAgain={again} onUseSeed={useSeed} translation={translationActions} />
              ))}
              {live ? <Turn answer={live} onAsk={askAgain} onAttach={attachFor} onAgain={again} onUseSeed={useSeed} translation={translationActions} /> : null}
              <div ref={bottom} />
            </div>
          </div>
        )}
        <div className="ch-comp" onDragOver={onDrag} onDragLeave={onDrag} onDrop={onDrag}>
          {gpuJob ? (
            <div className="ch-gpu" role="status">
              <Icon name="pause" />
              <span>
                The GPU is in use by <Link className="mono" to={`/jobs/${gpuJob.id}`}>{gpuJob.id}</Link> ({gpuJob.kind}).{" "}
                {mode === "auto" ? (
                  <>In <i>Auto</i>, RAG gives the passages it finds and image search still works; other answers wait for it.</>
                ) : mode === "generate" ? (
                  <>Generating does not wait for it: try again when it ends, or pause it.</>
                ) : mode === "translate" ? (
                  <>Translation runs on the GPU, so it waits for it; <i>Better</i> does not queue behind it.</>
                ) : mode === "caption" ? (
                  <>Captioning runs on the GPU and waits for it: try again when it ends.</>
                ) : (
                  <>LLM and RAG answers wait for it; questions below the threshold and <i>Images</i> still work.</>
                )}
              </span>
            </div>
          ) : loadingModel ? (
            <div className="ch-gpu loading" role="status">
              <Icon name="clock" />
              <span>
                <b>Loading the LLM…</b> The first answer after a pause takes a few seconds more (cold start).
              </span>
            </div>
          ) : null}
          {llmMissing ? (
            <div className="callout info">
              <Icon name="info" />
              <span>
                <b>LLM</b> and <b>RAG</b> need a pulled LLM: <span className="mono">docker compose run --rm dev python -m stratal.cli models pull qwen3-1.7b-q4km</span>
              </span>
            </div>
          ) : null}
          {ragMissing || imagesMissing ? (
            <div className="callout info">
              <Icon name="info" />
              <span>
                {ragMissing ? (
                  <>
                    <b>RAG</b> needs an index: ingest a folder as <i>Text corpus</i> and run it to <span className="mono">index</span> (
                    <Link className="ch-link" to="/datasets">Datasets</Link>).
                  </>
                ) : (
                  <>
                    <b>Images</b> needs a labelled version with CLIP vectors.
                  </>
                )}
              </span>
            </div>
          ) : null}
          <div className="row">
            <span className="group-btns ch-mode" role="group" aria-label="Mode">
              {MODES.map((m) => (
                <button key={m.mode} type="button" className="btn" aria-pressed={mode === m.mode} aria-label={m.label} title={m.label} onClick={() => { setMode(m.mode); }}>
                  <Icon name={m.icon} />
                  <span className="lbl">{m.label}</span>
                </button>
              ))}
            </span>
            <ModeMenu mode={mode} onMode={setMode} />
            {mode === "auto" ? (
              <>
                <SourcesPopover
                  sources={sources.data}
                  index={chosenIndex}
                  images={chosenImages}
                  model={chosenModel}
                  onIndex={setIndexId}
                  onImages={setImagesId}
                  onModel={setModelName}
                />
                <Button size="sm" onClick={() => picker.current?.click()}>
                  <Icon name="clip" />
                  Attach image
                </Button>
              </>
            ) : null}
            <input
              ref={picker}
              type="file"
              className="sr-only"
              tabIndex={-1}
              aria-label="Image file"
              accept={IMAGE_TYPES.join(",")}
              onChange={(e) => { if (mode === "caption") pickCaption(e.target.files?.[0]); else attach(e.target.files?.[0]); e.target.value = ""; }}
            />
            <VersionPicker mode={mode} sources={sources.data} index={chosenIndex} images={chosenImages} onIndex={setIndexId} onImages={setImagesId} />
            {mode === "images" || mode === "auto" || mode === "generate" || mode === "translate" || mode === "caption" ? null : (
              <span className="ch-model">
                <label htmlFor="chat-model">Model</label>
                <select id="chat-model" value={chosenModel ?? ""} disabled={llms.length === 0} onChange={(e) => { setModelName(e.target.value); }}>
                  {llms.length === 0 ? <option value="">No LLM pulled</option> : null}
                  {llms.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.display}{m.default ? " · default" : ""}
                    </option>
                  ))}
                </select>
                {llms.length > 0 ? <span className="note">{llms.length} pulled</span> : null}
              </span>
            )}
            <span className="hint">
              {mode === "auto" ? null : (
                <>
                  <Kbd>/</Kbd> to type ·{" "}
                </>
              )}
              <Kbd>Alt</Kbd>
              <Kbd>1</Kbd>–<Kbd>7</Kbd>
              {mode === "auto" ? null : " mode"}
            </span>
          </div>
          {mode === "generate" ? (
            <GenerateControls count={genCount} onCount={setGenCount} settings={genSettings} onSettings={setGenSettings} loras={loras.data} />
          ) : null}
          {mode === "translate" ? (
            <TranslateControls text={draft} choice={choice} onChange={setChoice} onUseBetter={() => { sendDraft("better"); }} table={languageTable} />
          ) : null}
          {mode === "translate" && (sampleLoad.state !== "idle" || sampled) ? (
            <SampleNote load={sampleLoad} sample={sampled} />
          ) : null}
          {mode === "auto" ? (
            <AttachedRow image={attached} error={attachError} onRemove={() => { setAttached(null); setAttachError(null); }} />
          ) : null}
          <div className="row">
            {dropping ? (
              <div className="ch-box au-drop">
                <Icon name="image" />
                Drop the image to attach it
              </div>
            ) : null}
            {mode === "caption" ? (
              <CaptionDrop
                image={capImage}
                error={capError}
                onBrowse={() => picker.current?.click()}
                onFile={pickCaption}
                onRemove={() => { setCapImage(null); setCapError(null); }}
              />
            ) : null}
            <textarea
              hidden={dropping || mode === "caption"}
              ref={box}
              className={mode === "translate" ? `ch-box ${scriptClass(sourceOf(choice, draft) ?? undefined)}` : "ch-box"}
              aria-label="Message"
              dir="auto"
              placeholder={PLACEHOLDER[mode]}
              value={draft}
              onChange={(e) => { setDraft(e.target.value); }}
              onKeyDown={onBoxKey}
              onPaste={onPaste}
              rows={2}
            />
            {streaming ? (
              <Button className="ch-send" onClick={stop}>
                <Icon name="stop" />
                Stop
              </Button>
            ) : (
              <Button
                variant="primary"
                className="ch-send"
                onClick={() => { sendDraft(); }}
                disabled={
                  mode === "caption"
                    ? !capImage
                    : !draft.trim() || ragMissing || imagesMissing || llmMissing || (mode === "translate" && draft.length > MAX_CHARS)
                }
              >
                <Icon name="send" />
                Send
              </Button>
            )}
          </div>
        </div>
      </div>
      <DeleteSession session={deleting} onClose={() => { setDeleting(null); }} onDeleted={(id) => {
        setDeleting(null);
        void client.invalidateQueries({ queryKey: chatKeys.sessions });
        if (id === sessionId) void navigate("/chat");
      }} />
      <DeleteSessions
        bulk={bulk}
        onClose={() => { setBulk(null); }}
        onDeleted={(ids) => {
          setBulk(null);
          picked.clear();
          setSelecting(false);
          void client.invalidateQueries({ queryKey: chatKeys.sessions });
          if (sessionId && ids.includes(sessionId)) void navigate("/chat");
        }}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------- parts

/** At 1,024 px the seven segments become one menu showing the current mode (open point 12a). */
function ModeMenu({ mode, onMode }: { mode: ChatMode; onMode: (mode: ChatMode) => void }) {
  const current = MODES.find((m) => m.mode === mode) ?? MODES[0];
  if (!current) return null;
  return (
    <Menu.Root>
      <Menu.Trigger asChild>
        <Button size="sm" className="ch-mode-menu" aria-label={`Mode: ${current.label}`}>
          <Icon name={current.icon} />
          {current.label}
          <Icon name="down" />
        </Button>
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content className="menu-pop" align="start" side="top" sideOffset={4}>
          {MODES.map((m, i) => (
            <Menu.Item key={m.mode} className="menu-item" onSelect={() => { onMode(m.mode); }}>
              <Icon name={m.icon} />
              {m.label}
              <Kbd>Alt {i + 1}</Kbd>
            </Menu.Item>
          ))}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  );
}

type Bulk = { kind: "ids"; ids: string[] } | { kind: "period"; key: PeriodKey; label: string; count: number };

function SessionList({ sessions, loading, error, current, onPick, onDelete, selection, onDeleteAll }: {
  sessions: SessionSummary[];
  loading: boolean;
  error: unknown;
  current: string | undefined;
  onPick: () => void;
  onDelete: (s: SessionSummary) => void;
  /** Set in *Select* mode: a click selects instead of opening (LLM-1.2). */
  selection: Selection | null;
  onDeleteAll: (key: PeriodKey, label: string, count: number) => void;
}) {
  if (loading) return <Skeleton width={180} height={12} />;
  if (error) return <ErrorState error={error} title="Conversations could not be loaded" />;
  const groups = groupByPeriod(sessions, (s) => s.updated_at, new Date());
  return (
    <>
      {groups.map(({ key, label, items }) => {
        const ids = items.map((s) => s.id);
        const chosen = selection ? ids.filter((id) => selection.has(id)).length : 0;
        return (
          <div key={key} style={{ display: "contents" }}>
            <div className={selection ? "grp k-sgrp" : "grp"}>
              {selection ? (
                <Check
                  checked={chosen === ids.length}
                  mixed={chosen > 0 && chosen < ids.length}
                  label={`Select every conversation of ${label}`}
                  onChange={(on) => { selection.setMany(ids, on); }}
                />
              ) : null}
              <span>{label}</span>
              {selection ? (
                <>
                  <span className="spacer" />
                  <Button size="sm" className="k-dangerghost" onClick={() => { onDeleteAll(key, label, items.length); }}>Delete all…</Button>
                </>
              ) : null}
            </div>
            {items.map((s) =>
              selection ? (
                <div key={s.id} className={selection.has(s.id) ? "ch-it k-pick is-checked" : "ch-it k-pick"} aria-current={s.id === current ? "true" : undefined}>
                  <label>
                    <Check checked={selection.has(s.id)} label={`Select “${s.title}”`} onChange={(on) => { selection.toggle(s.id, on); }} />
                    <span className="txt">
                      <b>{s.title}</b>
                      <span>
                        {s.mode ? MODES.find((m) => m.mode === s.mode)?.label : ""} · {relative(s.updated_at)}
                      </span>
                    </span>
                  </label>
                </div>
              ) : (
              <div key={s.id} className="ch-it" aria-current={s.id === current ? "true" : undefined}>
                <Link to={`/chat/${s.id}`} onClick={onPick}>
                  <b>{s.title}</b>
                  <span>
                    {s.mode ? MODES.find((m) => m.mode === s.mode)?.label : ""} · {relative(s.updated_at)}
                  </span>
                </Link>
                <Button size="sm" variant="ghost" className="ch-del" aria-label={`Delete “${s.title}”`} onClick={() => { onDelete(s); }}>
                  <Icon name="x" />
                </Button>
              </div>
              ),
            )}
          </div>
        );
      })}
    </>
  );
}

function relative(iso: string): string {
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 24 * 60) return `${Math.round(minutes / 60)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function VersionPicker({ mode, sources, index, images, onIndex, onImages }: {
  mode: ChatMode;
  sources: ChatSources | undefined;
  index: string | undefined;
  images: string | undefined;
  onIndex: (id: string) => void;
  onImages: (id: string) => void;
}) {
  if (mode === "rag" && sources?.indexes.length) {
    return (
      <select aria-label="Index version" value={index} onChange={(e) => { onIndex(e.target.value); }}>
        {sources.indexes.map((i) => (
          <option key={i.version_id} value={i.version_id}>
            {i.dataset} · {i.version_id} · index · {i.chunks.toLocaleString()} chunks
            {i.chunk_tokens ? ` · ${i.chunk_tokens} tokens` : ""}
          </option>
        ))}
      </select>
    );
  }
  if (mode === "images" && sources?.images.length) {
    return (
      <select aria-label="Labelled version" value={images} onChange={(e) => { onImages(e.target.value); }}>
        {sources.images.map((i) => (
          <option key={i.version_id} value={i.version_id}>
            {i.dataset} · {i.version_id} · {i.stage} · {i.images.toLocaleString()} images
          </option>
        ))}
      </select>
    );
  }
  return null;
}

type Ask = (answer: Answer, mode: ChatMode) => void;

interface TranslationActions {
  onSwap: (answer: Answer) => void;
  onOther: (answer: Answer, engine: Engine) => void;
  onInto: (answer: Answer, target: Language) => void;
  onCaptionInAuto: (answer: Answer) => void;
}

interface GenerateActions {
  onAgain: (answer: Answer) => void;
  onUseSeed: (seed: number) => void;
}

/** "English → Hindi, Fast" after Auto's route line, and why Better took it. */
function translatorRoute(a: Answer): { detail?: string; reason?: string } {
  const source = a.details.translation?.source ?? a.timings.source ?? a.details.handoff?.source;
  const target = a.details.translation?.target ?? a.timings.target ?? a.details.handoff?.target;
  if (!source || !target) return {};
  const handedOff = a.details.handoff?.to === "translate";
  return {
    detail: `${direction(source, target)}, ${handedOff ? "Better" : "Fast"}`,
    reason: handedOff ? `Fast has no ${direction(source, target)}` : undefined,
  };
}

function Turn({ answer, onAsk, onAttach, onAgain, onUseSeed, translation }: {
  answer: Answer;
  onAsk: Ask;
  onAttach: (question: string) => void;
  translation: TranslationActions;
} & GenerateActions) {
  const [linked, setLinked] = useState<number | null>(null);
  const choosing = answer.mode === "auto" && answer.streaming && !answer.details.route && !answer.problem;
  const kind = kindOf(answer);
  const tr = answer.details.translation;
  // The question's sentences are linked to the translation's when it is the text itself.
  const linkable = answer.mode === "translate" && tr !== undefined && tr.pairs.length === tr.sentences && tr.pairs.length > 0;
  const question = (
    <div className={linkable ? `ch-q tr-q ${scriptClass(tr.source)}` : "ch-q"} lang={linkable ? tr.source : undefined} dir={linkable && isRtl(tr.source) ? "rtl" : undefined}>
      {answer.image && answer.mode !== "caption" ? <Thumbnail image={answer.image} /> : null}
      {linkable ? <Sentences texts={tr.pairs.map((p) => p.source)} linked={linked} onLink={setLinked} label="Source sentence" /> : answer.question}
    </div>
  );
  if (kind === "translator" || answer.details.asked) {
    return (
      <>
        {question}
        {answer.mode === "auto" ? <RouteLine details={answer.details} streaming={answer.streaming} {...translatorRoute(answer)} /> : null}
        {choosing ? null : (
          <TranslationTurn answer={answer} onAsk={onAsk} actions={translation} linked={linked} onLink={setLinked} />
        )}
      </>
    );
  }
  if (answer.mode === "caption") {
    return (
      <>
        {question}
        {answer.problem && !answer.text ? (
          <Refusal problem={answer.problem} onRetry={() => { onAsk(answer, "auto"); }} onLlm={() => { onAsk(answer, "llm"); }} onAttach={() => { translation.onCaptionInAuto(answer); }} />
        ) : (
          <CaptionAnswer answer={answer} onAsk={onAsk} onInAuto={() => { translation.onCaptionInAuto(answer); }} />
        )}
      </>
    );
  }
  return (
    <>
      {question}
      {answer.mode === "auto" ? <RouteLine details={answer.details} streaming={answer.streaming} /> : null}
      {choosing ? null : answer.problem?.code === "gpu_busy" && kind === "image_gen" ? (
        <div className="ch-a">
          <div className="au-fall" role="alert">
            <Icon name="alert" />
            <span>{answer.problem.detail} {answer.problem.suggested_action}</span>
          </div>
          <Footer answer={answer} onAsk={onAsk} />
        </div>
      ) : answer.problem && !answer.text && !answer.details.generation ? (
        <Refusal
          problem={answer.problem}
          onRetry={() => { onAsk(answer, answer.mode); }}
          onLlm={() => { onAsk(answer, "llm"); }}
          onAttach={() => { onAttach(answer.question); }}
        />
      ) : answer.details.abstained ? (
        <Abstention answer={answer} onAsk={onAsk} />
      ) : (
        <AnswerBubble answer={answer} onAsk={onAsk} onAgain={onAgain} onUseSeed={onUseSeed} />
      )}
    </>
  );
}

function Refusal({ problem, onRetry, onLlm, onAttach }: {
  problem: Problem;
  onRetry: () => void;
  onLlm: () => void;
  onAttach: () => void;
}) {
  const job = /job_\d+/.exec(problem.detail)?.[0];
  return (
    <div className="ch-a err" role="alert">
      <div className="lead">
        <Icon name="alert" />
        <b className="code">{problem.code}</b>
        <span style={{ fontWeight: "var(--fw-regular)" }}>{problem.detail}</span>
      </div>
      {problem.suggested_action ? <p className="sub">{problem.suggested_action}</p> : null}
      <div className="row">
        {problem.code === "route_unavailable" ? (
          <Button size="sm" onClick={onLlm}>
            <Icon name="chat" />
            Ask the LLM instead
          </Button>
        ) : problem.code === "image_required" ? (
          <Button size="sm" onClick={onAttach}>
            <Icon name="clip" />
            Attach image
          </Button>
        ) : (
          <Button size="sm" onClick={onRetry}>
            <Icon name="refresh" />
            Retry
          </Button>
        )}
        {job ? (
          <Link className="btn sm ghost" to={`/jobs/${job}`}>
            Open {job}
          </Link>
        ) : null}
      </div>
    </div>
  );
}

function Abstention({ answer, onAsk }: { answer: Answer; onAsk: Ask }) {
  const nearest = answer.details.nearest;
  const index = answer.timings.index_version_id;
  return (
    <div className="ch-a abst">
      <div className="lead">
        <Icon name="info" />
        I don&apos;t know.
      </div>
      <p className="sub">
        The documents don&apos;t seem to cover this.
        {nearest ? (
          <>
            {" "}
            Nearest source:{" "}
            <Link className="ch-link mono" to={rowLink(index, nearest.row_key)}>
              {nearest.document} › {lastSections(nearest.section)}
            </Link>
            , relevance <span className="mono">{nearest.relevance.toFixed(2)}</span>
            {answer.details.threshold !== null && answer.details.threshold !== undefined ? (
              <>
                , below the threshold <span className="mono">{answer.details.threshold.toFixed(2)}</span>
              </>
            ) : null}
            .
          </>
        ) : null}{" "}
        The model was not asked.
      </p>
      <Footer answer={answer} onAsk={onAsk} />
    </div>
  );
}

function rowLink(version: string | null | undefined, row: string): string {
  return version ? `/versions/${version}?row=${encodeURIComponent(row)}` : "#";
}

function lastSections(path: string): string {
  return path.split(" › ").slice(1).join(" › ") || path;
}

function AnswerBubble({ answer, onAsk, onAgain, onUseSeed }: { answer: Answer; onAsk: Ask } & GenerateActions) {
  const [open, setOpen] = useState(false);
  const [focus, setFocus] = useState<number | null>(null);
  const given = answer.details.sources ?? answer.details.citations ?? [];
  const kind = kindOf(answer);
  // Passages with no written answer cite nothing: the nearest is shown, the rest folded.
  const unanswered = answer.details.unanswered !== undefined;
  const cited = unanswered ? given.slice(0, 1) : given.filter((s) => s.cited ?? true);
  const uncited = unanswered ? given.slice(1) : given.filter((s) => s.cited === false);
  const problem = answer.problem;
  const index = answer.timings.index_version_id;
  const sourceId = (n: number) => `${answer.key}-src-${n}`;
  const show = (n: number) => {
    setFocus(n);
    if (uncited.some((s) => s.n === n)) setOpen(true);
    window.setTimeout(() => document.getElementById(sourceId(n))?.focus(), 0);
  };
  return (
    <div className="ch-a">
      <FallbackNote details={answer.details} />
      {kind === "image_gen" ? (
        <GeneratedImages
          details={answer.details}
          streaming={answer.streaming}
          wanted={(answer.timings as { images?: number }).images ?? 1}
          prompt={answer.question}
          onAgain={() => { onAgain(answer); }}
          onUseSeed={onUseSeed}
        />
      ) : kind === "images" && answer.details.images ? (
        <>
          <p>
            {answer.details.images.length} images in <span className="mono">{answer.details.version_id}</span> nearest to “{answer.question}”
          </p>
          <div className="ch-grid">
            {answer.details.images.map((img) => (
              <Link key={img.row_key} className="ch-img" to={rowLink(answer.details.version_id, img.row_key)}>
                <img src={`/api/v1/blobs/${img.derived_sha256}?w=224`} alt={`${img.row_key}, similarity ${img.similarity.toFixed(2)}`} loading="lazy" />
                <span>
                  <b>{img.similarity.toFixed(2)}</b> · {img.row_key.replace(/\.[a-z]+$/i, "")}
                </span>
              </Link>
            ))}
          </div>
        </>
      ) : kind === "captioner" && answer.streaming && !answer.text ? (
        <p className="sub" role="status">
          <i className="pulse" /> Describing the image… The first one after a pause loads Florence-2, which takes a few seconds.
        </p>
      ) : unanswered ? null : kind === "assistant" ? (
        answer.text ? (
          <p>
            <CheckedText text={answer.text} unverified={answer.details.unverified ?? []} />
          </p>
        ) : answer.streaming ? (
          <p className="sub" role="status">
            <i className="pulse" /> Looking it up…
          </p>
        ) : null
      ) : (
        <p>
          <CitedText text={answer.text} onCite={show} />
          {answer.streaming ? <span className="caret" aria-hidden="true" /> : null}
        </p>
      )}
      {answer.details.tools?.length ? <LookUps tools={answer.details.tools} /> : null}
      {kind === "captioner" && answer.text ? (
        <p className="sub">
          <Icon name="info" className="au-inf" /> Florence-2 describes an image; it does not answer questions about one.
        </p>
      ) : null}
      {problem ? <FailedPartWay code={problem.code} detail={problem.detail} onRetry={() => { onAsk(answer, answer.mode); }} /> : null}
      {answer.details.stopped && kind !== "image_gen" ? (
        <span className="ch-stopped">
          <Icon name="stop" />
          {answer.text ? "Stopped" : "Stopped before the first token"}
        </span>
      ) : null}
      {kind === "rag" && !answer.streaming && given.length ? (
        <div className="ch-src">
          <h3>
            {unanswered ? "Passages" : "Sources"}
            {unanswered ? null : (
              <span>
                {cited.length} cited of {given.length} given
              </span>
            )}
          </h3>
          {cited.map((s) => (
            <SourceRow key={s.n} id={sourceId(s.n)} source={s} index={index} hot={focus === s.n} />
          ))}
          {uncited.length ? (
            open ? (
              uncited.map((s) => <SourceRow key={s.n} id={sourceId(s.n)} source={s} index={index} hot={focus === s.n} uncited />)
            ) : (
              <button type="button" className="ch-more" onClick={() => { setOpen(true); }}>
                <span className="no">{span(uncited)}</span>
                <Icon name="chevron" style={{ width: 12, height: 12 }} />
                {uncited.length} more{" "}
                {unanswered
                  ? uncited.length === 1 ? "passage" : "passages"
                  : `${uncited.length === 1 ? "source" : "sources"} given, not cited`}
              </button>
            )
          ) : null}
        </div>
      ) : null}
      {kind === "rag" && !answer.streaming && answer.details.uncited ? <p className="sub">No source cited.</p> : null}
      <Footer answer={answer} onAsk={onAsk} />
      <AlternativeOffer alternative={answer.details.alternative} onPick={(mode) => { onAsk(answer, mode); }} />
    </div>
  );
}

/** A translation, live or stored: Fast's answer, Better's progress then answer, a refusal, or
 * Auto asking back (SCREENS.md v9 §3f). */
function TranslationTurn({ answer, onAsk, actions, linked, onLink }: {
  answer: Answer;
  onAsk: Ask;
  actions: TranslationActions;
  linked: number | null;
  onLink: (n: number | null) => void;
}) {
  const tr = answer.details.translation;
  const problem = answer.problem;
  const engine: Engine | undefined = tr?.engine ?? answer.timings.engine ?? (answer.details.handoff?.to === "translate" ? "better" : undefined);
  const source = tr?.source ?? answer.timings.source;
  const target = tr?.target ?? answer.timings.target;
  const offer = (mode: ChatMode, other?: Engine) => {
    if (other) actions.onOther(answer, other);
    else onAsk(answer, mode);
  };
  if (answer.details.asked) {
    return (
      <>
        <AskedBack asked={answer.details.asked} onPick={(l) => { actions.onInto(answer, l); }} />
        <Footer answer={answer} onAsk={onAsk} />
      </>
    );
  }
  if (problem && !tr) {
    if (problem.code === "gpu_busy" && engine === "better") {
      return (
        <div className="ch-a">
          <div className="au-fall" role="alert">
            <Icon name="alert" />
            <span>
              {problem.detail}
              {source && target && fastCovers(source, target) ? null : ` ${problem.suggested_action ?? ""}`}
            </span>
            {source && target && fastCovers(source, target) ? (
              <Button size="sm" onClick={() => { actions.onOther(answer, "fast"); }}>
                Try Fast
              </Button>
            ) : null}
          </div>
          <Footer answer={answer} onAsk={onAsk} />
        </div>
      );
    }
    return (
      <>
        <Refusal problem={problem} onRetry={() => { onAsk(answer, answer.mode); }} onLlm={() => { onAsk(answer, "llm"); }} onAttach={() => undefined} />
        <AlternativeOffer alternative={answer.details.alternative} onPick={offer} />
      </>
    );
  }
  return (
    <div className="ch-a" aria-live={answer.streaming ? "polite" : undefined}>
      <TranslationBody
        text={answer.text}
        translation={tr}
        progress={answer.details.progress}
        streaming={answer.streaming}
        engine={engine}
        target={target}
        stopped={Boolean(answer.details.stopped || tr?.stopped)}
        how={answer.timings.how}
        linked={linked}
        onLink={onLink}
        onCopy={() => { void navigator.clipboard.writeText(answer.text); }}
        onSwap={() => { actions.onSwap(answer); }}
        onOther={(other) => { actions.onOther(answer, other); }}
      />
      {answer.details.sample ? (
        <p className={`tr-ref ${scriptClass(target)}`} lang={target}>
          <b>Reference</b>
          {answer.details.sample.reference}
        </p>
      ) : null}
      {problem ? <FailedPartWay code={problem.code} detail={problem.detail} onRetry={() => { onAsk(answer, answer.mode); }} /> : null}
      <Footer answer={answer} onAsk={onAsk} />
      <AlternativeOffer alternative={answer.details.alternative} onPick={offer} />
    </div>
  );
}

/** Caption's answer: the image and Florence-2's caption, with no LLM rewrite (ADR-0028 r34). */
function CaptionAnswer({ answer, onAsk, onInAuto }: { answer: Answer; onAsk: Ask; onInAuto: () => void }) {
  return (
    <div className="ch-a">
      <div className="tr-cap">
        {answer.image ? <Thumbnail image={answer.image} /> : null}
        {answer.streaming && !answer.text ? (
          <p className="sub" role="status">
            <i className="pulse" /> Describing the image… The first one after a pause loads Florence-2, which takes a few seconds.
          </p>
        ) : (
          <p>{answer.text}</p>
        )}
      </div>
      {answer.details.stopped ? (
        <span className="ch-stopped">
          <Icon name="stop" />
          Stopped
        </span>
      ) : null}
      {answer.text && !answer.streaming ? (
        <div className="tr-acts">
          <Button size="sm" variant="ghost" onClick={() => { void navigator.clipboard.writeText(answer.text); }}>
            <Icon name="copy" />
            Copy
          </Button>
          <Button size="sm" variant="ghost" onClick={onInAuto}>
            <Icon name="route" />
            Ask about it in Auto
          </Button>
        </div>
      ) : null}
      <Footer answer={answer} onAsk={onAsk} />
    </div>
  );
}

/** "4", "3–5" or "1, 2, 5": the numbers of the folded, uncited sources. */
function span(sources: Source[]): string {
  const numbers = sources.map((s) => s.n);
  const first = numbers[0];
  const last = numbers[numbers.length - 1];
  if (first === undefined || last === undefined) return "";
  if (first === last) return String(first);
  return last - first + 1 === numbers.length ? `${String(first)}–${String(last)}` : numbers.join(", ");
}

function CitedText({ text, onCite }: { text: string; onCite: (n: number) => void }) {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(MARKER)) {
    parts.push(text.slice(last, match.index));
    for (const n of (match[1] ?? "").split(/\s*,\s*/).map(Number)) {
      parts.push(
        <a
          key={`${match.index}-${n}`}
          href={`#src-${n}`}
          className="ch-cite"
          aria-label={`Source ${n}`}
          onClick={(e) => {
            e.preventDefault();
            onCite(n);
          }}
        >
          {n}
        </a>,
      );
    }
    last = match.index + match[0].length;
  }
  parts.push(text.slice(last));
  return <>{parts}</>;
}

function SourceRow({ id, source, index, hot, uncited }: { id: string; source: Source; index: string | null | undefined; hot: boolean; uncited?: boolean }) {
  const { sessionId } = useParams();
  const percent = `${Math.round(Math.max(0, Math.min(1, source.relevance)) * 100)}%`;
  // SCR-03 opens the chunk "cited as [n]" with the way back here (SCR-03 for corpora, region 5).
  const back = `${uncited ? "" : `&cited=${String(source.n)}`}${sessionId ? `&chat=${sessionId}` : ""}`;
  return (
    <Link id={id} className={`ch-s${uncited ? " unc" : ""}${hot ? " is-hover" : ""}`} to={`${rowLink(index, source.row_key)}${index ? back : ""}`}>
      <span className="no">{source.n}</span>
      <span>
        <span className="where">
          {source.document} › {lastSections(source.section)}
        </span>
        <span className="snip">{source.snippet}</span>
      </span>
      <span className="rel">
        {source.relevance.toFixed(2)}
        <i style={{ ["--p" as string]: percent }} />
      </span>
    </Link>
  );
}

type PairSample = Schemas["PairSample"];
type SampleLoad = { state: "idle" } | { state: "loading" } | { state: "failed"; detail: string };

const isLanguage = (value: string | undefined): value is Language => typeof value === "string" && value !== "";

/** A random test pair of the version, or any accepted pair when it has no test split. */
async function loadSample(versionId: string): Promise<PairSample> {
  const get = (split?: "test") =>
    call(() => api.GET("/api/v1/versions/{version_id}/pairs/sample", { params: { path: { version_id: versionId }, query: split ? { split } : {} } }));
  try {
    return await get("test");
  } catch (error) {
    if (error instanceof ApiError && error.problem.status === 404 && error.problem.code === "not_found" && !error.problem.detail.includes("not parallel text")) return get();
    throw error;
  }
}

/** "iitb50k · test · row 43", the footer's link back to the pair on SCR-03. */
function sampleWhere(s: SampleReference): string {
  const split = s.split === "val" ? "validation" : s.split;
  return [s.dataset, split, s.row !== null ? `row ${s.row.toLocaleString("en-US")}` : s.row_key].filter(Boolean).join(" · ");
}

function SampleNote({ load, sample }: { load: SampleLoad; sample: PairSample | null }) {
  if (load.state === "loading") {
    return <p className="sub tr-sample" role="status"><span className="spinner" /> Drawing a test pair…</p>;
  }
  if (load.state === "failed") {
    return <p className="sub tr-sample err" role="alert"><Icon name="alert" /> No sample: {load.detail}</p>;
  }
  if (!sample) return null;
  const split = sample.split === "val" ? "validation" : sample.split;
  return (
    <p className="sub tr-sample">
      <Icon name="info" /> A pair from <span className="mono">{sample.dataset}</span>{split ? ` · ${split}` : ""}
      {sample.row !== null ? ` · row ${sample.row.toLocaleString("en-US")}` : ""}: its reference shows under the answer.
    </p>
  );
}

function Footer({ answer, onAsk }: { answer: Answer; onAsk: Ask }) {
  const t = answer.timings;
  if (!t.route && !answer.streaming) return null;
  const kind = kindOf(answer);
  const { route: choice, fallback } = answer.details;
  const took = answer.details.abstained ? "RAG · abstained" : answer.mode === "caption" ? "Caption" : (routeLabel(kind) || t.route);
  const route = answer.mode === "auto" ? `Auto · ${took ?? ""}` : took;
  const translating = kind === "translator";
  const tr: Partial<Translation> = answer.details.translation ?? {};
  const source = tr.source ?? t.source;
  const target = tr.target ?? t.target;
  const firstToken = kind !== "images" && kind !== "captioner" && kind !== "image_gen" && !translating && !answer.details.asked && !answer.details.abstained && !answer.details.unanswered;
  const licence = tr.licence ?? (t.model?.startsWith("nllb") ? "CC-BY-NC-4.0" : undefined);
  return (
    <div className="ch-foot">
      <span className="route">{route}</span>
      {translating && source && target ? <span>{direction(source, target)}</span> : null}
      {translating && t.model ? (
        <span>
          {translatorName({ model: t.model, display: tr.display ?? t.display ?? t.model, revision: t.revision ?? "" })}
          {tr.adapter_name ? ` + ${tr.adapter_name}` : tr.adapter_version_id ? ` + ${tr.adapter_version_id}` : ""}
        </span>
      ) : t.model && !answer.details.abstained ? (
        <span>{shortModel(t)}</span>
      ) : null}
      {translating && licence?.includes("-NC-") ? <span className="tr-lic">{licence.replace(/^CC-BY-NC-/, "CC BY-NC ")}</span> : null}
      {translating && source && target && !measuredDirection(source, target) ? <span className="unm">not measured here</span> : null}
      {translating && (tr.detected ?? t.detected) ? (
        <span>
          found from the script
          {source && sharedScript(source, (tr.engine ?? "fast") === "fast" ? FAST_LANGS : undefined) ? (
            <>
              {" · choose "}
              <i>From</i> if it is another language
            </>
          ) : null}
        </span>
      ) : null}
      {answer.details.sample ? (
        <Link to={`/versions/${answer.details.sample.version_id}?row=${encodeURIComponent(answer.details.sample.row_key)}`}>
          {sampleWhere(answer.details.sample)}
        </Link>
      ) : null}
      {generationFacts(answer.details).map((fact) => (
        <span key={fact}>{fact}</span>
      ))}
      {t.device ? <span>{t.device.toUpperCase()}</span> : null}
      {fallback && fallback.to !== "sources" ? (
        <span>
          instead of {routeLabel(fallback.from)} · {fallback.code}
        </span>
      ) : null}
      {choice?.by === "classifier" ? (
        <span>
          chose in <b>{Math.round(choice.choose_ms)} ms</b>
        </span>
      ) : null}
      {t.cold_start && t.load_ms ? <span className="cold">cold start {seconds(t.load_ms)}</span> : null}
      {translating && answer.streaming && t.job_id ? (
        <Link className="mono" to={`/jobs/${t.job_id}`}>{t.job_id}</Link>
      ) : null}
      {translating && tr.sentences ? <span>{tr.sentences === 1 ? "1 sentence" : `${String(tr.sentences)} sentences`}</span> : null}
      {firstToken ? (
        <span>
          first token <b>{seconds(t.ttft_ms)}</b>
        </span>
      ) : null}
      {answer.streaming ? (
        <span>{translating ? "translating…" : "generating…"}</span>
      ) : (
        <span>
          {answer.details.stopped ? "stopped at" : "total"} <b>{seconds(t.total_ms)}</b>
        </span>
      )}
      {vramPeak(answer.details) ? <span>{vramPeak(answer.details)}</span> : null}
      {t.tokens_per_s ? (
        <span>
          <b>{Math.round(t.tokens_per_s)}</b> tok/s
        </span>
      ) : null}
      {kind === "images" && answer.details.searched ? (
        <span>
          <b>{answer.details.searched.toLocaleString()}</b> images searched
        </span>
      ) : null}
      {answer.details.tools?.length ? (
        <span>
          <b>{answer.details.tools.length}</b> {answer.details.tools.length === 1 ? "look-up" : "look-ups"}
        </span>
      ) : null}
      {kind === "rag" && t.index_version_id ? <span>index {t.index_version_id}</span> : null}
      {answer.details.unanswered ? (
        <Button size="sm" onClick={() => { onAsk(answer, answer.mode); }}>
          <Icon name="refresh" />
          Retry
        </Button>
      ) : null}
      {answer.mode === "auto" && !answer.streaming ? <AnswerWith onPick={(mode) => { onAsk(answer, mode); }} /> : null}
    </div>
  );
}

/** Deleting several conversations, or every one of a period (LLM-1.2): rows only, no job. */
function DeleteSessions({ bulk, onClose, onDeleted }: {
  bulk: Bulk | null;
  onClose: () => void;
  onDeleted: (ids: string[]) => void;
}) {
  const keep = useRef<HTMLButtonElement>(null);
  const [problem, setProblem] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const title = bulk?.kind === "period" ? `Delete every conversation of ${bulk.label}?` : `Delete ${String(bulk?.kind === "ids" ? bulk.ids.length : 0)} conversations?`;
  function confirm() {
    if (!bulk) return;
    const body =
      bulk.kind === "ids"
        ? { ids: bulk.ids }
        : (() => {
            const { from, to } = periodBounds(bulk.key, new Date());
            return { updated_from: from, updated_to: to };
          })();
    setBusy(true);
    deleteSessions(body).then(
      (done) => { setBusy(false); setProblem(null); onDeleted(done.ids); },
      (error: unknown) => { setBusy(false); setProblem(error); },
    );
  }
  return (
    <Modal
      open={bulk !== null}
      onOpenChange={(open) => { if (!open) { setProblem(null); onClose(); } }}
      title={title}
      icon={<Icon name="alert" />}
      alert
      initialFocus={keep}
      footer={
        <>
          <Button ref={keep} onClick={onClose}>Keep them</Button>
          <Button variant="danger" disabled={busy} onClick={confirm}>
            <Icon name="ban" />
            Delete conversations
          </Button>
        </>
      }
    >
      {bulk?.kind === "period" ? (
        <>
          <b>{bulk.count} listed</b> for {bulk.label.toLowerCase()}; any others last active then go too.
        </>
      ) : (
        <>The selected conversations</>
      )}{" "}
      Their messages are removed; the requests&apos; timings stay for NFR-6. This cannot be undone.
      {problem ? <ErrorState error={problem} title="They could not be deleted" /> : null}
    </Modal>
  );
}

function DeleteSession({ session, onClose, onDeleted }: {
  session: SessionSummary | null;
  onClose: () => void;
  onDeleted: (id: string) => void;
}) {
  const cancel = useRef<HTMLButtonElement>(null);
  const [problem, setProblem] = useState<unknown>(null);
  return (
    <Modal
      open={session !== null}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
      title="Delete this conversation?"
      icon={<Icon name="alert" />}
      alert
      initialFocus={cancel}
      footer={
        <>
          <Button ref={cancel} onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="danger"
            onClick={() => {
              if (!session) return;
              deleteSession(session.id).then(() => { onDeleted(session.id); }, setProblem);
            }}
          >
            Delete
          </Button>
        </>
      }
    >
      “<b>{session?.title}</b>” and its messages are removed
      <GeneratedCount sessionId={session?.id} />. The requests&apos; timings stay, for NFR-6. This cannot be undone.
      {problem ? <ErrorState error={problem} title="It could not be deleted" /> : null}
    </Modal>
  );
}

/** ", and its 4 generated images (2.0 MB)": what a conversation's deletion also takes. */
function GeneratedCount({ sessionId }: { sessionId: string | undefined }) {
  const generations = useSessionGenerations(sessionId);
  const files = (generations.data?.items ?? []).flatMap((g) => g.files);
  if (!files.length) return null;
  const bytes = files.reduce((sum, f) => sum + f.bytes, 0);
  return (
    <>
      , with <b>{files.length === 1 ? "1 generated image" : `${String(files.length)} generated images`}</b> (
      {(bytes / 2 ** 20).toFixed(1)} MB)
    </>
  );
}
