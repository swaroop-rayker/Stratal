// Chat on SCR-12 (LLM-1.1, LLM-2.1, LLM-2.3, LLM-2.4, UI-1.1, TRANS-1.1; ADR-0021 rule 8). The answer arrives as
// server-sent events over a POST, so it is read with fetch and a stream reader, not EventSource
// (which only GETs). Stopping aborts the fetch; the API stores the partial answer as "stopped".
import { useQuery } from "@tanstack/react-query";

import { ApiError, api, call, unreachable, type Problem, type Schemas } from "./client";

export type ChatMode = "auto" | "llm" | "rag" | "images" | "generate" | "translate" | "caption";
export type SessionSummary = Schemas["SessionSummary"];
export type SessionOut = Schemas["SessionOut"];
export type MessageOut = Schemas["MessageOut"];
export type RequestTimings = Schemas["RequestTimings"];
export type ChatSources = Schemas["ChatSources"];
export type LlmChoice = Schemas["LlmChoice"];

export interface Source {
  n: number;
  row_key: string;
  document: string;
  section: string;
  char_start: number | null;
  char_end: number | null;
  relevance: number;
  snippet: string;
  cited?: boolean;
}

export interface ImageHit {
  row_key: string;
  sha256: string;
  derived_sha256: string;
  similarity: number;
}

/** What the router chose (LLM-3.1). */
export interface RouteChoice {
  route: string;
  by: "rule" | "classifier" | "unavailable";
  score: number | null;
  runner_up: string | null;
  runner_up_score: number | null;
  choose_ms: number;
}

/** An image attached to a question: while live its data, stored only its size and thumbnail. */
export interface AttachedImage {
  width: number;
  height: number;
  thumbnail?: string;
  url?: string;
}

/** One read-only look-up of the assistant (LLM-4.1). */
export interface LookUp {
  name: string;
  arguments: Record<string, unknown>;
  /** In the look-up's order; a stored row's keys are not in any. Answers stored before
   * 2026-12-01's fix have none. */
  columns?: string[];
  rows: Record<string, unknown>[];
  note: string | null;
  found: number;
  ms: number;
}

/** What one answer carries besides its text, from its events (live) or its stored message. */
export interface AnswerDetails {
  citations?: Source[];
  sources?: Source[];
  removed?: number[];
  uncited?: boolean;
  abstained?: boolean;
  nearest?: Source | null;
  threshold?: number | null;
  images?: ImageHit[];
  searched?: number;
  version_id?: string;
  stopped?: boolean;
  error?: Problem;
  /** Auto: what the router chose, and what answered instead when that failed (LLM-3.2). */
  route?: RouteChoice;
  fallback?: { from: string; to: string; code: string; detail: string };
  /** The assistant (LLM-4.1): its look-ups, and what in the answer is in none of them. */
  tools?: LookUp[];
  unverified?: string[];
  /** RAG's passages with no written answer: why the LLM could not write one. */
  unanswered?: { code: string; detail: string };
  /** Generate (IMG-1.1, ADR-0026 rules 28–31): the images, and while they are made the step. */
  generation?: Generated;
  progress?: GenerateProgress;
  /** Auto: the router handed the message to Generate (rule 29) or to Better (ADR-0028 A6). */
  handoff?: Handoff;
  /** Auto: two routes were each other's runner-up (ADR-0026 rule 30, ADR-0025 A rule 5); or
   * Fast was asked for Hindi↔Kannada, and Better is offered (ADR-0028 Addendum A1). */
  alternative?: { mode: ChatMode; engine?: Engine };
  /** Translate (ADR-0028 rule 33): everything about the translation but its text. */
  translation?: Translation;
  /** Auto could not tell what to translate, or into what (ADR-0025 Addendum A rule 2). */
  asked?: { question: string; text: string | null; target: Language | null };
  /** SCR-03's Translate a sample: the dataset pair and its own translation (SCREENS.md v9). */
  sample?: SampleReference;
}

/** The ``sample`` event and ``details.sample``: the pair's reference, read by the API. */
export interface SampleReference {
  version_id: string;
  dataset: string;
  row_key: string;
  row: number | null;
  split: string | null;
  reference: string;
}

/** A language code from GET /translate/languages (ADR-0028 Addendum B). */
export type Language = string;
export type Engine = "fast" | "better";

export interface Handoff {
  to: string;
  prompt?: string;
  text?: string;
  source?: Language;
  target?: Language;
  how?: string;
}

/** The ``answer`` event of a translation, and the stored ``details.translation``. */
export interface Translation {
  text?: string;
  pairs: { source: string; text: string }[];
  engine: Engine;
  source: Language;
  target: Language;
  detected: boolean;
  model: string;
  revision: string;
  display: string;
  licence: string;
  adapter_version_id: string | null;
  /** The adapter's lineage name, when Fast served one (TRANS-1.2, ADR-0028 rule 6). */
  adapter_name?: string | null;
  sentences: number;
  stopped: boolean;
  how?: string | null;
}

/** Translate's row under the box (SCREENS.md v9 §3f); the message is the text. */
export interface TranslateSettings {
  target: Language;
  source?: Language | null;
  engine?: Engine;
  adapter_version_id?: string | null;
  /** The text is this parallel-text pair's source (SCR-03's Translate a sample). */
  sample?: { version_id: string; row_key: string } | null;
}

/** Generate's settings (SCREENS.md v8, *Settings…*); the message is the prompt. */
export interface GenerateSettings {
  negative_prompt?: string;
  seed?: number;
  images?: number;
  steps?: number;
  guidance?: number;
  adapter_version_id?: string;
}

export interface GeneratedImage {
  n: number;
  seed: number;
  url: string;
}

/** The ``generated`` event: the images and the settings that made them. */
export interface Generated {
  generation_id: string;
  images: GeneratedImage[];
  steps?: number;
  guidance?: number;
  scheduler?: string;
  negative_prompt?: string;
  adapter?: string | null;
  seconds?: number | null;
  peak_vram_reserved_mb?: number | null;
}

export interface GenerateProgress {
  step: number;
  total: number;
  /** Generate's only: a translation's progress counts sentences. */
  images?: number;
  activity: string | null;
}

export interface ChatRequest {
  session_id?: string;
  mode: ChatMode;
  message: string;
  index_version_id?: string;
  labelled_version_id?: string;
  /** The LLM that answers, by catalog name (UI-1.1); the default when left out. */
  model?: string;
  /** Auto: an image to describe, base64. */
  image_b64?: string;
  /** Generate's settings; Auto's hand-off uses the defaults. */
  generate?: GenerateSettings;
  /** Translate's settings (required in that mode). */
  translate?: TranslateSettings;
}

export type ChatEvent =
  | { name: "session"; data: { session_id: string; message_id: number } }
  | { name: "route"; data: RouteChoice }
  | { name: "fallback"; data: NonNullable<AnswerDetails["fallback"]> }
  | { name: "meta"; data: Partial<RequestTimings> & { display?: string } }
  | { name: "token"; data: { text: string } }
  | { name: "citations"; data: AnswerDetails }
  | { name: "images"; data: AnswerDetails }
  | { name: "tool"; data: LookUp }
  | { name: "checked"; data: { unverified: string[]; look_ups: number } }
  | { name: "progress"; data: GenerateProgress }
  | { name: "generated"; data: Generated }
  | { name: "handoff"; data: Handoff }
  | { name: "alternative"; data: { mode: ChatMode; engine?: Engine } }
  | { name: "answer"; data: Translation & { text: string } }
  | { name: "asked"; data: NonNullable<AnswerDetails["asked"]> }
  | { name: "sample"; data: SampleReference }
  | { name: "done"; data: Partial<RequestTimings> }
  | { name: "error"; data: Problem };

export const chatKeys = {
  sessions: ["chat", "sessions"] as const,
  session: (id: string) => ["chat", "sessions", id] as const,
  sources: ["chat", "sources"] as const,
};

export function useChatSessions() {
  return useQuery({
    queryKey: chatKeys.sessions,
    queryFn: () => call(() => api.GET("/api/v1/chat/sessions", { params: { query: { limit: 100 } } })),
  });
}

/** ``poll``: refetch every second, while an answer that was just stopped is being stored. */
export function useChatSession(id: string | undefined, poll = false) {
  return useQuery({
    queryKey: chatKeys.session(id ?? ""),
    queryFn: () =>
      call(() =>
        api.GET("/api/v1/chat/sessions/{session_id}", { params: { path: { session_id: id ?? "" } } }),
      ),
    enabled: id !== undefined,
    refetchInterval: poll ? 1000 : false,
  });
}

export function useChatSources() {
  return useQuery({
    queryKey: chatKeys.sources,
    queryFn: () => call(() => api.GET("/api/v1/chat/sources")),
  });
}

/** A trained LoRA of SD 1.5, for Generate's *Settings…* (ADR-0026 rule 6): its lineage's
 * latest trained version. A LoRA lineage's model is ``{name: "lora", base: "sd-1.5"}``. */
export interface SdLora {
  version_id: string;
  name: string;
}

export function useSdLoras(enabled: boolean) {
  return useQuery({
    queryKey: ["models", "sd-loras"],
    enabled,
    queryFn: async (): Promise<SdLora[]> => {
      const page = await call(() => api.GET("/api/v1/models", { params: { query: { state: "trained", limit: 200 } } }));
      return page.items
        .filter((l) => {
          const spec = l.model as { name?: string; base?: string };
          return spec.name === "lora" && spec.base === "sd-1.5" && l.latest_version_id;
        })
        .map((l) => ({ version_id: l.latest_version_id ?? "", name: l.name }));
    },
  });
}

/** A conversation's generations, to say what its deletion takes (rule 27). */
export function useSessionGenerations(sessionId: string | undefined) {
  return useQuery({
    queryKey: ["generations", "session", sessionId ?? ""],
    enabled: sessionId !== undefined,
    queryFn: () =>
      call(() => api.GET("/api/v1/generations", { params: { query: { session_id: sessionId ?? null, limit: 500 } } })),
  });
}

export async function deleteSession(id: string): Promise<void> {
  await call(() =>
    api.DELETE("/api/v1/chat/sessions/{session_id}", { params: { path: { session_id: id } } }),
  );
}

/** Delete several conversations (LLM-1.2): by ID, or every one last active in a period. */
export async function deleteSessions(body: {
  ids?: string[];
  updated_from?: string;
  updated_to?: string;
}): Promise<Schemas["DeletedSessions"]> {
  return call(() => api.POST("/api/v1/chat/sessions/delete", { body }));
}

/** Parse SSE text into events; returns the events and the unfinished remainder. */
export function parseSse(buffer: string): { events: ChatEvent[]; rest: string } {
  const events: ChatEvent[] = [];
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    let name = "";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event: ")) name = line.slice(7);
      else if (line.startsWith("data: ")) data += line.slice(6);
    }
    if (name && data) events.push({ name, data: JSON.parse(data) as unknown } as ChatEvent);
  }
  return { events, rest };
}

/** Send a message and call ``onEvent`` for each event until the answer ends or is aborted. */
export async function streamChat(
  body: ChatRequest,
  onEvent: (event: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await globalThis.fetch(`${globalThis.location.origin}/api/v1/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch {
    if (signal.aborted) return;
    throw unreachable();
  }
  if (!response.ok) {
    let problem: Problem;
    try {
      problem = { ...((await response.json()) as Problem), status: response.status };
    } catch {
      throw unreachable();
    }
    throw new ApiError(problem);
  }
  const reader = response.body?.getReader();
  if (reader === undefined) return;
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parsed = parseSse(buffer);
      buffer = parsed.rest;
      parsed.events.forEach(onEvent);
    }
  } catch (error) {
    if (!signal.aborted) throw error;
  }
}
