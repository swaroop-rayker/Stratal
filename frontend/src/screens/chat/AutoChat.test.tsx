// SCR-12's Auto mode (LLM-3.1, LLM-3.2; SCREENS.md v7): the route line, every fallback and
// refusal, Answer with…, an attached image, the Sources popover.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { MessageOut, RequestTimings, SessionOut } from "../../api/chat";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { ChatScreen } from "./ChatScreen";

const INDEX = "ds_710b60b40962";
const IMAGES = "ds_ade1d41f91f5";
const SESSION = "cs_4854c69731c4";
const NOW = new Date().toISOString();
const ROUTE = { route: "rag", by: "classifier", score: 0.73, runner_up: "images", runner_up_score: 0.69, choose_ms: 20.4 };
const sources = {
  indexes: [{ version_id: INDEX, dataset: "stratal-docs", chunks: 2555, chunk_tokens: 128, created_at: NOW }],
  images: [{ version_id: IMAGES, dataset: "coco10k", stage: "split", images: 9830, created_at: NOW }],
  llms: [{ name: "qwen3-1.7b-q4km", display: "Qwen3-1.7B (Q4_K_M)", revision: "d7f544eead69", bytes: 1, default: true }],
};

function timings(extra: Partial<RequestTimings> = {}): RequestTimings {
  return {
    route: "llm", model: "qwen3-1.7b-q4km", revision: "d7f544eead69a1b2", device: "gpu", index_version_id: null, cold_start: false,
    load_ms: null, ttft_ms: 300, total_ms: 1100, prompt_tokens: 90, output_tokens: 20, tokens_per_s: 101, status: "ok", error_code: null,
    routed_by: "classifier", fallback_from: null, fallback_reason: null, ...extra,
  };
}

function turn(answer: { text?: string; details?: Record<string, unknown>; request?: RequestTimings; question?: Record<string, unknown> }): SessionOut {
  const base = { mode: "auto", citations: null, created_at: NOW };
  const messages: MessageOut[] = [
    { ...base, id: 1, role: "user", content: "the question", details: answer.question ?? null, request: null },
    { ...base, id: 2, role: "assistant", content: answer.text ?? "", details: answer.details ?? null, request: answer.request ?? timings() },
  ];
  return { id: SESSION, title: "the question", created_at: NOW, updated_at: NOW, messages };
}

interface Chat {
  events: [string, unknown][];
  hold: boolean;
  posted: Record<string, unknown>[];
}

function open(stored: SessionOut | null, path = stored ? `/chat/${SESSION}` : "/chat"): Chat {
  const chat: Chat = { events: [], hold: false, posted: [] };
  stubApi({
    "/api/v1/chat/sources": sources,
    "/api/v1/chat/sessions": { items: [] },
    ...(stored ? { [`/api/v1/chat/sessions/${SESSION}`]: stored } : {}),
    "/api/v1/jobs": { items: [], next_cursor: null, counts: {} },
  });
  const inner = globalThis.fetch;
  vi.stubGlobal("fetch", vi.fn((input: Request | string, init?: RequestInit) => {
    if (typeof input !== "string") return inner(input);
    chat.posted.push(JSON.parse(init?.body as string) as Record<string, unknown>);
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const [name, data] of chat.events) controller.enqueue(encoder.encode(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`));
        if (!chat.hold) controller.close();
        else init?.signal?.addEventListener("abort", () => { controller.error(new DOMException("aborted", "AbortError")); });
      },
    });
    return Promise.resolve(new Response(body, { headers: { "Content-Type": "text/event-stream" } }));
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/chat/:sessionId?" element={<ChatScreen />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return chat;
}

async function say(text: string) {
  const box = await screen.findByRole("textbox", { name: "Message" });
  fireEvent.change(box, { target: { value: text } });
  await act(async () => {
    fireEvent.keyDown(box, { key: "Enter" });
    await Promise.resolve();
  });
}

/** An Image whose load succeeds at once with the given size. */
function stubImage(width: number, height: number) {
  vi.stubGlobal("Image", class {
    onload: (() => void) | null = null;
    naturalWidth = width;
    naturalHeight = height;
    set src(_value: string) { queueMicrotask(() => this.onload?.()); }
  });
}

beforeEach(() => {
  FakeSource.install();
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SCR-12 Auto", () => {
  test("test_LLM_3_1_a_new_chat_starts_in_auto_and_sends_the_latest_sources", async () => {
    const chat = open(null);
    expect(await screen.findByRole("button", { name: "Auto" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("Ask anything. Auto picks who answers.")).toBeInTheDocument();
    await screen.findByRole("button", { name: "Sources" });
    await waitFor(() => { expect(screen.queryByRole("combobox", { name: "Model" })).not.toBeInTheDocument(); });
    chat.events = [["session", { session_id: SESSION, message_id: 1 }], ["done", {}]];
    fireEvent.click(screen.getByRole("button", { name: "Sources" }));
    const panel = await screen.findByRole("dialog", { name: "Sources for Auto" });
    await waitFor(() => { expect(within(panel).getByLabelText("Documents, for RAG")).toHaveValue(INDEX); });
    expect(within(panel).getByLabelText("Images, for image search")).toHaveValue(IMAGES);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await say("hello");
    expect(chat.posted[0]).toMatchObject({ mode: "auto", message: "hello", index_version_id: INDEX, labelled_version_id: IMAGES, model: "qwen3-1.7b-q4km" });
  });

  test("test_LLM_3_1_choosing_then_the_route_line", async () => {
    const chat = open(null);
    chat.hold = true;
    chat.events = [["session", { session_id: SESSION, message_id: 1 }]];
    await say("why parquet");
    expect(await screen.findByText("Choosing…")).toBeInTheDocument();
  });

  test("test_LLM_3_1_the_route_line_and_footer_say_what_answered", async () => {
    open(turn({ text: "From the docs.", details: { route: ROUTE, sources: [] }, request: timings({ route: "rag", index_version_id: INDEX }) }));
    const line = (await screen.findByText("RAG", { selector: "b" })).closest(".au-route") as HTMLElement;
    expect(line).toHaveTextContent("Auto → RAGchose in 20 ms");
    expect(line).toHaveAttribute("title", "RAG 0.73, then Search images 0.69");
    const footer = screen.getByText("Auto · RAG").parentElement as HTMLElement;
    expect(footer).toHaveTextContent("chose in 20 ms");
    expect(footer).toHaveTextContent(`index ${INDEX}`);
  });

  test("test_LLM_3_1_answer_with_resends_in_a_manual_mode", async () => {
    const chat = open(turn({ text: "Hm.", details: { route: ROUTE } }));
    chat.events = [["session", { session_id: SESSION, message_id: 3 }], ["done", {}]];
    // RAG answers from the index the sources name, so they must have arrived.
    fireEvent.click(await screen.findByRole("button", { name: "Sources" }));
    await within(await screen.findByRole("dialog", { name: "Sources for Auto" })).findByRole("option", { name: new RegExp(INDEX) });
    fireEvent.click(screen.getByRole("button", { name: "Sources" }));
    const button = await screen.findByRole("button", { name: "Answer with…" });
    fireEvent.pointerDown(button, { button: 0, ctrlKey: false });
    const item = await screen.findByRole("menuitem", { name: /RAG/ });
    await act(async () => { fireEvent.click(item); await Promise.resolve(); });
    await waitFor(() => { expect(chat.posted).toHaveLength(1); });
    expect(chat.posted[0]).toMatchObject({ mode: "rag", message: "the question", index_version_id: INDEX, session_id: SESSION });
  });

  test("test_LLM_3_1_alt_1_is_auto_and_alt_3_is_rag", async () => {
    open(null);
    await screen.findByRole("button", { name: "Auto" });
    fireEvent.keyDown(window, { key: "3", altKey: true });
    expect(screen.getByRole("button", { name: "RAG" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.keyDown(window, { key: "1", altKey: true });
    expect(screen.getByRole("button", { name: "Auto" })).toHaveAttribute("aria-pressed", "true");
  });

  test("test_LLM_3_2_the_llm_answered_instead_of_rag", async () => {
    open(turn({
      text: "I can't say.",
      details: { route: ROUTE, fallback: { from: "rag", to: "llm", code: "not_found", detail: "There is no index version to answer from." } },
      request: timings({ fallback_from: "rag", fallback_reason: "not_found" }),
    }));
    expect(await screen.findByText(/No index could be read, so the LLM answered without/)).toBeInTheDocument();
    expect(screen.getByText("RAG failed")).toBeInTheDocument();
    expect(screen.getByText("Auto · LLM").parentElement).toHaveTextContent("instead of RAG · not_found");
  });

  test("test_LLM_3_2_passages_without_an_answer_name_the_job", async () => {
    const row = (n: number) => ({ n, row_key: `SPEC.md#${String(n)}`, document: "SPEC.md", section: `SPEC › ${String(n)}`, char_start: 0, char_end: 1, relevance: 0.8, snippet: "…", cited: false });
    open(turn({
      details: {
        route: ROUTE, sources: [row(1), row(2), row(3)], unanswered: { code: "gpu_busy", detail: "The GPU is in use by job_0181/refine." },
        fallback: { from: "rag", to: "sources", code: "gpu_busy", detail: "The GPU is in use by job_0181/refine." },
      },
      request: timings({ route: "rag", device: "cpu", ttft_ms: null }),
    }));
    const note = await screen.findByText(/These are the passages found; no answer was written/);
    expect(within(note).getByRole("link", { name: "job_0181" })).toHaveAttribute("href", "/jobs/job_0181");
    expect(screen.getByText("Passages")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /2 more passages/ })).toBeInTheDocument();
    expect(screen.queryByText(/first token/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  test("test_LLM_3_2_an_unavailable_route_offers_the_llm", async () => {
    const chat = open(turn({
      details: {
        route: { ...ROUTE, route: "translator" },
        error: { code: "route_unavailable", detail: "Translation arrives in phase 5.", suggested_action: "Ask the LLM instead." },
      },
      request: timings({ route: "translator", status: "refused", error_code: "route_unavailable" }),
    }));
    chat.events = [["session", { session_id: SESSION, message_id: 3 }], ["done", {}]];
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Translation arrives in phase 5.");
    expect(screen.getByText("Translate", { selector: "b" })).toBeInTheDocument();
    await act(async () => { fireEvent.click(within(alert).getByRole("button", { name: "Ask the LLM instead" })); await Promise.resolve(); });
    expect(chat.posted[0]).toMatchObject({ mode: "llm", message: "the question" });
  });

  test("test_LLM_3_2_a_missing_image_is_asked_for", async () => {
    const click = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    open(turn({
      details: { route: { ...ROUTE, route: "captioner" }, error: { code: "image_required", detail: "There is no image to describe.", suggested_action: null } },
      request: timings({ route: "captioner", status: "refused" }),
    }));
    const alert = await screen.findByRole("alert");
    fireEvent.click(within(alert).getByRole("button", { name: "Attach image" }));
    expect(click).toHaveBeenCalled();
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("the question");
    click.mockRestore();
  });

  test("test_LLM_3_2_a_broken_router_and_a_part_answer_say_so", async () => {
    open(turn({
      text: "Imagine you learn",
      details: {
        route: { ...ROUTE, route: "llm", by: "unavailable", score: null, runner_up: null, runner_up_score: null },
        error: { code: "llm_unavailable", detail: "The answer stopped.", suggested_action: null },
      },
      request: timings({ routed_by: "unavailable", status: "failed" }),
    }));
    expect(await screen.findByText(/The router is unavailable, so the LLM answered/)).toBeInTheDocument();
    expect(screen.getByText(/Imagine you learn/)).toBeInTheDocument();
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("llm_unavailable · The answer stopped.");
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  test("test_LLM_3_1_an_attached_image_is_sent_and_shown_with_the_question", async () => {
    stubImage(1600, 1200);
    const chat = open(null);
    chat.hold = true;
    chat.events = [
      ["session", { session_id: SESSION, message_id: 1 }],
      ["route", { route: "captioner", by: "rule", score: null, runner_up: null, runner_up_score: null, choose_ms: 1 }],
    ];
    const input = await screen.findByLabelText("Image file");
    const file = new File([new Uint8Array([1, 2, 3])], "IMG_2041.jpg", { type: "image/jpeg" });
    fireEvent.change(input, { target: { files: [file] } });
    expect(await screen.findByText("IMG_2041.jpg")).toBeInTheDocument();
    expect(screen.getByText(/1600 × 1200 · 1 KB/)).toBeInTheDocument();
    await say("What is in this picture?");
    expect(chat.posted[0]).toMatchObject({ mode: "auto", image_b64: "AQID" });
    expect(await screen.findByRole("img", { name: "The attached image, 1600 by 1200" })).toBeInTheDocument();
    expect(screen.getByText("an image is attached")).toBeInTheDocument();
    expect(screen.getByText(/Describing the image/)).toBeInTheDocument();
    expect(screen.queryByText("IMG_2041.jpg")).not.toBeInTheDocument();
  });

  test("test_LLM_3_1_a_stored_question_shows_its_thumbnail_and_the_caption_its_limit", async () => {
    open(turn({
      text: "A red bus.",
      question: { image: { width: 640, height: 480, thumbnail: "AQID" } },
      details: { route: { ...ROUTE, route: "captioner", by: "rule" } },
      request: timings({ route: "captioner", model: "florence-2-base", routed_by: "rule", tokens_per_s: null }),
    }));
    expect(await screen.findByRole("img", { name: "The attached image, 640 by 480" })).toHaveAttribute("src", "data:image/jpeg;base64,AQID");
    expect(screen.getByText(/does not answer questions about one/)).toBeInTheDocument();
    expect(screen.getByText("Auto · Captioner").parentElement).not.toHaveTextContent("first token");
  });

  test.each([
    ["scan.tiff", "image/tiff", 10, 10, 1],
    ["huge.png", "image/png", 5000, 4000, 1],
    ["heavy.png", "image/png", 10, 10, 8 * 2 ** 20 + 1],
  ])("test_LLM_3_1_an_unusable_image_is_refused_before_sending: %s", async (name, type, width, height, bytes) => {
    stubImage(width, height);
    const chat = open(null);
    const file = new File([new Uint8Array(1)], name, { type });
    Object.defineProperty(file, "size", { value: bytes });
    fireEvent.change(await screen.findByLabelText("Image file"), { target: { files: [file] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(`${name} cannot be attached: use JPEG, PNG or WebP, at most 8 MB and 16 megapixels.`);
    expect(chat.posted).toHaveLength(0);
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  test("test_LLM_3_1_an_image_can_be_pasted_and_removed", async () => {
    stubImage(10, 10);
    open(null);
    const file = new File([new Uint8Array(1)], "pasted.png", { type: "image/png" });
    fireEvent.paste(await screen.findByRole("textbox", { name: "Message" }), { clipboardData: { files: [file] } });
    await screen.findByText("pasted.png");
    fireEvent.click(screen.getByRole("button", { name: "Remove the image" }));
    expect(screen.queryByText("pasted.png")).not.toBeInTheDocument();
  });
});

const BEST = {
  name: "best_model", columns: ["model", "model_version", "lineage", "dataset_version", "test_macro_f1", "trained"], arguments: { dataset: "cifar10", version: "v3", metric: "f1" }, note: "Ranked by test_macro_f1, highest first.", found: 2, ms: 8.1,
  rows: [
    // As a stored row: JSONB keeps no key order.
    { model: "small_cnn", lineage: "ml_1111111111aa", trained: "2026-11-24", test_macro_f1: 0.8391, model_version: "mv_a4a0fb846812", dataset_version: "ds_f8e67211dd94" },
    { model: "small_cnn", model_version: "mv_bd1dd9537073", lineage: "ml_1111111111aa", dataset_version: "ds_f8e67211dd94", test_macro_f1: 0.8376, trained: "2026-11-22" },
  ],
};
const ASSISTANT = { route: "assistant", by: "classifier", score: 0.8, runner_up: "rag", runner_up_score: 0.6, choose_ms: 18.9 };

describe("SCR-12, the suite assistant", () => {
  const answered = (text: string, unverified: string[], tools: unknown[] = [BEST]) =>
    turn({ text, details: { route: ASSISTANT, tools, unverified }, request: timings({ route: "assistant" }) });

  test("test_LLM_4_1_look_ups_are_folded_rows_that_open_a_table", async () => {
    open(answered("The best F1 is 0.8391.", []));
    const row = await screen.findByRole("button", { name: 'best_model, dataset "cifar10", version "v3", metric "f1", 2 rows' });
    expect(row).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("table")).toBeNull();
    fireEvent.click(row);
    const table = within(screen.getByRole("table", { name: "best_model, 2 rows" }));
    expect(table.getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["model", "model version", "dataset version", "test macro f1", "trained"]);
    expect(table.getByText("0.8391")).toBeInTheDocument();
    expect(screen.getByText("Ranked by test_macro_f1, highest first.")).toBeInTheDocument();
    expect(screen.getByText("look-up", { exact: false, selector: ".ch-foot span" })).toHaveTextContent("1 look-up");
  });

  test("test_LLM_4_1_ids_open_their_screens", async () => {
    open(answered("Job_0140 made `ds_f8e67211dd94`.", []));
    expect(await screen.findByRole("link", { name: "ds_f8e67211dd94" })).toHaveAttribute("href", "/versions/ds_f8e67211dd94");
    expect(screen.getByRole("link", { name: "Job_0140" })).toHaveAttribute("href", "/jobs/job_0140");
    expect(screen.queryByText(/`/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /best_model/ }));
    expect(screen.getByRole("link", { name: "mv_a4a0fb846812" })).toHaveAttribute("href", "/models/ml_1111111111aa?version=mv_a4a0fb846812");
  });

  test("test_LLM_4_1_what_is_in_no_look_up_is_marked_with_a_word", async () => {
    open(answered("It is 0.8391, about 2 above mv_000000000000, at 0.2 and 12.", ["2", "mv_000000000000"]));
    const marks = (await screen.findAllByTitle(/Not in any look-up/)).map((m) => m.textContent);
    expect(marks).toEqual(["2 · unverified", "mv_000000000000 · unverified"]);
    expect(screen.getByText(/0\.8391, about/)).toBeInTheDocument();
  });

  test("test_LLM_4_1_a_percentage_and_a_signed_number_are_marked_whole", async () => {
    open(answered("Up 12.5% from -3.", ["12.5%", "-3"]));
    expect((await screen.findAllByTitle(/Not in any look-up/)).map((m) => m.textContent)).toEqual(["12.5% · unverified", "-3 · unverified"]);
  });

  test("test_LLM_4_1_an_unclear_dataset_shows_its_candidates", async () => {
    open(answered("Which dataset?", [], [{ ...BEST, columns: ["dataset"], arguments: { version: "v3" }, rows: [{ dataset: "cifar10" }, { dataset: "coco1k" }], note: "Not looked up: no dataset was named.", found: 2 }]));
    expect(await screen.findByText("not looked up · 2 candidates")).toBeInTheDocument();
  });

  test("test_LLM_4_1_an_answer_stored_without_its_columns_still_opens", async () => {
    open(answered("0.8391.", [], [{ ...BEST, columns: undefined }]));
    fireEvent.click(await screen.findByRole("button", { name: /best_model/ }));
    expect(within(screen.getByRole("table")).getAllByRole("columnheader")).toHaveLength(5);
  });

  test("test_LLM_4_1_a_look_up_that_found_nothing_says_why", async () => {
    open(answered("There is none.", [], [{ ...BEST, rows: [], found: 0, note: "There is no job 'job_9'." }]));
    fireEvent.click(await screen.findByRole("button", { name: /best_model, .* 0 rows/ }));
    expect(screen.getByText("There is no job 'job_9'.")).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
  });

  test("test_LLM_4_1_live_the_look_ups_come_before_the_answer", async () => {
    const chat = open(null);
    chat.hold = true;
    chat.events = [["session", { session_id: SESSION, message_id: 1 }], ["route", ASSISTANT], ["meta", { route: "assistant", device: "gpu" }], ["tool", BEST]];
    await say("best f1 on cifar10 v3?");
    expect(await screen.findByText("Looking it up…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /best_model/ })).toBeInTheDocument();
    expect(screen.getByText("Assistant")).toBeInTheDocument();
  });

  test("test_LLM_4_1_live_the_check_arrives_with_the_answer", async () => {
    const chat = open(null);
    chat.hold = true;
    chat.events = [
      ["session", { session_id: SESSION, message_id: 1 }], ["route", ASSISTANT], ["tool", BEST], ["token", { text: "It is 0.9." }],
      ["checked", { unverified: ["0.9"], look_ups: 1 }],
    ];
    await say("best f1 on cifar10 v3?");
    expect(await screen.findByText(/0\.9 · unverified/)).toBeInTheDocument();
    expect(screen.queryByText("Looking it up…")).toBeNull();
  });
});
