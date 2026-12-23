// SCR-12's Translate and Caption modes, and Auto translating (TRANS-1.1, UI-1.1; SCREENS.md v9
// §3f; mockup SCR-12translate_v1): the modes, detection and the row under the box, the request,
// Fast's answer with linked sentences, Better's progress, Hindi↔Kannada with Fast, the counter,
// asking back, and Caption's attach area and answer.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { MessageOut, RequestTimings, SessionOut } from "../../api/chat";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { ChatScreen } from "./ChatScreen";
import { detect } from "./translate";

const SESSION = "cs_7d2a90b14c3e";
const NOW = new Date().toISOString();
const sources = { indexes: [], images: [], llms: [] };

function timings(extra: Partial<RequestTimings> = {}): RequestTimings {
  return {
    route: "translator", model: "opus-mt-en-hi", revision: "43211ff5aa1c0b2d", device: "gpu", index_version_id: null, cold_start: false,
    load_ms: null, ttft_ms: null, total_ms: 412, prompt_tokens: null, output_tokens: null, tokens_per_s: null, status: "ok",
    error_code: null, routed_by: null, fallback_from: null, fallback_reason: null, ...extra,
  };
}

const translation = {
  pairs: [
    { source: "A black box in your car?", text: "अपनी कार में एक ब्लैक बॉक्स?" },
    { source: "Several states are not waiting.", text: "कई राज्य इंतजार नहीं कर रहे हैं।" },
  ],
  engine: "fast", source: "en", target: "hi", detected: true, model: "opus-mt-en-hi", revision: "43211ff5aa1c0b2d",
  display: "MarianMT en→hi", licence: "CC-BY-4.0", adapter_version_id: null, sentences: 2, stopped: false, how: null,
};

function stored(question: string, answer: string, details: Record<string, unknown>, mode = "translate", request = timings()): SessionOut {
  const base = { mode, citations: null, created_at: NOW };
  const messages: MessageOut[] = [
    { ...base, id: 1, role: "user", content: question, details: null, request: null },
    { ...base, id: 2, role: "assistant", content: answer, details, request },
  ];
  return { id: SESSION, title: question, created_at: NOW, updated_at: NOW, messages };
}

interface Chat {
  events: [string, unknown][];
  hold: boolean;
  posted: Record<string, unknown>[];
}

function open(session: SessionOut | null, extra: Record<string, unknown> = {}, at?: string): Chat {
  const chat: Chat = { events: [], hold: false, posted: [] };
  stubApi({
    "/api/v1/chat/sources": sources,
    "/api/v1/chat/sessions": { items: session ? [{ id: SESSION, title: session.title, mode: "translate", created_at: NOW, updated_at: NOW }] : [] },
    ...(session ? { [`/api/v1/chat/sessions/${SESSION}`]: session } : {}),
    "/api/v1/jobs": { items: [], next_cursor: null, counts: {} },
    "/api/v1/models": { items: [], next_cursor: null },
    "/api/v1/generations": { items: [] },
    ...extra,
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
      <MemoryRouter initialEntries={[at ?? (session ? `/chat/${SESSION}` : "/chat")]}>
        <Routes>
          <Route path="/chat/:sessionId?" element={<ChatScreen />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return chat;
}

async function type(text: string) {
  const box = await screen.findByRole("textbox", { name: "Message" });
  fireEvent.change(box, { target: { value: text } });
  return box;
}

async function send(text: string) {
  const box = await type(text);
  await act(async () => {
    fireEvent.keyDown(box, { key: "Enter" });
    await Promise.resolve();
  });
}

beforeEach(() => {
  FakeSource.install();
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SCR-12 Translate and Caption", () => {
  test("test_UI_1_1_translate_and_caption_are_modes_six_and_seven", async () => {
    open(null);
    const modes = await screen.findByRole("group", { name: "Mode" });
    fireEvent.keyDown(window, { key: "6", altKey: true });
    expect(within(modes).getByRole("button", { name: "Translate" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("group", { name: "Engine" })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "7", altKey: true });
    expect(within(modes).getByRole("button", { name: "Caption" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/an image \(JPEG, PNG or WebP, up to 8 MB\)/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Send/ })).toBeDisabled();
  });

  test("test_TRANS_1_1_the_script_is_detected_as_the_api_does", () => {
    expect(detect("नमस्ते, आप कैसे हैं?")?.language).toBe("hi");
    expect(detect("ನಮಸ್ಕಾರ")?.language).toBe("kn");
    expect(detect("Good morning")?.language).toBe("en");
    expect(detect("12:05 — 3/4")).toBeNull();
  });

  test("test_TRANS_1_1_translate_sends_the_direction_and_the_engine", async () => {
    const chat = open(null);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("नमस्ते, आप कैसे हैं?");
    expect(screen.getByRole("button", { name: /^From/ })).toHaveTextContent("Hindi(detected)");
    expect(screen.getByRole("button", { name: /^To/ })).toHaveTextContent("English");
    chat.events = [["session", { session_id: SESSION, message_id: 1 }]];
    await send("नमस्ते, आप कैसे हैं?");
    expect(chat.posted[0]).toMatchObject({ mode: "translate", message: "नमस्ते, आप कैसे हैं?", translate: { target: "en", source: null, engine: "fast" } });
  });

  test("test_TRANS_1_1_hindi_to_kannada_with_fast_offers_better_and_sends_it", async () => {
    const chat = open(null);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("नमस्ते");
    fireEvent.click(screen.getByRole("button", { name: /^To/ }));
    fireEvent.click(await screen.findByRole("option", { name: /Kannada/ }));
    expect(screen.getByText("Fast translates to and from English only.")).toBeInTheDocument();
    chat.events = [["session", { session_id: SESSION, message_id: 1 }]];
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Use Better (NLLB)" }));
      await Promise.resolve();
    });
    expect(chat.posted[0]).toMatchObject({ translate: { target: "kn", engine: "better" } });
    expect(within(screen.getByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ })).toHaveAttribute("aria-pressed", "true");
  });

  test("test_TRANS_1_1_over_2000_characters_cannot_be_sent", async () => {
    open(null);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("word ".repeat(450));
    expect(screen.getByText(/shorten it to send/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Send/ })).toBeDisabled();
  });

  test("test_TRANS_1_1_fast_answer_links_its_sentences_and_names_the_model", async () => {
    open(stored("A black box in your car? Several states are not waiting.", "अपनी कार में एक ब्लैक बॉक्स? कई राज्य इंतजार नहीं कर रहे हैं।", { translation }));
    const translated = await screen.findByLabelText(/Translated sentence 2/);
    const source = screen.getByLabelText(/Source sentence 2/);
    fireEvent.mouseEnter(translated);
    expect(translated).toHaveClass("is-linked");
    expect(screen.getByLabelText(/Source sentence 2/)).toHaveClass("is-linked");
    expect(source.closest(".ch-q")).not.toHaveClass("tr-hi");
    expect(translated.closest("p")).toHaveClass("tr-hi");
    expect(screen.getByText("English → Hindi")).toBeInTheDocument();
    expect(screen.getByText("MarianMT opus-mt-en-hi · 43211ff")).toBeInTheDocument();
    expect(screen.getByText("found from the script")).toBeInTheDocument();
    expect(screen.getByText("2 sentences")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try Better" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Swap" })).toBeInTheDocument();
  });

  test("test_TRANS_1_1_better_shows_loading_then_its_sentences_and_licence", async () => {
    const chat = open(null);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    fireEvent.click(within(screen.getByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    chat.hold = true;
    chat.events = [
      ["session", { session_id: SESSION, message_id: 1 }],
      ["meta", { route: "translator", engine: "better", model: "nllb-200-distilled-600m", revision: "a3e77be725cf", device: "gpu", cold_start: true, source: "hi", target: "kn", detected: true, job_id: "job_0301" }],
      ["progress", { step: 0, total: 2, activity: "Loading NLLB-200 distilled 600M (fp16)…" }],
    ];
    await send("नमस्ते। आप कैसे हैं?");
    expect(await screen.findByText("Loading NLLB-200 (fp16)…")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "job_0301" })).toBeInTheDocument();
    expect(screen.getByText("CC BY-NC 4.0")).toBeInTheDocument();
  });

  test("test_UI_1_1_auto_asking_back_offers_three_targets", async () => {
    const asked = { question: "What should I translate, and into which language?", text: null, target: null };
    const chat = open(stored("Can you translate something?", asked.question, { asked, route: { route: "translator", by: "classifier", score: 0.7, runner_up: "rag", runner_up_score: 0.4, choose_ms: 230 } }, "auto"));
    expect(await screen.findByText("What should I translate, and into which language?", { selector: ".lead" })).toBeInTheDocument();
    chat.events = [["session", { session_id: SESSION, message_id: 3 }]];
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "into Kannada" }));
      await Promise.resolve();
    });
    expect(chat.posted[0]).toMatchObject({ mode: "translate", message: "Can you translate something?", translate: { target: "kn", engine: "fast" } });
  });

  test("test_UI_1_1_a_stored_caption_shows_the_caption_and_its_actions", async () => {
    const request = timings({ route: "captioner", model: "florence-2-base", revision: "00921dfa1b2c", total_ms: 1100 });
    open(stored("kitchen.jpg", "A kitchen with a white refrigerator.", {}, "caption", request));
    expect(await screen.findByText("A kitchen with a white refrigerator.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Ask about it in Auto" })).toBeInTheDocument();
    expect(screen.getByText("Caption", { selector: ".route" })).toBeInTheDocument();
  });
  test("test_TRANS_1_1_translate_a_sample_sends_the_pair_and_shows_its_reference", async () => {
    const pair = {
      version_id: "ds_4e8a1c09b2f7", dataset: "iitb50k", languages: { source: "en", target: "hi" },
      row_key: "test-00000-of-00001.parquet#000000043", row: 43, split: "test",
      source: "It was not something people wanted.", target: "यह ऐसी चीज नहीं है, जिसे लोग चाहते थे।",
    };
    const chat = open(null, { "/api/v1/versions/ds_4e8a1c09b2f7/pairs/sample": pair }, "/chat?sample=ds_4e8a1c09b2f7");
    expect(await screen.findByText(/its reference shows under the answer/)).toHaveTextContent("A pair from iitb50k · test · row 43");
    const box = screen.getByRole("textbox", { name: "Message" });
    expect(box).toHaveValue(pair.source);
    const reference = { version_id: pair.version_id, dataset: "iitb50k", row_key: pair.row_key, row: 43, split: "test", reference: pair.target };
    chat.events = [
      ["session", { session_id: SESSION, message_id: 1 }],
      ["sample", reference],
      ["meta", timings({ total_ms: null })],
      ["answer", { ...translation, pairs: [{ source: pair.source, text: "ऐसा कुछ नहीं था जो लोग चाहते थे ।" }], sentences: 1, text: "ऐसा कुछ नहीं था जो लोग चाहते थे ।" }],
      ["done", { total_ms: 412 }],
    ];
    await act(async () => {
      fireEvent.keyDown(box, { key: "Enter" });
      await Promise.resolve();
    });
    expect(chat.posted[0]?.translate).toEqual({ target: "hi", source: "en", engine: "fast", sample: { version_id: pair.version_id, row_key: pair.row_key } });
    const shown = await screen.findByText(pair.target);
    expect(shown.closest("p")).toHaveClass("tr-ref");
    expect(shown.closest("p")).toHaveAttribute("lang", "hi");
    expect(screen.getByRole("link", { name: "iitb50k · test · row 43" })).toHaveAttribute("href", `/versions/${pair.version_id}?row=${encodeURIComponent(pair.row_key)}`);
  });

  test("test_TRANS_1_1_an_edited_sample_is_sent_without_its_reference", async () => {
    const pair = {
      version_id: "ds_4e8a1c09b2f7", dataset: "iitb50k", languages: { source: "en", target: "hi" },
      row_key: "test-00000-of-00001.parquet#000000043", row: 43, split: "test", source: "A box.", target: "एक डिब्बा।",
    };
    const chat = open(null, { "/api/v1/versions/ds_4e8a1c09b2f7/pairs/sample": pair }, "/chat?sample=ds_4e8a1c09b2f7");
    await screen.findByText(/its reference shows under the answer/);
    await send("A different box.");
    expect(chat.posted[0]?.translate).not.toHaveProperty("sample");
  });

  const TABLE = {
    languages: [
      { code: "ar", name: "Modern Standard Arabic", nllb: "arb_Arab", script: "Arab", rtl: true, measured: false },
      { code: "en", name: "English", nllb: "eng_Latn", script: "Latn", rtl: false, measured: true },
      { code: "fr", name: "French", nllb: "fra_Latn", script: "Latn", rtl: false, measured: false },
      { code: "hi", name: "Hindi", nllb: "hin_Deva", script: "Deva", rtl: false, measured: true },
      { code: "kn", name: "Kannada", nllb: "kan_Knda", script: "Knda", rtl: false, measured: true },
      { code: "ml", name: "Malayalam", nllb: "mal_Mlym", script: "Mlym", rtl: false, measured: false },
      { code: "mr", name: "Marathi", nllb: "mar_Deva", script: "Deva", rtl: false, measured: false },
      { code: "ta", name: "Tamil", nllb: "tam_Taml", script: "Taml", rtl: false, measured: false },
      { code: "te", name: "Telugu", nllb: "tel_Telu", script: "Telu", rtl: false, measured: false },
    ],
    fast: [
      { source: "en", target: "hi", model: "opus-mt-en-hi", score: "measured here · IITB test BLEU 10.8" },
      { source: "en", target: "ml", model: "opus-mt-en-dra", score: "Tatoeba BLEU 13.1" },
    ],
    script_defaults: { Latn: "en", Deva: "hi", Arab: "ar" },
    script_names: { Latn: "Latin", Deva: "Devanagari", Arab: "Arabic" },
  };
  const withTable = { "/api/v1/translate/languages": TABLE };

  test("test_TRANS_1_1_better_searches_every_language_and_sends_it", async () => {
    const chat = open(null, withTable);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("Where is the station?");
    fireEvent.click(within(screen.getByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    fireEvent.click(screen.getByRole("button", { name: /^To/ }));
    const search = await screen.findByRole("combobox", { name: "Search To languages" });
    expect(search).toHaveFocus();
    expect(screen.getByRole("group", { name: "Measured here" })).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "mar" } });
    const hit = await screen.findByRole("option", { name: /Marathi/ });
    expect(hit.querySelector("mark")).toHaveTextContent("Mar");
    expect(screen.queryByRole("option", { name: /Hindi/ })).not.toBeInTheDocument();
    fireEvent.keyDown(search, { key: "Enter" });
    expect(screen.getByRole("button", { name: /^To/ })).toHaveTextContent("Marathi");
    chat.events = [["session", { session_id: SESSION, message_id: 1 }]];
    await send("Where is the station?");
    expect(chat.posted[0]).toMatchObject({ translate: { target: "mr", engine: "better" } });
  });

  test("test_TRANS_1_1_an_empty_search_says_so", async () => {
    open(null, withTable);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    fireEvent.click(within(await screen.findByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    fireEvent.click(screen.getByRole("button", { name: /^To/ }));
    fireEvent.change(await screen.findByRole("combobox", { name: "Search To languages" }), { target: { value: "klingon" } });
    expect(screen.getByText(/No language matches “klingon”/)).toBeInTheDocument();
  });

  test("test_TRANS_1_1_a_language_fast_lacks_says_which", async () => {
    open(null, withTable);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("Where is the station?");
    fireEvent.click(within(screen.getByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    fireEvent.click(screen.getByRole("button", { name: /^To/ }));
    fireEvent.change(await screen.findByRole("combobox", { name: "Search To languages" }), { target: { value: "marathi" } });
    fireEvent.click(await screen.findByRole("option", { name: /Marathi/ }));
    // Back to Fast: Marathi is kept, and the line says why Fast cannot.
    fireEvent.click(within(screen.getByRole("group", { name: "Engine" })).getByRole("button", { name: "Fast" }));
    expect(screen.getByRole("button", { name: /^To/ })).toHaveTextContent("Marathi");
    expect(screen.getByText("Fast does not translate Marathi.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Use Better (NLLB)" })).toBeInTheDocument();
  });

  test("test_TRANS_1_1_fast_lists_its_six_with_their_scores", async () => {
    open(null, withTable);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("Good morning.");
    fireEvent.click(screen.getByRole("button", { name: /^To/ }));
    const list = await screen.findByRole("listbox", { name: "To" });
    expect(within(list).getAllByRole("option").map((o) => o.querySelector(".nm")?.textContent)).toEqual(["Hindi", "Kannada", "Malayalam", "Tamil", "Telugu"]);
    await waitFor(() => { expect(within(list).getByRole("option", { name: /Malayalam/ })).toHaveAttribute("title", "opus-mt-en-dra · Tatoeba BLEU 13.1 into Malayalam"); });
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  });

  test("test_TRANS_1_1_a_shared_script_is_marked_a_guess", async () => {
    open(null, withTable);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    fireEvent.click(within(await screen.findByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    await type("Bonjour, où est la gare ?");
    await waitFor(() => { expect(screen.getByRole("button", { name: /^From/ })).toHaveTextContent("English(detected from Latin script)"); });
    expect(screen.getByText(/Many languages use the Latin script/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^From/ }));
    fireEvent.change(await screen.findByRole("combobox", { name: "Search From languages" }), { target: { value: "fre" } });
    fireEvent.click(screen.getByRole("option", { name: /French/ }));
    expect(screen.queryByText(/Many languages use the Latin script/)).not.toBeInTheDocument();
  });

  test("test_TRANS_1_1_offered_languages_say_not_measured_and_arabic_reads_right_to_left", async () => {
    const arabic = { ...translation, pairs: [{ source: "Thank you.", text: "شكرا." }], engine: "better", target: "ar", model: "nllb-200-distilled-600m", display: "NLLB-200 distilled 600M", licence: "CC-BY-NC-4.0", sentences: 1 };
    open(stored("Thank you.", "شكرا.", { translation: arabic }, "translate", timings({ model: "nllb-200-distilled-600m" })), withTable);
    const answer = await screen.findByText("شكرا.");
    expect(answer.closest("p")).toHaveAttribute("dir", "rtl");
    expect(screen.getByText("not measured here")).toBeInTheDocument();
  });

  test("test_TRANS_1_1_the_list_failing_leaves_fasts_languages", async () => {
    open(null);
    fireEvent.keyDown(window, { key: "6", altKey: true });
    fireEvent.click(within(await screen.findByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    fireEvent.click(screen.getByRole("button", { name: /^To/ }));
    expect(await screen.findByText("Languages could not be loaded.")).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Tamil/ })).toBeInTheDocument();
  });

  test("test_TRANS_1_2_fast_offers_the_directions_adapters_and_sends_one", async () => {
    const adapters = { items: [{ version_id: "mv_7c21a0e94b33", name: "MarianMT en→hi · LoRA · iitb50k", val_loss: 2.91, trained_at: NOW, weights_bytes: 4_722_688 }] };
    const chat = open(null, { "/api/v1/translate/adapters": adapters });
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("Good morning.");
    const menu = await screen.findByRole("button", { name: /^Adapter/ });
    expect(menu).toHaveTextContent("none");
    fireEvent.click(menu);
    fireEvent.click(await screen.findByRole("option", { name: /iitb50k/ }));
    expect(screen.getByRole("button", { name: /^Adapter/ })).toHaveTextContent("MarianMT en→hi · LoRA · iitb50k");
    chat.events = [["session", { session_id: SESSION, message_id: 1 }]];
    await send("Good morning.");
    expect(chat.posted[0]?.translate).toMatchObject({ target: "hi", engine: "fast", adapter_version_id: "mv_7c21a0e94b33" });
  });

  test("test_TRANS_1_2_better_has_no_adapter_menu", async () => {
    open(null, { "/api/v1/translate/adapters": { items: [{ version_id: "mv_7c21a0e94b33", name: "LoRA", val_loss: null, trained_at: null, weights_bytes: null }] } });
    fireEvent.keyDown(window, { key: "6", altKey: true });
    await type("Good morning.");
    await screen.findByRole("button", { name: /^Adapter/ });
    fireEvent.click(within(screen.getByRole("group", { name: "Engine" })).getByRole("button", { name: /Better/ }));
    expect(screen.queryByRole("button", { name: /^Adapter/ })).not.toBeInTheDocument();
  });

  test("test_TRANS_1_2_a_stored_answer_names_its_adapter", async () => {
    const tuned = { ...translation, adapter_version_id: "mv_7c21a0e94b33", adapter_name: "MarianMT en→hi · LoRA · iitb50k" };
    open(stored("A black box in your car? Several states are not waiting.", "अपनी कार में एक ब्लैक बॉक्स? कई राज्य इंतजार नहीं कर रहे हैं।", { translation: tuned }));
    expect(await screen.findByText(/MarianMT opus-mt-en-hi · 43211ff \+ MarianMT en→hi · LoRA · iitb50k/)).toBeInTheDocument();
  });
});
