// SCR-12's Generate mode (IMG-1.1; SCREENS.md v8 §3e; mockup SCR-12generate_v1): the mode and its
// controls, the request it sends, progress then the images, their actions, the viewer, Auto's
// hand-off and both offers, the busy note, and what deleting a chat with images says.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { MessageOut, RequestTimings, SessionOut } from "../../api/chat";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { ChatScreen } from "./ChatScreen";

const SESSION = "cs_4854c69731c4";
const GEN = "gen_2e3967165873";
const NOW = new Date().toISOString();
const sources = {
  indexes: [],
  images: [{ version_id: "ds_ade1d41f91f5", dataset: "coco10k", stage: "split", images: 9830, created_at: NOW }],
  llms: [{ name: "qwen3-1.7b-q4km", display: "Qwen3-1.7B (Q4_K_M)", revision: "d7f544eead69", bytes: 1, default: true }],
};
const lora = {
  id: "ml_0a1b2c3d4e5f", name: "SD 1.5 · LoRA · coco10k", task: "image_generation", model: { name: "lora", base: "sd-1.5" },
  dataset: "coco10k", input_shape: null, classes: null, parameters: 1594368, counts: { base: 1, partial: 0, trained: 2 },
  latest_version_id: "mv_7c2e91a04b3d", latest_state: "trained", main_metric: null, weights_bytes: 6_400_000, checkpoint_bytes: 0,
  created_at: NOW, updated_at: NOW,
};
const image = (n: number, seed: number) => ({ n, seed, url: `/api/v1/generations/${GEN}/images/${String(n)}` });
const generated = {
  generation_id: GEN, images: [image(0, 42), image(1, 43)], steps: 25, guidance: 7.5, scheduler: "dpm_solver_pp",
  negative_prompt: "blurry", adapter: null, seconds: 9.4, peak_vram_reserved_mb: 3236,
};

function timings(extra: Partial<RequestTimings> = {}): RequestTimings {
  return {
    route: "image_gen", model: "sd-1.5", revision: "451f4fe16113bff5", device: "gpu", index_version_id: null, cold_start: true,
    load_ms: 4540, ttft_ms: null, total_ms: 13_400, prompt_tokens: null, output_tokens: null, tokens_per_s: null, status: "ok",
    error_code: null, routed_by: null, fallback_from: null, fallback_reason: null, ...extra,
  };
}

function stored(details: Record<string, unknown>, mode = "generate", request = timings()): SessionOut {
  const base = { mode, citations: null, created_at: NOW };
  const messages: MessageOut[] = [
    { ...base, id: 1, role: "user", content: "a cosy cabin at dusk", details: null, request: null },
    { ...base, id: 2, role: "assistant", content: "", details, request },
  ];
  return { id: SESSION, title: "a cosy cabin at dusk", created_at: NOW, updated_at: NOW, messages };
}

interface Chat {
  events: [string, unknown][];
  /** Keep the stream open after its events, as while an answer is made. */
  hold: boolean;
  posted: Record<string, unknown>[];
}

function open(session: SessionOut | null, extra: Record<string, unknown> = {}): Chat {
  const chat: Chat = { events: [], hold: false, posted: [] };
  stubApi({
    "/api/v1/chat/sources": sources,
    "/api/v1/chat/sessions": { items: session ? [{ id: SESSION, title: session.title, mode: "generate", created_at: NOW, updated_at: NOW }] : [] },
    ...(session ? { [`/api/v1/chat/sessions/${SESSION}`]: session } : {}),
    "/api/v1/jobs": { items: [], next_cursor: null, counts: {} },
    "/api/v1/models": { items: [lora], next_cursor: null },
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
      <MemoryRouter initialEntries={[session ? `/chat/${SESSION}` : "/chat"]}>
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

beforeEach(() => {
  FakeSource.install();
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SCR-12 Generate", () => {
  test("test_IMG_1_1_generate_is_the_fifth_mode_with_its_controls", async () => {
    open(null);
    const modes = await screen.findByRole("group", { name: "Mode" });
    expect(within(modes).getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual(["Auto", "LLM", "RAG", "Search images", "Generate", "Translate", "Caption"]);
    fireEvent.keyDown(window, { key: "5", altKey: true });
    expect(within(modes).getByRole("button", { name: "Generate" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("group", { name: "Images" })).toBeInTheDocument();
    expect(screen.getByText("512 × 512")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Model" })).not.toBeInTheDocument();
    expect(screen.getByPlaceholderText("Describe the picture…")).toBeInTheDocument();
  });

  test("test_IMG_1_1_settings_and_the_count_are_sent", async () => {
    const chat = open(null);
    fireEvent.click(await screen.findByRole("button", { name: "Generate" }));
    fireEvent.click(within(screen.getByRole("group", { name: "Images" })).getByRole("button", { name: "2" }));
    fireEvent.click(screen.getByRole("button", { name: /Settings…/ }));
    const pop = screen.getByRole("dialog", { name: "Generate settings" });
    fireEvent.change(within(pop).getByRole("textbox", { name: /Negative prompt/ }), { target: { value: "blurry" } });
    fireEvent.change(within(pop).getByRole("textbox", { name: /Seed/ }), { target: { value: "42" } });
    await waitFor(() => { expect(within(pop).getByRole("option", { name: /coco10k · mv_7c2e91a04b3d/ })).toBeInTheDocument(); });
    fireEvent.change(within(pop).getByRole("combobox", { name: /LoRA/ }), { target: { value: "mv_7c2e91a04b3d" } });
    expect(screen.getByLabelText("changed")).toBeInTheDocument();
    await say("a cosy cabin at dusk");
    expect(chat.posted[0]).toMatchObject({
      mode: "generate",
      message: "a cosy cabin at dusk",
      generate: { images: 2, steps: 25, guidance: 7.5, seed: 42, negative_prompt: "blurry", adapter_version_id: "mv_7c2e91a04b3d" },
    });
  });

  test("test_IMG_1_1_progress_then_the_images_with_their_seeds", async () => {
    const chat = open(null);
    chat.events = [
      ["session", { session_id: SESSION, message_id: 1 }],
      ["meta", { route: "image_gen", model: "sd-1.5", revision: "451f4fe16113", device: "gpu", cold_start: true, images: 2 }],
      ["progress", { step: 18, total: 25, images: 2, activity: "2 images · step 18 of 25" }],
    ];
    chat.hold = true;
    fireEvent.click(await screen.findByRole("button", { name: "Generate" }));
    await say("a cosy cabin at dusk");
    expect(await screen.findByRole("progressbar", { name: "Denoising steps" })).toHaveAttribute("aria-valuenow", "18");
    expect(screen.getByText("2 images")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
  });

  test("test_IMG_1_1_its_own_generation_is_not_another_job_in_the_way", async () => {
    const running = { id: "job_0223", kind: "generate", state: "running", stages: [{ idx: 0, name: "generate", queue: "gpu", status: "running" }] };
    const chat = open(null, { "/api/v1/jobs": { items: [running], next_cursor: null, counts: {} } });
    chat.events = [
      ["session", { session_id: SESSION, message_id: 1 }],
      ["meta", { route: "image_gen", model: "sd-1.5", job_id: "job_0223", images: 1 }],
    ];
    chat.hold = true;
    fireEvent.click(await screen.findByRole("button", { name: "Generate" }));
    await say("a red bus");
    expect(await screen.findByText(/Loading SD 1\.5/)).toBeInTheDocument();
    expect(screen.queryByText(/The GPU is in use by/)).not.toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
  });

  test("test_IMG_1_1_a_stored_answer_shows_its_images_actions_and_footer", async () => {
    const chat = open(stored({ generation: generated }));
    const first = await screen.findByRole("img", { name: /Image 1 of 2, seed 42/ });
    expect(first).toHaveAttribute("src", `/api/v1/generations/${GEN}/images/0`);
    expect(screen.getByRole("link", { name: "Download image 2 (PNG)" })).toHaveAttribute("download", "seed-43.png");
    const footer = screen.getByText("Generate", { selector: ".route" }).parentElement as HTMLElement;
    expect(footer).toHaveTextContent("SD 1.5 · 451f4fe");
    expect(footer).toHaveTextContent("DPM-Solver++ · 25 steps · guidance 7.5");
    expect(footer).toHaveTextContent("cold start 4.5 s");
    expect(footer).toHaveTextContent("VRAM peak 3.2 GB");
    // Use seed puts it in Settings…; Again resends with the answer's settings and a new seed.
    fireEvent.click(screen.getAllByRole("button", { name: "Use seed" })[1] as HTMLElement);
    fireEvent.click(screen.getByRole("button", { name: /Settings…/ }));
    expect(within(screen.getByRole("dialog", { name: "Generate settings" })).getByRole("textbox", { name: /Seed/ })).toHaveValue("43");
    await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Again" })[0] as HTMLElement); await Promise.resolve(); });
    expect(chat.posted[0]).toMatchObject({ mode: "generate", message: "a cosy cabin at dusk", generate: { images: 2, steps: 25, negative_prompt: "blurry" } });
    expect((chat.posted[0]?.generate as Record<string, unknown>).seed).toBeUndefined();
  });

  test("test_IMG_1_1_the_viewer_opens_an_image_at_full_size", async () => {
    open(stored({ generation: generated }));
    fireEvent.click(await screen.findByRole("button", { name: /Open Image 2 of 2/ }));
    const viewer = await screen.findByRole("dialog", { name: "Image 2 of 2" });
    expect(within(viewer).getByRole("img")).toHaveAttribute("src", `/api/v1/generations/${GEN}/images/1`);
    expect(within(viewer).getByText(/seed 43/)).toBeInTheDocument();
  });

  test("test_IMG_1_1_a_stopped_batch_keeps_no_image", async () => {
    open(stored({ stopped: true, progress: { step: 11, total: 25, images: 2, activity: null } }, "generate", timings({ status: "stopped" })));
    expect(await screen.findByText(/Stopped at step 11 of 25\. No image was kept/)).toBeInTheDocument();
  });

  test("test_IMG_1_1_auto_hands_off_and_offers_search_instead", async () => {
    const chat = open(stored(
      { route: { route: "image_gen", by: "classifier", score: 0.81, runner_up: "images", runner_up_score: 0.76, choose_ms: 266 }, handoff: { to: "generate", prompt: "a lighthouse" }, alternative: { mode: "images" }, generation: { ...generated, images: [image(0, 1556518228)] } },
      "auto",
    ));
    expect(await screen.findByText("Generate", { selector: "b" })).toBeInTheDocument();
    expect(screen.getByText("Auto · Generate")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /seed 1556518228/ })).toBeInTheDocument();
    expect(screen.getByText("Meant photos from your data?")).toBeInTheDocument();
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Search instead" })); await Promise.resolve(); });
    expect(chat.posted[0]).toMatchObject({ mode: "images", message: "a cosy cabin at dusk" });
  });

  test("test_IMG_1_1_search_offers_generate_instead", async () => {
    const chat = open(stored(
      { route: { route: "images", by: "classifier", score: 0.8, runner_up: "image_gen", runner_up_score: 0.78, choose_ms: 21 }, alternative: { mode: "generate" }, images: [], searched: 9830, version_id: "ds_ade1d41f91f5" },
      "auto",
      timings({ route: "images", model: null, revision: null }),
    ));
    await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Generate instead" })); await Promise.resolve(); });
    expect(chat.posted[0]).toMatchObject({ mode: "generate", generate: { images: 1 } });
  });

  test("test_IMG_1_1_gpu_busy_is_a_note_naming_the_job", async () => {
    open(stored(
      { error: { code: "gpu_busy", status: 409, title: "GPU busy", detail: "The GPU is in use by job_0231 (lora). Generating does not wait for it.", suggested_action: "Try again when it ends, or pause it.", request_id: null, errors: [] } },
      "generate",
      timings({ status: "refused", error_code: "gpu_busy", total_ms: 40 }),
    ));
    const note = await screen.findByRole("alert");
    expect(note).toHaveClass("au-fall");
    expect(note).toHaveTextContent("job_0231");
    expect(note).toHaveTextContent("Try again when it ends");
  });

  test("test_IMG_1_1_deleting_a_chat_says_how_many_images_go", async () => {
    const files = [{ n: 0, seed: 42, bytes: 1_048_576, sha256: "a", url: "u" }, { n: 1, seed: 43, bytes: 1_048_576, sha256: "b", url: "u" }];
    open(stored({ generation: generated }), { "/api/v1/generations": { items: [{ id: GEN, files }] } });
    fireEvent.click(await screen.findByRole("button", { name: "Delete “a cosy cabin at dusk”" }));
    const dialog = await screen.findByRole("alertdialog");
    await waitFor(() => { expect(dialog).toHaveTextContent("2 generated images (2.0 MB)"); });
  });
});
