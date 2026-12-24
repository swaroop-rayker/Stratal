// SCR-12's Generate mode (IMG-1.1; SCREENS.md v8 §3e; mockup SCR-12generate_v1, G2 approved
// 2026-12-04): the image count and *Settings…* in the composer, progress while a request's batch
// is made, the images with their seeds and actions, the viewer, and the Search/Generate offer.
import { useEffect, useRef, useState } from "react";

import type { AnswerDetails, ChatMode, Engine, GenerateSettings, GeneratedImage, SdLora } from "../../api/chat";
import { Modal } from "../../components/Modal";
import { Button, Icon, type IconName } from "../../components/ui";

export const MAX_IMAGES = 4;
export const SIZE = 512;
export const DEFAULTS = { steps: 25, guidance: 7.5 } as const;

/** What *Settings…* holds; the count of images sits beside it. */
export interface Settings {
  negative_prompt: string;
  seed: string;
  steps: number;
  guidance: number;
  adapter_version_id: string;
}

export const DEFAULT_SETTINGS: Settings = { negative_prompt: "", seed: "", steps: DEFAULTS.steps, guidance: DEFAULTS.guidance, adapter_version_id: "" };

export function changed(s: Settings): boolean {
  return (Object.keys(DEFAULT_SETTINGS) as (keyof Settings)[]).some((k) => s[k] !== DEFAULT_SETTINGS[k]);
}

/** The request's ``generate`` field. */
export function asRequest(s: Settings, images: number): GenerateSettings {
  const seed = s.seed.trim() === "" ? undefined : Number(s.seed);
  return {
    images,
    steps: s.steps,
    guidance: s.guidance,
    ...(s.negative_prompt.trim() ? { negative_prompt: s.negative_prompt.trim() } : {}),
    ...(seed !== undefined && Number.isInteger(seed) ? { seed } : {}),
    ...(s.adapter_version_id ? { adapter_version_id: s.adapter_version_id } : {}),
  };
}

// ---------------------------------------------------------------------------- the composer

export function GenerateControls({ count, onCount, settings, onSettings, loras }: {
  count: number;
  onCount: (n: number) => void;
  settings: Settings;
  onSettings: (s: Settings) => void;
  loras: SdLora[] | undefined;
}) {
  return (
    <div className="row gen-under">
      <span className="gen-settings">
        <span id="gen-count">Images</span>
        <span className="group-btns gen-count" role="group" aria-labelledby="gen-count">
          {Array.from({ length: MAX_IMAGES }, (_, i) => i + 1).map((n) => (
            <button key={n} type="button" className="btn" aria-pressed={count === n} onClick={() => { onCount(n); }}>
              {n}
            </button>
          ))}
        </span>
      </span>
      <SettingsPopover settings={settings} onChange={onSettings} loras={loras} />
      <span className="gen-size">
        {SIZE} × {SIZE}
      </span>
    </div>
  );
}

function SettingsPopover({ settings, onChange, loras }: {
  settings: Settings;
  onChange: (s: Settings) => void;
  loras: SdLora[] | undefined;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    root.current?.querySelector("textarea")?.focus();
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
  const set = (change: Partial<Settings>) => { onChange({ ...settings, ...change }); };
  const seedBad = settings.seed.trim() !== "" && !/^\d{1,10}$/.test(settings.seed.trim());
  return (
    <span className="au-sources" ref={root}>
      <Button ref={button} size="sm" aria-expanded={open} aria-haspopup="dialog" onClick={() => { setOpen((o) => !o); }}>
        <Icon name="sliders" />
        Settings…
        {changed(settings) ? <i className="gen-dot" aria-label="changed" /> : null}
      </Button>
      {open ? (
        <div className="au-pop gen-pop" role="dialog" aria-label="Generate settings">
          <label>
            Negative prompt
            <textarea
              className="input"
              rows={2}
              maxLength={1000}
              value={settings.negative_prompt}
              onChange={(e) => { set({ negative_prompt: e.target.value }); }}
            />
            <small>What to steer away from. Optional.</small>
          </label>
          <div className="pair">
            <label className={seedBad ? "bad" : undefined}>
              Seed
              <input className="input mono" inputMode="numeric" value={settings.seed} placeholder="drawn" onChange={(e) => { set({ seed: e.target.value }); }} aria-invalid={seedBad} />
              <small>{seedBad ? "A whole number, 0 or more" : "Empty: a new one each time"}</small>
            </label>
            <label>
              Steps
              <input className="input mono" type="number" min={10} max={50} value={settings.steps} onChange={(e) => { set({ steps: clamp(Number(e.target.value), 10, 50) }); }} />
              <small>10–50</small>
            </label>
          </div>
          <div className="pair">
            <label>
              Guidance
              <input className="input mono" type="number" min={1} max={15} step={0.5} value={settings.guidance} onChange={(e) => { set({ guidance: clamp(Number(e.target.value), 1, 15) }); }} />
              <small>1–15</small>
            </label>
            <label>
              LoRA
              <select value={settings.adapter_version_id} onChange={(e) => { set({ adapter_version_id: e.target.value }); }}>
                <option value="">None</option>
                {(loras ?? []).map((l) => (
                  <option key={l.version_id} value={l.version_id}>
                    {l.name} · {l.version_id}
                  </option>
                ))}
              </select>
              <small>{loras?.length ? "None, or a trained adapter" : "No LoRA of SD 1.5 trained yet"}</small>
            </label>
          </div>
          <div className="gen-pop-foot">
            <span className="fixed">
              {SIZE} × {SIZE} · DPM-Solver++
            </span>
            <span className="spacer" />
            <Button size="sm" variant="ghost" onClick={() => { onChange(DEFAULT_SETTINGS); }}>
              Reset
            </Button>
          </div>
        </div>
      ) : null}
    </span>
  );
}

function clamp(value: number, low: number, high: number): number {
  if (!Number.isFinite(value)) return low;
  return Math.min(high, Math.max(low, value));
}

// ---------------------------------------------------------------------------- the answer

/** Generate's answer body: loading, progress, the images, or a stopped batch. */
export function GeneratedImages({ details, streaming, wanted, prompt, onAgain, onUseSeed }: {
  details: AnswerDetails;
  streaming: boolean;
  /** How many images were asked for (the ``meta`` event), for the empty frames. */
  wanted: number;
  prompt: string;
  onAgain: () => void;
  onUseSeed: (seed: number) => void;
}) {
  const [viewing, setViewing] = useState<number | null>(null);
  const generation = details.generation;
  const progress = details.progress;
  if (generation) {
    const images = generation.images;
    return (
      <>
        <div className="gen-row" style={{ ["--cols" as string]: String(images.length) }}>
          {images.map((image, i) => (
            <ImageCard
              key={image.n}
              image={image}
              index={i}
              of={images.length}
              prompt={prompt}
              onOpen={() => { setViewing(i); }}
              onAgain={onAgain}
              onUseSeed={() => { onUseSeed(image.seed); }}
            />
          ))}
        </div>
        <Viewer images={images} at={viewing} prompt={prompt} onMove={setViewing} />
      </>
    );
  }
  if (details.stopped) {
    return (
      <span className="ch-stopped">
        <Icon name="stop" />
        {progress ? `Stopped at step ${String(progress.step)} of ${String(progress.total)}. ` : "Stopped before the first step. "}
        No image was kept: the batch was not finished.
      </span>
    );
  }
  if (!streaming) return null;
  const count = progress?.images ?? wanted;
  const frames = Math.max(1, Math.min(MAX_IMAGES, count));
  return (
    <div className="gen-prog" role="status" aria-live="polite">
      {progress ? (
        <div className="line">
          <i className="pulse" />
          <b>{count === 1 ? "1 image" : `${String(count)} images`}</b>
          <span>
            · step <span className="num">{progress.step}</span> of {progress.total}
          </span>
          <span className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={progress.total} aria-valuenow={progress.step} aria-label="Denoising steps">
            <i style={{ ["--p" as string]: `${String(Math.round((100 * progress.step) / Math.max(1, progress.total)))}%` }} />
          </span>
        </div>
      ) : (
        <>
          <div className="line">
            <i className="pulse" />
            <b>Loading SD 1.5 (fp16)…</b>
          </div>
          <p className="sub">The model is loaded for each request, so the first image takes a few seconds more.</p>
        </>
      )}
      <div className="gen-row" style={{ ["--cols" as string]: String(frames) }}>
        {Array.from({ length: frames }, (_, i) => (
          <div key={i} className="gen-img">
            <div className="ph wait">
              <Icon name="image" />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function ImageCard({ image, index, of, prompt, onOpen, onAgain, onUseSeed }: {
  image: GeneratedImage;
  index: number;
  of: number;
  prompt: string;
  onOpen: () => void;
  onAgain: () => void;
  onUseSeed: () => void;
}) {
  const label = `Image ${String(index + 1)} of ${String(of)}, seed ${String(image.seed)}: ${prompt}`;
  return (
    <div className="gen-img">
      <button type="button" className="ph" onClick={onOpen} aria-label={`Open ${label}`}>
        <img src={image.url} alt={label} width={SIZE} height={SIZE} loading="lazy" />
      </button>
      <div className="meta">
        <span>
          seed <b>{image.seed}</b>
        </span>
        <span className="spacer" />
        <a className="btn ghost sm gen-dl" href={image.url} download={`seed-${String(image.seed)}.png`} aria-label={`Download image ${String(index + 1)} (PNG)`} title="Download (PNG)">
          <Icon name="download" />
        </a>
        <Button size="sm" variant="ghost" onClick={onAgain} title="Same settings, a new seed">
          <Icon name="refresh" />
          <span className="lbl">Again</span>
        </Button>
        <Button size="sm" variant="ghost" onClick={onUseSeed} title="Put this seed in Settings…">
          <Icon name="seed" />
          <span className="lbl">Use seed</span>
        </Button>
      </div>
    </div>
  );
}

function Viewer({ images, at, prompt, onMove }: {
  images: GeneratedImage[];
  at: number | null;
  prompt: string;
  onMove: (at: number | null) => void;
}) {
  const image = at === null ? undefined : images[at];
  const close = useRef<HTMLButtonElement>(null);
  // The arrows move between a request's images wherever focus is in the viewer (found live).
  useEffect(() => {
    if (at === null) return;
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "ArrowRight" && at < images.length - 1) onMove(at + 1);
      if (event.key === "ArrowLeft" && at > 0) onMove(at - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); };
  }, [at, images.length, onMove]);
  return (
    <Modal
      open={image !== undefined}
      onOpenChange={(open) => { if (!open) onMove(null); }}
      title={image ? `Image ${String((at ?? 0) + 1)} of ${String(images.length)}` : "Image"}
      icon={<Icon name="image" />}
      width={600}
      initialFocus={close}
      footer={
        <>
          <span className="mono gen-view-meta">
            seed {image?.seed} · {SIZE} × {SIZE}
          </span>
          <span className="spacer" />
          {image ? (
            <a className="btn sm gen-dl" href={image.url} download={`seed-${String(image.seed)}.png`}>
              <Icon name="download" />
              Download
            </a>
          ) : null}
          <Button ref={close} size="sm" variant="ghost" onClick={() => { onMove(null); }}>
            Close <kbd>Esc</kbd>
          </Button>
        </>
      }
    >
      <div className="gen-big">
        {image ? <img src={image.url} alt={`${prompt}, seed ${String(image.seed)}, full size`} width={SIZE} height={SIZE} /> : null}
        {images.length > 1 ? <p className="sub">← → move between this request&apos;s images</p> : null}
      </div>
    </Modal>
  );
}

/** Rule 30's offer under the footer: the same message in the other mode. */
const OFFERS: Partial<Record<ChatMode, { icon: IconName; line: string; button: string }>> = {
  images: { icon: "search", line: "Meant photos from your data?", button: "Search instead" },
  generate: { icon: "wand", line: "Meant a new picture?", button: "Generate instead" },
  llm: { icon: "chat", line: "Meant a question about this sentence?", button: "Ask the LLM instead" },
  translate: { icon: "translate", line: "Meant to translate it?", button: "Translate instead" },
};

/** The runner-up's offer (ADR-0026 rule 30, ADR-0025 Addendum A rule 5), or Better offered for
 * Hindi↔Kannada asked of Fast (ADR-0028 Addendum A1). */
export function AlternativeOffer({ alternative, onPick }: {
  alternative: AnswerDetails["alternative"];
  onPick: (mode: ChatMode, engine?: Engine) => void;
}) {
  if (!alternative) return null;
  const offer =
    alternative.engine === "better"
      ? { icon: "translate" as IconName, line: "Fast translates to and from English only.", button: "Use Better (NLLB)" }
      : OFFERS[alternative.mode];
  if (!offer) return null;
  return (
    <div className="gen-alt">
      <Icon name={offer.icon} />
      <span>{offer.line}</span>
      <Button size="sm" onClick={() => { onPick(alternative.mode, alternative.engine); }}>
        {offer.button}
      </Button>
    </div>
  );
}

/** "SD 1.5 · 451f4fe · DPM-Solver++ · 25 steps · guidance 7.5" parts of the footer. */
export function generationFacts(details: AnswerDetails): string[] {
  const g = details.generation;
  if (!g) return [];
  const facts: string[] = [];
  if (g.steps !== undefined) facts.push(`DPM-Solver++ · ${String(g.steps)} steps · guidance ${String(g.guidance ?? DEFAULTS.guidance)}`);
  if (g.adapter) facts.push(`LoRA ${g.adapter}`);
  return facts;
}

/** "VRAM peak 3.3 GB", last in the footer as in the mockup. */
export function vramPeak(details: AnswerDetails): string | null {
  const peak = details.generation?.peak_vram_reserved_mb;
  return peak ? `VRAM peak ${(peak / 1024).toFixed(1)} GB` : null;
}
