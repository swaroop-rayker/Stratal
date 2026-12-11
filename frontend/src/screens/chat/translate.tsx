// SCR-12's Translate and Caption modes, and Auto translating (TRANS-1.1, UI-1.1; ADR-0028 rules
// 33–34 and Addendum A, ADR-0025 Addendum A; SCREENS.md v9 §3f; mockup SCR-12translate_v1, G2
// approved 2026-12-11): the row under the box, the answer with its sentences linked to the
// question's, Better's progress, asking back, and Caption's attach area and answer.
import * as Menu from "@radix-ui/react-dropdown-menu";
import { type DragEvent, useState } from "react";

import type { AnswerDetails, Engine, GenerateProgress, Language, Translation } from "../../api/chat";
import { Button, Icon } from "../../components/ui";
import type { Attached } from "./auto";

export const NAMES: Record<Language, string> = { en: "English", hi: "Hindi", kn: "Kannada" };
const LANGUAGES: Language[] = ["en", "hi", "kn"];
const SCRIPTS: Record<Language, string> = { en: "Latin", hi: "Devanagari", kn: "Kannada script" };
export const MAX_CHARS = 2000;
/** MarianMT's four directions (ADR-0028 rule 1); NLLB does all six (Addendum A1). */
const FAST: ReadonlySet<string> = new Set(["en>hi", "hi>en", "en>kn", "kn>en"]);

export const fastCovers = (source: Language, target: Language) => FAST.has(`${source}>${target}`);

/** The script with the most letters, as the API finds it (ADR-0028 rule 5), and its share. */
export function detect(text: string): { language: Language; share: number } | null {
  const counts: Record<Language, number> = { en: 0, hi: 0, kn: 0 };
  for (const ch of text) {
    const code = ch.codePointAt(0) ?? 0;
    if (code >= 0x0900 && code <= 0x097f) counts.hi += /\p{L}|\p{M}/u.test(ch) ? 1 : 0;
    else if (code >= 0x0c80 && code <= 0x0cff) counts.kn += /\p{L}|\p{M}/u.test(ch) ? 1 : 0;
    else if (/[A-Za-z]/.test(ch)) counts.en += 1;
  }
  const total = counts.en + counts.hi + counts.kn;
  if (total === 0) return null;
  const language = LANGUAGES.reduce<Language>((best, l) => (counts[l] > counts[best] ? l : best), "en");
  return { language, share: counts[language] / total };
}

/** The class that gives Hindi and Kannada their script's font (``--font-script``). */
export const scriptClass = (language: Language | undefined) => (language === "hi" ? "tr-hi" : language === "kn" ? "tr-kn" : "");

export function direction(source: Language, target: Language): string {
  return `${NAMES[source]} → ${NAMES[target]}`;
}

/** "MarianMT opus-mt-en-hi · 43211ff", "NLLB-200 distilled 600M · a3e77be". */
export function translatorName(t: Pick<Translation, "model" | "display" | "revision">): string {
  const name = t.model.startsWith("opus-mt-") ? `MarianMT ${t.model}` : t.display;
  return t.revision ? `${name} · ${t.revision.slice(0, 7)}` : name;
}

// ---------------------------------------------------------------------------- the composer row

export interface TranslateChoice {
  /** Chosen by hand; ``null`` follows the detection. */
  from: Language | null;
  to: Language;
  engine: Engine;
}

export const DEFAULT_CHOICE: TranslateChoice = { from: null, to: "hi", engine: "fast" };

/** The source the request will name: the one chosen, else the one detected. */
export function sourceOf(choice: TranslateChoice, text: string): Language | null {
  return choice.from ?? detect(text)?.language ?? null;
}

/** The choice as it applies to ``text``: To never equals From, so a target the detection
 * made equal to the source gives way to the first other language (English for Hindi). */
export function settled(choice: TranslateChoice, text: string): TranslateChoice {
  const from = sourceOf(choice, text);
  return from === choice.to ? { ...choice, to: LANGUAGES.find((l) => l !== from) ?? "en" } : choice;
}

export function TranslateControls({ text, choice: chosen, onChange, onUseBetter }: {
  text: string;
  choice: TranslateChoice;
  onChange: (choice: TranslateChoice) => void;
  /** Hindi↔Kannada with Fast: switch to Better and send (open point 12b). */
  onUseBetter: () => void;
}) {
  const found = detect(text);
  const choice = settled(chosen, text);
  const source = choice.from ?? found?.language ?? null;
  const pick = (next: Partial<TranslateChoice>) => {
    const merged = { ...choice, ...next };
    const from = merged.from ?? found?.language ?? null;
    // To never equals From: the first other language takes its place.
    if (from === merged.to) merged.to = LANGUAGES.find((l) => l !== from) ?? "en";
    onChange(merged);
  };
  const swap = () => {
    if (!source) return;
    onChange({ ...choice, from: choice.to, to: source });
  };
  const over = text.length > MAX_CHARS;
  const unsupported = choice.engine === "fast" && source !== null && !fastCovers(source, choice.to);
  return (
    <>
      <div className="row">
        <span className="tr-ctl">
          <span className="lab" id="tr-from">From</span>
          <Menu.Root>
            <Menu.Trigger asChild>
              <button type="button" className="tr-sel" aria-labelledby="tr-from tr-from-v" id="tr-from-v">
                {source ? NAMES[source] : "—"}
                {choice.from === null && source ? <em>(detected)</em> : null}
                <Icon name="down" />
              </button>
            </Menu.Trigger>
            <Menu.Portal>
              <Menu.Content className="menu-pop tr-menu" align="start" side="top" sideOffset={4}>
                {found ? (
                  <>
                    <Menu.Label className="hd">Detected</Menu.Label>
                    <Menu.Item className="menu-item" onSelect={() => { pick({ from: null }); }}>
                      {NAMES[found.language]}
                      <em>
                        found from the script · {Math.round(found.share * 100)} % {SCRIPTS[found.language]}
                      </em>
                    </Menu.Item>
                    <Menu.Separator className="sep" />
                  </>
                ) : null}
                <Menu.Label className="hd">Choose</Menu.Label>
                {LANGUAGES.map((l) => (
                  <Menu.Item key={l} className="menu-item" onSelect={() => { pick({ from: l }); }}>
                    {NAMES[l]}
                    {choice.from === l ? <Icon name="check" /> : null}
                  </Menu.Item>
                ))}
              </Menu.Content>
            </Menu.Portal>
          </Menu.Root>
          <Button size="sm" variant="ghost" aria-label="Swap the languages (Alt+S)" title="Swap the languages (Alt+S)" disabled={!source} onClick={swap}>
            <Icon name="swap" />
          </Button>
          <span className="lab" id="tr-to">To</span>
          <Menu.Root>
            <Menu.Trigger asChild>
              <button type="button" className="tr-sel" aria-labelledby="tr-to tr-to-v" id="tr-to-v">
                {NAMES[choice.to]}
                <Icon name="down" />
              </button>
            </Menu.Trigger>
            <Menu.Portal>
              <Menu.Content className="menu-pop tr-menu" align="start" side="top" sideOffset={4}>
                {LANGUAGES.filter((l) => l !== source).map((l) => (
                  <Menu.Item key={l} className="menu-item" onSelect={() => { pick({ to: l }); }}>
                    {NAMES[l]}
                    {choice.to === l ? <Icon name="check" /> : null}
                  </Menu.Item>
                ))}
              </Menu.Content>
            </Menu.Portal>
          </Menu.Root>
          <span className="lab tr-eng-lab" id="tr-engine">Engine</span>
          <span className="group-btns tr-eng" role="group" aria-labelledby="tr-engine">
            <button type="button" className="btn" aria-pressed={choice.engine === "fast"} title="MarianMT in the inference service: about 0.2 s a sentence" onClick={() => { onChange({ ...choice, engine: "fast" }); }}>
              Fast
            </button>
            <button type="button" className="btn" aria-pressed={choice.engine === "better"} title="NLLB-200 as a short GPU job: about 10 s to load" onClick={() => { onChange({ ...choice, engine: "better" }); }}>
              Better <em className="tr-pend">~10 s</em>
            </button>
          </span>
        </span>
        <span className={over ? "tr-count over" : "tr-count"} aria-live="polite">
          {over ? <b>{text.length.toLocaleString()}</b> : text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}
          {over ? " · shorten it to send" : ""}
        </span>
      </div>
      {unsupported ? (
        <div className="row">
          <div className="tr-line" role="status">
            <Icon name="info" />
            <span>Fast translates to and from English only.</span>
            <Button size="sm" variant="ghost" onClick={onUseBetter}>
              Use Better (NLLB)
            </Button>
          </div>
        </div>
      ) : null}
    </>
  );
}

// ---------------------------------------------------------------------------- the answer

/** Sentences as spans; the one at ``linked`` is highlighted, and hovering or focusing one
 * links it (the mockup's decision 2: underline and a soft background, not colour alone). */
export function Sentences({ texts, linked, onLink, label }: {
  texts: string[];
  linked: number | null;
  onLink: (n: number | null) => void;
  label: string;
}) {
  return (
    <>
      {texts.map((s, n) => (
        <span key={n}>
          {n > 0 ? " " : null}
          <span
            className={linked === n ? "tr-s is-linked" : "tr-s"}
            tabIndex={0}
            aria-label={`${label} ${String(n + 1)}: ${s}`}
            onMouseEnter={() => { onLink(n); }}
            onMouseLeave={() => { onLink(null); }}
            onFocus={() => { onLink(n); }}
            onBlur={() => { onLink(null); }}
          >
            {s}
          </span>
        </span>
      ))}
    </>
  );
}

/** "Into Hindi, as you asked." from Auto's ``how``. */
function chosenBecause(how: string | null | undefined): string | null {
  const why = how?.split("; ")[1];
  return why ? `${why.charAt(0).toUpperCase()}${why.slice(1)}.` : null;
}

export function TranslationBody({ text, translation, progress, streaming, engine, target, stopped, how, linked, onLink, onCopy, onSwap, onOther }: {
  text: string;
  translation: Translation | undefined;
  progress: GenerateProgress | undefined;
  streaming: boolean;
  engine: Engine | undefined;
  target: Language | undefined;
  stopped: boolean;
  how: string | null | undefined;
  linked: number | null;
  onLink: (n: number | null) => void;
  onCopy: () => void;
  onSwap: () => void;
  onOther: (engine: Engine) => void;
}) {
  const because = chosenBecause(how ?? translation?.how);
  const pairs = translation?.pairs ?? [];
  const other: Engine = engine === "better" ? "fast" : "better";
  const lang = translation?.target ?? target;
  const canFast = translation ? fastCovers(translation.source, translation.target) : true;
  return (
    <>
      {because ? <p className="sub">{because}</p> : null}
      {streaming && !translation ? (
        engine === "better" ? (
          <BetterProgress progress={progress} />
        ) : (
          <p className="sub" role="status">
            <i className="pulse" /> Translating…
          </p>
        )
      ) : null}
      {translation || text ? (
        <p className={`tr-out ${scriptClass(lang)}`} lang={lang}>
          {pairs.length ? <Sentences texts={pairs.map((p) => p.text)} linked={linked} onLink={onLink} label="Translated sentence" /> : text}
        </p>
      ) : null}
      {stopped && translation ? (
        <span className="ch-stopped">
          <Icon name="stop" />
          Stopped: {pairs.length} of {translation.sentences} sentences
        </span>
      ) : null}
      {translation && !streaming ? (
        <div className="tr-acts">
          <Button size="sm" variant="ghost" onClick={onCopy}>
            <Icon name="copy" />
            Copy
          </Button>
          <Button size="sm" variant="ghost" onClick={onSwap}>
            <Icon name="swap" />
            Swap
          </Button>
          {other === "fast" && !canFast ? null : (
            <Button size="sm" variant="ghost" onClick={() => { onOther(other); }}>
              <Icon name="translate" />
              {other === "better" ? "Try Better" : "Try Fast"}
            </Button>
          )}
        </div>
      ) : null}
    </>
  );
}

function BetterProgress({ progress }: { progress: GenerateProgress | undefined }) {
  const loading = !progress || progress.step === 0;
  const percent = progress && progress.total ? `${String(Math.round((100 * progress.step) / progress.total))}%` : "0%";
  return (
    <div className="tr-prog" role="status" aria-live="polite">
      <div className="line">
        <span className="pulse" />
        {loading ? (
          <b>Loading NLLB-200 (fp16)…</b>
        ) : (
          <>
            <b>
              Sentence <span className="num">{progress.step}</span> of {progress.total}
            </b>
            <span className="progress">
              <i style={{ ["--p" as string]: percent }} />
            </span>
          </>
        )}
      </div>
      {loading ? <p className="sub">Better runs as a short job and loads the model each time: about 10 s before the first sentence.</p> : null}
    </div>
  );
}

/** Auto could not tell what to translate or into what (ADR-0025 Addendum A rule 2). */
export function AskedBack({ asked, onPick }: { asked: NonNullable<AnswerDetails["asked"]>; onPick: (target: Language) => void }) {
  return (
    <div className="ch-a abst">
      <div className="lead">
        <Icon name="info" />
        {asked.question}
      </div>
      <p className="sub">Put the text in quotes or after a colon, and name the language, or pick one:</p>
      <div className="tr-chips">
        {(["hi", "kn", "en"] as Language[]).map((l) => (
          <Button key={l} size="sm" onClick={() => { onPick(l); }}>
            into {NAMES[l]}
          </Button>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------- Caption

function fileSize(bytes: number): string {
  return bytes < 2 ** 20 ? `${String(Math.max(1, Math.round(bytes / 1024)))} KB` : `${(bytes / 2 ** 20).toFixed(1)} MB`;
}

/** Caption's composer: an attach area instead of a text box (ADR-0028 rule 34). */
export function CaptionDrop({ image, error, onBrowse, onFile, onRemove }: {
  image: Attached | null;
  error: string | null;
  onBrowse: () => void;
  onFile: (file: File | undefined) => void;
  onRemove: () => void;
}) {
  const [over, setOver] = useState(false);
  const onDrag = (event: DragEvent<HTMLDivElement>) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.stopPropagation();
    setOver(event.type === "dragover");
    if (event.type === "drop") onFile(event.dataTransfer.files[0]);
  };
  if (image) {
    return (
      <div className="tr-drop has">
        <img className="tr-att" src={image.url} alt="" />
        <span>
          <b>{image.name}</b> · {fileSize(image.bytes)}
        </span>
        <Button size="sm" variant="ghost" onClick={onRemove}>
          <Icon name="x" />
          Remove
        </Button>
      </div>
    );
  }
  return (
    <div className={over ? "tr-drop is-over" : "tr-drop"} onDragOver={onDrag} onDragLeave={onDrag} onDrop={onDrag}>
      {error ? (
        <span className="tr-bad" role="alert">
          <Icon name="alert" />
          {error}
        </span>
      ) : (
        <>
          <Icon name="image" />
          <span>
            Drop, paste or{" "}
            <button type="button" className="ch-link" onClick={onBrowse}>
              Browse…
            </button>{" "}
            an image (JPEG, PNG or WebP, up to 8 MB)
          </span>
        </>
      )}
    </div>
  );
}
