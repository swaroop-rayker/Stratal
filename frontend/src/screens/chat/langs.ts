// The languages Translate offers (TRANS-1.1, UI-1.1; ADR-0028 Addendum B; SCREENS.md v10):
// the table from GET /translate/languages, and detection by script as the API does it
// (rule B3), so the row under the box can say what it found before anything is sent.
// Until the table loads (or when it fails), Fast's six languages are known here.
import { useQuery } from "@tanstack/react-query";

import { api, call, type Schemas } from "../../api/client";

export type Lang = Schemas["TranslateLanguage"];
type Table = Schemas["TranslateLanguages"];

/** Fast's six (rule 1, Addendum B1): known without the table, so Fast works if it fails. */
export const FAST_LANGS = ["en", "hi", "kn", "ml", "ta", "te"];
export const MEASURED = ["en", "hi", "kn"];
const FALLBACK: Lang[] = [
  { code: "en", name: "English", nllb: "eng_Latn", script: "Latn", rtl: false, measured: true },
  { code: "hi", name: "Hindi", nllb: "hin_Deva", script: "Deva", rtl: false, measured: true },
  { code: "kn", name: "Kannada", nllb: "kan_Knda", script: "Knda", rtl: false, measured: true },
  { code: "ml", name: "Malayalam", nllb: "mal_Mlym", script: "Mlym", rtl: false, measured: false },
  { code: "ta", name: "Tamil", nllb: "tam_Taml", script: "Taml", rtl: false, measured: false },
  { code: "te", name: "Telugu", nllb: "tel_Telu", script: "Telu", rtl: false, measured: false },
];
const SCRIPT_NAMES: Record<string, string> = {
  Latn: "Latin", Arab: "Arabic", Cyrl: "Cyrillic", Deva: "Devanagari", Beng: "Bengali", Guru: "Gurmukhi", Gujr: "Gujarati",
  Orya: "Odia", Taml: "Tamil", Telu: "Telugu", Knda: "Kannada", Mlym: "Malayalam", Sinh: "Sinhala", Thai: "Thai", Laoo: "Lao",
  Tibt: "Tibetan", Mymr: "Myanmar", Geor: "Georgian", Hang: "Hangul", Ethi: "Ethiopic", Khmr: "Khmer", Tfng: "Tifinagh",
  Grek: "Greek", Armn: "Armenian", Hebr: "Hebrew", Jpan: "Japanese", Hans: "Han", Hant: "Han",
};
const DEFAULTS: Record<string, string> = {
  Latn: "en", Deva: "hi", Arab: "ar", Cyrl: "ru", Beng: "bn", Ethi: "am", Tibt: "bo", Hebr: "he", Mymr: "my", Tfng: "tzm_Tfng", Han: "zho_Hans",
};

let languages: Lang[] = FALLBACK;
let byCode = new Map(FALLBACK.map((l) => [l.code, l]));
let fastScores = new Map<string, { model: string; score: string }>();
let loadedFrom: Table | undefined;

function use(table: Table | undefined) {
  if (!table || table === loadedFrom) return;
  loadedFrom = table;
  languages = table.languages;
  byCode = new Map(table.languages.map((l) => [l.code, l]));
  fastScores = new Map(table.fast.map((d) => [`${d.source}>${d.target}`, { model: d.model, score: d.score }]));
}

/** The table for this page; the helpers below read the last one loaded. */
export function useLanguageTable() {
  const query = useQuery({
    queryKey: ["translate", "languages"],
    queryFn: () => call(() => api.GET("/api/v1/translate/languages")),
    staleTime: Infinity,
    retry: false,
  });
  use(query.data);
  return { loaded: query.isSuccess, failed: query.isError, refetch: () => void query.refetch() };
}

/** Fast's fine-tuned adapters for a direction, newest first (TRANS-1.2; SCR-12's Adapter menu). */
export function useAdapters(source: string | null, target: string, enabled: boolean) {
  return useQuery({
    queryKey: ["translate", "adapters", source, target],
    queryFn: () => call(() => api.GET("/api/v1/translate/adapters", { params: { query: { source: source ?? "", target } } })),
    enabled: enabled && source !== null,
    staleTime: 60_000,
  });
}

/** Every language, A to Z by name (Better's list); Fast's six before the table loads. */
export const allLanguages = (): Lang[] => languages;
export const langName = (code: string): string => byCode.get(code)?.name ?? code;
export const isKnown = (code: string | null | undefined): code is string => Boolean(code && byCode.has(code));
export const isRtl = (code: string | null | undefined): boolean => Boolean(code && byCode.get(code)?.rtl);
export const fastCovers = (source: string, target: string): boolean => FAST_LANGS.includes(source) && FAST_LANGS.includes(target) && source !== target && (source === "en" || target === "en");
/** The menu's tooltip for a Fast direction: "opus-mt-en-dra · Tatoeba BLEU 13.1 into Malayalam". */
export function fastScore(source: string, target: string): string | undefined {
  const found = fastScores.get(`${source}>${target}`);
  if (!found) return undefined;
  const way = target === "en" ? `from ${langName(source)}` : `into ${langName(target)}`;
  return `${found.model} · ${found.score} ${way}`;
}
export const scriptName = (code: string): string => SCRIPT_NAMES[byCode.get(code)?.script ?? ""] ?? "";

/** OC-24: en↔hi and en↔kn are measured here; every other direction is offered, not measured. */
export const measuredDirection = (source: string, target: string): boolean =>
  (source === "en" && (target === "hi" || target === "kn")) || (target === "en" && (source === "hi" || source === "kn"));

/** Why Fast cannot translate ``source`` → ``target``, as the API words it (rule B1). */
export function fastLacks(source: string, target: string): string {
  const missing = [target, source].find((c) => !FAST_LANGS.includes(c));
  return missing ? `Fast does not translate ${langName(missing)}.` : "Fast translates to and from English only.";
}

// ---------------------------------------------------------------------------- detection

const RANGES: [string, [number, number][]][] = [
  ["Latn", [[0x41, 0x5a], [0x61, 0x7a], [0xc0, 0x24f], [0x1e00, 0x1eff]]],
  ["Arab", [[0x600, 0x6ff], [0x750, 0x77f], [0x8a0, 0x8ff], [0xfb50, 0xfdff], [0xfe70, 0xfeff]]],
  ["Cyrl", [[0x400, 0x52f]]], ["Grek", [[0x370, 0x3ff]]], ["Armn", [[0x530, 0x58f]]], ["Hebr", [[0x590, 0x5ff]]],
  ["Deva", [[0x900, 0x97f]]], ["Beng", [[0x980, 0x9ff]]], ["Guru", [[0xa00, 0xa7f]]], ["Gujr", [[0xa80, 0xaff]]],
  ["Orya", [[0xb00, 0xb7f]]], ["Taml", [[0xb80, 0xbff]]], ["Telu", [[0xc00, 0xc7f]]], ["Knda", [[0xc80, 0xcff]]],
  ["Mlym", [[0xd00, 0xd7f]]], ["Sinh", [[0xd80, 0xdff]]], ["Thai", [[0xe00, 0xe7f]]], ["Laoo", [[0xe80, 0xeff]]],
  ["Tibt", [[0xf00, 0xfff]]], ["Mymr", [[0x1000, 0x109f]]], ["Geor", [[0x10a0, 0x10ff]]],
  ["Hang", [[0x1100, 0x11ff], [0x3130, 0x318f], [0xac00, 0xd7af]]], ["Ethi", [[0x1200, 0x139f]]], ["Khmr", [[0x1780, 0x17ff]]],
  ["Tfng", [[0x2d30, 0x2d7f]]], ["Kana", [[0x3040, 0x30ff]]], ["Han", [[0x3400, 0x4dbf], [0x4e00, 0x9fff]]],
];
const LETTER = /\p{L}|\p{M}/u;

function counts(text: string): Map<string, number> {
  const found = new Map<string, number>();
  for (const ch of text) {
    if (!LETTER.test(ch)) continue;
    const point = ch.codePointAt(0) ?? 0;
    const hit = RANGES.find(([, ranges]) => ranges.some(([lo, hi]) => point >= lo && point <= hi));
    if (hit) found.set(hit[0], (found.get(hit[0]) ?? 0) + 1);
  }
  const kana = found.get("Kana") ?? 0;
  if (kana) {
    found.set("Kana", kana + (found.get("Han") ?? 0)); // kana with Han is Japanese
    found.delete("Han");
  }
  return found;
}

function candidates(script: string, pool: string[]): string[] {
  const tags = script === "Kana" ? ["Jpan"] : script === "Han" ? ["Hans", "Hant"] : [script];
  return pool.filter((c) => tags.includes(byCode.get(c)?.script ?? ""));
}

export interface Detected {
  language: string;
  /** The share of the letters in the language's script. */
  share: number;
  /** Other languages (among those offered) use this script: the answer is a guess. */
  shared: boolean;
}

/** The text's language by the script holding most of its letters, among ``among`` (rule B3). */
export function detect(text: string, among?: string[]): Detected | null {
  const pool = among ?? languages.map((l) => l.code);
  const found = counts(text);
  const total = [...found.values()].reduce((a, b) => a + b, 0);
  let best: string | null = null;
  for (const [script, n] of found) {
    if (candidates(script, pool).length && (best === null || n > (found.get(best) ?? 0))) best = script;
  }
  if (best === null || total === 0) return null;
  const options = candidates(best, pool);
  const fallback = DEFAULTS[best];
  const language = fallback && options.includes(fallback) ? fallback : (options[0] ?? "en");
  return { language, share: (found.get(best) ?? 0) / total, shared: options.length > 1 };
}

/** Whether ``code``'s script is shared by other offered languages (the footer's hint). */
export function sharedScript(code: string, among?: string[]): boolean {
  const script = byCode.get(code)?.script;
  if (!script) return false;
  const han = ["Hans", "Hant"];
  const same = han.includes(script) ? han : [script];
  return (among ?? languages.map((l) => l.code)).filter((c) => same.includes(byCode.get(c)?.script ?? "")).length > 1;
}

/** The class giving a non-Latin script its font (``--font-script``); Hindi and Kannada keep
 * their v1 classes. */
export function scriptClass(code: string | null | undefined): string {
  if (code === "hi") return "tr-hi";
  if (code === "kn") return "tr-kn";
  const script = code ? byCode.get(code)?.script : undefined;
  return script && script !== "Latn" ? "tr-script" : "";
}
