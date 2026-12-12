// The three languages of parallel text and translation (DATA-5.4, ADR-0028 rule 1), for the
// screens outside chat: the drawer, SCR-02's pill and SCR-03 (SCREENS.md v9 §3f).
export type Lang = "en" | "hi" | "kn";

export const LANGS: Lang[] = ["en", "hi", "kn"];
export const LANG_NAMES: Record<Lang, string> = { en: "English", hi: "Hindi", kn: "Kannada" };
export const SCRIPT_NAMES: Record<Lang, string> = { en: "Latin", hi: "Devanagari", kn: "Kannada" };

export const isLang = (value: unknown): value is Lang => value === "en" || value === "hi" || value === "kn";

/** The class giving Hindi and Kannada text the script's font (``--font-script``). */
export function scriptFont(language: string | null | undefined): string {
  return language === "hi" ? "m15-hi" : language === "kn" ? "m15-kn" : "";
}

/** "en → hi", the pill's text. */
export function pairText(languages: { source: string; target: string } | null | undefined): string | null {
  return languages ? `${languages.source} → ${languages.target}` : null;
}

/** A pair's place in its source file, from its row key: "test #43", "train #512,966". */
export function rowLabel(rowKey: string): string {
  const [file = "", number = ""] = rowKey.split("#");
  const head = (file.split("/").pop() ?? "").split(/[-_.]/)[0] ?? "";
  const n = Number(number);
  return Number.isFinite(n) && number ? `${head ? `${head} ` : ""}#${n.toLocaleString("en-US")}` : rowKey;
}

/** "Hindi" for "hi"; an unknown code as it is. */
export const langName = (code: string): string => (isLang(code) ? LANG_NAMES[code] : code);
