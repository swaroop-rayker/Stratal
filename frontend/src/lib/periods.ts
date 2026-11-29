// Time periods for grouping jobs and chats (RUN-1.11, LLM-1.2; SCREENS.md v6 §3c): local
// time, computed in the browser. A group's "Delete all…" sends its exact start and end.

export type PeriodKey = "today" | "yesterday" | "week" | "month" | "older";

export const PERIOD_LABELS: Record<PeriodKey, string> = {
  today: "Today",
  yesterday: "Yesterday",
  week: "Previous 7 days",
  month: "Previous 30 days",
  older: "Older",
};

const ORDER: PeriodKey[] = ["today", "yesterday", "week", "month", "older"];

/** Local midnight ``days`` days before ``now``'s, counted in calendar days (a DST change
 * makes a day 23 or 25 hours, so this never subtracts milliseconds). */
function midnight(now: Date, days: number): Date {
  return new Date(now.getFullYear(), now.getMonth(), now.getDate() - days);
}

/** The period's ``[from, to)``; ``from`` is null for *Older*, ``to`` null for *Today*. */
export function periodRange(key: PeriodKey, now: Date): { from: Date | null; to: Date | null } {
  switch (key) {
    case "today":
      return { from: midnight(now, 0), to: null };
    case "yesterday":
      return { from: midnight(now, 1), to: midnight(now, 0) };
    case "week":
      return { from: midnight(now, 7), to: midnight(now, 1) };
    case "month":
      return { from: midnight(now, 30), to: midnight(now, 7) };
    case "older":
      return { from: null, to: midnight(now, 30) };
  }
}

export function periodOf(when: Date, now: Date): PeriodKey {
  for (const key of ORDER) {
    const { from } = periodRange(key, now);
    if (from === null || when >= from) return key;
  }
  return "older";
}

/** ``items`` in their periods, newest period first; empty periods left out. */
export function groupByPeriod<T>(items: readonly T[], when: (item: T) => string, now: Date): { key: PeriodKey; label: string; items: T[] }[] {
  const groups = new Map<PeriodKey, T[]>();
  for (const item of items) {
    const key = periodOf(new Date(when(item)), now);
    const list = groups.get(key) ?? [];
    list.push(item);
    groups.set(key, list);
  }
  return ORDER.filter((key) => groups.has(key)).map((key) => ({
    key,
    label: PERIOD_LABELS[key],
    items: groups.get(key) ?? [],
  }));
}

/** The bounds the API takes for a period: an open end becomes the far past or the far
 * future (a range needs both ends), so rows not loaded on the page are covered too. */
export function periodBounds(key: PeriodKey, now: Date): { from: string; to: string } {
  const { from, to } = periodRange(key, now);
  return {
    from: (from ?? new Date(2000, 0, 1)).toISOString(),
    to: (to ?? new Date(now.getFullYear() + 1, 0, 1)).toISOString(),
  };
}
