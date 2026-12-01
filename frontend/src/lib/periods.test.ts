// RUN-1.11, LLM-1.2: time periods in local time (SCREENS.md v6 §3c).
import { describe, expect, test } from "vitest";

import { groupByPeriod, periodBounds, periodOf, periodRange } from "./periods";

describe("periods", () => {
  const now = new Date(2026, 10, 29, 8, 15); // 29 Nov, 08:15 local

  test("test_RUN_1_11_periods_split_at_local_midnight", () => {
    expect(periodOf(new Date(2026, 10, 29, 0, 0), now)).toBe("today");
    expect(periodOf(new Date(2026, 10, 28, 23, 59, 59), now)).toBe("yesterday");
    expect(periodOf(new Date(2026, 10, 28, 0, 0), now)).toBe("yesterday");
    expect(periodOf(new Date(2026, 10, 27, 23, 0), now)).toBe("week");
    expect(periodOf(new Date(2026, 10, 22, 0, 0), now)).toBe("week");
    expect(periodOf(new Date(2026, 10, 21, 23, 0), now)).toBe("month");
    expect(periodOf(new Date(2026, 9, 30, 0, 0), now)).toBe("month");
    expect(periodOf(new Date(2026, 9, 29, 23, 0), now)).toBe("older");
  });

  test("test_RUN_1_11_a_period_is_calendar_days_across_a_dst_change", () => {
    // Whatever the zone, "yesterday" starts at the previous calendar day's midnight, so a
    // 23- or 25-hour day never shifts the boundary by an hour.
    const zone = process.env.TZ;
    process.env.TZ = "Europe/Berlin"; // 29 Mar 2026 has 23 hours there
    try {
      const after = new Date(2026, 2, 30, 12, 0);
      const { from, to } = periodRange("yesterday", after);
      expect([from?.getDate(), from?.getHours(), to?.getDate(), to?.getHours()]).toEqual([29, 0, 30, 0]);
      expect(((to?.getTime() ?? 0) - (from?.getTime() ?? 0)) / 3_600_000).toBe(23);
    } finally {
      if (zone === undefined) delete process.env.TZ;
      else process.env.TZ = zone;
    }
  });

  test("test_LLM_1_2_groups_are_newest_first_and_empty_ones_left_out", () => {
    const items = [
      { id: "a", at: new Date(2026, 10, 29, 7).toISOString() },
      { id: "b", at: new Date(2026, 10, 20, 7).toISOString() },
      { id: "c", at: new Date(2026, 10, 29, 1).toISOString() },
    ];
    const groups = groupByPeriod(items, (i) => i.at, now);
    expect(groups.map((g) => [g.label, g.items.map((i) => i.id)])).toEqual([
      ["Today", ["a", "c"]],
      ["Previous 30 days", ["b"]],
    ]);
  });

  test("test_RUN_1_11_open_ends_become_bounds_the_api_takes", () => {
    const today = periodBounds("today", now);
    expect(new Date(today.from).getTime()).toBe(new Date(2026, 10, 29).getTime());
    expect(new Date(today.to).getFullYear()).toBe(2027);
    const older = periodBounds("older", now);
    expect(new Date(older.from).getFullYear()).toBe(2000);
    expect(new Date(older.to).getTime()).toBe(new Date(2026, 9, 30).getTime());
  });
});
