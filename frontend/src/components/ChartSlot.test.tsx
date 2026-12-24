// The charts load lazily (ADR-0028 rule 37, M15 K12): pre-bundling the chart library was
// killed at the dev container's 400 MB, and without it a page load asked for about 600 files.
import { render, screen } from "@testing-library/react";
import { lazy } from "react";
import { afterEach, expect, test, vi } from "vitest";

import { ChartSlot } from "./ChartSlot";

const sources = import.meta.glob<string>("../**/*.{ts,tsx}", { query: "?raw", import: "default", eager: true });

afterEach(() => { vi.restoreAllMocks(); });

test("test_UI_2_1_no_screen_imports_the_chart_library_up_front", () => {
  const charts = Object.entries(sources).filter(([, text]) => /from "echarts/.test(text)).map(([path]) => path);
  expect(charts.sort()).toEqual(["../screens/system/Lanes.tsx", "./LiveChart.tsx"]);
  const eager = Object.entries(sources)
    .filter(([path]) => !charts.includes(path))
    .filter(([, text]) => /^import (?!type )[^;]*from "[^"]*\/(LiveChart|Lanes)";/m.test(text))
    .map(([path]) => path);
  expect(eager).toEqual([]);
});

test("test_UI_2_1_a_chart_keeps_its_place_while_it_loads", async () => {
  let arrive: (m: { default: () => React.JSX.Element }) => void = () => undefined;
  const Late = lazy(() => new Promise<{ default: () => React.JSX.Element }>((resolve) => { arrive = resolve; }));
  render(<ChartSlot height={156}><Late /></ChartSlot>);
  expect(screen.getByTestId("chart-loading")).toHaveStyle({ height: "156px" });
  arrive({ default: () => <p>the chart</p> });
  expect(await screen.findByText("the chart")).toBeInTheDocument();
});

test("test_UI_2_1_a_chart_that_cannot_load_leaves_the_screen_working", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const Broken = lazy(() => Promise.reject<{ default: () => React.JSX.Element }>(new Error("no file")));
  render(<><h1>System</h1><ChartSlot height={156}><Broken /></ChartSlot></>);
  expect(await screen.findByRole("alert")).toHaveTextContent("The chart could not be shown");
  expect(screen.getByRole("heading", { name: "System" })).toBeInTheDocument();
});
