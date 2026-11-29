// SCR-11's Try it answer for a regression model (REG-1.4): the true value, the prediction and
// the gap, never "matches"/"differs" (the owner's change, 2026-11-29). Classification is as approved.
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Schemas } from "../../api/client";
import { Answer, regressionDecimals, regressionGap } from "./TryValues";

type Prediction = Schemas["Prediction"];

function regression(value: number | null): Prediction {
  return { task: "regression", value, top: null } as unknown as Prediction;
}

function callout(): string | null {
  return screen.queryByText(/This row's/)?.closest(".callout")?.textContent ?? null;
}

describe("Try it's regression answer", () => {
  it("test_REG_1_4_shows_the_true_value_the_prediction_and_the_gap", () => {
    render(<Answer result={regression(241.9183)} truth="242.77" target={null} />);

    expect(callout()).toBe("This row's value: 242.77 · predicted 241.92 · off by 0.85");
    expect(screen.queryByText(/differs|matches/)).toBeNull();
    expect(screen.getByRole("status", { name: "Prediction" })).toHaveTextContent("241.92");
  });

  it("test_REG_1_4_uses_the_true_values_decimals_between_2_and_6", () => {
    expect(regressionDecimals("242.77")).toBe(2);
    expect(regressionDecimals("5")).toBe(2); // a whole number still shows 2
    expect(regressionDecimals("0.123")).toBe(3);
    expect(regressionDecimals("3.14159265358")).toBe(6); // capped
    expect(regressionDecimals("1e-7")).toBe(6); // exponent form: as many as allowed
    expect(regressionDecimals(null)).toBe(2);
    expect(regressionDecimals("  ")).toBe(2);
  });

  it("test_REG_1_4_gap_edge_cases", () => {
    // exactly right
    expect(regressionGap(242.77, "242.77")).toEqual({ truth: "242.77", predicted: "242.77", off: "0.00" });
    // over or under: the gap is a distance, never negative
    expect(regressionGap(-3.5, "-1.25")?.off).toBe("2.25");
    expect(regressionGap(10, "7.5")?.off).toBe("2.50");
    // a whole-number truth and a long prediction read alike
    expect(regressionGap(4.98765, "5")).toEqual({ truth: "5.00", predicted: "4.99", off: "0.01" });
    // a tiny value in exponent form is not shown as 0.00
    expect(regressionGap(2e-7, "1e-7")).toEqual({ truth: "0.000000", predicted: "0.000000", off: "0.000000" });
    // nothing to compare: no true value, no prediction, or a true value that is not a number
    expect(regressionGap(1, null)).toBeNull();
    expect(regressionGap(null, "2.5")).toBeNull();
    expect(regressionGap(undefined, "2.5")).toBeNull();
    expect(regressionGap(1, "n/a")).toBeNull();
    expect(regressionGap(1, "")).toBeNull();
  });

  it("test_REG_1_4_no_true_value_shows_the_prediction_alone", () => {
    render(<Answer result={regression(12.3456)} truth={null} target="voltage" />);

    expect(callout()).toBeNull();
    expect(screen.getByRole("status", { name: "Prediction" })).toHaveTextContent("voltage12.35");
  });

  it("test_REG_1_4_a_missing_prediction_shows_a_dash_and_no_gap", () => {
    render(<Answer result={regression(null)} truth="242.77" target={null} />);

    expect(callout()).toBeNull();
    expect(screen.getByRole("status", { name: "Prediction" })).toHaveTextContent("–");
  });

  it("test_REG_1_4_classification_keeps_matches_and_differs", () => {
    const top = [{ class: "class_0", probability: 0.8 }, { class: "class_1", probability: 0.2 }];
    const classified = { task: "classification", value: null, top } as unknown as Prediction;
    const { unmount } = render(<Answer result={classified} truth="class_0" target={null} />);
    expect(callout()).toBe("This row's label: class_0 · matches");
    unmount();

    render(<Answer result={classified} truth="class_1" target={null} />);
    expect(callout()).toBe("This row's label: class_1 · differs");
  });
});
