import { fireEvent, render, screen } from "@testing-library/react";
import { expect, test } from "vitest";

import { BoxesMasksOverlay, parseRowBoxes } from "./RowDrawer";
import type { Row } from "./rows";

const SAMPLE_ROW: Row = {
  row_key: "img_0001.jpg",
  sha256: "a".repeat(64),
  derived_sha256: "b".repeat(64),
  status: "accepted",
  annotations: JSON.stringify([
    { x1: 0.1, y1: 0.2, x2: 0.6, y2: 0.8, class_id: 0, iscrowd: false },
    { x1: 0.5, y1: 0.3, x2: 0.9, y2: 0.9, class_id: 1, iscrowd: false },
  ]),
  num_boxes: 2,
  mask_sha256: "c".repeat(64),
  derived_mask_sha256: "d".repeat(64),
};

test("test_DATA_5_7_boxes_masks_overlay_renders_boxes_and_toggles_mask", () => {
  expect(parseRowBoxes(SAMPLE_ROW.annotations)).toHaveLength(2);
  render(<BoxesMasksOverlay row={SAMPLE_ROW} classes={["cat", "dog"]} />);

  expect(screen.getByLabelText("Bounding box overlay (2 boxes)")).toBeInTheDocument();
  expect(screen.getByText("cat")).toBeInTheDocument();
  expect(screen.getByText("dog")).toBeInTheDocument();
  const maskImg = screen.getByAltText("Semantic mask overlay for img_0001.jpg");
  expect(maskImg).toHaveAttribute("src", `/api/v1/blobs/${"d".repeat(64)}?colorize_mask=true`);

  fireEvent.click(screen.getByLabelText(/Show boxes/i));
  expect(screen.queryByLabelText("Bounding box overlay (2 boxes)")).not.toBeInTheDocument();

  const slider = screen.getByLabelText("Mask opacity");
  fireEvent.change(slider, { target: { value: "80" } });
  expect(screen.getByText("80%")).toBeInTheDocument();

  fireEvent.click(screen.getByLabelText(/Show mask/i));
  expect(screen.queryByAltText("Semantic mask overlay for img_0001.jpg")).not.toBeInTheDocument();
});
