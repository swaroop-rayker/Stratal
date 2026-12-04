// IMG-1.2 and IMG-1.3 on SCR-04 and SCR-11 (SCR-04finetune_v1, M14-sheets_v1): the LoRA run's
// numbers from its events, the out-of-memory suggestion, and the report's words and bins.
import { describe, expect, test } from "vitest";

import type { Job, StreamEvent } from "../../api/client";
import { bins, verdict } from "../models/ImgReport";
import { loraSuggestion, trainingModel } from "./jobs";
import { deriveLora, stepSeconds } from "./LoraView";

function event(extra: Partial<StreamEvent>): StreamEvent {
  return {
    id: 1, event_uid: Math.random().toString(), ts: "2026-12-04T14:00:00Z", job_id: "job_0241", stage: "lora", substage: null, version_id: null,
    type: "activity", level: "INFO", step: null, total: null, message: "", metrics: null, ...extra,
  } as StreamEvent;
}

function job(extra: Partial<Job> = {}): Job {
  return {
    id: "job_0241", kind: "train", state: "running",
    stages: [{ name: "encode", config: {} }, { name: "lora", config: { accumulate: 2, rank: 8 } }],
    ...extra,
  } as unknown as Job;
}

describe("SCR-04, an image LoRA", () => {
  test("test_IMG_1_2_the_run_is_read_from_its_events", () => {
    const d = deriveLora([
      event({ substage: "setup", metrics: { trainable_parameters: 1594368, total_steps: 7893 } }),
      event({ substage: "validate", metrics: { base_val_loss: 0.1162 } }),
      event({ type: "stage_progress", substage: "train", step: 250, total: 7893, metrics: { loss: 0.13, learning_rate: 1e-4, update_s: 1.1, vram_headroom_mb: 1900 } }),
      event({ substage: "validate", metrics: { val_loss: 0.1139, base_val_loss: 0.1162, step: 500 } }),
      event({ substage: "checkpoint", metrics: { step: 500 } }),
      event({ substage: "samples", metrics: { sample_step: 0 } }),
      event({ substage: "samples", metrics: { sample_step: 500 } }),
      event({ stage: "encode", substage: "validate", metrics: { val_loss: 9 } }),
    ]);
    expect(d.base).toBe(0.1162);
    expect(d.val).toEqual([[0, 0.1162], [500, 0.1139]]);
    expect(d.train).toEqual([[250, 0.13]]);
    expect([d.trainable, d.totalSteps, d.checkpointStep, d.headroomMb]).toEqual([1594368, 7893, 500, 1900]);
    expect(d.sampleSteps).toEqual([0, 500]);
    expect(stepSeconds(job(), d)).toBeCloseTo(0.55);
  });

  test("test_IMG_1_2_an_out_of_memory_run_suggests_one_setting", () => {
    const failed = (action: string) => job({ state: "failed", error: { code: "gpu_oom", reason: "x", suggested_action: action } });
    expect(loraSuggestion(failed("Train with batch_size 1 (it was 2)."))).toEqual({ field: "batch_size", value: 1 });
    expect(loraSuggestion(failed("Train with rank 4 (it was 8)."))).toEqual({ field: "rank", value: 4 });
    expect(loraSuggestion(failed("Stop other work on the GPU, or train remotely with a bundle (IMG-1.4)."))).toBeNull();
    expect(trainingModel(job())).toBe("Image LoRA");
  });
});

describe("SCR-11, the before/after report", () => {
  const m = (low: number, high: number, d: number) => ({ pairs: 200, base_mean: 0.6, lora_mean: 0.6 + d, mean_difference: d, ci_low: low, ci_high: high, better: 1, same: 0, worse: 1 });
  test("test_IMG_1_3_the_interval_is_said_in_words", () => {
    expect(verdict(m(-0.0021, 0.0017, -0.0002), "prompt")).toBe("No clear change: zero is inside the interval.");
    expect(verdict(m(0.0128, 0.0202, 0.0165), "photo")).toBe("Closer to the dataset’s photos.");
    expect(verdict(m(-0.02, -0.01, -0.015), "prompt")).toBe("Further from the prompts.");
  });

  test("test_IMG_1_3_both_sides_share_one_axis", () => {
    const h = bins([0.5, 0.6, 0.7], [0.55, 0.7, 0.7], 4);
    expect(h.edges).toHaveLength(5);
    expect(h.base.reduce((a, b) => a + b, 0)).toBe(3);
    expect(h.lora.reduce((a, b) => a + b, 0)).toBe(3);
    expect(h.lora[3]).toBe(2);
  });
});
