// SCR-04 v2 (M8, mockup SCR-04v2_v1): what the job view derives from a training run's events
// (RUN-1.3, RUN-1.6, RUN-1.8, RUN-1.9), and the epochs strip and banners drawn from it.
import { render, screen } from "@testing-library/react";
import { describe, expect, test } from "vitest";

import type { Job, JobStage, StreamEvent } from "../../api/client";
import { BenchPanel, deriveTraining, Epochs, StateBanner, TrainingCharts } from "./Training";

let uid = 0;
function event(extra: Partial<StreamEvent>): StreamEvent {
  uid += 1;
  return {
    id: uid, event_uid: `e${String(uid)}`, ts: "2026-11-18T10:00:00Z", job_id: "job_0031", stage: "train",
    substage: null, version_id: null, type: "activity", level: "INFO", step: null, total: null, message: "",
    metrics: null, reason: null, suggested_action: null, attempt: 1, ...extra,
  };
}

const progress = (step: number, loss: number) =>
  event({ type: "stage_progress", substage: "train", step, total: 60, message: `step ${String(step)}`, metrics: { loss, accuracy: 0.5, learning_rate: 0.001, grad_norm: 2, step_ms: 12, samples_per_s: 10000 } });
const validate = (epoch: number) =>
  event({ substage: "validate", message: `Epoch ${String(epoch)}`, metrics: { epoch, train_loss: 1, train_accuracy: 0.6, val_loss: 0.9, val_accuracy: 0.55 + epoch / 100 } });
const checkpoint = (step: number, message: string) => event({ substage: "checkpoint", message, metrics: { checkpoint_step: step, checkpoint_bytes: 3_400_000 } });

const run = [
  event({ substage: "device", message: "Benchmarking devices: 20 steps on each", metrics: { device_benchmark_steps: 20 } }),
  event({ substage: "device", message: "Benchmarked the GPU: 12.0 ms per step", metrics: { device_gpu_step_ms: 12 } }),
  event({ substage: "device", message: "Benchmarked the CPU: 41.0 ms per step", metrics: { device_cpu_step_ms: 41 } }),
  event({ substage: "device", message: "Device auto: the GPU is faster", metrics: { device_choice: "gpu", device_gpu_step_ms: 12, device_cpu_step_ms: 41, device_benchmark_cached: 0 } }),
  progress(10, 2.1), progress(20, 1.8), validate(1), checkpoint(20, "Saving checkpoint at the end of epoch 1 (3.3 MB, 24 ms)"),
  progress(30, 1.5), progress(40, 1.3), validate(2), checkpoint(40, "Saving checkpoint at the end of epoch 2 (3.3 MB, 24 ms)"),
  progress(45, 1.2),
  event({ stage: null, type: "action", level: "WARN", message: "GPU at 84 °C: pausing", metrics: { code: "thermal_pause", gpu_temp_c: 84 } }),
  checkpoint(45, "Saving checkpoint in epoch 3, step 5 (3.3 MB, 22 ms)"),
  event({ stage: null, type: "job_state", ts: "2026-11-18T10:31:00Z", message: "Job running → paused", metrics: { from: "running", to: "paused", actor: "supervisor" } }),
];

function trainJob(state: Job["state"], extra: Partial<Job> = {}): Job {
  const stage: JobStage = {
    idx: 0, name: "train", queue: "gpu", status: state === "paused" ? "paused" : "running", config: { model: { name: "small_cnn" }, epochs: 3 },
    input_version_id: "ds_f8e67211dd94", output_version_id: null, cache_hit: false, step: 45, total: 60, throughput: null,
    eta_seconds: null, activity: "Epoch 3/3 · step 5/20", metrics: { epoch: 3 }, peaks: null, started_at: "2026-11-18T10:00:00Z",
    finished_at: null, error: null,
  };
  return {
    id: "job_0031", kind: "train", state, desired_state: null, attempt: 1, dataset: "cifar10", current_stage: "train",
    output_version_id: null, error: null, summary: null, created_at: "2026-11-18T10:00:00Z", started_at: "2026-11-18T10:00:00Z",
    finished_at: null, stages: [stage], ...extra,
  };
}

describe("SCR-04 v2 training", () => {
  test("test_RUN_1_10_a_fine_tunes_epoch_0_is_the_val_curves_start_not_an_epoch_done", () => {
    const zero = event({ substage: "validate", message: "Epoch 0, before training: val loss 0.7004", metrics: { epoch: 0, val_loss: 0.70038, val_accuracy: 0.84035, parent_val_loss: 0.70038 } });
    const data = deriveTraining([zero, progress(10, 0.6), validate(1)]);

    expect(data.baseline).toMatchObject({ epoch: 0, valLoss: 0.70038 });
    expect(data.epochs.map((e) => e.epoch)).toEqual([1]);
  });

  test("test_RUN_1_8_the_score_tile_shows_the_runs_own_metric_accuracy_or_rmse", () => {
    const step = (n: number, m: Record<string, number>) => event({ type: "stage_progress", substage: "train", step: n, total: 60, message: "", metrics: { loss: 0.5, ...m } });
    const regression = [step(10, { rmse: 3.14774 }), event({ substage: "validate", message: "", metrics: { epoch: 1, train_loss: 0.4, train_rmse: 1.16198, val_loss: 0.3, val_rmse: 1.11538 } })];
    const data = deriveTraining(regression);
    expect(data.score?.key).toBe("rmse");
    expect(data.steps[0]?.score).toBe(3.14774);
    expect(data.epochs[0]).toMatchObject({ trainScore: 1.16198, valScore: 1.11538 });
    render(<TrainingCharts job={trainJob("completed")} data={data} />);
    expect(screen.getByText("RMSE")).toBeTruthy();
    expect(screen.getByText("3.148")).toBeTruthy();
    expect(screen.getByText("1.115")).toBeTruthy();
    expect(screen.queryByText("Accuracy")).toBeNull();

    // Classification keeps accuracy in %; a run reporting both picks accuracy (SCORES' order).
    const both = deriveTraining([step(10, { accuracy: 0.5, rmse: 2 }), validate(1)]);
    expect(both.score?.key).toBe("accuracy");
    expect(both.epochs[0]?.valScore).toBeCloseTo(0.56);
  });

  test("test_RUN_1_8_steps_epochs_checkpoints_pauses_and_the_benchmark_come_from_the_events", () => {
    const data = deriveTraining(run);

    expect(data.steps.map((s) => s.step)).toEqual([10, 20, 30, 40, 45]);
    expect(data.steps[0]?.loss).toBe(2.1);
    expect(data.epochs.map((e) => e.epoch)).toEqual([1, 2]);
    expect(data.checkpoints).toEqual([
      { step: 20, epoch: 1, atEpochEnd: true },
      { step: 40, epoch: 2, atEpochEnd: true },
      { step: 45, epoch: 3, atEpochEnd: false },
    ]);
    expect(data.pauses).toEqual([{ afterEpoch: 2, heat: true, at: "2026-11-18T10:31:00Z", temperature: 84 }]);
    expect(data.bench).toEqual({ gpu: 12, cpu: 41, choice: "gpu", cached: false });
  });

  test("test_RUN_1_3_the_epochs_strip_marks_checkpoints_and_the_kept_one", () => {
    render(<Epochs job={trainJob("paused", { pause_reason: "thermal" })} data={deriveTraining(run)} />);

    const items = screen.getAllByRole("listitem").map((i) => i.getAttribute("aria-label"));
    expect(items).toEqual([
      "Epoch 1: completed, checkpoint removed",
      "Epoch 2: completed, checkpoint removed",
      "Paused for heat at 10:31:00",
      "Epoch 3: pending, checkpoint kept",
    ]);
  });

  test("test_RUN_1_6_the_heat_banner_says_the_limits_and_the_temperature_now", () => {
    render(
      <StateBanner job={trainJob("paused", { pause_reason: "thermal" })} data={deriveTraining(run)} now={Date.now()} gpuTemp={79.4} limits={{ pause: 83, resume: 75 }} />,
    );

    expect(screen.getByRole("status")).toHaveTextContent("Paused for heat: the GPU reached 84 °C (limit 83 °C)");
    expect(screen.getByRole("status")).toHaveTextContent("It resumes by itself below 75 °C; it is 79 °C now.");
  });

  test("test_RUN_1_9_the_benchmark_panel_shows_the_gpu_measured_while_the_cpu_runs", () => {
    render(<BenchPanel bench={{ gpu: 9, cpu: null, choice: null, cached: false }} />);

    expect(screen.getByRole("status", { name: "Device benchmark" })).toHaveTextContent("GPU9 ms/stepCPUmeasuring…");
  });

  test("test_BUILD_2_9_AC1_per_output_losses_and_total_loss_render_on_scr04", () => {
    const multi = [
      event({
        type: "stage_progress",
        substage: "train",
        step: 10,
        total: 40,
        message: "step 10",
        metrics: {
          loss: 2.35,
          loss_lm_head: 3.1,
          loss_match: 0.8,
          learning_rate: 0.001,
          grad_norm: 1.5,
          step_ms: 20,
          samples_per_s: 160,
        },
      }),
      event({
        substage: "validate",
        message: "Epoch 1",
        metrics: {
          epoch: 1,
          train_loss: 2.35,
          val_loss: 2.1,
          train_loss_lm_head: 3.1,
          val_loss_lm_head: 2.8,
          train_loss_match: 0.8,
          val_loss_match: 0.7,
        },
      }),
    ];
    const data = deriveTraining(multi);
    expect(data.lossNames).toEqual(["lm_head", "match"]);
    expect(data.steps[0]?.losses).toEqual({ lm_head: 3.1, match: 0.8 });
    expect(data.epochs[0]?.valLosses).toEqual({ lm_head: 2.8, match: 0.7 });

    render(<TrainingCharts job={trainJob("running")} data={data} />);
    const region = screen.getByRole("region", { name: "Per-output losses" });
    expect(region).toHaveTextContent("loss_lm_head");
    expect(region).toHaveTextContent("loss_match");
    expect(region).toHaveTextContent("2.800");
    expect(region).toHaveTextContent("0.700");
  });
});
