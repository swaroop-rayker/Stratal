import { expect, test } from "vitest";

import type { StreamEvent } from "../../api/client";
import { deriveTraining } from "./Training";

function ev(partial: Partial<StreamEvent>): StreamEvent {
  return {
    id: 1,
    event_uid: `ev_${Math.random().toString(36).slice(2)}`,
    ts: "2026-12-29T10:00:00Z",
    level: "INFO",
    job_id: "job_m19",
    stage: "train",
    substage: "train",
    version_id: null,
    type: "stage_progress",
    step: 1,
    total: 100,
    message: "",
    reason: null,
    suggested_action: null,
    attempt: 1,
    metrics: {},
    ...partial,
  };
}

test("test_RUN_1_19_derive_training_captures_detection_and_segmentation_metrics", () => {
  const det = deriveTraining([
    ev({ step: 10, substage: "train", metrics: { loss: 1.4, loss_cls: 0.6, loss_box: 0.5, loss_ctr: 0.3 } }),
    ev({ step: 20, substage: "validate", metrics: { epoch: 1, val_loss: 1.1, val_map50: 0.42 } }),
  ]);
  expect(det.m19?.kind).toBe("detection");
  expect(det.m19?.lossCls).toBeCloseTo(0.6);
  expect(det.m19?.valMap50).toBeCloseTo(0.42);
  expect(det.score?.key).toBe("map50");

  const seg = deriveTraining([
    ev({ step: 10, substage: "train", metrics: { loss: 0.9, loss_ce: 0.5, loss_dice: 0.4 } }),
    ev({ step: 20, substage: "validate", metrics: { epoch: 1, val_loss: 0.7, val_miou: 0.63 } }),
  ]);
  expect(seg.m19?.kind).toBe("segmentation");
  expect(seg.m19?.lossCe).toBeCloseTo(0.5);
  expect(seg.m19?.valMiou).toBeCloseTo(0.63);
  expect(seg.score?.key).toBe("miou");
});

test("test_RUN_1_20_derive_training_captures_clip_and_captioner_metrics", () => {
  const dual = deriveTraining([
    ev({ step: 10, substage: "train", metrics: { loss: 2.1, temperature: 14.3 } }),
    ev({
      step: 20,
      substage: "validate",
      metrics: { epoch: 1, val_loss: 1.8, val_i2t_r1: 0.35, val_i2t_r5: 0.68, val_t2i_r1: 0.32, val_t2i_r5: 0.65 },
    }),
  ]);
  expect(dual.m19?.kind).toBe("multimodal_dual");
  expect(dual.m19?.temperature).toBeCloseTo(14.3);
  expect(dual.m19?.valI2tR1).toBeCloseTo(0.35);
  expect(dual.m19?.valT2iR5).toBeCloseTo(0.65);

  const cap = deriveTraining([
    ev({ step: 20, substage: "validate", metrics: { epoch: 1, val_loss: 2.3, val_perplexity: 9.97 } }),
  ]);
  expect(cap.m19?.kind).toBe("multimodal_caption");
  expect(cap.m19?.valPerplexity).toBeCloseTo(9.97);
});

test("test_RUN_1_22_derive_training_captures_hybrid_vlm_metrics", () => {
  const hyb = deriveTraining([
    ev({ step: 5, substage: "train", metrics: { loss: 2.2, loss_text: 2.2, text_mix_ratio: 0.5 } }),
    ev({ step: 10, substage: "train", metrics: { loss: 2.5, loss_vision: 2.5, text_mix_ratio: 0.5 } }),
    ev({
      step: 20,
      substage: "validate",
      metrics: {
        epoch: 1,
        val_loss: 2.3,
        val_text_bpb: 1.482,
        val_vision_loss: 2.341,
        text_mix_ratio: 0.5,
      },
    }),
  ]);
  expect(hyb.m19?.kind).toBe("multimodal_hybrid");
  expect(hyb.m19?.lossText).toBeCloseTo(2.2);
  expect(hyb.m19?.lossVision).toBeCloseTo(2.5);
  expect(hyb.m19?.valTextBpb).toBeCloseTo(1.482);
  expect(hyb.m19?.valVisionLoss).toBeCloseTo(2.341);
  expect(hyb.m19?.textMixRatio).toBeCloseTo(0.5);
  expect(hyb.score?.key).toBe("text_bpb");
});
