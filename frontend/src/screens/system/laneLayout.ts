// The lanes' measures, apart from Lanes.tsx so that reading them does not load the chart
// library (ADR-0028 rule 37).
export const LANE_H = 56;
export const LANE_GAP = 8;
export const AXIS_H = 20;

export function lanesHeight(lanes: number): number {
  return lanes * (LANE_H + LANE_GAP) + AXIS_H;
}
