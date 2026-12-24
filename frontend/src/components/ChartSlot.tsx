// The place a chart loads into (ADR-0028 rule 37, UI-2.1). The chart library is about 600
// files under the dev server and pre-bundling it does not fit that container's memory, so
// chart components are loaded with React.lazy when the first one is shown. Until then the
// slot holds a skeleton of the chart's own height, so nothing moves. A load that fails says so
// here; the screen around it keeps working.
import { Component, type ReactNode, Suspense } from "react";

class ChartBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  override state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  override render() {
    if (!this.state.failed) return this.props.children;
    return <p className="note" role="alert">The chart could not be shown. Reload the page to try again.</p>;
  }
}

export function ChartSlot({ height, children }: { height: number; children: ReactNode }) {
  return (
    <ChartBoundary>
      <Suspense fallback={<span className="skeleton" data-testid="chart-loading" style={{ display: "block", height }} />}>
        {children}
      </Suspense>
    </ChartBoundary>
  );
}
