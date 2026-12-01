import "@testing-library/jest-dom/vitest";

import { cleanup, configure } from "@testing-library/react";
import { afterEach } from "vitest";

// The default wait is 1 s of wall clock. With the laptop's cores busy a screen can take
// longer to render, and any `findBy` then failed (seen 2026-12-01: 4 and 7 failures in two
// runs beside 16 busy loops). A wait that succeeds still ends at once.
configure({ asyncUtilTimeout: 8_000 });

// Vitest runs without globals, so Testing Library cannot clean up by itself.
afterEach(() => {
  cleanup();
});
