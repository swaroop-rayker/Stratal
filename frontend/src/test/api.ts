// Test helper: answer the API's fetches by path from fixtures, without a server.
import { vi } from "vitest";

// JSON to answer with, a Response, or a function of the request URL (and JSON body) giving either.
type Answer = unknown;

/** Stub fetch: the first route whose path matches (exactly, or as a prefix ending in "*")
 * answers; a Response is returned as is, anything else as JSON 200. Unknown paths are 404. */
export function stubApi(routes: Record<string, Answer>) {
  const calls: { method: string; url: URL; body: unknown }[] = [];
  const fetch = vi.fn(async (input: Request | string | URL, init?: RequestInit) => {
    const isReq = typeof input === "object" && !(input instanceof URL);
    const rawUrl = isReq ? input.url : input.toString();
    const url = new URL(rawUrl, "http://localhost");
    const method = (isReq ? input.method : (init?.method ?? "GET")).toUpperCase();
    let body: unknown;
    if (method !== "GET") {
      if (isReq) {
        body = await input.clone().json().catch(() => undefined);
      } else if (typeof init?.body === "string") {
        try { body = JSON.parse(init.body) as unknown; } catch { body = undefined; }
      }
    }
    calls.push({ method, url, body });
    const key = Object.keys(routes).find((path) =>
      path.endsWith("*") ? url.pathname.startsWith(path.slice(0, -1)) : url.pathname === path,
    );
    if (key === undefined) {
      return Response.json({ code: "not_found", detail: `no fixture for ${url.pathname}` }, { status: 404 });
    }
    const answer = routes[key];
    const value = typeof answer === "function" ? (answer as (u: URL, b: unknown) => unknown)(url, body) : answer;
    return value instanceof Response ? value.clone() : Response.json(value); // a body is read once
  });
  vi.stubGlobal("fetch", fetch);
  return calls;
}

export const emptyList = { items: [], next_cursor: null, counts: {} };
