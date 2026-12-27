/**
 * Experimental proxy to the local Python FastAPI hybrid backend (P1.0).
 *
 * The Python backend must never be exposed publicly. This proxy is the only
 * bridge used by the experimental frontend panel:
 *  - disabled by default (`AVTOBOT_HYBRID_ENABLED`), so production behaviour is
 *    unchanged;
 *  - forwards only the fixed /v3 endpoints;
 *  - adds the server-side `X-API-Key` (never sent to the browser);
 *  - forwards the browser's `X-Assessment-Token` for ownership checks;
 *  - returns sanitized errors only.
 */
import { Readable } from "node:stream";
import type { Express, Request, Response } from "express";

const TRUTHY = new Set(["1", "true", "yes", "on"]);
const ASSESSMENT_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

function paramAssessmentId(req: Request): string {
  const raw = req.params.assessmentId;
  const value = Array.isArray(raw) ? raw[0] : raw;
  return typeof value === "string" && ASSESSMENT_ID_RE.test(value) ? value : "";
}
const IDLE_TIMEOUT_MS = 200_000;

function backendBase(): string {
  const raw = (process.env.AVTOBOT_PYTHON_URL || "http://127.0.0.1:8000").trim();
  if (/^https?:\/\//i.test(raw)) {
    return raw.replace(/\/+$/, "");
  }
  return "http://127.0.0.1:8000";
}

export function hybridEnabledOnServer(): boolean {
  return TRUTHY.has((process.env.AVTOBOT_HYBRID_ENABLED || "").trim().toLowerCase());
}

function upstreamHeaders(req: Request, extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = { ...extra };
  const apiKey = (process.env.AVTOBOT_HYBRID_API_KEY || "").trim();
  if (apiKey) {
    headers["X-API-Key"] = apiKey;
  }
  const token = req.headers["x-assessment-token"];
  if (typeof token === "string" && token.length > 0 && token.length <= 256) {
    headers["X-Assessment-Token"] = token;
  }
  return headers;
}

type FetchFailure = { kind: "timeout" | "unavailable" };

function classifyFetchError(error: unknown): FetchFailure {
  const name = (error as { name?: string } | null)?.name;
  if (name === "TimeoutError" || name === "AbortError") {
    return { kind: "timeout" };
  }
  return { kind: "unavailable" };
}

async function readUpstreamText(upstream: globalThis.Response): Promise<string> {
  try {
    return await upstream.text();
  } catch {
    return "";
  }
}

function sendUpstream(
  res: Response,
  upstream: globalThis.Response,
  text: string,
  copyRetryAfter = false,
): void {
  res.status(upstream.status);
  const contentType = upstream.headers.get("content-type");
  if (contentType) {
    res.setHeader("Content-Type", contentType);
  }
  if (copyRetryAfter) {
    const retryAfter = upstream.headers.get("retry-after");
    if (retryAfter && /^\d{1,5}$/.test(retryAfter)) {
      res.setHeader("Retry-After", retryAfter);
    }
  }
  res.send(text);
}

function failureResponse(res: Response, failure: FetchFailure): void {
  if (failure.kind === "timeout") {
    res.status(504).json({ detail: "python_backend_timeout" });
  } else {
    res.status(502).json({ detail: "python_backend_unavailable" });
  }
}

export function registerHybridProxy(app: Express): void {
  // Status: cheap, never exposes backend credentials.
  app.get("/api/hybrid/status", async (_req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) {
      res.json({
        enabled: false,
        backend_available: false,
        allowed_modes: [],
        external_ai_enabled: false,
        legacy_default_unchanged: true,
      });
      return;
    }
    try {
      const upstream = await fetch(`${backendBase()}/v3/status`, {
        method: "GET",
        signal: AbortSignal.timeout(3000),
      });
      const text = await readUpstreamText(upstream);
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(text) as Record<string, unknown>;
      } catch {
        body = {};
      }
      if (!upstream.ok) {
        res.status(upstream.status === 503 ? 200 : upstream.status).json({
          enabled: true,
          backend_available: false,
          allowed_modes: [],
          external_ai_enabled: false,
          legacy_default_unchanged: true,
        });
        return;
      }
      res.json({ ...body, backend_available: true });
    } catch (error) {
      if (classifyFetchError(error).kind === "timeout") {
        res.json({
          enabled: true,
          backend_available: false,
          allowed_modes: [],
          external_ai_enabled: false,
          legacy_default_unchanged: true,
        });
        return;
      }
      res.json({
        enabled: true,
        backend_available: false,
        allowed_modes: [],
        external_ai_enabled: false,
        legacy_default_unchanged: true,
      });
    }
  });

  // Create assessment: raw multipart stream forwarded as-is (original bytes
  // preserved for SHA256 demo cache matching).
  app.post("/api/hybrid/assessment", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) {
      res.status(503).json({ detail: "hybrid_experimental_disabled" });
      return;
    }
    const contentType = req.headers["content-type"];
    if (typeof contentType !== "string" || !contentType.toLowerCase().startsWith("multipart/form-data")) {
      res.status(415).json({ detail: "multipart_form_data_required" });
      return;
    }
    try {
      const headers = upstreamHeaders(req, { "Content-Type": contentType });
      const contentLength = req.headers["content-length"];
      if (typeof contentLength === "string") {
        headers["Content-Length"] = contentLength;
      }
      const upstream = await fetch(`${backendBase()}/v3/assessment`, {
        method: "POST",
        headers,
        body: Readable.toWeb(req) as unknown as BodyInit,
        // @ts-expect-error Node fetch requires duplex for streamed bodies.
        duplex: "half",
        signal: AbortSignal.timeout(IDLE_TIMEOUT_MS),
      });
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) {
      failureResponse(res, classifyFetchError(error));
    }
  });

  // Read assessment (owner token required, forwarded to Python).
  app.get("/api/hybrid/assessment/:assessmentId", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) {
      res.status(503).json({ detail: "hybrid_experimental_disabled" });
      return;
    }
    const assessmentId = paramAssessmentId(req);
    if (!assessmentId) {
      res.status(404).json({ detail: "assessment_not_found" });
      return;
    }
    try {
      const upstream = await fetch(
        `${backendBase()}/v3/assessment/${encodeURIComponent(assessmentId)}`,
        {
          method: "GET",
          headers: upstreamHeaders(req),
          signal: AbortSignal.timeout(IDLE_TIMEOUT_MS),
        },
      );
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) {
      failureResponse(res, classifyFetchError(error));
    }
  });

  // Pricing estimate (experimental, flag-gated in Python).
  app.get("/api/hybrid/assessment/:assessmentId/pricing", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) { res.status(503).json({ detail: "hybrid_experimental_disabled" }); return; }
    const assessmentId = paramAssessmentId(req);
    if (!assessmentId) { res.status(404).json({ detail: "assessment_not_found" }); return; }
    try {
      const upstream = await fetch(`${backendBase()}/v3/assessment/${encodeURIComponent(assessmentId)}/pricing`, { method: "GET", headers: upstreamHeaders(req), signal: AbortSignal.timeout(IDLE_TIMEOUT_MS) });
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) { failureResponse(res, classifyFetchError(error)); }
  });

  app.post("/api/hybrid/assessment/:assessmentId/manual-price", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) { res.status(503).json({ detail: "hybrid_experimental_disabled" }); return; }
    const assessmentId = paramAssessmentId(req);
    if (!assessmentId) { res.status(404).json({ detail: "assessment_not_found" }); return; }
    try {
      const upstream = await fetch(`${backendBase()}/v3/assessment/${encodeURIComponent(assessmentId)}/manual-price`, { method: "POST", headers: upstreamHeaders(req, { "Content-Type": "application/json" }), body: JSON.stringify(req.body ?? {}), signal: AbortSignal.timeout(IDLE_TIMEOUT_MS) });
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) { failureResponse(res, classifyFetchError(error)); }
  });

  app.delete("/api/hybrid/assessment/:assessmentId/manual-price/:manualPriceId", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) { res.status(503).json({ detail: "hybrid_experimental_disabled" }); return; }
    const assessmentId = paramAssessmentId(req);
    const raw = req.params.manualPriceId;
    const manualPriceId = Array.isArray(raw) ? raw[0] : raw;
    if (!assessmentId || typeof manualPriceId !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(manualPriceId)) { res.status(404).json({ detail: "not_found" }); return; }
    try {
      const upstream = await fetch(`${backendBase()}/v3/assessment/${encodeURIComponent(assessmentId)}/manual-price/${encodeURIComponent(manualPriceId)}`, { method: "DELETE", headers: upstreamHeaders(req), signal: AbortSignal.timeout(IDLE_TIMEOUT_MS) });
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) { failureResponse(res, classifyFetchError(error)); }
  });

  // Per-detail repair/replace/diagnostics scenario selection (flag + token gated).
  app.post("/api/hybrid/assessment/:assessmentId/scenario-selection", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) { res.status(503).json({ detail: "hybrid_experimental_disabled" }); return; }
    const assessmentId = paramAssessmentId(req);
    if (!assessmentId) { res.status(404).json({ detail: "assessment_not_found" }); return; }
    try {
      const upstream = await fetch(`${backendBase()}/v3/assessment/${encodeURIComponent(assessmentId)}/scenario-selection`, { method: "POST", headers: upstreamHeaders(req, { "Content-Type": "application/json" }), body: JSON.stringify(req.body ?? {}), signal: AbortSignal.timeout(IDLE_TIMEOUT_MS) });
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) { failureResponse(res, classifyFetchError(error)); }
  });

  // Human-in-the-loop review action.
  app.post("/api/hybrid/assessment/:assessmentId/review", async (req: Request, res: Response) => {
    if (!hybridEnabledOnServer()) {
      res.status(503).json({ detail: "hybrid_experimental_disabled" });
      return;
    }
    const assessmentId = paramAssessmentId(req);
    if (!assessmentId) {
      res.status(404).json({ detail: "assessment_not_found" });
      return;
    }
    try {
      const upstream = await fetch(
        `${backendBase()}/v3/assessment/${encodeURIComponent(assessmentId)}/review`,
        {
          method: "POST",
          headers: upstreamHeaders(req, { "Content-Type": "application/json" }),
          body: JSON.stringify(req.body ?? {}),
          signal: AbortSignal.timeout(IDLE_TIMEOUT_MS),
        },
      );
      const text = await readUpstreamText(upstream);
      sendUpstream(res, upstream, text, true);
    } catch (error) {
      failureResponse(res, classifyFetchError(error));
    }
  });
}
