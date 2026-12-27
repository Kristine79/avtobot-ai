# P1.0 Hybrid Integration Report: AvtoBot AI

## Executive Summary
P1.0 successfully delivers an opt-in, experimental hybrid integration connecting the existing Express + React frontend with the Python FastAPI backend and the Gemini-first multimodal pipeline (Strategy G, `p09.gemini_first_fusion.v1`). 

Production defaults remain strictly unchanged (`AVTOBOT_HYBRID_ENABLED=0`, legacy detector and endpoints continue to operate identically). When explicitly enabled, the system provides local computer vision, independent Vision LLM analysis, rigorous evidence fusion, human-in-the-loop (HITL) corrections, offline demo mode, and a pricing-prep contract.

---

## Architecture & Implementation Overview

1. **Feature Flagging & Configuration (`hybrid_config.py`)**:
   - `AVTOBOT_HYBRID_ENABLED`: default `0` (opt-in).
   - `AVTOBOT_ASSESSMENT_MODE`: `legacy`, `cv_only`, `hybrid`, `demo`.
   - Security controls: concurrency semaphores, request rate limiting, timeout guardrails, explicit CORS origins (wildcard `*` rejected).

2. **Backend Engine & LangGraph Orchestration (`hybrid_pipeline.py`, `workflow.py`)**:
   - LangGraph StateGraph (`build_hybrid_graph`) orchestrates: Quality Gate → Route (Request New Photo | Demo Evidence | CV Analysis | Parallel CV + Vision LLM) → Strategy G Evidence Fusion → Finalization.
   - Singleton model loading ensures ONNX sessions are loaded once and reused across requests without memory leaks.

3. **Human-in-the-Loop Store (`hitl_store.py`)**:
   - Immutable original AI evidence (`ai_result`) stored alongside append-only user corrections.
   - Computes final claims dynamically via deep-copy replay.
   - Enforces ownership verification via `X-Assessment-Token` SHA256 hashes.
   - Explicitly flags that user corrections are not expert ground truth and are never used for auto-training.

4. **Offline Demo Index (`demo_index.py`)**:
   - Keyed strictly by exact image SHA256 matching over P0.6 CV rows and P0.7.1 Gemini Mode B cache.
   - Returns explicit demo source markers; missing hashes yield controlled `demo_no_cached_evidence_for_image_sha256` failure without fallback to paid models.

5. **API Contract & Security (`hybrid_contract.py`, `app.py`, `server/hybridProxy.ts`)**:
   - Strict Pydantic v2 schemas (`p10.hybrid.v1`).
   - Server-side proxy keeps Python backend credentials and API keys completely out of browser reach.
   - Streaming multipart upload preserves raw binary bytes for exact SHA256 demo matching.

6. **Frontend Integration (`client/src/components/hybrid-assessment-panel.tsx`, `client/src/pages/home.tsx`)**:
   - Minimal experimental integration mounted in damage assessment mode when `AVTOBOT_HYBRID_ENABLED=1`.
   - Russian localization, heuristic confidence badges (never presented as calibrated probabilities), explicit consent checkbox for external LLM calls, and interactive HITL review buttons.

---

## Test Results & Quality Assurance

- **Python Pytest (`test_p10_hybrid.py`)**: **203 tests passed** (140 legacy + 63 new hybrid/HITL/demo/multimodal tests).
- **TypeScript Typecheck (`npm run check`)**: Clean across client/server code.
- **Frontend Production Build (`npm run build`)**: Successfully compiled in 22.76s.
- **Browser Validation (CDP Headless Edge)**:
   - Validated both desktop (`1280x900`) and mobile (`390x844`) viewports.
   - Zero console errors, zero failed network requests, zero horizontal layout overflow.
   - Successfully uploaded raw test image, ran offline demo assessment, verified primary/additional/conflict damage buckets, and submitted HITL confirmation.

---

## Security & npm Audit Summary

- **Security Scan**: No secrets, absolute paths, or unvalidated file inputs in code.
- **`npm audit` Analysis**:
   - Total vulnerabilities: 30 (5 critical, 13 high, 11 moderate, 1 low).
   - Production vulnerabilities: 17 (3 critical, 7 high, 7 moderate).
   - Critical production vulnerabilities reside in transitive dependencies (`form-data`, `request` via `node-telegram-bot-api`, `proxy-addr`). None are introduced by P1.0 code. No forced upgrades performed to maintain dependency stability.

---

## VPS Readiness Assessment
- **Memory Footprint**: Base uvicorn startup ~90 MB; peak memory under ONNX inference ~815 MB WS / 1.25 GB Private (fits comfortably within 2–4 GB RAM target VPS).
- **Startup Time**: ~5.2 seconds.
- **Concurrency**: Bounded via `AVTOBOT_MAX_CONCURRENT` (default 1, max 16) and thread pool executor timeouts.
