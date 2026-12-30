# AvtoBot AI / Car Estimator

> **Work in Progress | Research & Development**
>
> An experimental AI-assisted vehicle damage assessment and repair-cost estimation system. Active development; not production-ready. Outputs are preliminary and require professional human review. The live application is not currently offered as a finished product.

## Project overview

AvtoBot AI explores how computer vision, multimodal language models and deterministic business rules can be combined to assess vehicle damage from photos and prepare indicative repair estimates.

## Implemented and experimental components

- Image quality checks and computer-vision damage detection with ONNX model fusion.
- Multimodal model evaluation and evidence fusion, including confidence and uncertainty handling.
- Hybrid assessment workflow with LangGraph and human-in-the-loop review.
- Deterministic repair-cost calculation, manual price inputs, repair scenario selection and reactive recalculation with stale-result protection.
- React/TypeScript interface, Node.js API integration, Python/FastAPI backend, and automated backend tests.

The repository contains engineering reports, evaluation artifacts and development journals. Experimental components and pricing coverage remain subject to validation; model weights, provider credentials and local reference data are not required to be published with the source code.

## Documentation

- [Python backend and local development](python-backend/README.md)
- [Evidence fusion design](python-backend/P08_EVIDENCE_FUSION_DESIGN.md)
- [Repair-cost architecture](P12_REPAIR_COST_ARCHITECTURE.md)
- [Repair scenario selection and recalculation](P122B_SCENARIO_RECALC_REPORT.md)

## Status and limitations

This is an independently developed technical prototype and portfolio research project. It is not a certified appraisal tool or a substitute for professional inspection. Real-world validation, data access, pricing coverage and production deployment are ongoing work.
