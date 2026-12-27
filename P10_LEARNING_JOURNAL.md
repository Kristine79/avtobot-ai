# P1.0 Learning Journal: AvtoBot AI Hybrid Integration

## Key Technical Decisions & Rationales

1. **Opt-in Feature Flagging**:
   - *Challenge*: Integrating an advanced multi-model pipeline without risking stability or altering default production behavior.
   - *Solution*: Designed `hybrid_config.py` with `AVTOBOT_HYBRID_ENABLED=0` by default. Production routes (`/v2`) remain untouched while new experimental logic lives in `/v3`.

2. **Raw Binary Streaming for SHA256 Demo Matching**:
   - *Challenge*: Existing frontend image upload helpers compressed images to base64 data URLs, altering bytes and breaking exact SHA256 demo matching against pre-computed cache.
   - *Solution*: Built a raw `File` input handler in `hybrid-assessment-panel.tsx` and streamed multipart form-data as-is through Express proxy (`Node` fetch `duplex: "half"` + `Readable.toWeb`).

3. **Immutable HITL Audit Trail**:
   - *Challenge*: Allowing user corrections while ensuring AI evidence remains untampered for audit and debugging.
   - *Solution*: Stored raw model results separately in `hitl_store.py` and computed final claims via dynamic deep-copy replay of append-only user overrides.

4. **Model Memory Management**:
   - *Challenge*: Running multiple ONNX models (YOLO11, CarDD seg) on resource-constrained VPS (2–4 GB RAM).
   - *Solution*: Singleton pattern (`_CV_DETECTOR`) with thread locks prevents model reloading per request while keeping memory footprint predictable.

---

## Obstacles Overcome

- **TypeScript Type Safety in Proxy**: Resolved parameter type definitions for Express route params (`string | string[]`).
- **Review Endpoint Order**: Ensured authentication and enabled checks run before body validation to correctly return 401/503 rather than 422 on disabled/unauthenticated requests.
- **Pricing Prep Purity**: Excluded rejected candidate buckets from coarse operational prep to prevent invalid cost estimates.

---

## Future Recommendations
- Connect a validated pricing engine in P2.0 using the structured pricing-prep contracts.
- Expand test coverage for live Gemini API calls when production API keys are configured.
