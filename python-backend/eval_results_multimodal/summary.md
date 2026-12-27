# P0.7 multimodal benchmark — machine summary

**Live Vision LLM run: NOT RUN** — no fresh free key was provided; existing legacy env keys were not used. Mode A below is real CV output; offline mock results are plumbing self-test only and NOT model quality.

## Provider research snapshot (2026-12-26)

| Provider | Free confirmed | P0.7 status |
|---|---|---|
| Google AI Studio / Gemini API | True | eligible_free_with_new_key |
| OpenRouter | True | eligible_free_with_new_key |
| Hugging Face Inference Providers | False | excluded_not_free |
| Mistral AI / Pixtral | False | excluded_not_free |
| Alibaba Cloud Model Studio (Qwen VL) | False | excluded_free_quota_auto_billing_risk |
| Groq | False | excluded_no_free_vision_model_in_snapshot |

### OpenRouter free image-input text-output models (public API snapshot)

| Model ID | Context | Inputs | structured_outputs | response_format |
|---|---:|---|---|---|
| `particle-ai/particle-1:free` | 1048576 | text,image | True | True |
| `nvidia/nemotron-3.5-super-vl:free` | 1000000 | text,image,video | True | True |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 256000 | text,audio,image,video | False | False |
| `google/gemma-4-26b-a4b-it:free` | 262144 | image,text,video | False | True |
| `google/gemma-4-31b-it:free` | 262144 | image,text,video | False | True |
| `openrouter/free` | 200000 | text,image | True | True |

## Mode A — real CV pipeline baseline on dev14

- Images: 14/14; TP/FP/TN/FN = 12/1/1/0
- Image-level P/R/F1/FPR = 0.923 / 1.000 / 0.960 / 0.500
- GT damages: 15; full(type+part) match 5/15 (0.333); type-any match 15; part-any match 6; missed full 10
- Predictions: 33 total, 15 matched, 18 unmatched/extra, 1 on clean images
- Latency avg/median/p95 ms: 12742.23 / 11595.78 / 16346.05; API requests: 0; tokens: n/a

### Per-image Mode A

| Image | GT | CV pred | CV n | GT n | full | type | part | extra | statuses |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| adqval_vehide_02012020_103156image673083 | True | True | 3 | 1 | 0 | 1 | 0 | 2 | {'probable': 3} |
| adqval_vehide_06012020_092915image418111 | True | True | 1 | 1 | 0 | 1 | 0 | 0 | {'probable': 1} |
| adqval_vehide_14012020_161902image417059 | True | True | 3 | 1 | 0 | 1 | 0 | 2 | {'probable': 2, 'ambiguous': 1} |
| adqval_vehide_17012020_110057image668422 | True | True | 1 | 1 | 0 | 1 | 0 | 0 | {'ambiguous': 1} |
| adqval_vehide_31012020_083907image520779 | True | True | 3 | 1 | 0 | 1 | 0 | 2 | {'unassigned': 3} |
| drbimmer_F_Normal_FN_101 | False | True | 1 | 0 | 0 | 0 | 0 | 1 | {'probable': 1} |
| drbimmer_R_Normal_RN_101 | False | False | 0 | 0 | 0 | 0 | 0 | 0 | {} |
| hard_existing_damage_01009 | True | True | 6 | 2 | 0 | 2 | 0 | 4 | {'unassigned': 4, 'ambiguous': 2} |
| ind_FB_1 | True | True | 3 | 2 | 2 | 2 | 2 | 1 | {'probable': 3} |
| ind_FC_1 | True | True | 3 | 2 | 1 | 2 | 1 | 1 | {'probable': 3} |
| ind_RB_1 | True | True | 2 | 1 | 0 | 1 | 1 | 1 | {'probable': 1, 'ambiguous': 1} |
| ind_RC_1 | True | True | 3 | 1 | 1 | 1 | 1 | 2 | {'probable': 2, 'unassigned': 1} |
| vehide_02012020_135519image932094 | True | True | 3 | 1 | 1 | 1 | 1 | 2 | {'probable': 2, 'ambiguous': 1} |
| vehide_27102020_150009image94508 | True | True | 1 | 1 | 0 | 1 | 0 | 0 | {'ambiguous': 1} |

## Offline mock plumbing self-test (NOT quality)

- A: valid=14/14, TP/FP/TN/FN=12/1/1/0, P/R/F1=0.923/1.000/0.960, is_mock=False
- B: valid=14/14, TP/FP/TN/FN=0/0/0/0, P/R/F1=—/—/—, is_mock=True
- C: valid=14/14, TP/FP/TN/FN=12/1/1/0, P/R/F1=0.923/1.000/0.960, is_mock=True
- D: valid=14/14, TP/FP/TN/FN=12/1/1/0, P/R/F1=0.923/1.000/0.960, is_mock=True
- E: processed=14, skipped=1, api_requests=13, candidates=33

Mock rule: B returns uncertain; C/D copy CV; E returns uncertain verdicts. This validates adapter/prompts/metrics/anchoring plumbing and MUST NOT be cited as model quality.

## Final holdout

- 40 reserved images (disjoint from dev14); status=pending_manual_annotation; metrics not computed until manual annotation is completed.
