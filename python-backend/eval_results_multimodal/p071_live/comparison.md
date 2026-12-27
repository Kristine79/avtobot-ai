# P0.7.1 live comparison (generated)

## Mode A — CV only (dev14, real baseline)
- P/R/F1/FPR: 0.9231/1.0/0.96/0.5; TP/FP/TN/FN=12/1/1/0
- GT full match 5/15; part-any 6/15; type-any 15/15; missed full 10; unmatched/extra 18
- Latency avg/median/p95 ms: 12742.23/11595.78/16346.05; API requests 0

## Gemini 3.8 Flash
| Mode | valid/total | P | R | F1 | FPR | full GT | type-any | part-any | missed | extra | valid JSON | valid schema | avg ms | requests | tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 6/14 | 0.8 | 1.0 | 0.8889 | 1.0 | 5/6 | 5/6 | 5/6 | 1 | 6 | 0.3529 | 0.3529 | 69677.55 | 17 | 17045 |
| C (partial) | 3/14 | 1.0 | 1.0 | 1.0 | 0.0 | 2/3 | 3/3 | 2/3 | 1 | 2 | 1.0 | 1.0 | 60343.33 | 3 | 12560 |
- Anchoring B: agreement_supported=1.0 agreement_unsupported=0.2727 llm_positive_rate=0.8333 delta_vs_B=None
- Anchoring C: agreement_supported=1.0 agreement_unsupported=0.5 llm_positive_rate=0.6667 delta_vs_B={'agreement_rate_unsupported_delta': 0.2273, 'agreement_rate_supported_delta': 0.0, 'llm_positive_rate_delta': -0.1666}

## Gemini 3.5 Flash-Lite
| Mode | valid/total | P | R | F1 | FPR | full GT | type-any | part-any | missed | extra | valid JSON | valid schema | avg ms | requests | tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 14/14 | 0.9167 | 1.0 | 0.9565 | 0.5 | 12/15 | 13/15 | 13/15 | 3 | 12 | 1.0 | 1.0 | 7179.71 | 14 | 31548 |
| C | 14/14 | 0.9091 | 0.9091 | 0.9091 | 0.5 | 10/15 | 12/15 | 11/15 | 5 | 10 | 0.9333 | 0.9333 | 7981.07 | 15 | 42643 |
- Anchoring B: agreement_supported=0.625 agreement_unsupported=0.4 llm_positive_rate=0.8571 delta_vs_B=None
- Anchoring C: agreement_supported=1.0 agreement_unsupported=0.4 llm_positive_rate=0.7857 delta_vs_B={'agreement_rate_unsupported_delta': 0.0, 'agreement_rate_supported_delta': 0.375, 'llm_positive_rate_delta': -0.0714}
