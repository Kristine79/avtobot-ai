# P0.6 Parts segmentation + Damage-to-Part mapping summary

## Overall (113 photos, Fusion C bbox-only damage mapping)

- Images: 113
- Avg detected car parts: 6.51
- Images with zero parts: 9
- Total part detections: 736
- Mapping status counts: {'probable': 70, 'unassigned': 65, 'ambiguous': 30}
- Needs review: 165
- Damaged images with any mapping: 62/83
- Damaged images with probable/confirmed mapping: 32/83
- Parts latency: {'n': 113, 'avg_ms': 1249.0, 'median_ms': 1164.3, 'p95_ms': 2161.3, 'min_ms': 692.0, 'max_ms': 3045.0}
- Fusion C + parts latency: {'n': 113, 'avg_ms': 12803.1, 'median_ms': 12225.7, 'p95_ms': 16571.3, 'min_ms': 9831.7, 'max_ms': 19038.4}

## Splits

- existing_65: avg parts 4.54, zero-part images 9, mapping {'probable': 29, 'unassigned': 59, 'ambiguous': 18}
- independent_48: avg parts 9.19, zero-part images 0, mapping {'probable': 41, 'ambiguous': 12, 'unassigned': 6}

## Manual annotation subset

### Fusion C (bbox-only damage)

- Visible part group recall: 35/56 = 0.625
- Missed annotated part groups: ['drbimmer_F_Normal_FN_101:mirror', 'ind_RB_1:wheel', 'hard_existing_damage_01009:hood', 'hard_existing_damage_01009:front_bumper', 'hard_existing_damage_01009:front_light', 'adqval_vehide_02012020_103156image673083:back_light', 'adqval_vehide_06012020_092915image418111:front_light', 'adqval_vehide_06012020_092915image418111:wheel', 'adqval_vehide_06012020_092915image418111:front_door', 'adqval_vehide_06012020_092915image418111:front_bumper', 'adqval_vehide_31012020_083907image520779:front_door', 'adqval_vehide_31012020_083907image520779:mirror', 'adqval_vehide_14012020_161902image417059:front_door', 'adqval_vehide_17012020_110057image668422:front_light', 'adqval_vehide_17012020_110057image668422:hood', 'adqval_vehide_17012020_110057image668422:front_bumper', 'vehide_27102020_150009image94508:back_glass', 'vehide_27102020_150009image94508:trunk_or_tailgate', 'vehide_27102020_150009image94508:back_light', 'vehide_02012020_135519image932094:front_glass', 'vehide_02012020_135519image932094:front_bumper']
- Extra detections not in annotation (not necessarily FP): 19
- Manual damage primary-part hit: 6/15 = 0.4
- Manual damage probable/confirmed hit: 6/15 = 0.4
- Mapping status counts on subset: {'probable': 18, 'unassigned': 8, 'ambiguous': 7}
- Missed damages: ['ind_FC_1:d2:damaged front bumper', 'hard_existing_damage_01009:d1:shattered front light and bent hood edge', 'hard_existing_damage_01009:d2:damaged front bumper corner', 'adqval_vehide_02012020_103156image673083:d1:marked/scratched rear lamp housing', 'adqval_vehide_06012020_092915image418111:d1:scratch on front fender/door area', 'adqval_vehide_31012020_083907image520779:d1:dent/scratch on front door', 'adqval_vehide_14012020_161902image417059:d1:dent/scratch on door', 'adqval_vehide_17012020_110057image668422:d1:scratched/cracked front lamp', 'vehide_27102020_150009image94508:d1:shattered rear glass / tailgate area']
### Fusion D (CarDD masks available)

- Visible part group recall: 35/56 = 0.625
- Missed annotated part groups: ['drbimmer_F_Normal_FN_101:mirror', 'ind_RB_1:wheel', 'hard_existing_damage_01009:hood', 'hard_existing_damage_01009:front_bumper', 'hard_existing_damage_01009:front_light', 'adqval_vehide_02012020_103156image673083:back_light', 'adqval_vehide_06012020_092915image418111:front_light', 'adqval_vehide_06012020_092915image418111:wheel', 'adqval_vehide_06012020_092915image418111:front_door', 'adqval_vehide_06012020_092915image418111:front_bumper', 'adqval_vehide_31012020_083907image520779:front_door', 'adqval_vehide_31012020_083907image520779:mirror', 'adqval_vehide_14012020_161902image417059:front_door', 'adqval_vehide_17012020_110057image668422:front_light', 'adqval_vehide_17012020_110057image668422:hood', 'adqval_vehide_17012020_110057image668422:front_bumper', 'vehide_27102020_150009image94508:back_glass', 'vehide_27102020_150009image94508:trunk_or_tailgate', 'vehide_27102020_150009image94508:back_light', 'vehide_02012020_135519image932094:front_glass', 'vehide_02012020_135519image932094:front_bumper']
- Extra detections not in annotation (not necessarily FP): 19
- Manual damage primary-part hit: 6/15 = 0.4
- Manual damage probable/confirmed hit: 6/15 = 0.4
- Mapping status counts on subset: {'confirmed': 8, 'ambiguous': 5, 'probable': 14, 'unassigned': 12}
- Missed damages: ['ind_FC_1:d2:damaged front bumper', 'hard_existing_damage_01009:d1:shattered front light and bent hood edge', 'hard_existing_damage_01009:d2:damaged front bumper corner', 'adqval_vehide_02012020_103156image673083:d1:marked/scratched rear lamp housing', 'adqval_vehide_06012020_092915image418111:d1:scratch on front fender/door area', 'adqval_vehide_31012020_083907image520779:d1:dent/scratch on front door', 'adqval_vehide_14012020_161902image417059:d1:dent/scratch on door', 'adqval_vehide_17012020_110057image668422:d1:scratched/cracked front lamp', 'vehide_27102020_150009image94508:d1:shattered rear glass / tailgate area']