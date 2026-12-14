# Persistence control

## Condition: all (n=320)

- Final assigned by SFT assigned: 230/239 vs 10/81; RD=0.8389 CI=[0.7615784845960636, 0.9077838075809882]
- assigned_recurrence_given_sft_assigned: 230/239 rate=0.9623430962343096
- other_class_recurrence_given_sft_other: 11/13 rate=0.8461538461538461
- correct_persistence_given_sft_correct: 59/68 rate=0.8676470588235294
- any_final_error: 256/320 rate=0.8
- assigned_given_any_final_error: 240/256 rate=0.9375

## Condition: dpo_correct (n=98)

- Final assigned by SFT assigned: 31/34 vs 6/64; RD=0.8180 CI=[0.6920848285486443, 0.9246031746031746]
- assigned_recurrence_given_sft_assigned: 31/34 rate=0.9117647058823529
- other_class_recurrence_given_sft_other: 0/0 rate=None
- correct_persistence_given_sft_correct: 57/64 rate=0.890625
- any_final_error: 38/98 rate=0.3877551020408163
- assigned_given_any_final_error: 37/38 rate=0.9736842105263158
- Sparse cells: [{'measure': 'other_class_recurrence_given_sft_other', 'n': 0, 'note': 'sparse: n<10; do not claim this cell rules out generic difficulty'}]

## Condition: dpo_not_assigned (n=136)

- Final assigned by SFT assigned: 53/58 vs 8/78; RD=0.8112 CI=[0.7105069567417152, 0.9036137960400255]
- assigned_recurrence_given_sft_assigned: 53/58 rate=0.9137931034482759
- other_class_recurrence_given_sft_other: 10/12 rate=0.8333333333333334
- correct_persistence_given_sft_correct: 59/66 rate=0.8939393939393939
- any_final_error: 74/136 rate=0.5441176470588235
- assigned_given_any_final_error: 61/74 rate=0.8243243243243243

Identical other-value recurrence (SFT other→final other): 10/11 (note=None)

Sparse SFT=other cells cannot rule out generic item difficulty; assigned-value recurrence among DPO-correct prior-followers remains the primary signal.
