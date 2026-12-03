# Reproduction report: `v4_repro_replay` vs `v4_repro_replay_smoke` (tiers [1])

## 1. Inputs

- documents in both runs: 120 (only reference: 0, only new: 0)
- same token count N: 100.0% of documents
- identical kept-question token ids: 100.0% of documents (kept questions: reference 1730, new 1730)
- full-model grades agree on 100.0% of asked questions

## 2. Score tensors

Skipped: the new run replays the reference's stored scores.

- rd_curves.pt: max |new - reference| = 0
- fixed_split.pt: max |new - reference| = 0

## 3. Per-question agreement on `exact` (random excluded)

- overall: 99.33% of 3870 (question, method, budget) results
- hard_needles: 98.96%
- needles: 99.51%
- squad: 99.54%
- by precision recipe (net = questions new minus reference; flips with no net direction are numerics): fp16 99.68% of 946.0 (net +3); int2 98.84% of 1290.0 (net +3); int4 99.46% of 1290.0 (net +3); mixed 99.71% of 344.0 (net +1)

Lowest-agreement methods:

```
     dataset             scorer       alloc recipe  budget  agreement  questions   ref   new
hard_needles expected_attention      global   int2    0.10      0.867         15 0.400 0.533
hard_needles              kvzip     uniform   int2    0.05      0.867         15 0.133 0.267
     needles             recent     uniform   int2    0.10      0.875         16 0.625 0.625
       squad              kvzip     uniform   int2    0.05      0.917         12 0.167 0.250
       squad            learned  head split   int4    0.10      0.917         12 0.417 0.333
       squad            learned head-chosen  mixed    0.05      0.917         12 0.250 0.333
       squad             oracle     uniform   int2    0.05      0.917         12 0.583 0.667
       squad             oracle     uniform   int4    0.10      0.917         12 0.750 0.833
```

## 4. Curves (new minus reference)

- largest |difference|: 0.083; 8 of 84 cells differ by more than 5 points

```
     dataset                                           group  budget   ref   new   diff  lo  hi
       squad                              head-chosen (ours)    0.05 0.250 0.333  0.083 NaN NaN
       squad                 learned ranking + one precision    0.05 0.083 0.083  0.000 NaN NaN
       squad                                           KVzip    0.05 0.417 0.417  0.000 NaN NaN
       squad                              Expected Attention    0.05 0.083 0.083  0.000 NaN NaN
       squad             SnapKV-full (whole-document window)    0.05 0.167 0.167  0.000 NaN NaN
       squad                                      RDKV-style    0.05 0.083 0.083  0.000 NaN NaN
       squad                           KVzip + RD allocation    0.05 0.083 0.083  0.000 NaN NaN
       squad                                best simple rule    0.05 0.167 0.167  0.000 NaN NaN
       squad                     oracle (sees the questions)    0.05 0.583 0.667  0.083 NaN NaN
       squad                         SnapKV (last 32 tokens)    0.05 0.083 0.083  0.000 NaN NaN
       squad                   PyramidKV-style layer budgets    0.05 0.083 0.083  0.000 NaN NaN
       squad head's per-document layer split + one precision    0.05 0.333 0.333  0.000 NaN NaN
       squad       fixed average layer split + one precision    0.05 0.333 0.333  0.000 NaN NaN
       squad             head-chosen, equal memory per layer    0.05 0.083 0.083  0.000 NaN NaN
       squad                              head-chosen (ours)    0.10 0.750 0.750  0.000 NaN NaN
       squad                 learned ranking + one precision    0.10 0.250 0.250  0.000 NaN NaN
       squad                                           KVzip    0.10 0.667 0.667  0.000 NaN NaN
       squad                              Expected Attention    0.10 0.250 0.250  0.000 NaN NaN
       squad             SnapKV-full (whole-document window)    0.10 0.167 0.167  0.000 NaN NaN
       squad                                      RDKV-style    0.10 0.167 0.167  0.000 NaN NaN
       squad                           KVzip + RD allocation    0.10 0.250 0.250  0.000 NaN NaN
       squad                                best simple rule    0.10 0.333 0.333  0.000 NaN NaN
       squad                     oracle (sees the questions)    0.10 0.750 0.833  0.083 NaN NaN
       squad                         SnapKV (last 32 tokens)    0.10 0.083 0.083  0.000 NaN NaN
       squad                   PyramidKV-style layer budgets    0.10 0.167 0.167  0.000 NaN NaN
       squad head's per-document layer split + one precision    0.10 0.583 0.583  0.000 NaN NaN
       squad       fixed average layer split + one precision    0.10 0.500 0.500  0.000 NaN NaN
       squad             head-chosen, equal memory per layer    0.10 0.333 0.333  0.000 NaN NaN
     needles                              head-chosen (ours)    0.05 0.875 0.875  0.000 NaN NaN
     needles                 learned ranking + one precision    0.05 0.438 0.438  0.000 NaN NaN
     needles                                           KVzip    0.05 0.688 0.688  0.000 NaN NaN
     needles                              Expected Attention    0.05 0.312 0.312  0.000 NaN NaN
     needles             SnapKV-full (whole-document window)    0.05 0.250 0.250  0.000 NaN NaN
     needles                                      RDKV-style    0.05 0.125 0.125  0.000 NaN NaN
     needles                           KVzip + RD allocation    0.05 0.188 0.188  0.000 NaN NaN
     needles                                best simple rule    0.05 0.188 0.188  0.000 NaN NaN
     needles                     oracle (sees the questions)    0.05 0.812 0.812  0.000 NaN NaN
     needles                         SnapKV (last 32 tokens)    0.05 0.188 0.188  0.000 NaN NaN
     needles                   PyramidKV-style layer budgets    0.05 0.250 0.250  0.000 NaN NaN
     needles head's per-document layer split + one precision    0.05 0.750 0.750  0.000 NaN NaN
     needles       fixed average layer split + one precision    0.05 0.688 0.688  0.000 NaN NaN
     needles             head-chosen, equal memory per layer    0.05 0.500 0.500  0.000 NaN NaN
     needles                              head-chosen (ours)    0.10 1.000 1.000  0.000 NaN NaN
     needles                 learned ranking + one precision    0.10 0.625 0.688  0.062 NaN NaN
     needles                                           KVzip    0.10 0.875 0.875  0.000 NaN NaN
     needles                              Expected Attention    0.10 0.500 0.500  0.000 NaN NaN
     needles             SnapKV-full (whole-document window)    0.10 0.375 0.375  0.000 NaN NaN
     needles                                      RDKV-style    0.10 0.438 0.438  0.000 NaN NaN
     needles                           KVzip + RD allocation    0.10 0.625 0.625  0.000 NaN NaN
     needles                                best simple rule    0.10 0.625 0.625  0.000 NaN NaN
     needles                     oracle (sees the questions)    0.10 0.938 0.938  0.000 NaN NaN
     needles                         SnapKV (last 32 tokens)    0.10 0.500 0.500  0.000 NaN NaN
     needles                   PyramidKV-style layer budgets    0.10 0.500 0.500  0.000 NaN NaN
     needles head's per-document layer split + one precision    0.10 0.938 0.938  0.000 NaN NaN
     needles       fixed average layer split + one precision    0.10 0.938 0.938  0.000 NaN NaN
     needles             head-chosen, equal memory per layer    0.10 0.875 0.875  0.000 NaN NaN
hard_needles                              head-chosen (ours)    0.05 0.667 0.667  0.000 NaN NaN
hard_needles                 learned ranking + one precision    0.05 0.267 0.267  0.000 NaN NaN
hard_needles                                           KVzip    0.05 0.467 0.467  0.000 NaN NaN
hard_needles                              Expected Attention    0.05 0.200 0.267  0.067 NaN NaN
hard_needles             SnapKV-full (whole-document window)    0.05 0.133 0.133  0.000 NaN NaN
hard_needles                                      RDKV-style    0.05 0.067 0.067  0.000 NaN NaN
hard_needles                           KVzip + RD allocation    0.05 0.200 0.200  0.000 NaN NaN
hard_needles                                best simple rule    0.05 0.200 0.200  0.000 NaN NaN
hard_needles                     oracle (sees the questions)    0.05 0.867 0.867  0.000 NaN NaN
hard_needles                         SnapKV (last 32 tokens)    0.05 0.067 0.067  0.000 NaN NaN
hard_needles                   PyramidKV-style layer budgets    0.05 0.333 0.333  0.000 NaN NaN
hard_needles head's per-document layer split + one precision    0.05 0.600 0.533 -0.067 NaN NaN
hard_needles       fixed average layer split + one precision    0.05 0.667 0.667  0.000 NaN NaN
hard_needles             head-chosen, equal memory per layer    0.05 0.267 0.267  0.000 NaN NaN
hard_needles                              head-chosen (ours)    0.10 1.000 1.000  0.000 NaN NaN
hard_needles                 learned ranking + one precision    0.10 0.800 0.867  0.067 NaN NaN
hard_needles                                           KVzip    0.10 0.667 0.667  0.000 NaN NaN
hard_needles                              Expected Attention    0.10 0.533 0.533  0.000 NaN NaN
hard_needles             SnapKV-full (whole-document window)    0.10 0.333 0.333  0.000 NaN NaN
hard_needles                                      RDKV-style    0.10 0.067 0.067  0.000 NaN NaN
hard_needles                           KVzip + RD allocation    0.10 0.600 0.600  0.000 NaN NaN
hard_needles                                best simple rule    0.10 0.333 0.333  0.000 NaN NaN
hard_needles                     oracle (sees the questions)    0.10 1.000 1.000  0.000 NaN NaN
hard_needles                         SnapKV (last 32 tokens)    0.10 0.067 0.067  0.000 NaN NaN
hard_needles                   PyramidKV-style layer budgets    0.10 0.600 0.600  0.000 NaN NaN
hard_needles head's per-document layer split + one precision    0.10 1.000 1.000  0.000 NaN NaN
hard_needles       fixed average layer split + one precision    0.10 0.933 1.000  0.067 NaN NaN
hard_needles             head-chosen, equal memory per layer    0.10 0.733 0.733  0.000 NaN NaN
```

Cells whose pick involves `random` (GPU-dependent in v4, not expected to match): squad/best simple rule/0.1, needles/best simple rule/0.05, hard_needles/best simple rule/0.1

## Verdict

```
{
 "per_question_agreement": 0.99328165374677,
 "max_abs_curve_diff": 0.08333333333333337,
 "cells_over_5_points": 8,
 "claims_changed": null,
 "noise_floor": null,
 "curves_pass": false,
 "claims_pass": false
}
```