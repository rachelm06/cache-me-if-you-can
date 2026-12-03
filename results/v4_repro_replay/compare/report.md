# Reproduction report: `v4_repro_replay` vs `v4_colab` (tiers [1])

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

- overall: 96.22% of 233550 (question, method, budget) results
- hard_needles: 95.30%
- needles: 97.38%
- squad: 95.87%
- by precision recipe (net = questions new minus reference; flips with no net direction are numerics): fp16 99.46% of 57090.0 (net +25); int2 92.39% of 77850.0 (net +81); int4 97.67% of 77850.0 (net -12); mixed 96.27% of 20760.0 (net +29)

Lowest-agreement methods:

```
     dataset             scorer       alloc recipe  budget  agreement  questions   ref   new
hard_needles              kvzip     uniform   int2    0.15      0.836        605 0.507 0.493
hard_needles expected_attention     uniform   int2    0.15      0.840        605 0.506 0.514
hard_needles        snapkv_full     uniform   int2    0.15      0.841        605 0.476 0.479
hard_needles              kvzip     uniform   int2    0.10      0.846        605 0.350 0.342
hard_needles             oracle     uniform   int2    0.10      0.850        605 0.590 0.602
hard_needles            learned fixed split   int2    0.10      0.858        605 0.536 0.532
hard_needles            learned  head split   int2    0.10      0.858        605 0.539 0.529
hard_needles expected_attention     uniform   int2    0.10      0.860        605 0.369 0.344
```

## 4. Curves (new minus reference)

- largest |difference|: 0.026; 0 of 126 cells differ by more than 5 points

```
     dataset                                           group  budget   ref   new   diff     lo     hi
       squad                              head-chosen (ours)    0.05 0.486 0.504  0.018 -0.004  0.042
       squad                 learned ranking + one precision    0.05 0.236 0.232 -0.004 -0.025  0.016
       squad                                           KVzip    0.05 0.400 0.392 -0.008 -0.033  0.023
       squad                              Expected Attention    0.05 0.232 0.250  0.018 -0.006  0.041
       squad             SnapKV-full (whole-document window)    0.05 0.201 0.205  0.004 -0.011  0.023
       squad                                      RDKV-style    0.05 0.126 0.136  0.010 -0.001  0.022
       squad                           KVzip + RD allocation    0.05 0.234 0.230 -0.004 -0.022  0.015
       squad                                best simple rule    0.05 0.173 0.177  0.004 -0.013  0.023
       squad                     oracle (sees the questions)    0.05 0.780 0.778 -0.002 -0.019  0.018
       squad                         SnapKV (last 32 tokens)    0.05 0.124 0.124  0.000 -0.024  0.026
       squad                   PyramidKV-style layer budgets    0.05 0.157 0.148 -0.008 -0.025  0.008
       squad head's per-document layer split + one precision    0.05 0.366 0.362 -0.004 -0.026  0.019
       squad       fixed average layer split + one precision    0.05 0.370 0.368 -0.002 -0.017  0.016
       squad             head-chosen, equal memory per layer    0.05 0.307 0.299 -0.008 -0.021  0.007
       squad                              head-chosen (ours)    0.10 0.758 0.772  0.014 -0.005  0.038
       squad                 learned ranking + one precision    0.10 0.398 0.402  0.004 -0.039  0.044
       squad                                           KVzip    0.10 0.693 0.675 -0.018 -0.040  0.002
       squad                              Expected Attention    0.10 0.415 0.411 -0.004 -0.027  0.024
       squad             SnapKV-full (whole-document window)    0.10 0.325 0.335  0.010 -0.015  0.034
       squad                                      RDKV-style    0.10 0.278 0.280  0.002 -0.015  0.016
       squad                           KVzip + RD allocation    0.10 0.474 0.490  0.016 -0.004  0.038
       squad                                best simple rule    0.10 0.280 0.307  0.026  0.004  0.053
       squad                     oracle (sees the questions)    0.10 0.862 0.860 -0.002 -0.018  0.015
       squad                         SnapKV (last 32 tokens)    0.10 0.278 0.260 -0.018 -0.037  0.004
       squad                   PyramidKV-style layer budgets    0.10 0.246 0.246  0.000 -0.045  0.042
       squad head's per-document layer split + one precision    0.10 0.665 0.679  0.014 -0.004  0.032
       squad       fixed average layer split + one precision    0.10 0.667 0.663 -0.004 -0.023  0.016
       squad             head-chosen, equal memory per layer    0.10 0.447 0.459  0.012 -0.003  0.031
       squad                              head-chosen (ours)    0.15 0.850 0.846 -0.004 -0.027  0.020
       squad                 learned ranking + one precision    0.15 0.541 0.557  0.016  0.002  0.036
       squad                                           KVzip    0.15 0.809 0.813  0.004 -0.015  0.028
       squad                              Expected Attention    0.15 0.561 0.557 -0.004 -0.025  0.018
       squad             SnapKV-full (whole-document window)    0.15 0.467 0.457 -0.010 -0.040  0.016
       squad                                      RDKV-style    0.15 0.407 0.411  0.004 -0.014  0.023
       squad                           KVzip + RD allocation    0.15 0.695 0.693 -0.002 -0.023  0.023
       squad                                best simple rule    0.15 0.404 0.404  0.000 -0.051  0.052
       squad                     oracle (sees the questions)    0.15 0.880 0.880  0.000 -0.019  0.022
       squad                         SnapKV (last 32 tokens)    0.15 0.380 0.388  0.008 -0.016  0.029
       squad                   PyramidKV-style layer budgets    0.15 0.376 0.384  0.008 -0.018  0.032
       squad head's per-document layer split + one precision    0.15 0.823 0.825  0.002 -0.015  0.025
       squad       fixed average layer split + one precision    0.15 0.811 0.823  0.012 -0.005  0.030
       squad             head-chosen, equal memory per layer    0.15 0.604 0.598 -0.006 -0.020  0.012
     needles                              head-chosen (ours)    0.05 0.970 0.968 -0.002 -0.011  0.006
     needles                 learned ranking + one precision    0.05 0.754 0.738 -0.016 -0.040  0.008
     needles                                           KVzip    0.05 0.731 0.724 -0.008 -0.026  0.009
     needles                              Expected Attention    0.05 0.289 0.289  0.000 -0.031  0.030
     needles             SnapKV-full (whole-document window)    0.05 0.213 0.210 -0.003 -0.016  0.011
     needles                                      RDKV-style    0.05 0.163 0.164  0.002 -0.003  0.006
     needles                           KVzip + RD allocation    0.05 0.442 0.441 -0.002 -0.016  0.013
     needles                                best simple rule    0.05 0.261 0.258 -0.003 -0.011  0.004
     needles                     oracle (sees the questions)    0.05 0.978 0.981  0.003 -0.006  0.014
     needles                         SnapKV (last 32 tokens)    0.05 0.220 0.231  0.011  0.000  0.022
     needles                   PyramidKV-style layer budgets    0.05 0.564 0.550 -0.014 -0.032  0.004
     needles head's per-document layer split + one precision    0.05 0.896 0.889 -0.006 -0.019  0.006
     needles       fixed average layer split + one precision    0.05 0.908 0.902 -0.006 -0.017  0.005
     needles             head-chosen, equal memory per layer    0.05 0.771 0.777  0.006 -0.010  0.022
     needles                              head-chosen (ours)    0.10 0.989 0.994  0.005 -0.002  0.013
     needles                 learned ranking + one precision    0.10 0.923 0.918 -0.005 -0.011  0.002
     needles                                           KVzip    0.10 0.902 0.896 -0.006 -0.020  0.009
     needles                              Expected Attention    0.10 0.502 0.506  0.003 -0.014  0.020
     needles             SnapKV-full (whole-document window)    0.10 0.476 0.491  0.016 -0.007  0.038
     needles                                      RDKV-style    0.10 0.346 0.336 -0.009 -0.019 -0.000
     needles                           KVzip + RD allocation    0.10 0.839 0.837 -0.002 -0.013  0.010
     needles                                best simple rule    0.10 0.515 0.513 -0.002 -0.014  0.012
     needles                     oracle (sees the questions)    0.10 0.992 0.992  0.000 -0.009  0.006
     needles                         SnapKV (last 32 tokens)    0.10 0.447 0.444 -0.003 -0.019  0.013
     needles                   PyramidKV-style layer budgets    0.10 0.807 0.804 -0.003 -0.016  0.009
     needles head's per-document layer split + one precision    0.10 0.991 0.987 -0.003 -0.009  0.003
     needles       fixed average layer split + one precision    0.10 0.991 0.991  0.000 -0.005  0.005
     needles             head-chosen, equal memory per layer    0.10 0.943 0.937 -0.006 -0.016  0.003
     needles                              head-chosen (ours)    0.15 0.994 0.997  0.003  0.000  0.008
     needles                 learned ranking + one precision    0.15 0.987 0.986 -0.002 -0.005  0.000
     needles                                           KVzip    0.15 0.949 0.953  0.003 -0.003  0.011
     needles                              Expected Attention    0.15 0.705 0.709  0.005 -0.014  0.024
     needles             SnapKV-full (whole-document window)    0.15 0.708 0.714  0.006 -0.008  0.021
     needles                                      RDKV-style    0.15 0.480 0.482  0.002 -0.009  0.011
     needles                           KVzip + RD allocation    0.15 0.954 0.956  0.002 -0.008  0.011
     needles                                best simple rule    0.15 0.731 0.722 -0.009 -0.032  0.011
     needles                     oracle (sees the questions)    0.15 0.991 0.995  0.005  0.000  0.011
     needles                         SnapKV (last 32 tokens)    0.15 0.649 0.664  0.014 -0.006  0.037
     needles                   PyramidKV-style layer budgets    0.15 0.905 0.902 -0.003 -0.012  0.006
     needles head's per-document layer split + one precision    0.15 0.995 0.998  0.003  0.000  0.008
     needles       fixed average layer split + one precision    0.15 0.997 0.995 -0.002 -0.008  0.003
     needles             head-chosen, equal memory per layer    0.15 0.981 0.991  0.009  0.002  0.017
hard_needles                              head-chosen (ours)    0.05 0.615 0.607 -0.008 -0.030  0.013
hard_needles                 learned ranking + one precision    0.05 0.180 0.180  0.000 -0.014  0.017
hard_needles                                           KVzip    0.05 0.440 0.455  0.015 -0.000  0.032
hard_needles                              Expected Attention    0.05 0.228 0.210 -0.018 -0.045  0.004
hard_needles             SnapKV-full (whole-document window)    0.05 0.132 0.144  0.012 -0.004  0.030
hard_needles                                      RDKV-style    0.05 0.096 0.093 -0.003 -0.016  0.011
hard_needles                           KVzip + RD allocation    0.05 0.164 0.162 -0.002 -0.016  0.013
hard_needles                                best simple rule    0.05 0.195 0.180 -0.015 -0.027 -0.004
hard_needles                     oracle (sees the questions)    0.05 0.914 0.914  0.000 -0.012  0.011
hard_needles                         SnapKV (last 32 tokens)    0.05 0.127 0.126 -0.002 -0.016  0.014
hard_needles                   PyramidKV-style layer budgets    0.05 0.126 0.116 -0.010 -0.030  0.007
hard_needles head's per-document layer split + one precision    0.05 0.413 0.421  0.008 -0.012  0.028
hard_needles       fixed average layer split + one precision    0.05 0.441 0.431 -0.010 -0.027  0.007
hard_needles             head-chosen, equal memory per layer    0.05 0.200 0.207  0.007 -0.007  0.021
hard_needles                              head-chosen (ours)    0.10 0.899 0.893 -0.007 -0.021  0.007
hard_needles                 learned ranking + one precision    0.10 0.360 0.369  0.008 -0.012  0.030
hard_needles                                           KVzip    0.10 0.711 0.707 -0.003 -0.018  0.014
hard_needles                              Expected Attention    0.10 0.435 0.425 -0.010 -0.023  0.003
hard_needles             SnapKV-full (whole-document window)    0.10 0.329 0.307 -0.021 -0.046  0.004
hard_needles                                      RDKV-style    0.10 0.266 0.261 -0.005 -0.019  0.009
hard_needles                           KVzip + RD allocation    0.10 0.527 0.526 -0.002 -0.027  0.022
hard_needles                                best simple rule    0.10 0.344 0.355  0.012 -0.009  0.031
hard_needles                     oracle (sees the questions)    0.10 0.952 0.949 -0.003 -0.014  0.006
hard_needles                         SnapKV (last 32 tokens)    0.10 0.263 0.256 -0.007 -0.030  0.015
hard_needles                   PyramidKV-style layer budgets    0.10 0.221 0.220 -0.002 -0.051  0.043
hard_needles head's per-document layer split + one precision    0.10 0.843 0.851  0.008 -0.011  0.026
hard_needles       fixed average layer split + one precision    0.10 0.856 0.838 -0.018 -0.034 -0.004
hard_needles             head-chosen, equal memory per layer    0.10 0.534 0.539  0.005 -0.009  0.022
hard_needles                              head-chosen (ours)    0.15 0.940 0.940  0.000 -0.013  0.013
hard_needles                 learned ranking + one precision    0.15 0.565 0.562 -0.003 -0.015  0.006
hard_needles                                           KVzip    0.15 0.810 0.803 -0.007 -0.024  0.010
hard_needles                              Expected Attention    0.15 0.641 0.636 -0.005 -0.028  0.018
hard_needles             SnapKV-full (whole-document window)    0.15 0.483 0.486  0.003 -0.010  0.017
hard_needles                                      RDKV-style    0.15 0.441 0.461  0.020  0.007  0.035
hard_needles                           KVzip + RD allocation    0.15 0.780 0.782  0.002 -0.018  0.020
hard_needles                                best simple rule    0.15 0.474 0.479  0.005 -0.023  0.031
hard_needles                     oracle (sees the questions)    0.15 0.972 0.974  0.002 -0.011  0.013
hard_needles                         SnapKV (last 32 tokens)    0.15 0.412 0.418  0.007 -0.019  0.031
hard_needles                   PyramidKV-style layer budgets    0.15 0.367 0.354 -0.013 -0.034  0.007
hard_needles head's per-document layer split + one precision    0.15 0.947 0.945 -0.002 -0.019  0.014
hard_needles       fixed average layer split + one precision    0.15 0.949 0.957  0.008 -0.003  0.020
hard_needles             head-chosen, equal memory per layer    0.15 0.742 0.732 -0.010 -0.028  0.008
```

Cells whose pick involves `random` (GPU-dependent in v4, not expected to match): squad/best simple rule/0.15

## 5. Paper claims (ours minus each method; 95% CI over documents)

- 79 of 81 claims unchanged

Changed:

```
                                                  ref_claim    new_claim
side                                                                    
dataset budget vs                                                       
needles 0.15   learned ranking + one precision         n.s.  ours better
squad   0.15   KVzip                            ours better         n.s.
```

## Verdict

```
{
 "per_question_agreement": 0.9622222222222222,
 "max_abs_curve_diff": 0.026422764227642226,
 "cells_over_5_points": 0,
 "claims_changed": 2,
 "noise_floor": 0.9947916666666666,
 "agreement_pass": false,
 "curves_pass": true,
 "claims_pass": false
}
```