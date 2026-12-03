# Reproduction report: `v4_repro_fresh` vs `v4_colab` (tiers [1])

## 1. Inputs

- documents in both runs: 120 (only reference: 0, only new: 0)
- same token count N: 100.0% of documents
- identical kept-question token ids: 85.0% of documents (kept questions: reference 1730, new 1735)
- full-model grades agree on 99.4% of asked questions

## 2. Score tensors (new first pass vs reference)

```
                   rank_corr         top10_overlap        
                        mean     min          mean     min
tensor                                                    
expected_attention    0.9996  0.9970        0.9874  0.9794
kvzip                 0.9988  0.9986        0.9687  0.9603
learned               0.9998  0.9996        0.9882  0.9823
oracle                0.9952  0.9730        0.9634  0.9188
rd_probe              0.9981  0.9930        0.9768  0.9528
snapkv                0.9979  0.9925        0.9754  0.9472
snapkv_full           0.9997  0.9995        0.9901  0.9873
utilities             1.0000  0.9999           NaN     NaN
```

- rd_curves.pt: max |new - reference| = 8.14e-06
- fixed_split.pt: max |new - reference| = 0.000279

## 3. Per-question agreement on `exact` (random excluded)

- overall: 94.03% of 233145 (question, method, budget) results
- hard_needles: 93.02%
- needles: 95.57%
- squad: 93.29%
- by precision recipe (net = questions new minus reference; flips with no net direction are numerics): fp16 98.43% of 56991.0 (net +20); int2 88.16% of 77715.0 (net -50); int4 96.52% of 77715.0 (net +35); mixed 94.63% of 20724.0 (net -31)

Lowest-agreement methods:

```
     dataset             scorer   alloc recipe  budget  agreement  questions   ref   new
hard_needles             oracle uniform   int2    0.10      0.688        603 0.589 0.569
hard_needles             oracle uniform   int2    0.15      0.720        603 0.577 0.556
hard_needles              kvzip uniform   int2    0.15      0.750        603 0.507 0.493
hard_needles expected_attention  global   int2    0.15      0.751        603 0.498 0.507
       squad             oracle uniform   int2    0.15      0.764        491 0.536 0.519
hard_needles             oracle uniform   int2    0.05      0.766        603 0.653 0.642
       squad             oracle uniform   int2    0.10      0.770        491 0.564 0.542
hard_needles              kvzip uniform   int2    0.10      0.771        603 0.350 0.330
```

## 4. Curves (new minus reference)

- largest |difference|: 0.029; 0 of 126 cells differ by more than 5 points

```
     dataset                                           group  budget   ref   new   diff     lo     hi
       squad                              head-chosen (ours)    0.05 0.486 0.495  0.009 -0.012  0.035
       squad                 learned ranking + one precision    0.05 0.236 0.227 -0.008 -0.026  0.014
       squad                                           KVzip    0.05 0.400 0.392 -0.008 -0.032  0.024
       squad                              Expected Attention    0.05 0.232 0.245  0.014 -0.021  0.048
       squad             SnapKV-full (whole-document window)    0.05 0.201 0.191 -0.010 -0.026  0.014
       squad                                      RDKV-style    0.05 0.126 0.135  0.009 -0.002  0.022
       squad                           KVzip + RD allocation    0.05 0.234 0.235  0.002 -0.025  0.029
       squad                                best simple rule    0.05 0.173 0.175  0.002 -0.015  0.023
       squad                     oracle (sees the questions)    0.05 0.780 0.791  0.010 -0.015  0.047
       squad                         SnapKV (last 32 tokens)    0.05 0.124 0.117 -0.007 -0.018  0.006
       squad                   PyramidKV-style layer budgets    0.05 0.157 0.151 -0.006 -0.025  0.014
       squad head's per-document layer split + one precision    0.05 0.366 0.366  0.000 -0.017  0.025
       squad       fixed average layer split + one precision    0.05 0.370 0.362 -0.008 -0.026  0.012
       squad             head-chosen, equal memory per layer    0.05 0.307 0.300 -0.007 -0.019  0.008
       squad                              head-chosen (ours)    0.10 0.758 0.751 -0.008 -0.025  0.011
       squad                 learned ranking + one precision    0.10 0.398 0.412  0.014 -0.008  0.042
       squad                                           KVzip    0.10 0.693 0.674 -0.019 -0.042  0.006
       squad                              Expected Attention    0.10 0.415 0.419  0.004 -0.029  0.034
       squad             SnapKV-full (whole-document window)    0.10 0.325 0.318 -0.007 -0.035  0.031
       squad                                      RDKV-style    0.10 0.278 0.258 -0.021 -0.046  0.002
       squad                           KVzip + RD allocation    0.10 0.474 0.459 -0.015 -0.044  0.020
       squad                                best simple rule    0.10 0.280 0.302  0.021  0.001  0.048
       squad                     oracle (sees the questions)    0.10 0.862 0.859 -0.003 -0.023  0.022
       squad                         SnapKV (last 32 tokens)    0.10 0.278 0.256 -0.023 -0.052  0.012
       squad                   PyramidKV-style layer budgets    0.10 0.246 0.245 -0.000 -0.042  0.037
       squad head's per-document layer split + one precision    0.10 0.665 0.664 -0.001 -0.018  0.019
       squad       fixed average layer split + one precision    0.10 0.667 0.664 -0.003 -0.024  0.020
       squad             head-chosen, equal memory per layer    0.10 0.447 0.459  0.012 -0.008  0.041
       squad                              head-chosen (ours)    0.15 0.850 0.833 -0.017 -0.043  0.014
       squad                 learned ranking + one precision    0.15 0.541 0.531 -0.009 -0.028  0.013
       squad                                           KVzip    0.15 0.809 0.789 -0.020 -0.046  0.010
       squad                              Expected Attention    0.15 0.561 0.557 -0.004 -0.025  0.017
       squad             SnapKV-full (whole-document window)    0.15 0.467 0.445 -0.023 -0.054  0.014
       squad                                      RDKV-style    0.15 0.407 0.414  0.008 -0.013  0.027
       squad                           KVzip + RD allocation    0.15 0.695 0.696  0.001 -0.026  0.030
       squad                                best simple rule    0.15 0.404 0.404 -0.000 -0.037  0.043
       squad                     oracle (sees the questions)    0.15 0.880 0.877 -0.003 -0.032  0.026
       squad                         SnapKV (last 32 tokens)    0.15 0.380 0.404  0.024 -0.010  0.071
       squad                   PyramidKV-style layer budgets    0.15 0.376 0.372 -0.004 -0.032  0.026
       squad head's per-document layer split + one precision    0.15 0.823 0.807 -0.016 -0.034  0.008
       squad       fixed average layer split + one precision    0.15 0.811 0.815  0.004 -0.016  0.028
       squad             head-chosen, equal memory per layer    0.15 0.604 0.584 -0.020 -0.041  0.007
     needles                              head-chosen (ours)    0.05 0.970 0.964 -0.006 -0.014  0.000
     needles                 learned ranking + one precision    0.05 0.754 0.757  0.004 -0.021  0.030
     needles                                           KVzip    0.05 0.731 0.721 -0.011 -0.028  0.009
     needles                              Expected Attention    0.05 0.289 0.301  0.012 -0.019  0.044
     needles             SnapKV-full (whole-document window)    0.05 0.213 0.205 -0.008 -0.028  0.010
     needles                                      RDKV-style    0.05 0.163 0.156 -0.007 -0.016  0.001
     needles                           KVzip + RD allocation    0.05 0.442 0.451  0.009 -0.010  0.030
     needles                                best simple rule    0.05 0.261 0.257 -0.004 -0.011  0.003
     needles                     oracle (sees the questions)    0.05 0.978 0.978  0.000 -0.009  0.010
     needles                         SnapKV (last 32 tokens)    0.05 0.220 0.229  0.009 -0.007  0.025
     needles                   PyramidKV-style layer budgets    0.05 0.564 0.569  0.005 -0.017  0.030
     needles head's per-document layer split + one precision    0.05 0.896 0.897  0.002 -0.013  0.016
     needles       fixed average layer split + one precision    0.05 0.908 0.897 -0.011 -0.021 -0.001
     needles             head-chosen, equal memory per layer    0.05 0.771 0.778  0.007 -0.009  0.021
     needles                              head-chosen (ours)    0.10 0.989 0.992  0.003 -0.005  0.013
     needles                 learned ranking + one precision    0.10 0.923 0.921 -0.001 -0.013  0.009
     needles                                           KVzip    0.10 0.902 0.896 -0.006 -0.020  0.008
     needles                              Expected Attention    0.10 0.502 0.494 -0.009 -0.035  0.020
     needles             SnapKV-full (whole-document window)    0.10 0.476 0.470 -0.005 -0.033  0.023
     needles                                      RDKV-style    0.10 0.346 0.330 -0.016 -0.033 -0.002
     needles                           KVzip + RD allocation    0.10 0.839 0.838 -0.001 -0.023  0.022
     needles                                best simple rule    0.10 0.515 0.514 -0.001 -0.014  0.013
     needles                     oracle (sees the questions)    0.10 0.992 0.989 -0.003 -0.010  0.003
     needles                         SnapKV (last 32 tokens)    0.10 0.447 0.432 -0.015 -0.042  0.013
     needles                   PyramidKV-style layer budgets    0.10 0.807 0.806 -0.001 -0.016  0.012
     needles head's per-document layer split + one precision    0.10 0.991 0.984 -0.006 -0.014  0.002
     needles       fixed average layer split + one precision    0.10 0.991 0.987 -0.003 -0.009  0.003
     needles             head-chosen, equal memory per layer    0.10 0.943 0.945  0.002 -0.011  0.014
     needles                              head-chosen (ours)    0.15 0.994 0.997  0.003  0.000  0.008
     needles                 learned ranking + one precision    0.15 0.987 0.986 -0.002 -0.005  0.000
     needles                                           KVzip    0.15 0.949 0.950  0.000 -0.011  0.011
     needles                              Expected Attention    0.15 0.705 0.726  0.021  0.002  0.043
     needles             SnapKV-full (whole-document window)    0.15 0.708 0.710  0.002 -0.019  0.024
     needles                                      RDKV-style    0.15 0.480 0.483  0.002 -0.012  0.016
     needles                           KVzip + RD allocation    0.15 0.954 0.951 -0.003 -0.012  0.006
     needles                                best simple rule    0.15 0.731 0.722 -0.009 -0.031  0.011
     needles                     oracle (sees the questions)    0.15 0.991 0.995  0.005  0.000  0.011
     needles                         SnapKV (last 32 tokens)    0.15 0.649 0.634 -0.015 -0.047  0.017
     needles                   PyramidKV-style layer budgets    0.15 0.905 0.905  0.000 -0.013  0.013
     needles head's per-document layer split + one precision    0.15 0.995 0.997  0.002 -0.003  0.006
     needles       fixed average layer split + one precision    0.15 0.997 0.995 -0.002 -0.006  0.003
     needles             head-chosen, equal memory per layer    0.15 0.981 0.987  0.006 -0.002  0.014
hard_needles                              head-chosen (ours)    0.05 0.615 0.601 -0.014 -0.035  0.008
hard_needles                 learned ranking + one precision    0.05 0.180 0.180  0.000 -0.016  0.019
hard_needles                                           KVzip    0.05 0.440 0.442  0.002 -0.018  0.023
hard_needles                              Expected Attention    0.05 0.228 0.209 -0.019 -0.042  0.003
hard_needles             SnapKV-full (whole-document window)    0.05 0.132 0.142  0.010 -0.007  0.031
hard_needles                                      RDKV-style    0.05 0.096 0.086 -0.010 -0.021  0.000
hard_needles                           KVzip + RD allocation    0.05 0.164 0.171  0.007 -0.013  0.026
hard_needles                                best simple rule    0.05 0.195 0.182 -0.013 -0.025 -0.001
hard_needles                     oracle (sees the questions)    0.05 0.914 0.925  0.011 -0.002  0.024
hard_needles                         SnapKV (last 32 tokens)    0.05 0.127 0.134  0.007 -0.011  0.024
hard_needles                   PyramidKV-style layer budgets    0.05 0.126 0.132  0.007 -0.009  0.022
hard_needles head's per-document layer split + one precision    0.05 0.413 0.442  0.029  0.009  0.046
hard_needles       fixed average layer split + one precision    0.05 0.441 0.430 -0.011 -0.035  0.011
hard_needles             head-chosen, equal memory per layer    0.05 0.200 0.194 -0.006 -0.023  0.011
hard_needles                              head-chosen (ours)    0.10 0.899 0.892 -0.007 -0.024  0.011
hard_needles                 learned ranking + one precision    0.10 0.360 0.368  0.007 -0.028  0.040
hard_needles                                           KVzip    0.10 0.711 0.719  0.008 -0.010  0.023
hard_needles                              Expected Attention    0.10 0.435 0.416 -0.019 -0.036 -0.002
hard_needles             SnapKV-full (whole-document window)    0.10 0.329 0.313 -0.016 -0.043  0.016
hard_needles                                      RDKV-style    0.10 0.266 0.270  0.004 -0.014  0.021
hard_needles                           KVzip + RD allocation    0.10 0.527 0.508 -0.019 -0.045  0.007
hard_needles                                best simple rule    0.10 0.344 0.356  0.012 -0.009  0.033
hard_needles                     oracle (sees the questions)    0.10 0.952 0.950 -0.002 -0.017  0.013
hard_needles                         SnapKV (last 32 tokens)    0.10 0.263 0.257 -0.006 -0.035  0.024
hard_needles                   PyramidKV-style layer budgets    0.10 0.221 0.217 -0.005 -0.044  0.031
hard_needles head's per-document layer split + one precision    0.10 0.843 0.854  0.011 -0.012  0.032
hard_needles       fixed average layer split + one precision    0.10 0.856 0.841 -0.015 -0.030 -0.001
hard_needles             head-chosen, equal memory per layer    0.10 0.534 0.536  0.003 -0.017  0.024
hard_needles                              head-chosen (ours)    0.15 0.940 0.935 -0.005 -0.021  0.010
hard_needles                 learned ranking + one precision    0.15 0.565 0.566  0.001 -0.012  0.014
hard_needles                                           KVzip    0.15 0.810 0.806 -0.004 -0.024  0.014
hard_needles                              Expected Attention    0.15 0.641 0.637 -0.004 -0.025  0.017
hard_needles             SnapKV-full (whole-document window)    0.15 0.483 0.483  0.001 -0.019  0.020
hard_needles                                      RDKV-style    0.15 0.441 0.452  0.011 -0.012  0.032
hard_needles                           KVzip + RD allocation    0.15 0.780 0.770 -0.010 -0.034  0.014
hard_needles                                best simple rule    0.15 0.474 0.482  0.007 -0.020  0.034
hard_needles                     oracle (sees the questions)    0.15 0.972 0.974  0.002 -0.014  0.016
hard_needles                         SnapKV (last 32 tokens)    0.15 0.412 0.399 -0.013 -0.049  0.020
hard_needles                   PyramidKV-style layer budgets    0.15 0.367 0.348 -0.019 -0.049  0.007
hard_needles head's per-document layer split + one precision    0.15 0.947 0.950  0.003 -0.013  0.020
hard_needles       fixed average layer split + one precision    0.15 0.949 0.959  0.010 -0.003  0.021
hard_needles             head-chosen, equal memory per layer    0.15 0.742 0.743  0.001 -0.020  0.022
```

Cells whose pick involves `random` (GPU-dependent in v4, not expected to match): squad/best simple rule/0.15

## 5. Paper claims (ours minus each method; 95% CI over documents)

- 80 of 81 claims unchanged

Changed:

```
                                               ref_claim    new_claim
side                                                                 
dataset budget vs                                                    
needles 0.15   learned ranking + one precision      n.s.  ours better
```

## Verdict

```
{
 "per_question_agreement": 0.9403289798194256,
 "max_abs_curve_diff": 0.028829839636582533,
 "cells_over_5_points": 0,
 "claims_changed": 1,
 "noise_floor": 0.9913194444444444,
 "agreement_pass": false,
 "curves_pass": true,
 "claims_pass": false
}
```