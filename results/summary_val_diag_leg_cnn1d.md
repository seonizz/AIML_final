# diag_leg_cnn1d: validation (held-out videos)

- model: cnn1d
- features: leg+arm
- keypoints: clean
- best_epoch: 28
- videos: 7, windows: 172
- window accuracy: 0.855
- window macro-F1: 0.812
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      0.909     1.000     0.952        30
     jack_ok      0.949     1.000     0.974        37
  lunge_half      0.786     0.786     0.786        14
    lunge_ok      0.915     0.935     0.925        46
  squat_half      0.667     0.667     0.667        21
    squat_ok      0.667     0.500     0.571        24

    accuracy                          0.855       172
   macro avg      0.815     0.815     0.812       172
weighted avg      0.846     0.855     0.848       172
```

Videos: jack_half/s1_mix_d2_05, jack_ok/s1_mix_d2_05, lunge_half/s1_mix_d2_03, lunge_ok/s1_mix_d2_01, lunge_ok/s1_mix_d2_05, squat_half/s1_mix_d2_01, squat_ok/s1_front_d0_01
