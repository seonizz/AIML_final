# baseline_mlp: validation (held-out videos)

- model: mlp
- features: raw
- keypoints: clean
- best_epoch: 5
- videos: 7, windows: 198
- window accuracy: 0.616
- window macro-F1: 0.466
- video accuracy (window probabilities averaged per video): 0.571

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      1.000     0.212     0.350        33
     jack_ok      0.661     0.951     0.780        41
  lunge_half      0.000     0.000     0.000        17
    lunge_ok      0.607     1.000     0.755        54
  squat_half      0.429     0.360     0.391        25
    squat_ok      0.591     0.464     0.520        28

    accuracy                          0.616       198
   macro avg      0.548     0.498     0.466       198
weighted avg      0.607     0.616     0.549       198
```

Videos: jack_half/s1_mix_d2_05, jack_ok/s1_mix_d2_05, lunge_half/s1_mix_d2_03, lunge_ok/s1_mix_d2_01, lunge_ok/s1_mix_d2_05, squat_half/s1_mix_d2_01, squat_ok/s1_front_d0_01
