# final_v3: validation (held-out videos)

- model: cnn1d_max
- features: leg+arm
- keypoints: clean
- best_epoch: 5
- videos: 7, windows: 152
- window accuracy: 0.993
- window macro-F1: 0.989
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      1.000     1.000     1.000        30
     jack_ok      1.000     1.000     1.000        37
  lunge_half      1.000     1.000     1.000        14
    lunge_ok      1.000     1.000     1.000        41
  squat_half      1.000     0.944     0.971        18
    squat_ok      0.923     1.000     0.960        12

    accuracy                          0.993       152
   macro avg      0.987     0.991     0.989       152
weighted avg      0.994     0.993     0.993       152
```

Videos: jack_half/s1_mix_d2_05, jack_ok/s1_mix_d2_05, lunge_half/s1_mix_d2_03, lunge_ok/s1_mix_d2_01, lunge_ok/s1_mix_d2_05, squat_half/s1_mix_d2_01, squat_ok/s1_front_d0_01
