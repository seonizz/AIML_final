# diag_leg_cnn1d: test (videos never used in training)

- model: cnn1d
- features: leg+arm
- keypoints: clean
- videos: 7, windows: 116
- window accuracy: 0.784
- window macro-F1: 0.706
- video accuracy (window probabilities averaged per video): 0.857

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      0.333     0.500     0.400         2
     jack_ok      0.750     1.000     0.857         3
  lunge_half      1.000     0.364     0.533        22
    lunge_ok      0.763     1.000     0.865        45
  squat_half      0.739     0.895     0.810        19
    squat_ok      0.895     0.680     0.773        25

    accuracy                          0.784       116
   macro avg      0.747     0.740     0.706       116
weighted avg      0.825     0.784     0.765       116
```

Videos: jack_half/s1_mix_d1_01, jack_ok/s1_mix_d1_01, lunge_half/s1_mix_d1_01, lunge_ok/s1_mix_d1_01, lunge_ok/s1_mix_d1_02, squat_half/s1_mix_d1_01, squat_ok/s1_mix_d1_01
