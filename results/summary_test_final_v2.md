# final_v2: test (videos never used in training)

- model: cnn1d_max
- features: leg+arm
- keypoints: clean
- videos: 7, windows: 116
- window accuracy: 0.845
- window macro-F1: 0.792
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      0.333     0.500     0.400         2
     jack_ok      1.000     1.000     1.000         3
  lunge_half      0.824     0.636     0.718        22
    lunge_ok      0.840     0.933     0.884        45
  squat_half      0.826     1.000     0.905        19
    squat_ok      0.950     0.760     0.844        25

    accuracy                          0.845       116
   macro avg      0.795     0.805     0.792       116
weighted avg      0.854     0.845     0.842       116
```

Videos: jack_half/s1_mix_d1_01, jack_ok/s1_mix_d1_01, lunge_half/s1_mix_d1_01, lunge_ok/s1_mix_d1_01, lunge_ok/s1_mix_d1_02, squat_half/s1_mix_d1_01, squat_ok/s1_mix_d1_01
