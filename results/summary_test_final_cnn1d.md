# final_cnn1d: test (videos never used in training)

- model: cnn1d
- features: angle+arm
- keypoints: clean
- videos: 7, windows: 116
- window accuracy: 0.819
- window macro-F1: 0.754
- video accuracy (window probabilities averaged per video): 0.857

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      0.500     0.500     0.500         2
     jack_ok      0.750     1.000     0.857         3
  lunge_half      1.000     0.409     0.581        22
    lunge_ok      0.763     1.000     0.865        45
  squat_half      0.850     0.895     0.872        19
    squat_ok      0.909     0.800     0.851        25

    accuracy                          0.819       116
   macro avg      0.795     0.767     0.754       116
weighted avg      0.849     0.819     0.803       116
```

Videos: jack_half/s1_mix_d1_01, jack_ok/s1_mix_d1_01, lunge_half/s1_mix_d1_01, lunge_ok/s1_mix_d1_01, lunge_ok/s1_mix_d1_02, squat_half/s1_mix_d1_01, squat_ok/s1_mix_d1_01
