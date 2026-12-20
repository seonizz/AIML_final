# final_v2_rep: test (videos never used in training)

- model: cnn1d_max
- features: leg+arm
- keypoints: clean
- videos: 7, windows: 100
- window accuracy: 0.920
- window macro-F1: 0.888
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      1.000     0.500     0.667         2
     jack_ok      1.000     1.000     1.000         3
  lunge_half      1.000     0.684     0.812        19
    lunge_ok      0.864     1.000     0.927        38
  squat_half      0.947     1.000     0.973        18
    squat_ok      0.950     0.950     0.950        20

    accuracy                          0.920       100
   macro avg      0.960     0.856     0.888       100
weighted avg      0.929     0.920     0.915       100
```

Videos: jack_half/s1_mix_d1_01, jack_ok/s1_mix_d1_01, lunge_half/s1_mix_d1_01, lunge_ok/s1_mix_d1_01, lunge_ok/s1_mix_d1_02, squat_half/s1_mix_d1_01, squat_ok/s1_mix_d1_01
