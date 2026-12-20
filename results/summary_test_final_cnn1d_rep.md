# final_cnn1d_rep: test (videos never used in training)

- model: cnn1d
- features: angle+arm
- keypoints: clean
- videos: 7, windows: 100
- window accuracy: 0.870
- window macro-F1: 0.824
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      1.000     0.500     0.667         2
     jack_ok      0.750     1.000     0.857         3
  lunge_half      1.000     0.474     0.643        19
    lunge_ok      0.792     1.000     0.884        38
  squat_half      0.944     0.944     0.944        18
    squat_ok      0.950     0.950     0.950        20

    accuracy                          0.870       100
   macro avg      0.906     0.811     0.824       100
weighted avg      0.893     0.870     0.857       100
```

Videos: jack_half/s1_mix_d1_01, jack_ok/s1_mix_d1_01, lunge_half/s1_mix_d1_01, lunge_ok/s1_mix_d1_01, lunge_ok/s1_mix_d1_02, squat_half/s1_mix_d1_01, squat_ok/s1_mix_d1_01
