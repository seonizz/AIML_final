# baseline_mlp: test (videos never used in training)

- model: mlp
- features: raw
- keypoints: clean
- videos: 7, windows: 143
- window accuracy: 0.587
- window macro-F1: 0.442
- video accuracy (window probabilities averaged per video): 0.714

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      1.000     0.167     0.286         6
     jack_ok      0.500     0.571     0.533         7
  lunge_half      0.000     0.000     0.000        26
    lunge_ok      0.584     1.000     0.738        52
  squat_half      0.556     0.435     0.488        23
    squat_ok      0.630     0.586     0.607        29

    accuracy                          0.587       143
   macro avg      0.545     0.460     0.442       143
weighted avg      0.496     0.587     0.508       143
```

Videos: jack_half/s1_mix_d1_01, jack_ok/s1_mix_d1_01, lunge_half/s1_mix_d1_01, lunge_ok/s1_mix_d1_01, lunge_ok/s1_mix_d1_02, squat_half/s1_mix_d1_01, squat_ok/s1_mix_d1_01
