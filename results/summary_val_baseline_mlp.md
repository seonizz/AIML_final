# baseline_mlp: validation (held-out videos)

- model: mlp
- features: raw
- keypoints: clean
- best_epoch: 12
- videos: 6, windows: 109
- window accuracy: 0.514
- window macro-F1: 0.467
- video accuracy (window probabilities averaged per video): 0.667

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      1.000     0.500     0.667         8
     jack_ok      0.833     0.714     0.769         7
  lunge_half      0.000     0.000     0.000        16
    lunge_ok      0.436     1.000     0.608        24
  squat_half      0.333     0.080     0.129        25
    squat_ok      0.553     0.724     0.627        29

    accuracy                          0.514       109
   macro avg      0.526     0.503     0.467       109
weighted avg      0.446     0.514     0.428       109
```

Videos: jack_half/s2_mix_d2_01, jack_ok/s1_front_d0_01, lunge_half/s1_front_d0_01, lunge_ok/s1_front_d0_01, squat_half/s2_mix_d2_01, squat_ok/s1_mix_d1_01
