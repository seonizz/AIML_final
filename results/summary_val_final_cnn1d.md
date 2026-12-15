# final_cnn1d: validation (held-out videos)

- model: cnn1d
- features: angle+arm
- keypoints: clean
- best_epoch: 15
- videos: 7, windows: 172
- window accuracy: 0.843
- window macro-F1: 0.801
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      0.938     1.000     0.968        30
     jack_ok      1.000     1.000     1.000        37
  lunge_half      0.722     0.929     0.812        14
    lunge_ok      0.953     0.891     0.921        46
  squat_half      0.550     0.524     0.537        21
    squat_ok      0.591     0.542     0.565        24

    accuracy                          0.843       172
   macro avg      0.792     0.814     0.801       172
weighted avg      0.842     0.843     0.841       172
```

Videos: jack_half/s1_mix_d2_05, jack_ok/s1_mix_d2_05, lunge_half/s1_mix_d2_03, lunge_ok/s1_mix_d2_01, lunge_ok/s1_mix_d2_05, squat_half/s1_mix_d2_01, squat_ok/s1_front_d0_01
