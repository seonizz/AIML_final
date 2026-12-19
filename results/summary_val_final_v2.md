# final_v2: validation (held-out videos)

- model: cnn1d_max
- features: leg+arm
- keypoints: clean
- best_epoch: 7
- videos: 7, windows: 172
- window accuracy: 0.901
- window macro-F1: 0.873
- video accuracy (window probabilities averaged per video): 1.000

Per-class report (window level):

```
              precision    recall  f1-score   support

   jack_half      0.909     1.000     0.952        30
     jack_ok      1.000     1.000     1.000        37
  lunge_half      0.824     1.000     0.903        14
    lunge_ok      1.000     0.935     0.966        46
  squat_half      0.692     0.857     0.766        21
    squat_ok      0.812     0.542     0.650        24

    accuracy                          0.901       172
   macro avg      0.873     0.889     0.873       172
weighted avg      0.906     0.901     0.897       172
```

Videos: jack_half/s1_mix_d2_05, jack_ok/s1_mix_d2_05, lunge_half/s1_mix_d2_03, lunge_ok/s1_mix_d2_01, lunge_ok/s1_mix_d2_05, squat_half/s1_mix_d2_01, squat_ok/s1_front_d0_01
