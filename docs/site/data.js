window.PORTFOLIO_DATA = {
 "generated_at": "2026-12-10 21:25",
 "device": "cuda",
 "dataset": {
  "name": "LivDet 2013",
  "sensors": [
   "Biometrika",
   "Digital",
   "Italdata",
   "Sagem"
  ],
  "n_train": 11503,
  "n_val": 3254,
  "n_test": 2085,
  "counts": {
   "train": {
    "BodyDouble_高仿翻模": 739,
    "EcoFlex_硅橡胶": 492,
    "Gelatin_明胶": 492,
    "Latex_乳胶": 1274,
    "Live_真人活体": 6009,
    "Modasil_改性硅胶": 492,
    "Playdoh_橡皮泥": 751,
    "WoodGlue_木胶": 1254
   },
   "test": {
    "BodyDouble_高仿翻模": 131,
    "EcoFlex_硅橡胶": 54,
    "Gelatin_明胶": 64,
    "Latex_乳胶": 176,
    "Live_真人活体": 1336,
    "Modasil_改性硅胶": 64,
    "Playdoh_橡皮泥": 90,
    "WoodGlue_木胶": 170
   }
  }
 },
 "demos": [
  {
   "file": "BodyDouble_高仿翻模.jpg",
   "asset": "assets/samples/BodyDouble_高仿翻模.jpg",
   "truth": "BodyDouble",
   "truth_zh": "BodyDouble",
   "is_live": false,
   "p_real": 0.0436,
   "material": "木胶（伪造）",
   "material_label": "WoodGlue_木胶",
   "conf": 0.9153,
   "topk": [
    {
     "label": "WoodGlue_木胶",
     "name_zh": "木胶（伪造）",
     "prob": 0.9153
    },
    {
     "label": "Gelatin_明胶",
     "name_zh": "明胶（伪造）",
     "prob": 0.0248
    },
    {
     "label": "BodyDouble_高仿翻模",
     "name_zh": "高仿翻模（伪造）",
     "prob": 0.0233
    }
   ],
   "flat_pred_zh": "木胶（伪造）",
   "flat_conf": 0.8795,
   "latency_ms": 41.9,
   "live_ok": true,
   "mat_ok": false,
   "ok": false
  },
  {
   "file": "EcoFlex_硅橡胶.jpg",
   "asset": "assets/samples/EcoFlex_硅橡胶.jpg",
   "truth": "EcoFlex",
   "truth_zh": "EcoFlex",
   "is_live": false,
   "p_real": 0.0465,
   "material": "硅橡胶（伪造）",
   "material_label": "EcoFlex_硅橡胶",
   "conf": 0.842,
   "topk": [
    {
     "label": "EcoFlex_硅橡胶",
     "name_zh": "硅橡胶（伪造）",
     "prob": 0.842
    },
    {
     "label": "WoodGlue_木胶",
     "name_zh": "木胶（伪造）",
     "prob": 0.0315
    },
    {
     "label": "BodyDouble_高仿翻模",
     "name_zh": "高仿翻模（伪造）",
     "prob": 0.0291
    }
   ],
   "flat_pred_zh": "硅橡胶（伪造）",
   "flat_conf": 0.8915,
   "latency_ms": 21.7,
   "live_ok": true,
   "mat_ok": true,
   "ok": true
  },
  {
   "file": "Gelatin_明胶.jpg",
   "asset": "assets/samples/Gelatin_明胶.jpg",
   "truth": "Gelatin",
   "truth_zh": "Gelatin",
   "is_live": false,
   "p_real": 0.0488,
   "material": "明胶（伪造）",
   "material_label": "Gelatin_明胶",
   "conf": 0.9582,
   "topk": [
    {
     "label": "Gelatin_明胶",
     "name_zh": "明胶（伪造）",
     "prob": 0.9582
    },
    {
     "label": "EcoFlex_硅橡胶",
     "name_zh": "硅橡胶（伪造）",
     "prob": 0.0102
    },
    {
     "label": "Modasil_改性硅胶",
     "name_zh": "改性硅胶（伪造）",
     "prob": 0.0084
    }
   ],
   "flat_pred_zh": "明胶（伪造）",
   "flat_conf": 0.9081,
   "latency_ms": 20.5,
   "live_ok": true,
   "mat_ok": true,
   "ok": true
  },
  {
   "file": "Latex_乳胶.jpg",
   "asset": "assets/samples/Latex_乳胶.jpg",
   "truth": "Latex",
   "truth_zh": "Latex",
   "is_live": false,
   "p_real": 0.0486,
   "material": "木胶（伪造）",
   "material_label": "WoodGlue_木胶",
   "conf": 0.8685,
   "topk": [
    {
     "label": "WoodGlue_木胶",
     "name_zh": "木胶（伪造）",
     "prob": 0.8685
    },
    {
     "label": "Latex_乳胶",
     "name_zh": "乳胶（伪造）",
     "prob": 0.0412
    },
    {
     "label": "Gelatin_明胶",
     "name_zh": "明胶（伪造）",
     "prob": 0.0253
    }
   ],
   "flat_pred_zh": "乳胶（伪造）",
   "flat_conf": 0.6782,
   "latency_ms": 21.5,
   "live_ok": true,
   "mat_ok": false,
   "ok": false
  },
  {
   "file": "Live_真人活体.jpg",
   "asset": "assets/samples/Live_真人活体.jpg",
   "truth": "Live",
   "truth_zh": "Live",
   "is_live": true,
   "p_real": 0.9536,
   "material": "真人活体",
   "material_label": "1_Real",
   "conf": 0.9536,
   "topk": [
    {
     "label": "1_Real",
     "name_zh": "真人活体",
     "prob": 0.9536
    }
   ],
   "flat_pred_zh": "真人活体",
   "flat_conf": 0.9067,
   "latency_ms": 10.0,
   "live_ok": true,
   "mat_ok": true,
   "ok": true
  },
  {
   "file": "Modasil_改性硅胶.jpg",
   "asset": "assets/samples/Modasil_改性硅胶.jpg",
   "truth": "Modasil",
   "truth_zh": "Modasil",
   "is_live": false,
   "p_real": 0.0453,
   "material": "改性硅胶（伪造）",
   "material_label": "Modasil_改性硅胶",
   "conf": 0.9296,
   "topk": [
    {
     "label": "Modasil_改性硅胶",
     "name_zh": "改性硅胶（伪造）",
     "prob": 0.9296
    },
    {
     "label": "Latex_乳胶",
     "name_zh": "乳胶（伪造）",
     "prob": 0.0146
    },
    {
     "label": "BodyDouble_高仿翻模",
     "name_zh": "高仿翻模（伪造）",
     "prob": 0.0128
    }
   ],
   "flat_pred_zh": "改性硅胶（伪造）",
   "flat_conf": 0.9288,
   "latency_ms": 26.8,
   "live_ok": true,
   "mat_ok": true,
   "ok": true
  },
  {
   "file": "Playdoh_橡皮泥.jpg",
   "asset": "assets/samples/Playdoh_橡皮泥.jpg",
   "truth": "Playdoh",
   "truth_zh": "Playdoh",
   "is_live": false,
   "p_real": 0.0481,
   "material": "橡皮泥（伪造）",
   "material_label": "Playdoh_橡皮泥",
   "conf": 0.9055,
   "topk": [
    {
     "label": "Playdoh_橡皮泥",
     "name_zh": "橡皮泥（伪造）",
     "prob": 0.9055
    },
    {
     "label": "Latex_乳胶",
     "name_zh": "乳胶（伪造）",
     "prob": 0.0222
    },
    {
     "label": "BodyDouble_高仿翻模",
     "name_zh": "高仿翻模（伪造）",
     "prob": 0.0186
    }
   ],
   "flat_pred_zh": "橡皮泥（伪造）",
   "flat_conf": 0.9034,
   "latency_ms": 26.4,
   "live_ok": true,
   "mat_ok": true,
   "ok": true
  },
  {
   "file": "WoodGlue_木胶.jpg",
   "asset": "assets/samples/WoodGlue_木胶.jpg",
   "truth": "WoodGlue",
   "truth_zh": "WoodGlue",
   "is_live": false,
   "p_real": 0.0502,
   "material": "木胶（伪造）",
   "material_label": "WoodGlue_木胶",
   "conf": 0.9093,
   "topk": [
    {
     "label": "WoodGlue_木胶",
     "name_zh": "木胶（伪造）",
     "prob": 0.9093
    },
    {
     "label": "Modasil_改性硅胶",
     "name_zh": "改性硅胶（伪造）",
     "prob": 0.0241
    },
    {
     "label": "Gelatin_明胶",
     "name_zh": "明胶（伪造）",
     "prob": 0.0201
    }
   ],
   "flat_pred_zh": "木胶（伪造）",
   "flat_conf": 0.8791,
   "latency_ms": 22.9,
   "live_ok": true,
   "mat_ok": true,
   "ok": true
  }
 ],
 "demo_summary": {
  "n": 8,
  "live_ok": 8,
  "mat_ok": 6
 },
 "threshold_sweep": [
  {
   "thr": 0.05,
   "far": 0.4433,
   "frr": 0.0,
   "acc": 0.8408
  },
  {
   "thr": 0.06,
   "far": 0.0814,
   "frr": 0.0007,
   "acc": 0.9703
  },
  {
   "thr": 0.07,
   "far": 0.0628,
   "frr": 0.0015,
   "acc": 0.9765
  },
  {
   "thr": 0.08,
   "far": 0.0547,
   "frr": 0.0022,
   "acc": 0.9789
  },
  {
   "thr": 0.09,
   "far": 0.0494,
   "frr": 0.0022,
   "acc": 0.9808
  },
  {
   "thr": 0.1,
   "far": 0.0467,
   "frr": 0.0022,
   "acc": 0.9818
  },
  {
   "thr": 0.11,
   "far": 0.0467,
   "frr": 0.003,
   "acc": 0.9813
  },
  {
   "thr": 0.12,
   "far": 0.0387,
   "frr": 0.003,
   "acc": 0.9842
  },
  {
   "thr": 0.13,
   "far": 0.0374,
   "frr": 0.003,
   "acc": 0.9847
  },
  {
   "thr": 0.14,
   "far": 0.0347,
   "frr": 0.003,
   "acc": 0.9856
  },
  {
   "thr": 0.15,
   "far": 0.0334,
   "frr": 0.003,
   "acc": 0.9861
  },
  {
   "thr": 0.16,
   "far": 0.0334,
   "frr": 0.003,
   "acc": 0.9861
  },
  {
   "thr": 0.17,
   "far": 0.032,
   "frr": 0.003,
   "acc": 0.9866
  },
  {
   "thr": 0.18,
   "far": 0.032,
   "frr": 0.003,
   "acc": 0.9866
  },
  {
   "thr": 0.19,
   "far": 0.0307,
   "frr": 0.003,
   "acc": 0.9871
  },
  {
   "thr": 0.2,
   "far": 0.0307,
   "frr": 0.003,
   "acc": 0.9871
  },
  {
   "thr": 0.21,
   "far": 0.0307,
   "frr": 0.0037,
   "acc": 0.9866
  },
  {
   "thr": 0.22,
   "far": 0.0307,
   "frr": 0.0037,
   "acc": 0.9866
  },
  {
   "thr": 0.23,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.24,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.25,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.26,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.27,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.28,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.29,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.3,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.31,
   "far": 0.028,
   "frr": 0.0045,
   "acc": 0.9871
  },
  {
   "thr": 0.32,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.33,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.34,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.35,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.36,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.37,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.38,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.39,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.4,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.41,
   "far": 0.0267,
   "frr": 0.0045,
   "acc": 0.9875
  },
  {
   "thr": 0.42,
   "far": 0.0254,
   "frr": 0.0052,
   "acc": 0.9875
  },
  {
   "thr": 0.43,
   "far": 0.0254,
   "frr": 0.0052,
   "acc": 0.9875
  },
  {
   "thr": 0.44,
   "far": 0.0254,
   "frr": 0.0052,
   "acc": 0.9875
  },
  {
   "thr": 0.45,
   "far": 0.0254,
   "frr": 0.0052,
   "acc": 0.9875
  },
  {
   "thr": 0.46,
   "far": 0.024,
   "frr": 0.0052,
   "acc": 0.988
  },
  {
   "thr": 0.47,
   "far": 0.0214,
   "frr": 0.006,
   "acc": 0.9885
  },
  {
   "thr": 0.48,
   "far": 0.0214,
   "frr": 0.0067,
   "acc": 0.988
  },
  {
   "thr": 0.49,
   "far": 0.0214,
   "frr": 0.0067,
   "acc": 0.988
  },
  {
   "thr": 0.5,
   "far": 0.0214,
   "frr": 0.0067,
   "acc": 0.988
  },
  {
   "thr": 0.51,
   "far": 0.0214,
   "frr": 0.0067,
   "acc": 0.988
  },
  {
   "thr": 0.52,
   "far": 0.02,
   "frr": 0.0067,
   "acc": 0.9885
  },
  {
   "thr": 0.53,
   "far": 0.02,
   "frr": 0.0075,
   "acc": 0.988
  },
  {
   "thr": 0.54,
   "far": 0.02,
   "frr": 0.0075,
   "acc": 0.988
  },
  {
   "thr": 0.55,
   "far": 0.02,
   "frr": 0.0075,
   "acc": 0.988
  },
  {
   "thr": 0.56,
   "far": 0.0187,
   "frr": 0.0075,
   "acc": 0.9885
  },
  {
   "thr": 0.57,
   "far": 0.0187,
   "frr": 0.0075,
   "acc": 0.9885
  },
  {
   "thr": 0.58,
   "far": 0.0187,
   "frr": 0.0075,
   "acc": 0.9885
  },
  {
   "thr": 0.59,
   "far": 0.0174,
   "frr": 0.0075,
   "acc": 0.989
  },
  {
   "thr": 0.6,
   "far": 0.0174,
   "frr": 0.0075,
   "acc": 0.989
  },
  {
   "thr": 0.61,
   "far": 0.0174,
   "frr": 0.0075,
   "acc": 0.989
  },
  {
   "thr": 0.62,
   "far": 0.0174,
   "frr": 0.0082,
   "acc": 0.9885
  },
  {
   "thr": 0.63,
   "far": 0.0174,
   "frr": 0.009,
   "acc": 0.988
  },
  {
   "thr": 0.64,
   "far": 0.0174,
   "frr": 0.009,
   "acc": 0.988
  },
  {
   "thr": 0.65,
   "far": 0.0174,
   "frr": 0.009,
   "acc": 0.988
  },
  {
   "thr": 0.66,
   "far": 0.0174,
   "frr": 0.009,
   "acc": 0.988
  },
  {
   "thr": 0.67,
   "far": 0.0174,
   "frr": 0.009,
   "acc": 0.988
  },
  {
   "thr": 0.68,
   "far": 0.0174,
   "frr": 0.0097,
   "acc": 0.9875
  },
  {
   "thr": 0.69,
   "far": 0.0174,
   "frr": 0.0097,
   "acc": 0.9875
  },
  {
   "thr": 0.7,
   "far": 0.0174,
   "frr": 0.0097,
   "acc": 0.9875
  },
  {
   "thr": 0.71,
   "far": 0.016,
   "frr": 0.0097,
   "acc": 0.988
  },
  {
   "thr": 0.72,
   "far": 0.016,
   "frr": 0.0097,
   "acc": 0.988
  },
  {
   "thr": 0.73,
   "far": 0.016,
   "frr": 0.0097,
   "acc": 0.988
  },
  {
   "thr": 0.74,
   "far": 0.016,
   "frr": 0.0105,
   "acc": 0.9875
  },
  {
   "thr": 0.75,
   "far": 0.016,
   "frr": 0.0105,
   "acc": 0.9875
  },
  {
   "thr": 0.76,
   "far": 0.016,
   "frr": 0.0105,
   "acc": 0.9875
  },
  {
   "thr": 0.77,
   "far": 0.0147,
   "frr": 0.0105,
   "acc": 0.988
  },
  {
   "thr": 0.78,
   "far": 0.0147,
   "frr": 0.0105,
   "acc": 0.988
  },
  {
   "thr": 0.79,
   "far": 0.0147,
   "frr": 0.012,
   "acc": 0.9871
  },
  {
   "thr": 0.8,
   "far": 0.0147,
   "frr": 0.0127,
   "acc": 0.9866
  },
  {
   "thr": 0.81,
   "far": 0.0134,
   "frr": 0.0135,
   "acc": 0.9866
  },
  {
   "thr": 0.82,
   "far": 0.0134,
   "frr": 0.0135,
   "acc": 0.9866
  },
  {
   "thr": 0.83,
   "far": 0.0134,
   "frr": 0.015,
   "acc": 0.9856
  },
  {
   "thr": 0.84,
   "far": 0.0134,
   "frr": 0.0165,
   "acc": 0.9847
  },
  {
   "thr": 0.85,
   "far": 0.0107,
   "frr": 0.018,
   "acc": 0.9847
  },
  {
   "thr": 0.86,
   "far": 0.0107,
   "frr": 0.018,
   "acc": 0.9847
  },
  {
   "thr": 0.87,
   "far": 0.0107,
   "frr": 0.018,
   "acc": 0.9847
  },
  {
   "thr": 0.88,
   "far": 0.0093,
   "frr": 0.0195,
   "acc": 0.9842
  },
  {
   "thr": 0.89,
   "far": 0.0093,
   "frr": 0.0195,
   "acc": 0.9842
  },
  {
   "thr": 0.9,
   "far": 0.0093,
   "frr": 0.0202,
   "acc": 0.9837
  },
  {
   "thr": 0.91,
   "far": 0.0093,
   "frr": 0.021,
   "acc": 0.9832
  },
  {
   "thr": 0.92,
   "far": 0.0093,
   "frr": 0.021,
   "acc": 0.9832
  },
  {
   "thr": 0.93,
   "far": 0.0093,
   "frr": 0.024,
   "acc": 0.9813
  },
  {
   "thr": 0.94,
   "far": 0.0067,
   "frr": 0.0284,
   "acc": 0.9794
  },
  {
   "thr": 0.95,
   "far": 0.004,
   "frr": 0.1602,
   "acc": 0.8959
  }
 ],
 "test_probs": {
  "summary": {
   "n_real": 1336,
   "n_fake": 749,
   "mean_p_real_real": 0.9461,
   "mean_p_real_fake": 0.0709,
   "hist": {
    "bins": [
     0.0,
     0.05,
     0.1,
     0.15,
     0.2,
     0.25,
     0.3,
     0.35,
     0.4,
     0.45,
     0.5,
     0.55,
     0.6,
     0.65,
     0.7,
     0.75,
     0.8,
     0.85,
     0.9,
     0.95,
     1.0
    ],
    "real": [
     0,
     3,
     1,
     0,
     2,
     0,
     0,
     0,
     1,
     2,
     1,
     0,
     2,
     1,
     1,
     3,
     7,
     3,
     187,
     1122
    ],
    "fake": [
     417,
     297,
     10,
     2,
     2,
     0,
     1,
     0,
     1,
     3,
     1,
     2,
     0,
     0,
     1,
     1,
     3,
     1,
     4,
     3
    ]
   }
  }
 },
 "benchmark": {
  "n": 40,
  "mean_ms": 11.7,
  "p50_ms": 11.3,
  "p95_ms": 16.3,
  "fps": 85.4,
  "device": "cuda"
 },
 "metrics": {
  "cascade": {
   "l1_model": "efficientnet_b0",
   "l2_model": "efficientnet_b0",
   "l1_classes": [
    "1_Real",
    "2_Fake"
   ],
   "l2_classes": [
    "BodyDouble_高仿翻模",
    "EcoFlex_硅橡胶",
    "Gelatin_明胶",
    "Latex_乳胶",
    "Modasil_改性硅胶",
    "Playdoh_橡皮泥",
    "WoodGlue_木胶"
   ],
   "n_test": 2085,
   "l1": {
    "accuracy": 0.988009592326139,
    "sensitivity": 0.9786381842456608,
    "specificity": 0.9932634730538922,
    "far": 0.021361815754339118,
    "frr": 0.006736526946107785,
    "tp": 733,
    "fn": 16,
    "fp": 9,
    "tn": 1327,
    "far_n": "16/749",
    "frr_n": "9/1336"
   },
   "l2": {
    "accuracy": 0.8867667121418826,
    "n": 733
   },
   "end_to_end": {
    "accuracy": 0.9482014388489208,
    "flat_baseline": 0.9535
   },
   "confusion": [
    [
     122,
     0,
     0,
     0,
     0,
     0,
     4,
     5
    ],
    [
     0,
     53,
     1,
     0,
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     64,
     0,
     0,
     0,
     0,
     0
    ],
    [
     4,
     7,
     2,
     117,
     8,
     4,
     0,
     34
    ],
    [
     0,
     0,
     0,
     2,
     1327,
     1,
     5,
     1
    ],
    [
     0,
     0,
     0,
     0,
     0,
     62,
     0,
     2
    ],
    [
     1,
     0,
     0,
     0,
     5,
     0,
     83,
     1
    ],
    [
     1,
     0,
     2,
     13,
     3,
     1,
     1,
     149
    ]
   ],
   "labels": [
    "BodyDouble_高仿翻模",
    "EcoFlex_硅橡胶",
    "Gelatin_明胶",
    "Latex_乳胶",
    "Live_真人活体",
    "Modasil_改性硅胶",
    "Playdoh_橡皮泥",
    "WoodGlue_木胶"
   ]
  },
  "stage1": {
   "model": "efficientnet_b0",
   "test_top1": 0.988009592326139,
   "test_top5": "",
   "precision_macro": 0.9879784968680569,
   "recall_macro": 0.9859508286497765,
   "f1_macro": 0.986950444736354,
   "params_M": 4.01,
   "n_test": 2085,
   "per_class": {
    "1_Real": {
     "precision": 0.9880863737900223,
     "recall": 0.9932634730538922,
     "f1": 0.9906681597611049,
     "support": 1336
    },
    "2_Fake": {
     "precision": 0.9878706199460916,
     "recall": 0.9786381842456608,
     "f1": 0.9832327297116029,
     "support": 749
    }
   },
   "confusion": [
    [
     1327,
     9
    ],
    [
     16,
     733
    ]
   ],
   "labels": [
    "1_Real",
    "2_Fake"
   ]
  },
  "stage2": {
   "model": "efficientnet_b0",
   "test_top1": 0.8825100133511349,
   "test_top5": "",
   "precision_macro": 0.8981033526823597,
   "recall_macro": 0.9177118775260895,
   "f1_macro": 0.9053538591092264,
   "params_M": 4.02,
   "n_test": 749,
   "per_class": {
    "BodyDouble_高仿翻模": {
     "precision": 0.9384615384615385,
     "recall": 0.9312977099236641,
     "f1": 0.9348659003831418,
     "support": 131
    },
    "EcoFlex_硅橡胶": {
     "precision": 0.8833333333333333,
     "recall": 0.9814814814814815,
     "f1": 0.9298245614035088,
     "support": 54
    },
    "Gelatin_明胶": {
     "precision": 0.927536231884058,
     "recall": 1.0,
     "f1": 0.9624060150375939,
     "support": 64
    },
    "Latex_乳胶": {
     "precision": 0.8857142857142857,
     "recall": 0.7045454545454546,
     "f1": 0.7848101265822784,
     "support": 176
    },
    "Modasil_改性硅胶": {
     "precision": 0.9253731343283582,
     "recall": 0.96875,
     "f1": 0.9465648854961832,
     "support": 64
    },
    "Playdoh_橡皮泥": {
     "precision": 0.945054945054945,
     "recall": 0.9555555555555556,
     "f1": 0.9502762430939227,
     "support": 90
    },
    "WoodGlue_木胶": {
     "precision": 0.78125,
     "recall": 0.8823529411764706,
     "f1": 0.8287292817679558,
     "support": 170
    }
   },
   "confusion": [
    [
     122,
     0,
     0,
     0,
     0,
     4,
     5
    ],
    [
     0,
     53,
     1,
     0,
     0,
     0,
     0
    ],
    [
     0,
     0,
     64,
     0,
     0,
     0,
     0
    ],
    [
     5,
     7,
     2,
     124,
     4,
     0,
     34
    ],
    [
     0,
     0,
     0,
     0,
     62,
     0,
     2
    ],
    [
     2,
     0,
     0,
     1,
     0,
     86,
     1
    ],
    [
     1,
     0,
     2,
     15,
     1,
     1,
     150
    ]
   ],
   "labels": [
    "BodyDouble_高仿翻模",
    "EcoFlex_硅橡胶",
    "Gelatin_明胶",
    "Latex_乳胶",
    "Modasil_改性硅胶",
    "Playdoh_橡皮泥",
    "WoodGlue_木胶"
   ]
  },
  "flat8": {
   "mobilenet_v3_large": {
    "model": "mobilenet_v3_large",
    "test_top1": 0.9534772182254196,
    "test_top5": "",
    "precision_macro": 0.9011633290150847,
    "recall_macro": 0.9234537762260038,
    "f1_macro": 0.9095952139342716,
    "params_M": 4.21,
    "n_test": 2085,
    "per_class": {
     "BodyDouble_高仿翻模": {
      "precision": 0.9682539682539683,
      "recall": 0.9312977099236641,
      "f1": 0.9494163424124513,
      "support": 131
     },
     "EcoFlex_硅橡胶": {
      "precision": 0.8059701492537313,
      "recall": 1.0,
      "f1": 0.8925619834710744,
      "support": 54
     },
     "Gelatin_明胶": {
      "precision": 0.8732394366197183,
      "recall": 0.96875,
      "f1": 0.9185185185185185,
      "support": 64
     },
     "Latex_乳胶": {
      "precision": 0.8827586206896552,
      "recall": 0.7272727272727273,
      "f1": 0.7975077881619937,
      "support": 176
     },
     "Live_真人活体": {
      "precision": 0.9888558692421991,
      "recall": 0.9962574850299402,
      "f1": 0.9925428784489188,
      "support": 1336
     },
     "Modasil_改性硅胶": {
      "precision": 0.9411764705882353,
      "recall": 1.0,
      "f1": 0.9696969696969697,
      "support": 64
     },
     "Playdoh_橡皮泥": {
      "precision": 0.9010989010989011,
      "recall": 0.9111111111111111,
      "f1": 0.9060773480662984,
      "support": 90
     },
     "WoodGlue_木胶": {
      "precision": 0.847953216374269,
      "recall": 0.8529411764705882,
      "f1": 0.8504398826979472,
      "support": 170
     }
    },
    "confusion": [
     [
      122,
      0,
      0,
      0,
      0,
      0,
      5,
      4
     ],
     [
      0,
      54,
      0,
      0,
      0,
      0,
      0,
      0
     ],
     [
      0,
      1,
      62,
      0,
      1,
      0,
      0,
      0
     ],
     [
      3,
      12,
      4,
      128,
      5,
      2,
      1,
      21
     ],
     [
      0,
      0,
      1,
      1,
      1331,
      0,
      3,
      0
     ],
     [
      0,
      0,
      0,
      0,
      0,
      64,
      0,
      0
     ],
     [
      1,
      0,
      0,
      1,
      5,
      0,
      82,
      1
     ],
     [
      0,
      0,
      4,
      15,
      4,
      2,
      0,
      145
     ]
    ],
    "labels": [
     "BodyDouble_高仿翻模",
     "EcoFlex_硅橡胶",
     "Gelatin_明胶",
     "Latex_乳胶",
     "Live_真人活体",
     "Modasil_改性硅胶",
     "Playdoh_橡皮泥",
     "WoodGlue_木胶"
    ]
   },
   "efficientnet_b0": {
    "model": "efficientnet_b0",
    "test_top1": 0.9525179856115108,
    "test_top5": "",
    "precision_macro": 0.9117194147226735,
    "recall_macro": 0.9225212640816596,
    "f1_macro": 0.9147097161642874,
    "params_M": 4.02,
    "n_test": 2085,
    "per_class": {
     "BodyDouble_高仿翻模": {
      "precision": 0.9465648854961832,
      "recall": 0.9465648854961832,
      "f1": 0.9465648854961832,
      "support": 131
     },
     "EcoFlex_硅橡胶": {
      "precision": 0.8571428571428571,
      "recall": 1.0,
      "f1": 0.9230769230769231,
      "support": 54
     },
     "Gelatin_明胶": {
      "precision": 0.96875,
      "recall": 0.96875,
      "f1": 0.96875,
      "support": 64
     },
     "Latex_乳胶": {
      "precision": 0.8985507246376812,
      "recall": 0.7045454545454546,
      "f1": 0.7898089171974523,
      "support": 176
     },
     "Live_真人活体": {
      "precision": 0.9881217520415738,
      "recall": 0.9962574850299402,
      "f1": 0.9921729407379799,
      "support": 1336
     },
     "Modasil_改性硅胶": {
      "precision": 0.9411764705882353,
      "recall": 1.0,
      "f1": 0.9696969696969697,
      "support": 64
     },
     "Playdoh_橡皮泥": {
      "precision": 0.9010989010989011,
      "recall": 0.9111111111111111,
      "f1": 0.9060773480662984,
      "support": 90
     },
     "WoodGlue_木胶": {
      "precision": 0.7923497267759563,
      "recall": 0.8529411764705882,
      "f1": 0.8215297450424929,
      "support": 170
     }
    },
    "confusion": [
     [
      124,
      0,
      0,
      0,
      0,
      0,
      5,
      2
     ],
     [
      0,
      54,
      0,
      0,
      0,
      0,
      0,
      0
     ],
     [
      0,
      1,
      62,
      0,
      1,
      0,
      0,
      0
     ],
     [
      5,
      8,
      0,
      124,
      3,
      2,
      1,
      33
     ],
     [
      0,
      0,
      0,
      0,
      1331,
      0,
      3,
      2
     ],
     [
      0,
      0,
      0,
      0,
      0,
      64,
      0,
      0
     ],
     [
      1,
      0,
      0,
      0,
      6,
      0,
      82,
      1
     ],
     [
      1,
      0,
      2,
      14,
      6,
      2,
      0,
      145
     ]
    ],
    "labels": [
     "BodyDouble_高仿翻模",
     "EcoFlex_硅橡胶",
     "Gelatin_明胶",
     "Latex_乳胶",
     "Live_真人活体",
     "Modasil_改性硅胶",
     "Playdoh_橡皮泥",
     "WoodGlue_木胶"
    ]
   },
   "resnet18": {
    "model": "resnet18",
    "test_top1": 0.943884892086331,
    "test_top5": "",
    "precision_macro": 0.8930924575410559,
    "recall_macro": 0.9028701829402047,
    "f1_macro": 0.8934669820110599,
    "params_M": 11.18,
    "n_test": 2085,
    "per_class": {
     "BodyDouble_高仿翻模": {
      "precision": 0.9457364341085271,
      "recall": 0.9312977099236641,
      "f1": 0.9384615384615385,
      "support": 131
     },
     "EcoFlex_硅橡胶": {
      "precision": 0.7397260273972602,
      "recall": 1.0,
      "f1": 0.8503937007874016,
      "support": 54
     },
     "Gelatin_明胶": {
      "precision": 0.9516129032258065,
      "recall": 0.921875,
      "f1": 0.9365079365079365,
      "support": 64
     },
     "Latex_乳胶": {
      "precision": 0.8721804511278195,
      "recall": 0.6590909090909091,
      "f1": 0.7508090614886731,
      "support": 176
     },
     "Live_真人活体": {
      "precision": 0.9815634218289085,
      "recall": 0.9962574850299402,
      "f1": 0.9888558692421991,
      "support": 1336
     },
     "Modasil_改性硅胶": {
      "precision": 0.9264705882352942,
      "recall": 0.984375,
      "f1": 0.9545454545454546,
      "support": 64
     },
     "Playdoh_橡皮泥": {
      "precision": 0.9195402298850575,
      "recall": 0.8888888888888888,
      "f1": 0.903954802259887,
      "support": 90
     },
     "WoodGlue_木胶": {
      "precision": 0.807909604519774,
      "recall": 0.8411764705882353,
      "f1": 0.8242074927953891,
      "support": 170
     }
    },
    "confusion": [
     [
      122,
      0,
      0,
      0,
      1,
      0,
      4,
      4
     ],
     [
      0,
      54,
      0,
      0,
      0,
      0,
      0,
      0
     ],
     [
      0,
      2,
      59,
      0,
      3,
      0,
      0,
      0
     ],
     [
      3,
      17,
      2,
      116,
      7,
      3,
      0,
      28
     ],
     [
      1,
      0,
      0,
      1,
      1331,
      0,
      2,
      1
     ],
     [
      0,
      0,
      0,
      1,
      0,
      63,
      0,
      0
     ],
     [
      3,
      0,
      0,
      0,
      6,
      0,
      80,
      1
     ],
     [
      0,
      0,
      1,
      15,
      8,
      2,
      1,
      143
     ]
    ],
    "labels": [
     "BodyDouble_高仿翻模",
     "EcoFlex_硅橡胶",
     "Gelatin_明胶",
     "Latex_乳胶",
     "Live_真人活体",
     "Modasil_改性硅胶",
     "Playdoh_橡皮泥",
     "WoodGlue_木胶"
    ]
   }
  },
  "loso": [
   {
    "留出传感器": "Sagem",
    "同设备val": 0.9489,
    "跨设备test": 0.6435426377844804
   },
   {
    "留出传感器": "Digital",
    "同设备val": 0.9328,
    "跨设备test": 0.632630410654828
   },
   {
    "留出传感器": "Italdata",
    "同设备val": 0.9465,
    "跨设备test": 0.4871621621621622
   },
   {
    "留出传感器": "Biometrika",
    "同设备val": 0.9508,
    "跨设备test": 0.6477581521739131
   }
  ]
 }
};
