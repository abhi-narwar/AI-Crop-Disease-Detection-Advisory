# MobileNetV2 Model Evaluation Report (`MODEL_EVALUATION_REPORT.md`)

**Evaluated At:** 2026-11-27 10:40:52  
**Trained Model:** `saved_models/crop_disease_mobilenetv2.h5` (`MobileNetV2`)  
**Independent Test Dataset:** `dataset/processed/test` (`3,091` unseen images across `15` classes)  
**Data Leakage Check:** Class order matches model (`True`); MD5 hash overlap with `train`/`val` = `0`

---

## 1. Plain-English Guide to Every Metric

Before looking at the scores, here is what each evaluation metric means in simple terms:

- **Test Accuracy (`Top-1`):** Out of all `3,091` unseen test photos, the percentage where the model's #1 top guess matched the true disease. *(Formula: Correct Predictions ÷ Total Test Images)*.
- **Top-3 Accuracy:** The percentage of test photos where the true disease appeared inside the model's top 3 ranked suggestions.
- **Precision:** *"When the model predicts Disease X, how often is it right?"* High precision means very few false alarms.
- **Recall (Sensitivity):** *"Out of all leaves that truly have Disease X, how many did the model catch?"* High recall means very few missed infections (crucial for dangerous diseases like Late Blight).
- **F1-Score:** The harmonic mean combining Precision and Recall into one balanced score (`0.0` to `1.0`). A class only gets a high F1-Score if **both** Precision and Recall are high.
- **Support:** The exact number of real test images belonging to that class.
- **Macro Average:** Computes the simple unweighted average across all 15 classes—so a tiny class (`Potato___healthy`, `23` images) counts just as much as a huge class (`Tomato__Tomato_YellowLeaf__Curl_Virus`, `481` images). Great for spotting imbalance issues.
- **Weighted Average:** Averages per-class scores weighted by each class's `Support`—reflecting overall performance across the real distribution of test photos.
- **Confusion Matrix:** A `15 × 15` grid where each **row** is the true disease and each **column** is what MobileNetV2 predicted. Numbers on the main diagonal are correct hits; off-diagonal numbers show exact mistakes.

---

## 2. Overall Held-Out Test Performance (`3,091` Images)

| Metric | Observed Value | Interpretation |
| :--- | :---: | :--- |
| **Test Top-1 Accuracy** | **94.44%** (`2,919` / `3,091`) | `172` total misclassifications across 3,091 unseen leaves |
| **Test Top-3 Accuracy** | **99.58%** | True condition appears in top 3 candidates almost every time |
| **Macro Precision** | **0.9414** (`94.14%`) | Unweighted average precision across all 15 classes |
| **Macro Recall** | **0.9483** (`94.83%`) | Unweighted average recall across all 15 classes |
| **Macro F1-Score** | **0.9431** | Balanced unweighted average across rare & common classes |
| **Weighted Precision** | **0.9479** (`94.79%`) | Support-weighted precision across 3,091 test images |
| **Weighted Recall** | **0.9444** (`94.44%`) | Equals overall Top-1 accuracy |
| **Weighted F1-Score** | **0.9444** | Support-weighted overall F1 |

---

## 3. Per-Class Performance Metrics (`15` Classes)

| # | Class Name | Crop | Support | Correct | Errors | Precision | Recall | F1-Score | Top Confused With |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | `Pepper__bell___Bacterial_spot` | Bell Pepper | 149 | 147 | 2 | 0.9735 | 0.9866 | **0.9800** | `Pepper__bell___healthy` (1) |
| 1 | `Pepper__bell___healthy` | Bell Pepper | 221 | 217 | 4 | 0.9954 | 0.9819 | **0.9886** | `Pepper__bell___Bacterial_spot` (4) |
| 2 | `Potato___Early_blight` | Potato | 150 | 148 | 2 | 1.0000 | 0.9867 | **0.9933** | `Potato___Late_blight` (1) |
| 3 | `Potato___Late_blight` | Potato | 150 | 143 | 7 | 0.9408 | 0.9533 | **0.9470** | `Potato___healthy` (3) |
| 4 | `Potato___healthy` | Potato | 23 | 23 | 0 | 0.8846 | 1.0000 | **0.9388** | None |
| 5 | `Tomato_Bacterial_spot` | Tomato | 319 | 312 | 7 | 0.9043 | 0.9781 | **0.9398** | `Tomato_Septoria_leaf_spot` (5) |
| 6 | `Tomato_Early_blight` | Tomato | 150 | 133 | 17 | 0.8750 | 0.8867 | **0.8808** | `Tomato_Septoria_leaf_spot` (12) |
| 7 | `Tomato_Late_blight` | Tomato | 285 | 231 | 54 | 0.9872 | 0.8105 | **0.8902** | `Tomato_Leaf_Mold` (14) |
| 8 | `Tomato_Leaf_Mold` | Tomato | 143 | 141 | 2 | 0.8494 | 0.9860 | **0.9126** | `Tomato_Septoria_leaf_spot` (1) |
| 9 | `Tomato_Septoria_leaf_spot` | Tomato | 265 | 251 | 14 | 0.8423 | 0.9472 | **0.8917** | `Tomato_Bacterial_spot` (4) |
| 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` | Tomato | 252 | 242 | 10 | 0.9453 | 0.9603 | **0.9528** | `Tomato_Leaf_Mold` (3) |
| 11 | `Tomato__Target_Spot` | Tomato | 210 | 186 | 24 | 0.9738 | 0.8857 | **0.9277** | `Tomato_Bacterial_spot` (10) |
| 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` | Tomato | 481 | 457 | 24 | 0.9978 | 0.9501 | **0.9734** | `Tomato_Bacterial_spot` (9) |
| 13 | `Tomato__Tomato_mosaic_virus` | Tomato | 56 | 51 | 5 | 0.9808 | 0.9107 | **0.9444** | `Tomato_Septoria_leaf_spot` (2) |
| 14 | `Tomato_healthy` | Tomato | 237 | 237 | 0 | 0.9713 | 1.0000 | **0.9854** | None |

### Raw Scikit-Learn Classification Report

```text
                                             precision    recall  f1-score   support

              Pepper__bell___Bacterial_spot     0.9735    0.9866    0.9800       149
                     Pepper__bell___healthy     0.9954    0.9819    0.9886       221
                      Potato___Early_blight     1.0000    0.9867    0.9933       150
                       Potato___Late_blight     0.9408    0.9533    0.9470       150
                           Potato___healthy     0.8846    1.0000    0.9388        23
                      Tomato_Bacterial_spot     0.9043    0.9781    0.9398       319
                        Tomato_Early_blight     0.8750    0.8867    0.8808       150
                         Tomato_Late_blight     0.9872    0.8105    0.8902       285
                           Tomato_Leaf_Mold     0.8494    0.9860    0.9126       143
                  Tomato_Septoria_leaf_spot     0.8423    0.9472    0.8917       265
Tomato_Spider_mites_Two_spotted_spider_mite     0.9453    0.9603    0.9528       252
                        Tomato__Target_Spot     0.9738    0.8857    0.9277       210
      Tomato__Tomato_YellowLeaf__Curl_Virus     0.9978    0.9501    0.9734       481
                Tomato__Tomato_mosaic_virus     0.9808    0.9107    0.9444        56
                             Tomato_healthy     0.9713    1.0000    0.9854       237

                                   accuracy                         0.9444      3091
                                  macro avg     0.9414    0.9483    0.9431      3091
                               weighted avg     0.9479    0.9444    0.9444      3091
```

---

## 4. Classes With Lower Performance & Why Misclassifications Occur

Classes scoring below `0.93` F1-Score, `0.92` Recall, or `0.92` Precision on the held-out test set:

| Class Name | Support | Precision | Recall | F1-Score | Main Error Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Tomato_Early_blight` | 150 | 0.8750 | 0.8867 | 0.8808 | Missed `17` -> `Tomato_Septoria_leaf_spot` (12); pulled `19` false positives (mostly from `Tomato_Late_blight`: 8) |
| `Tomato_Late_blight` | 285 | 0.9872 | 0.8105 | 0.8902 | Missed `54` -> `Tomato_Leaf_Mold` (14); pulled `3` false positives (mostly from `Potato___Late_blight`: 3) |
| `Tomato_Septoria_leaf_spot` | 265 | 0.8423 | 0.9472 | 0.8917 | Missed `14` -> `Tomato_Bacterial_spot` (4); pulled `47` false positives (mostly from `Tomato_Late_blight`: 13) |
| `Tomato_Leaf_Mold` | 143 | 0.8494 | 0.9860 | 0.9126 | Missed `2` -> `Tomato_Septoria_leaf_spot` (1); pulled `25` false positives (mostly from `Tomato_Late_blight`: 14) |
| `Tomato__Target_Spot` | 210 | 0.9738 | 0.8857 | 0.9277 | Missed `24` -> `Tomato_Bacterial_spot` (10); pulled `5` false positives (mostly from `Tomato_Spider_mites_Two_spotted_spider_mite`: 3) |
| `Potato___healthy` | 23 | 0.8846 | 1.0000 | 0.9388 | Missed `0` -> `None` (0); pulled `3` false positives (mostly from `Potato___Late_blight`: 3) |
| `Tomato_Bacterial_spot` | 319 | 0.9043 | 0.9781 | 0.9398 | Missed `7` -> `Tomato_Septoria_leaf_spot` (5); pulled `33` false positives (mostly from `Tomato__Target_Spot`: 10) |
| `Tomato__Tomato_mosaic_virus` | 56 | 0.9808 | 0.9107 | 0.9444 | Missed `5` -> `Tomato_Septoria_leaf_spot` (2); pulled `1` false positives (mostly from `Tomato__Tomato_YellowLeaf__Curl_Virus`: 1) |

### Top Misclassification Pairs (Directly From Confusion Matrix)

| Actual Class | Predicted Class | Errors | % of Actual Class | Agronomic / Visual Explanation |
| :--- | :--- | :---: | :---: | :--- |
| `Tomato_Late_blight` | `Tomato_Leaf_Mold` | 14 | 4.91% | Both thrive in high humidity and produce diffuse olive-brown blotches and downy undersides that appear similar when photographed from the leaf surface. |
| `Tomato_Late_blight` | `Tomato_Septoria_leaf_spot` | 13 | 4.56% | All of these tomato foliar diseases form small-to-medium dark brown circular spots with yellow halos; once spots coalesce, distinguishing Septoria specks from Bacterial Spot or Blight lesions becomes visually subtle. |
| `Tomato_Early_blight` | `Tomato_Septoria_leaf_spot` | 12 | 8.0% | All of these tomato foliar diseases form small-to-medium dark brown circular spots with yellow halos; once spots coalesce, distinguishing Septoria specks from Bacterial Spot or Blight lesions becomes visually subtle. |
| `Tomato__Target_Spot` | `Tomato_Bacterial_spot` | 10 | 4.76% | Early Target Spot lesions start as small dark pinpoint-to-circular spots with yellow halos that closely resemble Bacterial Spot before concentric rings expand. |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | `Tomato_Bacterial_spot` | 9 | 1.87% | Severe leaf distortion, curling, and localized chlorosis/necrosis in crowded field lighting can confuse viral yellowing with bacterial leaf blighting. |
| `Tomato_Late_blight` | `Potato___Late_blight` | 8 | 2.81% | Both Potato and Tomato Late Blight are caused by the exact same oomycete pathogen (Phytophthora infestans), producing nearly identical dark water-soaked lesions. |
| `Tomato_Late_blight` | `Tomato_Early_blight` | 8 | 2.81% | Both diseases infect the same crop and create dark brown necrotic patches; overlapping blotches in advanced stages blur concentric-ring vs. water-soaked boundaries. |
| `Tomato__Target_Spot` | `Tomato_Septoria_leaf_spot` | 7 | 3.33% | All of these tomato foliar diseases form small-to-medium dark brown circular spots with yellow halos; once spots coalesce, distinguishing Septoria specks from Bacterial Spot or Blight lesions becomes visually subtle. |
| `Tomato_Bacterial_spot` | `Tomato_Septoria_leaf_spot` | 5 | 1.57% | All of these tomato foliar diseases form small-to-medium dark brown circular spots with yellow halos; once spots coalesce, distinguishing Septoria specks from Bacterial Spot or Blight lesions becomes visually subtle. |
| `Tomato_Early_blight` | `Tomato_Bacterial_spot` | 5 | 3.33% | Overlapping visual symptoms (leaf chlorosis, necrotic spotting, lighting variation, or background clutter) at 224x224 input resolution. |
| `Tomato_Late_blight` | `Tomato_Bacterial_spot` | 5 | 1.75% | Overlapping visual symptoms (leaf chlorosis, necrotic spotting, lighting variation, or background clutter) at 224x224 input resolution. |
| `Tomato_Late_blight` | `Tomato_healthy` | 5 | 1.75% | Faint edge discoloration, camera shadows, or very early localized spots near leaf margins can resemble healthy leaf shading or vice versa. |

---

## 5. Visualizations & Saved Output Files

### Confusion Matrix Heatmap (Counts & Row-Normalized Recall %)

![Confusion Matrix Heatmap](../evaluation/confusion_matrix_heatmap.png)

### Per-Class Precision, Recall & F1-Score Comparison

![Per-Class F1 Chart](../evaluation/per_class_f1_chart.png)

### Exported Evaluation Files
- **Evaluation JSON:** `evaluation/evaluation_report.json` (and synced `saved_models/evaluation_metrics.json`)
- **Per-Class Metrics CSV:** `evaluation/per_class_metrics.csv`
- **Confusion Matrix CSV:** `evaluation/confusion_matrix.csv`
- **Misclassification Pairs CSV:** `evaluation/misclassification_pairs.csv`
- **All 3,091 Image Predictions CSV:** `evaluation/test_predictions.csv`
