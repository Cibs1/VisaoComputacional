# 🧪 Model Evaluation with Confusion Matrix

To thoroughly evaluate the performance of the trained gesture classifier, we implemented a dedicated evaluation module that computes a **confusion matrix** and detailed **classification metrics**.

This analysis goes significantly beyond simple accuracy and provides insight into how the model behaves on each gesture class.

---

## 🔷 Why a Confusion Matrix?

In multi-class classification tasks like gesture recognition, accuracy alone is insufficient. Some gestures may be easy to classify, while others are visually similar and prone to confusion.

A confusion matrix reveals:

- which gestures are commonly misclassified  
- which gestures are reliably recognized  
- symmetry/asymmetry in misclassification  
- pairs of visually similar gestures  
- weaknesses in the model that may affect real-time OS control  

---

## 🔷 Metrics Computed

For each gesture class, the module computes:

### ✓ **Precision**
How many predicted instances of a gesture were actually correct.

### ✓ **Recall**
How many actual instances of a gesture were correctly detected by the model.

### ✓ **F1-score**
Harmonic mean of precision and recall.

### ✓ **Support**
Number of test samples for each gesture.

### ✓ **Overall accuracy**
\[
\text{Accuracy} = \frac{\text{correct predictions}}{\text{total samples}}
\]

---

## 🔷 Outputs

The module saves:

- **confusion_matrix.png** — full heatmap  
- **classification_report.json** — numerical metrics  
- **classification_report.md** — formatted report for documentation  

These files are included in the project’s evaluation section.

---

## 🔷 Importance for Real-Time Gesture Control

Understanding misclassification patterns ensures that:

- dangerous gesture confusions are identified  
- unreliable gestures can be removed or re-trained  
- OS-level interactions remain safe and predictable  

This evaluation stage bridges the gap between model training and real-world deployment.
