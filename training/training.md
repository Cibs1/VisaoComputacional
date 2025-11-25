# 🧠 Model Training

We trained a convolutional neural network for gesture classification using the MobileNetV2 architecture. The model was initialized with ImageNet pretrained weights, and its final classifier layer was replaced with a linear layer outputting 35 classes corresponding to HaGRID gesture categories.

---

## 1. Loss Function

We used the standard **Cross-Entropy Loss**, which is defined for multi-class classification as:

\[
\mathcal{L} = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)
\]

This is well-suited for one-hot encoded class labels.

---

## 2. Optimizer

The **Adam** optimizer was used with a learning rate of \( 10^{-4} \):

\[
\theta_{t+1} = \theta_t - \alpha \cdot \frac{m_t}{\sqrt{v_t} + \epsilon}
\]

Adam combines momentum and RMSProp, providing stable convergence.

---

## 3. Learning Rate Scheduling

To prevent stagnation during training, we use:

- StepLR: reduce LR by factor 0.5 every 5 epochs

This helps the model refine weights in later epochs.

---

## 4. Training Loop

For each epoch:

1. Forward pass  
2. Compute loss  
3. Backpropagate gradients  
4. Update weights  
5. Compute training accuracy  

This corresponds to the **TP9 – Deep Learning** slides (backpropagation).

---

## 5. Validation Loop

Runs in evaluation mode with no gradient computation:

- Measures validation loss  
- Measures validation accuracy  

The best model (highest validation accuracy) is saved to disk.

---

## 6. TensorBoard Logging

We record:

- Train/val loss  
- Train/val accuracy  
- LR schedule  

This provides a visual summary of the training process.

---

## 7. Hardware

Training supports both:

- CPU (slower but works)  
- CUDA-enabled GPU (recommended)  

PyTorch automatically selects the available device.

---

## 8. Saved Model

The best-performing model is saved as:

