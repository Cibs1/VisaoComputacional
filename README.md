# VisaoComputacional
Trabalho de Visao Computacional

# architecture
[ Webcam Frame ]
       ↓
[ MediaPipe Hand Detection ]
       ↓
[ Compute Hand Bounding Box ]
       ↓
[ Crop Hand ]
       ↓
[ Resize 224×224 ]
       ↓
[ Normalize (ImageNet) ]
       ↓
[ CNN Classifier (PyTorch) ]
       ↓
[ Predicted Gesture Label ]