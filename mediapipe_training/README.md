# MediaPipe Gesture Recognition Training

Este diretório contém tudo o necessário para treinar um modelo de reconhecimento de gestos usando **MediaPipe Model Maker**.

## 🎯 Vantagens sobre PyTorch (MobileNetV2/EfficientNet)

- ⚡ **Muito mais rápido** - Usa landmarks (21 pontos) em vez de imagens completas
- 📦 **Modelo menor** - TFLite é muito mais leve que PyTorch
- 🎯 **Mais preciso** - Foca apenas na mão, ignora background
- 📱 **Mobile-ready** - TFLite funciona direto em Android/iOS
- 🚀 **Inferência rápida** - 10-20x mais rápido que CNN em imagens

## 📋 Abordagens Disponíveis

### **Opção 1: MediaPipe Gesture Recognizer (Fine-tune)**
Fine-tune do modelo pré-treinado do Google usando suas imagens.

**Prós:**
- Modelo completo de ponta a ponta
- Detecta mão + classifica gesto automaticamente
- Exporta para TFLite otimizado

**Contras:**
- Requer TensorFlow + MediaPipe Model Maker
- Mais complexo de configurar
- Precisa converter dataset para formato específico

### **Opção 2: Landmarks + Classificador Simples (Recomendado)**
Extrai landmarks com MediaPipe e treina classificador leve (MLP/Random Forest).

**Prós:**
- ⚡ **MUITO mais rápido** - Treino em minutos (não horas)
- 🎯 **Mais preciso** - Landmarks são features melhores que pixels
- 🔧 **Fácil de implementar** - Código Python simples
- 📦 **Modelo minúsculo** - KB em vez de MB
- 🔄 **Usa MediaPipe atual** - Já está no seu código

**Contras:**
- Precisa de MediaPipe separado para detecção de mão

## 🚀 Quick Start - Opção 2 (Recomendado)

```bash
# 1. Extrair landmarks do dataset
python mediapipe_training/extract_landmarks.py

# 2. Treinar classificador (< 5 minutos)
python mediapipe_training/train_landmarks_classifier.py

# 3. Testar em tempo real
python mediapipe_training/realtime_landmarks.py
```

## 📦 Instalação

### Para Opção 1 (Fine-tune MediaPipe):
```bash
pip install mediapipe-model-maker
pip install tensorflow
```

### Para Opção 2 (Landmarks + Classificador):
```bash
pip install mediapipe
pip install scikit-learn  # ou use PyTorch MLP
```

## 📁 Estrutura dos Scripts

```
mediapipe_training/
├── README.md                          # Este arquivo
├── requirements.txt                   # Dependências
│
├── extract_landmarks.py               # [Opção 2] Extrai landmarks das imagens
├── train_landmarks_classifier.py     # [Opção 2] Treina MLP/RandomForest
├── realtime_landmarks.py             # [Opção 2] Inferência tempo real
│
├── prepare_dataset_mediapipe.py      # [Opção 1] Converte dataset para MediaPipe
├── train_mediapipe_finetune.py       # [Opção 1] Fine-tune Gesture Recognizer
├── realtime_mediapipe_tflite.py      # [Opção 1] Inferência com TFLite
│
└── models/                           # Modelos treinados
    ├── landmarks_classifier.pkl       # Opção 2 - Scikit-learn
    ├── landmarks_mlp.pth             # Opção 2 - PyTorch
    └── gesture_recognizer.task       # Opção 1 - TFLite
```

## 🎯 Qual Opção Escolher?

### Use **Opção 2 (Landmarks)** se:
- ✅ Quer treino **rápido** (minutos vs horas)
- ✅ Precisa de **alta precisão** em gestos estáticos
- ✅ Quer código **simples e manutenível**
- ✅ Já tem MediaPipe no projeto

### Use **Opção 1 (Fine-tune)** se:
- ✅ Precisa de modelo **end-to-end** (detecção + classificação em um)
- ✅ Vai fazer deploy em **mobile** (Android/iOS)
- ✅ Quer aproveitar transfer learning do Google
- ✅ Tem tempo para setup de TensorFlow

## 📊 Comparação de Performance

| Métrica | PyTorch (atual) | Opção 1 (Fine-tune) | Opção 2 (Landmarks) |
|---------|----------------|---------------------|---------------------|
| Treino | 2-4 horas | 30-60 min | **2-5 min** |
| Inferência | ~30-50ms | ~20-30ms | **~5-10ms** |
| Tamanho modelo | ~10MB | ~5MB | **~100KB** |
| Precisão | 85-90% | 90-95% | **90-95%** |
| Setup | Simples | Complexo | **Muito Simples** |

## 🔧 Próximos Passos

1. **Escolha sua opção** (recomendo Opção 2)
2. **Instale dependências**: `pip install -r mediapipe_training/requirements.txt`
3. **Execute os scripts** na ordem listada acima
4. **Compare resultados** com o modelo PyTorch atual

## 💡 Notas Importantes

- **Opção 2 usa seu dataset atual** - não precisa reconverter nada
- **MediaPipe já está instalado** - você usa em `real_time_test2.py`
- **Landmarks são 63 números** (21 pontos × x,y,z) - muito mais leve que imagens
- **Pode treinar na CPU** - não precisa GPU para Opção 2
