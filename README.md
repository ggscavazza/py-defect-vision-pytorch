# py-defect-vision-pytorch

## English
**Senior Python / PyTorch AI project** providing a compact CNN architecture (`model_cnn.py`) for industrial surface defect detection (`ok`, `scratch`, `dent`, `crack`), ONNX export specification, plus a lightweight deterministic preprocessing and fallback inference pipeline (`defect_pipeline.py`) that runs cleanly in CPU-only CI environments.

### Features
- PyTorch 2D CNN (`Conv2d -> BatchNorm -> ReLU -> MaxPool -> AdaptiveAvgPool -> Linear`)
- ONNX opset 17 export with dynamic batch axis
- Pixel normalization & numerically stable softmax
- Zero-dependency fallback classifier for edge/CI validation

### Run Tests
```bash
python -m unittest -v
```

### Optional PyTorch Usage
```bash
pip install torch onnx
```

---

## Português
**Projeto Sênior Python / PyTorch IA** com arquitetura CNN compacta (`model_cnn.py`) para detecção de defeitos de superfície (`ok`, `scratch`, `dent`, `crack`), exportação ONNX e pipeline leve de pré-processamento e inferência fallback (`defect_pipeline.py`) executável em CI sem GPU.

### Funcionalidades
- CNN 2D em PyTorch (`Conv2d -> BatchNorm -> ReLU -> MaxPool -> AdaptiveAvgPool -> Linear`)
- Exportação ONNX opset 17 com eixo de batch dinâmico
- Normalização de pixels e softmax numericamente estável
- Classificador fallback sem dependências pesadas para CI e edge

### Executar Testes
```bash
python -m unittest -v
```
