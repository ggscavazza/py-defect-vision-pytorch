# py-defect-vision-pytorch

![CI](https://github.com/ggscavazza/py-defect-vision-pytorch/actions/workflows/ci.yml/badge.svg)

## English
**Senior Python / PyTorch AI project** featuring a compact 2D CNN (`model_cnn.py`) for industrial surface defect detection (`ok`, `scratch`, `dent`, `crack`), ONNX opset 17 export, a lightweight deterministic fallback pipeline (`defect_pipeline.py`), a zero-dependency **HTTP API** (`server.py`), an **installable PWA Inspection Studio** (`web/`), and **Docker Compose** deployment.

### Features
- PyTorch 2D CNN (`Conv2d -> BatchNorm -> ReLU -> MaxPool -> AdaptiveAvgPool -> Linear`)
- ONNX opset 17 export with dynamic batch axis
- Pixel normalization & numerically stable softmax
- Zero-dependency HTTP API (`GET /api/v1/health`, `POST /api/v1/inspect`) with strict `[0.0, 1.0]` input validation and path-traversal protection
- Installable PWA Inspection Studio with live presets, probability bars, and inspection history
- Non-root Dockerfile & Docker Compose with healthcheck

### Run Locally
```bash
python server.py
# Open http://localhost:8080
```

### Run with Docker Compose
```bash
docker compose up --build
```

### Run Tests (Unit + API Integration)
```bash
python -m unittest -v
```

---

## Português
**Projeto Sênior Python / PyTorch IA** com CNN 2D compacta (`model_cnn.py`) para detecção de defeitos de superfície (`ok`, `scratch`, `dent`, `crack`), exportação ONNX opset 17, pipeline determinístico fallback (`defect_pipeline.py`), **API HTTP sem dependências externas** (`server.py`), **PWA instalável Defect Vision Studio** (`web/`) e **Docker Compose**.

### Funcionalidades
- CNN 2D em PyTorch (`Conv2d -> BatchNorm -> ReLU -> MaxPool -> AdaptiveAvgPool -> Linear`)
- Exportação ONNX opset 17 com eixo de batch dinâmico
- Normalização de pixels e softmax numericamente estável
- API HTTP (`GET /api/v1/health`, `POST /api/v1/inspect`) com validação estrita `[0.0, 1.0]` e proteção contra path traversal
- PWA instalável com presets, barras de probabilidade e histórico de inspeções
- Dockerfile non-root e Docker Compose com healthcheck

### Executar Localmente
```bash
python server.py
# Acesse http://localhost:8080
```

### Executar com Docker Compose
```bash
docker compose up --build
```

### Executar Testes (Unitários + Integração HTTP)
```bash
python -m unittest -v
```
