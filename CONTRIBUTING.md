# 🤝 Contributing to DeepTrace

Thank you for your interest in contributing to DeepTrace! This document provides guidelines and instructions for contributing.

---

## Getting Started

1. **Fork** the repository
2. **Clone** your fork: `git clone https://github.com/YOUR_USERNAME/deeptrace.git`
3. **Create a branch**: `git checkout -b feature/your-feature-name`
4. **Set up** the development environment (see [Setup Guide](docs/SETUP_GUIDE.md))

---

## Development Workflow

### Code Style

- Follow **PEP 8** for Python code
- Use **type hints** for function signatures
- Write **docstrings** for all public functions/classes
- Maximum line length: 100 characters
- Use meaningful variable names

### Commit Messages

Follow the conventional commit format:
```
feat: add video batch processing
fix: correct FFT normalisation for grayscale inputs
docs: update API reference with video endpoint
test: add unit tests for FrequencyCNN
refactor: simplify face detector fallback logic
```

### Pull Request Process

1. Ensure all tests pass: `python test_engine.py`
2. Update documentation if adding new features
3. Add your changes to the CHANGELOG
4. Submit a PR with a clear description of changes

---

## Project Architecture

```
ai_model/     → Neural network code (model, preprocessing, inference)
backend/      → FastAPI REST API
streamlit_app/ → Streamlit frontend
notebooks/    → Training notebooks
docs/         → Documentation
```

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed architecture documentation.

---

## Key Areas for Contribution

### 🧠 AI Model
- Additional face detection backends (RetinaFace, YOLO)
- New frequency-domain features (DCT, wavelet)
- Adversarial robustness training
- Model compression (quantisation, pruning)

### 🌐 Backend
- Video analysis API endpoint
- Batch image analysis
- PostgreSQL support
- Redis caching for frequent queries

### 🎨 Frontend
- Real-time video stream analysis
- Batch upload support
- Dark/light theme toggle
- Mobile-responsive layout improvements

### 📚 Documentation
- Tutorial videos
- API usage examples in multiple languages
- Deployment guides for cloud platforms (AWS, GCP, Azure)

---

## Testing

```bash
# Run inference test
python test_engine.py

# Run FastAPI backend test
uvicorn backend.main:app --reload

# Run Streamlit frontend
python -m streamlit run streamlit_app/app.py
```

---

## Code of Conduct

- Be respectful and constructive in all interactions
- Follow the project's coding standards
- Report bugs with reproducible examples
- Credit original authors when building on existing work

---

*Thank you for contributing to DeepTrace! 🔍*
