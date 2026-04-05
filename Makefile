# InterviewAI — Developer Commands
# Usage: make <target>

.PHONY: install run test test-cov lint clean setup

# ── Setup ──────────────────────────────────────────────────────────────────────
install:
	python -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt
	cp -n .env.example .env || true
	@echo "✅ Installation complete. Edit .env and add your ANTHROPIC_API_KEY"

setup: install
	mkdir -p data/resumes data/jds logs
	@echo "✅ Project directories created"

# ── Run ────────────────────────────────────────────────────────────────────────
run:
	streamlit run src/app.py

# ── Tests ──────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html
	@echo "📊 Coverage report saved to htmlcov/index.html"

test-fast:
	pytest tests/ -v -m "not slow and not integration"

# ── Code quality ───────────────────────────────────────────────────────────────
lint:
	python -m flake8 src/ tests/ --max-line-length=100 --ignore=E501,W503
	python -m mypy src/ --ignore-missing-imports

format:
	python -m black src/ tests/ --line-length=100

# ── Cleanup ────────────────────────────────────────────────────────────────────
clean:
	rm -rf __pycache__ .pytest_cache htmlcov .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	@echo "✅ Cleaned"

clean-sessions:
	rm -f checkpoints.db
	@echo "⚠️  All interview sessions deleted"

# ── Help ───────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "InterviewAI — Available Commands"
	@echo "─────────────────────────────────"
	@echo "  make install       Install dependencies + create .env"
	@echo "  make setup         Install + create data directories"
	@echo "  make run           Start the Streamlit app"
	@echo "  make test          Run all tests"
	@echo "  make test-cov      Run tests with coverage report"
	@echo "  make test-fast     Run fast tests only (skip slow/integration)"
	@echo "  make lint          Run flake8 + mypy"
	@echo "  make format        Auto-format with black"
	@echo "  make clean         Remove build artifacts"
	@echo "  make clean-sessions Delete all checkpoint data"
	@echo ""
