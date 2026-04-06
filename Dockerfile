# Base image -- slim = no dev tools, much smaller
FROM python:3.12-slim

# Set working directory inside container
WORKDIR /app

# Install curl for the health check command
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# LAYER ORDER MATTERS:
# Copy requirements first -- Docker caches this layer
# If your code changes but requirements dont, pip install is skipped
COPY requirements.docker.txt .
RUN pip install --no-cache-dir -r requirements.docker.txt

# Copy source code and model AFTER dependencies
# Code changes frequently, dependencies rarely
COPY src/ ./src/
COPY models/ ./models/

# Document the port (does not publish it)
EXPOSE 8000

# Health check -- Docker marks container unhealthy if this fails
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the API server
# JSON array form = exec form = correct signal handling
CMD ["uvicorn", "src.serve.serve:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]