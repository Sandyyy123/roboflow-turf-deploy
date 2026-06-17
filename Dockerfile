FROM python:3.11-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" python-multipart pydantic Pillow

COPY . .

EXPOSE 8080
# DEMO mode works out of the box; set ROBOFLOW_API_KEY + ROBOFLOW_MODEL_ID for real inference.
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8080"]
