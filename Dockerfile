# Stage 1: compile the C++ distance library.
FROM gcc:latest AS builder
RUN apt-get update && apt-get install -y cmake
WORKDIR /app
COPY src_cpp/ /app/src_cpp/
RUN mkdir build_cpp && cd build_cpp && \
    cmake ../src_cpp && \
    make

# Stage 2: Python service.
FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image small.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Bring in the compiled C++ library.
COPY --from=builder /app/build_cpp/libdistance.so /app/build_cpp/

# App code, demo data, and the prebuilt index folder.
# If index/ has the big corpus the API serves it, otherwise it builds from demo data.
COPY src_python/ /app/src_python/
COPY data/ /app/data/
COPY index/ /app/index/

ENV PYTHONPATH=/app/src_python
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "src_python.main:app", "--host", "0.0.0.0", "--port", "8000"]
