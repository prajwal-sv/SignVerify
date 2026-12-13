# Dockerfile - tells Hugging Face how to build and run SignVerify online

# 1. start from a small computer that already has Python 3.12
FROM python:3.12-slim

# 2. install the packages (same TensorFlow and Keras versions used for training)
RUN pip install --no-cache-dir \
    tensorflow-cpu==2.22.0 \
    keras==3.16.0 \
    fastapi \
    uvicorn \
    python-multipart \
    pillow

# 3. copy our project files into the folder /app
WORKDIR /app
COPY backend ./backend
COPY frontend ./frontend
COPY models ./models
COPY outputs ./outputs

# 4. start the server from inside the backend folder
#    Hugging Face opens port 7860, and 0.0.0.0 lets people from outside connect
WORKDIR /app/backend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
