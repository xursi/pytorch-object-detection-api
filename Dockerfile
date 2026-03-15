# Use a Python base image, compatible with ARM architecture if needed
# For ARM-based macOS (M1/M2/M3 chips), ensure you use an ARM-compatible base image.
# Python 3.9-slim-buster is generally multi-arch compatible.
FROM python:3.9-slim-buster

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install system dependencies if any are needed for Python packages
# For example, if you use OpenCV, you might need build-essential, cmake, etc.
# RUN apt-get update && apt-get install -y --no-install-recommends \
#    build-essential \
#    cmake \
#    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code into the container
COPY main.py .
COPY detector.pth .

# Expose the port that FastAPI will run on
EXPOSE 7001

# Command to run the FastAPI application using Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7001"]