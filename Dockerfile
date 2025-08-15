# Step 1: Use a lightweight Python image
FROM python:3.10-slim

# Step 2: Set working directory
WORKDIR /app

# Step 3: Install OS-level dependencies (gcc is needed for some Python packages)
RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

# Step 4: Copy requirements first (better caching)
COPY requirements.txt .

# Step 5: Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Step 6: Download TextBlob corpora
RUN python -m textblob.download_corpora

# Step 7: Copy project files
COPY . .

# Step 8: Expose the app port (change if your app runs on another port)
EXPOSE 5000

# Step 9: Run the app
CMD ["streamlit", "run", "app.py", "--server.port=5000", "--server.address=0.0.0.0", "--server.headless=true"]


