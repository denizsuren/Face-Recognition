# Face Recognition System

A FastAPI-based face recognition system that extracts face embeddings with InsightFace, searches similar identities with FAISS, and stores passport-style user records in PostgreSQL.

## Overview

This project provides a complete local face recognition workflow for identity verification scenarios such as airport security demos, access control prototypes, or biometric registration experiments. It detects faces from images or camera frames, converts them into normalized 512-dimensional embeddings, compares them against a FAISS similarity index, and maps matched vectors to user records stored in PostgreSQL.

## Features

- Face detection and embedding extraction using InsightFace.
- Fast vector similarity search with FAISS `IndexFlatIP`.
- PostgreSQL storage for user identity and passport metadata.
- FastAPI endpoints for identifying users and registering new users.
- Camera-based client for capturing a live frame and checking it against the API.
- Debug endpoints for validating FAISS and database consistency.
- Optional batch embedding generation from an `images/` dataset folder.

## Project Structure

```text
.
├── api.py          # FastAPI service for identification, user registration, and debug checks
├── camera.py       # Camera client that captures a frame and sends embeddings to the API
├── embedding.py    # Dataset preprocessing, FAISS index creation, and PostgreSQL migration
├── control.py      # Simple FAISS index inspection and search test script
└── README.md       # Project documentation
```

Generated runtime files may include:

```text
embeddings.pkl      # Extracted face embeddings
metadata.pkl        # Metadata for indexed images
face_index.faiss    # FAISS vector index
```

## Requirements

- Python 3.9 or newer
- PostgreSQL
- A webcam for `camera.py`
- Python packages:
  - `fastapi`
  - `uvicorn`
  - `opencv-python`
  - `insightface`
  - `onnxruntime`
  - `faiss-cpu`
  - `numpy`
  - `psycopg2-binary`
  - `requests`
  - `python-multipart`

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install fastapi uvicorn opencv-python insightface onnxruntime faiss-cpu numpy psycopg2-binary requests python-multipart
```

## Database Setup

Create a PostgreSQL database that matches the configuration in `api.py` and `embedding.py`.

Default configuration used by `api.py`:

```python
DB_CONFIG = {
    "dbname": "fastapi",
    "user": "postgres",
    "password": "password123",
    "host": "localhost",
    "port": "5432"
}
```

Before running the project, update the database credentials in both `api.py` and `embedding.py` for your local PostgreSQL environment.

## Usage

### 1. Prepare Training Images

Create an `images/` folder in the project root and place face images inside it:

```text
images/
├── person_1.jpg
├── person_2.png
└── person_3.jpeg
```

### 2. Generate Embeddings and Build the Index

Run:

```bash
python embedding.py
```

This script:

- Extracts face embeddings from images.
- Saves embeddings to `embeddings.pkl`.
- Builds `face_index.faiss`.
- Creates the `passports` table in PostgreSQL.
- Migrates image metadata into the database.
- Verifies that FAISS positions and database `user_id` values are aligned.

### 3. Start the API

Run:

```bash
python api.py
```

The API will start at:

```text
http://localhost:8000
```

### 4. Run the Camera Client

In a second terminal, run:

```bash
python camera.py
```

The camera client opens your webcam. Press `q` to capture the current frame, or press `ESC` to cancel. If the captured face matches an existing FAISS vector above the configured similarity threshold, the user is identified. Otherwise, the script prompts for a name and passport ID, then registers the new user.

## API Endpoints

### `POST /identify`

Identifies a user from a face embedding.

Request body:

```json
{
  "embedding": [0.0123, -0.0456, 0.0789]
}
```

Possible response:

```json
{
  "status": "matched",
  "similarity": 0.72,
  "user": {
    "user_id": 0,
    "name": "person_1_face0",
    "passport_id": "TR-123456"
  }
}
```

### `POST /add_user`

Adds a new user from an existing embedding.

Request body:

```json
{
  "name": "Jane Doe",
  "passport_id": "TR-987654",
  "embedding": [0.0123, -0.0456, 0.0789]
}
```

### `POST /add_user_from_image`

Adds a new user by uploading an image file.

Form fields:

- `name`
- `passport_id`
- `file`

### `GET /debug/stats`

Returns FAISS and database record counts, threshold settings, sequential ID status, and index type.

### `GET /debug/mapping_check`

Checks whether FAISS vector positions correctly map to PostgreSQL `user_id` values.

### `GET /debug/test_search`

Runs a sample FAISS search for debugging.

### `POST /debug/test_identify`

Returns detailed similarity, threshold, and mapping information for a submitted embedding.

## How Matching Works

InsightFace returns normalized face embeddings. The project stores these embeddings in a FAISS `IndexFlatIP` index, where inner product similarity is used for comparison. The FAISS vector position is treated as the PostgreSQL `user_id`, so keeping the FAISS index and database table synchronized is essential.

The default similarity threshold is:

```python
SIMILARITY_THRESHOLD = 0.55
```

If the top similarity score is greater than or equal to this threshold, the user is treated as a match. Otherwise, the user is treated as new.

## Notes

- This project is designed for local development and prototyping.
- Do not commit real passport data, biometric data, database passwords, or generated FAISS indexes to a public repository.
- For production use, move database credentials into environment variables, add authentication, validate uploads more strictly, and review biometric privacy requirements for your jurisdiction.

## License

No license has been specified yet. Add a license file before distributing or publishing this project.
