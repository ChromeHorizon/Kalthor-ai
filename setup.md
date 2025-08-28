# Kalthor Text Moderation AI - Setup Guide

## Overview
This repository contains the text moderation AI system for Kalthor Discord bot. The system uses a two-stage approach:
- **Stage 1**: TinyLM filter for initial risk detection
- **Stage 2**: BERT models for detailed sexual/harmful content classification

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Models
The trained models are not included in this repository due to size limitations. You need to download them separately:

#### Option A: Download from Release (Recommended)
1. Go to the [Releases](https://github.com/ChromeHorizon/Kalthor-ai/releases) page
2. Download the latest model files
3. Extract to the project directory

#### Option B: Train Your Own Models
Follow the training instructions in the README.md file.

### 3. Run the API Server
```bash
python main.py
```

The server will start on `http://localhost:8000`

## API Endpoints

- `POST /moderate` - Moderate single text with Stage 1 + Stage 2
- `POST /moderate/batch` - Batch text moderation
- `POST /stage2/moderate` - Stage 2 only classification
- `GET /health` - Health check
- `GET /` - API info

## Model Files Required

The following model directories should be present:
- `models/stage1-minilm-risk-detector/` - Stage 1 TinyLM model
- `bert_sexual_model/` - Stage 2 sexual content BERT model
- `bert_harmful_model/` - Stage 2 harmful content BERT model

## Configuration

The system is optimized for high-throughput processing across 30+ Discord guilds with:
- Thread pool workers: 8
- Batch processing enabled
- Fast inference with DistilBERT models

## Troubleshooting

If you encounter issues:
1. Check that all model files are downloaded
2. Verify Python dependencies are installed
3. Check the logs for specific error messages
4. Ensure sufficient disk space for model loading
