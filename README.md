# Kalthor Stage 1 TinyLM Filter API

A high-performance Python API service that provides **Stage 1 filtering** for Discord text moderation using Microsoft TinyLM. Optimized for handling **30+ guilds** simultaneously with minimal latency.

## Architecture

This service implements a **two-stage moderation pipeline**:

1. **Stage 1 (This API)**: Microsoft TinyLM-based binary risk detection (safe vs risky)
   - **Fast filtering** to reduce load on expensive Stage 2 LLM
   - **High throughput** optimized for 30+ guilds
   - **Low latency** (~50-200ms per request)

2. **Stage 2 (Now Available)**: DialoGPT-based hate speech classification with severity levels
   - Only processes messages flagged by Stage 1
   - **Hate speech severity classification** (none, low, medium, high)
   - **Context-aware analysis** for better accuracy
   - Integrated into the main `/moderate` endpoint

## Performance Optimizations

### For 30+ Guilds:
- **8 Thread Pool Workers** for concurrent processing
- **4 Uvicorn Workers** for multi-process handling
- **Batch Processing** endpoint for high throughput
- **GPU Acceleration** (if available)
- **Reduced token length** (256 vs 512) for speed
- **Thread-local model instances** to prevent conflicts

### Expected Performance:
- **Concurrent requests**: ✅ Yes, handles multiple simultaneous requests
- **Response time**: ~50-200ms per request
- **Throughput**: 10-50 requests/second (depending on VPS specs)
- **Memory usage**: ~2-4GB (with multiple model instances)

## Setup

### Prerequisites

- Python 3.8+
- PyTorch
- Transformers library
- VPS with 4+ CPU cores recommended

### Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure your model is in the correct location:
```
models/
└── stage1-minilm-risk-detector/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.txt
    └── special_tokens_map.json
```

### Running the Service

#### Option 1: Using the startup script (Recommended)
```bash
./start.sh
```

#### Option 2: Direct Python execution
```bash
python3 main.py
```

The service will be available at `http://localhost:8000`

## API Endpoints

### Health Check
- **GET** `/health` - Detailed health status with performance info
- **GET** `/` - Basic health check

### Moderation
- **POST** `/moderate` - Single text moderation with Stage 1 + Stage 2 (optimized for speed)
- **POST** `/moderate/batch` - Batch text moderation (for high throughput)
- **POST** `/stage2/moderate` - Stage 2 only - hate speech classification with severity levels

#### Single Text Request Format
```json
{
  "text": "Message to moderate"
}
```

#### Single Text Response Format
```json
{
  "is_risky": true,
  "confidence": 0.85,
  "risk_score": 0.85,
  "stage": 1,
  "needs_stage2": true,
  "reason": "Stage 1: Content flagged for Stage 2 review (confidence: 0.850)",
  "processing_time_ms": 45.2
}
```

#### Batch Request Format
```json
{
  "texts": [
    "Message 1 to moderate",
    "Message 2 to moderate",
    "Message 3 to moderate"
  ]
}
```

#### Batch Response Format
```json
{
  "results": [
    {
      "text": "Message 1 to moderate",
      "is_risky": false,
      "confidence": 0.92,
      "risk_score": 0.08,
      "stage": 1,
      "needs_stage2": false
    }
  ],
  "batch_processing_time_ms": 120.5,
  "avg_time_per_text_ms": 40.2,
  "texts_processed": 3
}
```

## Integration with Kalthor Bot

### Node.js Client Example

```javascript
const axios = require('axios');

class Stage1ModerationClient {
    constructor(baseUrl = 'http://localhost:8000') {
        this.baseUrl = baseUrl;
    }

    async moderateText(text) {
        try {
            const response = await axios.post(`${this.baseUrl}/moderate`, {
                text: text
            }, {
                timeout: 10000,
                headers: { "Content-Type": "application/json" }
            });
            
            return response.data;
        } catch (error) {
            console.error('Stage 1 moderation error:', error.message);
            return { is_risky: false, error: error.message };
        }
    }

    async moderateBatch(texts) {
        try {
            const response = await axios.post(`${this.baseUrl}/moderate/batch`, {
                texts: texts
            }, {
                timeout: 30000,
                headers: { "Content-Type": "application/json" }
            });
            
            return response.data;
        } catch (error) {
            console.error('Stage 1 batch moderation error:', error.message);
            return { results: [], error: error.message };
        }
    }
}

// Usage
const client = new Stage1ModerationClient();
const result = await client.moderateText("Hello world");
console.log(result);
```

## Configuration

### Environment Variables
- `PORT` - API port (default: 8000)
- `HOST` - API host (default: 0.0.0.0)
- `WORKERS` - Number of Uvicorn workers (default: 4)
- `THREAD_POOL_SIZE` - Thread pool size (default: 8)

### Performance Tuning

For different server configurations:

#### Small VPS (2-4 cores, 4GB RAM)
```bash
export WORKERS=2
export THREAD_POOL_SIZE=4
```

#### Medium VPS (4-8 cores, 8GB RAM)
```bash
export WORKERS=4
export THREAD_POOL_SIZE=8
```

#### Large VPS (8+ cores, 16GB+ RAM)
```bash
export WORKERS=6
export THREAD_POOL_SIZE=12
```

## Monitoring

### Health Check Response
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "Stage 1 TinyLM Text Filter",
  "model_path": "models/stage1-minilm-risk-detector",
  "concurrent_processing": true,
  "thread_pool_workers": 8,
  "optimized_for": "30+ guilds high throughput",
  "stage": "1 (Filter)"
}
```

### Performance Metrics
- **Processing time per request** (included in response)
- **Batch processing efficiency** (avg time per text)
- **Concurrent request handling** (thread pool utilization)
- **Memory usage** (model instances per thread)

## Troubleshooting

### Common Issues

1. **Model loading errors**
   - Ensure model files are in correct location
   - Check file permissions
   - Verify model compatibility

2. **High memory usage**
   - Reduce number of workers
   - Lower thread pool size
   - Monitor with `htop` or similar

3. **Slow response times**
   - Check CPU usage
   - Consider GPU acceleration
   - Optimize batch sizes

4. **Connection timeouts**
   - Increase timeout values
   - Check network connectivity
   - Monitor server resources

## Deployment

### Production Setup
1. Use a process manager (PM2, systemd)
2. Set up reverse proxy (nginx)
3. Configure SSL certificates
4. Set up monitoring and logging
5. Use environment variables for configuration

### Docker (Optional)
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["python", "main.py"]
```

## Future Enhancements

- **Stage 2 Integration**: Connect to more powerful LLM for detailed classification
- **Model Quantization**: Further optimize for speed
- **Caching**: Redis-based response caching
- **Load Balancing**: Multiple API instances
- **Metrics Dashboard**: Real-time performance monitoring
