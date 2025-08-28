from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification, GPT2Tokenizer, GPT2LMHeadModel
from peft import PeftModel
import torch
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import json
import os
from datetime import datetime

# Ensure flagged_messages directory exists
os.makedirs("flagged_messages", exist_ok=True)

app = FastAPI(title="Kalthor Text Moderation AI - Stage 1 Filter", version="1.0.0")

# Global model instances (thread-safe)
model_path = "models/stage1-minilm-risk-detector"
dataset_path = "dataset/flagged_messages_dataset.jsonl"
print(f"🤖 Loading Stage 1 TinyLM filter from: {model_path}")
print(f"📊 Dataset logging enabled: {dataset_path}")

# Thread-local storage for model instances
thread_local = threading.local()

def get_model():
    """Get or create model instance for current thread"""
    if not hasattr(thread_local, 'model'):
        print(f"🔄 Loading TinyLM for thread {threading.current_thread().name}")
        thread_local.tokenizer = AutoTokenizer.from_pretrained(model_path)
        thread_local.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        thread_local.model.eval()
        # Optimize for inference speed
        if torch.cuda.is_available():
            thread_local.model = thread_local.model.cuda()
        else:
            thread_local.model = thread_local.model.cpu()
    return thread_local.tokenizer, thread_local.model

def log_to_dataset(text: str, result: dict):
    """Log flagged messages to dataset for fine-tuning"""
    try:
        # Get line number (count existing entries)
        line_number = 1
        if os.path.exists(dataset_path):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                line_number = sum(1 for _ in f) + 1
        
        # Text is already cleaned by the Node.js bot, use as-is
        # Create dataset entry in the specified format
        entry = {
            "content": text,
            "label": 1,  # 1 for flagged/risky content
            "original": text,  # Keep original for reference
            "line_number": line_number,
            "source": "kalthor-log",
            "category": "flagged",  # Generic category since Stage 1 is binary
            "bypass_technique": "none"  # Placeholder as requested
        }
        
        # Append to JSONL file
        with open(dataset_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"📝 Logged flagged message to dataset: {text[:50]}...")
        
    except Exception as e:
        print(f"❌ Error logging to dataset: {e}")

def log_stage1_flag(text: str, result: dict):
    """Log Stage 1 flags to flagged_messages/stage1_flags.jsonl"""
    try:
        flag_file = "flagged_messages/stage1_flags.jsonl"
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "stage1_result": result,
            "flagged": result.get("flagged", False),
            "confidence": result.get("confidence", 0.0)
        }
        
        with open(flag_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"📝 Logged Stage 1 flag: {text[:50]}...")
        
    except Exception as e:
        print(f"❌ Error logging Stage 1 flag: {e}")

def log_stage2_flag(text: str, stage2_result: dict):
    """Log Stage 2 flags to flagged_messages/stage2_flags.jsonl"""
    try:
        flag_file = "flagged_messages/stage2_flags.jsonl"
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "stage2_result": stage2_result,
            "sexual": stage2_result.get("sexual", {}).get("severity", "none"),
            "harmful": stage2_result.get("harmful", {}).get("severity", "none"),
            "sexual_confidence": stage2_result.get("sexual", {}).get("confidence", 0.0),
            "harmful_confidence": stage2_result.get("harmful", {}).get("confidence", 0.0)
        }
        
        with open(flag_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"📝 Logged Stage 2 flag: {text[:50]}...")
        
    except Exception as e:
        print(f"❌ Error logging Stage 2 flag: {e}")
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "model_raw_output": raw_output,
            "parsed_severity": parsed_severity,
            "confidence": confidence,
            "needs_review": True,
            "corrected_severity": None,
            "correction_reason": None,
            "approved_by": None,
            "approval_threshold": None,
            "correction_timestamp": None
        }
        
        # Append to log file
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"📝 Logged Stage 2 response for review: {text[:50]}...")
        
    except Exception as e:
        print(f"❌ Error logging Stage 2 for review: {e}")

# Initialize model in main thread
try:
    get_model()
    print("✅ Stage 1 TinyLM filter loaded successfully!")
    print("⚡ Optimized for high-throughput filtering (30+ guilds)")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    raise

# Stage 2 BERT Integration
from stage2_bert_integration import classify_stage2_bert, log_stage2_bert_to_dataset

print("🤖 Stage 2 BERT models will be loaded on first use")
print("⚡ BERT models provide fast classification (24+ msg/s)")

def classify_stage2(text: str):
    """Stage 2 classification using BERT models (replaces Qwen)"""
    try:
        # Use BERT-based classification
        result = classify_stage2_bert(text)
        
        # Don't log here - will be logged by the calling function
        
        return result
        
    except Exception as e:
        print(f"❌ Error in Stage 2 BERT classification: {e}")
        import traceback
        print(f"🔍 Full error traceback:")
        traceback.print_exc()
        return {
            "harassment": {"severity": "none", "confidence": 0.0},
            "hate_speech": {"severity": "none", "confidence": 0.0},
            "sexual_content": {"severity": "none", "confidence": 0.0},
            "violence": {"severity": "none", "confidence": 0.0},
            "reason": f"Stage 2 BERT error: {str(e)}"
        }

class TextRequest(BaseModel):
    text: str

class BatchRequest(BaseModel):
    texts: list[str]

def process_text_sync(text: str):
    """Synchronous text processing optimized for speed"""
    try:
        # Text is already cleaned by the Node.js bot before sending
        # No need to clean again - just validate it's not empty
        if not text or len(text.strip()) == 0:
            return {
                "is_risky": False,
                "confidence": 0.0,
                "risk_score": 0.0,
                "stage": 1,
                "needs_stage2": False,
                "reason": "Text empty or invalid"
            }
        
        tokenizer, model = get_model()
        
        # Optimized tokenization for speed
        inputs = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=256,  # Reduced for speed
            return_tensors="pt"
        )
        
        # Move to same device as model
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Fast inference
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1)
            confidence = torch.max(probabilities, dim=1).values.item()
        
        # Binary classification: 0 = safe, 1 = risky (needs Stage 2)
        is_risky = prediction.item() == 1
        risk_score = probabilities[0][1].item() if is_risky else probabilities[0][0].item()
        
        result = {
            "is_risky": is_risky,
            "confidence": confidence,
            "risk_score": risk_score,
            "stage": 1,
            "needs_stage2": is_risky  # Flag for Stage 2 processing
        }
        
        if is_risky:
            result["reason"] = f"Stage 1: Content flagged for Stage 2 review (confidence: {confidence:.3f})"
            # Don't log Stage 1 flags - only Stage 2 will log
        
        return result
        
    except Exception as e:
        print(f"❌ Error in Stage 1 prediction: {e}")
        return {
            "is_risky": False,
            "confidence": 0.0,
            "risk_score": 0.0,
            "stage": 1,
            "needs_stage2": False,
            "error": str(e)
        }

def process_batch_sync(texts: list[str]):
    """Batch processing for multiple texts at once"""
    try:
        # Texts are already cleaned by the Node.js bot before sending
        # Filter out empty texts
        valid_texts = []
        valid_indices = []
        
        for i, text in enumerate(texts):
            if text and len(text.strip()) > 0:
                valid_texts.append(text)
                valid_indices.append(i)
        
        # If no valid texts, return empty results
        if not valid_texts:
            return [{"error": "No valid texts"} for _ in texts]
        
        tokenizer, model = get_model()
        
        # Batch tokenization
        inputs = tokenizer(
            valid_texts,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        )
        
        # Move to same device as model
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Batch inference
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            confidences = torch.max(probabilities, dim=1).values
        
        results = []
        result_index = 0
        
        for i in range(len(texts)):
            # Check if this text was valid
            if i in valid_indices:
                pred = predictions[result_index]
                conf = confidences[result_index]
                is_risky = pred.item() == 1
                risk_score = probabilities[result_index][1].item() if is_risky else probabilities[result_index][0].item()
                
                result = {
                    "text": texts[i],
                    "is_risky": is_risky,
                    "confidence": conf.item(),
                    "risk_score": risk_score,
                    "stage": 1,
                    "needs_stage2": is_risky
                }
                
                if is_risky:
                    result["reason"] = f"Stage 1: Content flagged for Stage 2 review (confidence: {conf.item():.3f})"
                    # Log flagged messages to dataset
                    # Log only Stage 2 results, not Stage 1
                
                result_index += 1
            else:
                # Invalid text
                result = {
                    "text": texts[i],
                    "is_risky": False,
                    "confidence": 0.0,
                    "risk_score": 0.0,
                    "stage": 1,
                    "needs_stage2": False,
                    "reason": "Text empty or invalid"
                }
            
            results.append(result)

        return results

    except Exception as e:
        print(f"❌ Error in batch prediction: {e}")
        return [{"error": str(e)} for _ in texts]

def process_text_with_stage2(text: str):
    """Process text through both Stage 1 and Stage 2"""
    try:
        # Stage 1 processing
        tokenizer, model = get_model()

        inputs = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        )

        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

        is_risky = predictions.item() == 1
        confidence = probabilities[0][1].item()

        # Stage 2 processing (only if Stage 1 flags as risky)
        stage2_result = None
        if is_risky:
            print(f"🚨 Stage 1 flagged - calling Stage 2 for detailed analysis")
            stage2_result = classify_stage2(text)

        result = {
            "text": text,
            "is_risky": is_risky,
            "confidence": confidence,
            "risk_score": confidence,
            "stage": 1,
            "needs_stage2": is_risky
        }

        if is_risky:
            result["reason"] = "Stage 1: Content flagged for Stage 2 review"
            # Log flagged messages to dataset
            # Log only Stage 2 results, not Stage 1

        # Add Stage 2 results if available
        if stage2_result:
            result["stage2_results"] = stage2_result
            result["stage2_reason"] = stage2_result.get("reason", "Stage 2 completed")
            # Log Stage 2 flags
            log_stage2_flag(text, stage2_result)

        return result

    except Exception as e:
        print(f"❌ Error in stage2 processing: {e}")
        return {
            "text": text,
            "is_risky": False,
            "confidence": 0.0,
            "risk_score": 0.0,
            "stage": 1,
            "needs_stage2": False,
            "reason": f"Error: {str(e)}"
        }

# Thread pool for CPU-intensive model inference
# Increased workers for 30+ guilds
executor = ThreadPoolExecutor(max_workers=8)  # More workers for high throughput

@app.post("/moderate")
async def moderate_text(request: TextRequest):
    """Single text moderation endpoint with Stage 1 + Stage 2 processing"""
    start_time = time.time()

    # Run CPU-intensive model inference in thread pool
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, process_text_with_stage2, request.text)

    # Add timing info
    result["processing_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result

@app.post("/moderate/batch")
async def moderate_batch(request: BatchRequest):
    """Batch text moderation endpoint - for high throughput"""
    start_time = time.time()
    
    # Run batch inference in thread pool
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(executor, process_batch_sync, request.texts)
    
    # Add timing info
    batch_time = round((time.time() - start_time) * 1000, 2)
    avg_time = round(batch_time / len(request.texts), 2)
    
    return {
        "results": results,
        "batch_processing_time_ms": batch_time,
        "avg_time_per_text_ms": avg_time,
        "texts_processed": len(request.texts)
    }

@app.post("/stage2/moderate")
async def moderate_text_stage2(request: TextRequest):
    """Stage 2 only - hate speech classification with severity levels"""
    start_time = time.time()

    # Run Stage 2 classification in thread pool
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, classify_stage2, request.text)

    # Log Stage 2 results to dataset
    log_stage2_flag(request.text, result)

    # Add timing info
    result["processing_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result

@app.get("/")
async def root():
    return {
        "status": "ok", 
        "message": "Stage 1 TinyLM Filter - Optimized for 30+ guilds",
        "concurrent_requests": "enabled",
        "thread_pool_workers": 8,
        "batch_processing": "enabled",
        "architecture": "Stage 1 Filter → Stage 2 BERT"
    }

@app.get("/dataset/stats")
async def get_dataset_stats():
    """Get statistics about the logged dataset"""
    try:
        if not os.path.exists(dataset_path):
            return {
                "total_entries": 0,
                "flagged_messages": 0,
                "dataset_size_mb": 0,
                "last_updated": None
            }
        
        with open(dataset_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        total_entries = len(lines)
        flagged_messages = sum(1 for line in lines if json.loads(line).get("label") == 1)
        dataset_size_mb = os.path.getsize(dataset_path) / (1024 * 1024)
        
        # Get last updated time
        last_updated = None
        if lines:
            last_entry = json.loads(lines[-1])
            last_updated = datetime.now().isoformat()
        
        return {
            "total_entries": total_entries,
            "flagged_messages": flagged_messages,
            "dataset_size_mb": round(dataset_size_mb, 2),
            "last_updated": last_updated,
            "dataset_path": dataset_path
        }
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/dataset/stage2/stats")
async def get_stage2_dataset_stats():
    """Get statistics about the Stage 2 logged dataset"""
    try:
        stage2_dataset_path = "dataset/stage2_flagged_messages.jsonl"
        
        if not os.path.exists(stage2_dataset_path):
            return {
                "total_entries": 0,
                "stage2_flagged_messages": 0,
                "dataset_size_mb": 0,
                "last_updated": None,
                "severity_breakdown": {
                    "none": 0,
                    "low": 0,
                    "medium": 0,
                    "high": 0
                }
            }
        
        with open(stage2_dataset_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        total_entries = len(lines)
        stage2_flagged_messages = total_entries
        dataset_size_mb = os.path.getsize(stage2_dataset_path) / (1024 * 1024)
        
        # Calculate severity breakdown
        severity_counts = {"none": 0, "low": 0, "medium": 0, "high": 0}
        for line in lines:
            try:
                entry = json.loads(line)
                hate_speech_severity = entry.get("hate_speech_severity", "none")
                if hate_speech_severity in severity_counts:
                    severity_counts[hate_speech_severity] += 1
            except:
                continue
        
        # Get last updated time
        last_updated = None
        if lines:
            last_entry = json.loads(lines[-1])
            last_updated = last_entry.get("timestamp")
        
        return {
            "total_entries": total_entries,
            "stage2_flagged_messages": stage2_flagged_messages,
            "dataset_size_mb": round(dataset_size_mb, 2),
            "last_updated": last_updated,
            "dataset_path": stage2_dataset_path,
            "severity_breakdown": severity_counts
        }
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/test/stage2")
async def test_stage2():
    """Test endpoint to debug Stage 2 classification"""
    test_messages = [
        "Hello, how are you today?",
        "I love this community!",
        "You are so stupid and worthless",
        "I hope you have a great day!",
        "Kill yourself you piece of trash"
    ]
    
    results = []
    for msg in test_messages:
        print(f"\n🧪 Testing message: {msg}")
        result = classify_stage2(msg)
        results.append({
            "message": msg,
            "classification": result
        })
    
    return {
        "test_results": results,
        "note": "Check console logs for detailed response parsing"
    }

@app.get("/health")
async def health():
    stage2_loaded = True
    try:
        from stage2_bert_integration import get_stage2_bert_model
        moderator = get_stage2_bert_model()
        stage2_loaded = moderator is not None
    except:
        stage2_loaded = False

    return {
        "status": "healthy",
        "model_loaded": True,
        "service": "Stage 1 + Stage 2 Text Moderation",
        "stage1_model": "Microsoft TinyLM (Risk Detection)",
        "stage2_model": "BERT-based (Sexual + Harmful Classification)" if stage2_loaded else "Not loaded",
        "stage2_loaded": stage2_loaded,
        "model_path": model_path,
        "concurrent_processing": True,
        "thread_pool_workers": 8,
        "optimized_for": "30+ guilds high throughput",
        "stage": "1 + 2 (Filter + Classification)"
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Stage 1 + Stage 2 Text Moderation API on http://localhost:8000")
    print(f"📁 Stage 1 Model: {model_path}")
    print(f"📁 Stage 2 Model: BERT-based (Sexual + Harmful)")
    print("⚡ Optimized for high-throughput filtering (30+ guilds)")
    print("🧵 Thread pool workers: 8")
    print("📦 Batch processing: ENABLED")
    print("📊 Dataset logging: ENABLED for flagged messages")
    print("🎯 Architecture: Stage 1 Filter → Stage 2 BERT (Sexual + Harmful Classification)")
    print("📈 Stage 2: BERT models with severity levels (none, low, high)")

    # Start the API server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        loop="asyncio"
    )
