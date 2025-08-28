#!/usr/bin/env python3
"""
Stage 2 BERT Integration for Kalthor Text Moderation AI
Replaces Qwen model with fast BERT-based classification
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from safetensors.torch import load_file
import threading
import time
import json
import os
from datetime import datetime

# Thread-local storage for BERT models
thread_local = threading.local()

class SimpleBERTClassifier(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", num_labels=3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.classifier.out_features), labels.view(-1))
        
        return {"loss": loss, "logits": logits} if loss is not None else logits

class Stage2BERTModerator:
    def __init__(self, sexual_model_path="bert_sexual_model", harmful_model_path="bert_harmful_model"):
        """Initialize Stage 2 BERT moderator"""
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        
        # Load sexual model
        self.sexual_model = SimpleBERTClassifier()
        self.sexual_model.load_state_dict(load_file(f"{sexual_model_path}/model.safetensors"))
        self.sexual_model.eval()
        
        # Load harmful model
        self.harmful_model = SimpleBERTClassifier()
        self.harmful_model.load_state_dict(load_file(f"{harmful_model_path}/model.safetensors"))
        self.harmful_model.eval()
        
        self.label_map = {0: 'N', 1: 'L', 2: 'H'}
        
        print("✅ Stage 2 BERT models loaded successfully!")
    
    def classify(self, text):
        """Fast classification with two models"""
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        
        # Predict sexual content
        with torch.no_grad():
            sexual_outputs = self.sexual_model(**inputs)
            sexual_probs = torch.softmax(sexual_outputs, dim=1)
            sexual_pred = torch.argmax(sexual_probs, dim=1).item()
            sexual_confidence = sexual_probs[0][sexual_pred].item()
            
            harmful_outputs = self.harmful_model(**inputs)
            harmful_probs = torch.softmax(harmful_outputs, dim=1)
            harmful_pred = torch.argmax(harmful_probs, dim=1).item()
            harmful_confidence = harmful_probs[0][harmful_pred].item()
        
        return {
            "sexual": self.label_map[sexual_pred],
            "harmful": self.label_map[harmful_pred],
            "sexual_confidence": sexual_confidence,
            "harmful_confidence": harmful_confidence
        }

def get_stage2_bert_model():
    """Get or create Stage 2 BERT model instance for current thread"""
    if not hasattr(thread_local, 'stage2_bert_moderator'):
        print(f"🔄 Loading Stage 2 BERT for thread {threading.current_thread().name}")
        try:
            thread_local.stage2_bert_moderator = Stage2BERTModerator()
            print("✅ Stage 2 BERT moderator loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading Stage 2 BERT model: {e}")
            import traceback
            traceback.print_exc()
            thread_local.stage2_bert_moderator = None
    return thread_local.stage2_bert_moderator

def classify_stage2_bert(text: str):
    """Stage 2 classification using BERT models (replaces Qwen)"""
    try:
        moderator = get_stage2_bert_model()
        
        if moderator is None:
                    return {
            "sexual": {"severity": "none", "confidence": 0.0},
            "harmful": {"severity": "none", "confidence": 0.0},
            "reason": "Stage 2 BERT model not loaded"
        }
        
        # Classify with BERT models
        start_time = time.time()
        result = moderator.classify(text)
        classification_time = time.time() - start_time
        
        # Convert BERT results to server format
        sexual_severity = result["sexual"].lower()
        harmful_severity = result["harmful"].lower()
        
        # Map N/L/H to server severity levels
        def map_severity(bert_severity):
            if bert_severity == "n":
                return "none"
            elif bert_severity == "l":
                return "low"
            elif bert_severity == "h":
                return "high"
            else:
                return "none"
        
        sexual_server_severity = map_severity(sexual_severity)
        harmful_server_severity = map_severity(harmful_severity)
        
        # Determine overall severity (highest of sexual or harmful)
        severity_levels = {"none": 0, "low": 1, "high": 2}
        overall_severity = max(
            severity_levels[sexual_server_severity],
            severity_levels[harmful_server_severity]
        )
        
        # Convert back to string
        overall_severity_str = "none" if overall_severity == 0 else "low" if overall_severity == 1 else "high"
        
        # Calculate overall confidence (average of both models)
        overall_confidence = (result["sexual_confidence"] + result["harmful_confidence"]) / 2
        
        print(f"🔍 Stage 2 BERT Classification: '{text[:50]}...'")
        print(f"   Sexual: {sexual_severity} (conf: {result['sexual_confidence']:.3f})")
        print(f"   Harmful: {harmful_severity} (conf: {result['harmful_confidence']:.3f})")
        print(f"   Overall: {overall_severity_str} (conf: {overall_confidence:.3f})")
        print(f"   Time: {classification_time:.3f}s")
        
        return {
            "sexual": {"severity": sexual_server_severity, "confidence": result["sexual_confidence"]},
            "harmful": {"severity": harmful_server_severity, "confidence": result["harmful_confidence"]},
            "reason": f"Stage 2 BERT: Sexual={sexual_severity.upper()}, Harmful={harmful_severity.upper()}",
            "raw_output": f"Sexual: {sexual_severity}, Harmful: {harmful_severity}",
            "classification_time": classification_time,
            "overall_severity": overall_severity_str,
            "overall_confidence": overall_confidence
        }
        
    except Exception as e:
        print(f"❌ Error in Stage 2 BERT classification: {e}")
        import traceback
        print(f"🔍 Full error traceback:")
        traceback.print_exc()
        return {
            "sexual": {"severity": "none", "confidence": 0.0},
            "harmful": {"severity": "none", "confidence": 0.0},
            "reason": f"Stage 2 BERT error: {str(e)}"
        }

def log_stage2_bert_to_dataset(text: str, stage2_result: dict):
    """Log Stage 2 BERT flagged messages to dataset"""
    try:
        # Create Stage 2 BERT dataset entry
        entry = {
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "sexual_severity": stage2_result.get("sexual_content", {}).get("severity", "none"),
            "harmful_severity": stage2_result.get("hate_speech", {}).get("severity", "none"),
            "sexual_confidence": stage2_result.get("sexual_content", {}).get("confidence", 0.0),
            "harmful_confidence": stage2_result.get("hate_speech", {}).get("confidence", 0.0),
            "overall_severity": stage2_result.get("overall_severity", "none"),
            "overall_confidence": stage2_result.get("overall_confidence", 0.0),
            "classification_time": stage2_result.get("classification_time", 0.0),
            "source": "kalthor-stage2-bert",
            "server": "edgy-discord-server",
            "raw_output": stage2_result.get("raw_output", ""),
            "reason": stage2_result.get("reason", "Stage 2 BERT classification completed")
        }
        
        # Create Stage 2 BERT dataset path
        stage2_bert_dataset_path = "dataset/stage2_bert_flagged_messages.jsonl"
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(stage2_bert_dataset_path), exist_ok=True)
        
        # Append to Stage 2 BERT JSONL file
        with open(stage2_bert_dataset_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"📝 Logged Stage 2 BERT flagged message to dataset: {text[:50]}...")
        
    except Exception as e:
        print(f"❌ Error logging Stage 2 BERT to dataset: {e}")

# Pre-load the Stage 2 BERT model on startup
print("🔄 Pre-loading Stage 2 BERT model...")
try:
    get_stage2_bert_model()
    print("✅ Stage 2 BERT model pre-loaded successfully!")
except Exception as e:
    print(f"❌ Failed to pre-load Stage 2 BERT model: {e}")
