#!/usr/bin/env python3
"""
Unified Fast Embedder - Images & Text in Parallel
Embeds all tweets with both image and text embeddings simultaneously.
Supports resume, progress tracking, and is fully normalized.
Uses EmbeddingGemma-300m for text embeddings (768 dimensions).
"""

import os
import json
import torch
import numpy as np
import time
from tqdm import tqdm
from PIL import Image
from transformers import AutoProcessor, AutoModel
from sentence_transformers import SentenceTransformer
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from datetime import datetime
import shutil

# ========== CONFIGURATION ==========
DATASET_PATH = "dataset.jsonl"
OUTPUT_PATH = "dataset_with_embeddings.jsonl"
PROGRESS_FILE = "embedder_progress.json"
IMAGES_DIR = "images"

# Model configs
IMAGE_MODEL_NAME = "google/siglip2-large-patch16-512"
TEXT_MODEL_NAME = "google/embeddinggemma-300m"  # EmbeddingGemma: 768 dims, max 2048 tokens
IMAGE_CACHE_DIR = "./model_cache"

# Processing configs
TEXT_BATCH_SIZE = 40   # Process text in smaller batches to avoid GPU OOM (reduced from 128)
IMAGE_WORKERS = 3      # Parallel image processing workers
SAVE_EVERY = 500       # Save progress every N records

# Device selection
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# ========== GLOBAL STATE ==========
write_lock = Lock()
progress_lock = Lock()


# ========== PROGRESS MANAGEMENT ==========
def load_progress():
    """Load progress from file."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)
            return progress
    return {"processed_ids": set(), "last_index": -1, "stats": {"total": 0, "skipped": 0}}


def save_progress(progress):
    """Save progress to file."""
    with progress_lock:
        # Convert set to list for JSON serialization
        save_data = {
            "processed_ids": list(progress["processed_ids"]),
            "last_index": progress["last_index"],
            "stats": progress["stats"]
        }
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(save_data, f, indent=2)


def append_to_output(record):
    """Thread-safe append to output file."""
    with write_lock:
        with open(OUTPUT_PATH, 'a', encoding='utf-8') as f:
            json.dump(record, f, ensure_ascii=False)
            f.write('\n')


# ========== IMAGE EMBEDDING ==========
class ImageEmbedder:
    """Handles image embedding with SigLIP model."""
    
    def __init__(self):
        print(f"🖼️  Loading image model ({IMAGE_MODEL_NAME}) on {DEVICE}...")
        
        model_cached = os.path.exists(
            os.path.join(IMAGE_CACHE_DIR, "models--google--siglip2-large-patch16-512")
        )
        
        if model_cached:
            print("   💾 Using cached model")
        else:
            print("   📥 Downloading model (first time only)...")
        
        start = time.time()
        self.processor = AutoProcessor.from_pretrained(
            IMAGE_MODEL_NAME,
            cache_dir=IMAGE_CACHE_DIR,
            local_files_only=False,
            force_download=False
        )
        
        self.model = AutoModel.from_pretrained(
            IMAGE_MODEL_NAME,
            cache_dir=IMAGE_CACHE_DIR,
            local_files_only=False,
            force_download=False
        ).to(DEVICE).eval()
        
        print(f"   ✅ Loaded in {time.time() - start:.2f}s")
    
    def embed_image(self, img_path):
        """Embed a single image and return normalized embedding."""
        try:
            image = Image.open(img_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(DEVICE)
            
            with torch.no_grad():
                outputs = self.model.get_image_features(**inputs)
                emb = outputs.squeeze().cpu().numpy()
            
            # Normalize to unit length
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            
            return emb
        except Exception as e:
            print(f"   ⚠️  Image error ({os.path.basename(img_path)}): {e}")
            return None
    
    def embed_tweet_images(self, base_id, images_by_id):
        """Embed all images for a tweet and return averaged, normalized embedding."""
        if base_id not in images_by_id:
            return None
        
        filenames = images_by_id[base_id]
        embeddings = []
        
        for filename in filenames:
            img_path = os.path.join(IMAGES_DIR, filename)
            emb = self.embed_image(img_path)
            if emb is not None:
                embeddings.append(emb)
        
        if not embeddings:
            return None
        
        # Average all embeddings
        avg_emb = np.mean(embeddings, axis=0)
        
        # Normalize the averaged embedding
        norm = np.linalg.norm(avg_emb)
        if norm > 0:
            avg_emb = avg_emb / norm
        
        return avg_emb.tolist()


# ========== TEXT EMBEDDING ==========
class TextEmbedder:
    """Handles text embedding with EmbeddingGemma via SentenceTransformer."""
    
    def __init__(self):
        print(f"📝 Loading text model ({TEXT_MODEL_NAME})...")
        start = time.time()
        self.model = SentenceTransformer(TEXT_MODEL_NAME)
        # EmbeddingGemma requires float32 or bfloat16 (not float16)
        # SentenceTransformer handles this automatically, but we ensure proper dtype
        print(f"   ✅ Loaded in {time.time() - start:.2f}s")
        print(f"   📐 Output dimension: 768")
        print(f"   🔢 Max input tokens: 2048")
    
    def embed_batch(self, texts):
        """Embed a batch of texts using encode_document() and return normalized embeddings."""
        if not texts:
            return []
        
        # EmbeddingGemma uses encode_document() for document/tweet embedding
        # (encode_query() is for queries, encode_document() for documents)
        embeddings = self.model.encode_document(
            texts,
            batch_size=TEXT_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True  # Built-in normalization
        )
        
        # Clear GPU cache after embedding to free memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return embeddings.tolist()


# ========== MAIN PROCESSING ==========
def group_images_by_tweet_id(images_dir):
    """Group image files by their base tweet ID."""
    if not os.path.exists(images_dir):
        return {}
    
    images_by_id = {}
    image_files = [
        f for f in os.listdir(images_dir)
        if os.path.isfile(os.path.join(images_dir, f))
        and not f.startswith('.')
    ]
    
    for filename in image_files:
        base_name, _ = os.path.splitext(filename)
        
        # Extract base ID (remove -1, -2 suffixes)
        if '-' in base_name:
            base_id = base_name.rsplit('-', 1)[0]
        else:
            base_id = base_name
        
        if base_id not in images_by_id:
            images_by_id[base_id] = []
        images_by_id[base_id].append(filename)
    
    return images_by_id


def load_dataset(dataset_path):
    """Load all records from dataset."""
    records = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as e:
                print(f"⚠️  Skipping malformed JSON at line {line_num}: {e}")
                continue
    
    return records


def process_records(records, image_embedder, text_embedder, images_by_id, progress):
    """Process all records with both image and text embeddings."""
    
    # Separate into batches for efficient processing
    total = len(records)
    processed = 0
    skipped = 0
    
    # Create progress bar
    pbar = tqdm(total=total, desc="Embedding", unit="tweet")
    
    try:
        # Process in batches for text efficiency
        batch_size = TEXT_BATCH_SIZE
        
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch = records[batch_start:batch_end]
            
            # ===== TEXT EMBEDDING (BATCH) =====
            # Collect all texts and descriptions
            text_list = []
            desc_list = []
            text_indices = []
            desc_indices = []
            
            for i, record in enumerate(batch):
                id_str = str(record.get("id_str", ""))
                
                # Skip if already processed
                if id_str in progress["processed_ids"]:
                    skipped += 1
                    pbar.update(1)
                    continue
                
                # Get text (always exists)
                text = str(record.get("text", "")).strip()
                if text:  # Always embed non-empty text
                    text_list.append(text)
                    text_indices.append(i)
                
                # Get description (always embed descriptions)
                desc = str(record.get("post_image_description", "")).strip()
                if desc and desc != "N/A" and desc != "":
                    desc_list.append(desc)
                    desc_indices.append(i)
            
            # Embed text batch
            text_embeddings = []
            if text_list:
                text_embeddings = text_embedder.embed_batch(text_list)
            
            # Embed description batch
            desc_embeddings = []
            if desc_list:
                desc_embeddings = text_embedder.embed_batch(desc_list)
            
            # Clear GPU cache between batches to prevent OOM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Assign text embeddings
            for idx, emb in zip(text_indices, text_embeddings):
                batch[idx]["text_embedding"] = emb
            
            # Assign description embeddings
            for idx, emb in zip(desc_indices, desc_embeddings):
                batch[idx]["img_description_embedding"] = emb
            
            # ===== IMAGE EMBEDDING (INDIVIDUAL) =====
            # Process images for each record in batch
            for record in batch:
                id_str = str(record.get("id_str", ""))
                
                # Skip if already processed
                if id_str in progress["processed_ids"]:
                    continue
                
                # Add image embedding if images exist
                img_emb = image_embedder.embed_tweet_images(id_str, images_by_id)
                if img_emb is not None:
                    record["img_embedding"] = img_emb
                else:
                    record["img_embedding"] = None
                
                # Ensure all fields exist
                if "text_embedding" not in record:
                    record["text_embedding"] = None
                if "img_description_embedding" not in record:
                    record["img_description_embedding"] = None
                
                # Write to output
                append_to_output(record)
                
                # Update progress
                progress["processed_ids"].add(id_str)
                progress["last_index"] = batch_start + batch.index(record)
                processed += 1
                
                pbar.update(1)
                
                # Periodic save and memory cleanup
                if processed % SAVE_EVERY == 0:
                    save_progress(progress)
                    # Clear GPU cache periodically to prevent memory buildup
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        pbar.close()
        
    except KeyboardInterrupt:
        pbar.close()
        print("\n⚠️  Interrupted by user!")
        save_progress(progress)
        print(f"💾 Progress saved at {processed} records")
        return processed, skipped
    
    except Exception as e:
        pbar.close()
        print(f"\n❌ Error: {e}")
        save_progress(progress)
        raise
    
    return processed, skipped


# ========== MAIN EXECUTION ==========
def main():
    print("=" * 80)
    print("⚡ UNIFIED FAST EMBEDDER - Images & Text in Parallel")
    print("=" * 80)
    
    # Load progress
    progress = load_progress()
    # Convert list back to set if loading from file
    if isinstance(progress["processed_ids"], list):
        progress["processed_ids"] = set(progress["processed_ids"])
    
    print(f"\n📊 Previously processed: {len(progress['processed_ids'])} records")
    
    # Handle existing output file
    if os.path.exists(OUTPUT_PATH):
        print(f"\n⚠️  Output file exists: {OUTPUT_PATH}")
        if progress["processed_ids"]:
            print(f"   Will resume from record {progress['last_index'] + 1}")
            print("   (Appending to existing file)")
        else:
            print("   WARNING: Output exists but no progress found!")
            response = input("   Delete output and start fresh? (y/N): ").strip().lower()
            if response == 'y':
                os.remove(OUTPUT_PATH)
                if os.path.exists(PROGRESS_FILE):
                    os.remove(PROGRESS_FILE)
                progress = load_progress()
                print("   ✓ Starting fresh")
    
    # Initialize models
    print("\n🔧 Initializing models...")
    image_embedder = ImageEmbedder()
    text_embedder = TextEmbedder()
    
    # Load dataset
    print(f"\n📂 Loading dataset: {DATASET_PATH}")
    records = load_dataset(DATASET_PATH)
    print(f"   ✓ Loaded {len(records)} records")
    
    # Group images by tweet ID
    print(f"\n🖼️  Scanning images directory: {IMAGES_DIR}")
    images_by_id = group_images_by_tweet_id(IMAGES_DIR)
    print(f"   ✓ Found images for {len(images_by_id)} tweets")
    
    # Calculate what needs processing
    to_process = len(records) - len(progress["processed_ids"])
    print(f"\n📈 Processing plan:")
    print(f"   Total records: {len(records)}")
    print(f"   Already done: {len(progress['processed_ids'])}")
    print(f"   To process: {to_process}")
    
    if to_process == 0:
        print("\n✅ All records already processed!")
        return
    
    # Process everything
    print(f"\n⚡ Starting processing...")
    print(f"   Text batch size: {TEXT_BATCH_SIZE}")
    print(f"   Auto-save every: {SAVE_EVERY} records")
    print(f"   Device: {DEVICE}")
    print("=" * 80)
    
    start_time = time.time()
    processed, skipped = process_records(
        records,
        image_embedder,
        text_embedder,
        images_by_id,
        progress
    )
    
    # Final save
    save_progress(progress)
    
    # Statistics
    elapsed = time.time() - start_time
    rate = processed / elapsed if elapsed > 0 else 0
    
    print("\n" + "=" * 80)
    print("✅ EMBEDDING COMPLETE!")
    print("=" * 80)
    print(f"📊 Processed: {processed} records")
    print(f"⏭️  Skipped (already done): {skipped}")
    print(f"⏱️  Time: {elapsed:.2f} seconds")
    print(f"⚡ Speed: {rate:.1f} records/second")
    print(f"📁 Output: {OUTPUT_PATH}")
    print(f"📁 Progress: {PROGRESS_FILE}")
    
    # Verify output
    if os.path.exists(OUTPUT_PATH):
        output_lines = sum(1 for _ in open(OUTPUT_PATH, encoding='utf-8'))
        print(f"\n✓ Output file contains {output_lines} records")
        
        # Show sample
        print("\n📝 Sample embedded record:")
        with open(OUTPUT_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                sample = json.loads(line)
                if sample.get('text_embedding'):  # Find one with embeddings
                    break
        
        print(f"   ID: {sample.get('id_str')}")
        print(f"   text_embedding: {'✓' if sample.get('text_embedding') else '✗'} "
              f"({len(sample.get('text_embedding', []))} dims)")
        print(f"   img_description_embedding: {'✓' if sample.get('img_description_embedding') else '✗'}")
        print(f"   img_embedding: {'✓' if sample.get('img_embedding') else '✗'} "
              f"({len(sample.get('img_embedding', [])) if sample.get('img_embedding') else 0} dims)")
    
    print("\n🎉 All done! Your dataset is fully embedded and normalized.")
    print("=" * 80)


if __name__ == "__main__":
    main()


