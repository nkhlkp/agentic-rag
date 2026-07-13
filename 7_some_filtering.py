import json
from tqdm import tqdm

INPUT_FILE = "thread_chunks_filtered.jsonl"
OUTPUT_FILE = "reddit_chunks_unified.jsonl"

total = 0
with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
    
    for line in tqdm(infile, desc="Unifying Reddit Schema"):
        data = json.loads(line)
        
        # Build full Reddit URL
        permalink = data.get("permalink", "")
        url = f"https://www.reddit.com{permalink}" if permalink else ""
        
        unified_doc = {
            "chunk_id": data["chunk_id"],
            "text": data["text"],
            "metadata": {
                "source": "reddit",
                "score": data.get("score", 0),
                "num_comments": data.get("num_comments", 0),
                "url": url
            }
        }
        
        outfile.write(json.dumps(unified_doc) + "\n")
        total += 1

print(f"✅ Unified {total} Reddit chunks.")