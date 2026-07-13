import json
import mwparserfromhell
import hashlib
from tqdm import tqdm

INPUT_FILE = "metakgp_scraped_data.jsonl"
OUTPUT_FILE = "metakgp_chunks.jsonl"
MAX_CHARS = 2000
MIN_CHARS = 300

def split_long_text(text, max_chars):
    # Splits text preserving paragraph breaks where possible
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""
    
    for p in paragraphs:
        if len(current_chunk) + len(p) < max_chars:
            current_chunk += p + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = p + "\n\n"
            
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

def process_metakgp():
    total_chunks = 0
    
    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
        
        for line in tqdm(infile, desc="Processing MetaKGP"):
            data = json.loads(line)
            title = data.get("title", "")
            raw_content = data.get("content", "")
            url = data.get("url", "")
            
            # Strip Wiki Markup
            try:
                wikicode = mwparserfromhell.parse(raw_content)
                clean_text = wikicode.strip_code()
            except:
                continue # Skip if parsing fails
            
            if len(clean_text) < MIN_CHARS:
                continue
                
            # Chunk the cleaned text
            chunks = split_long_text(clean_text, MAX_CHARS)
            
            for i, chunk_text in enumerate(chunks):
                if len(chunk_text) < MIN_CHARS:
                    continue
                    
                # Create a standardized schema
                chunk_id = f"metakgp_{hashlib.md5(title.encode()).hexdigest()[:8]}_{i}"
                
                unified_doc = {
                    "chunk_id": chunk_id,
                    "text": f"Title: {title}\n\n{chunk_text}",
                    "metadata": {
                        "source": "metakgp",
                        "title": title,
                        "url": url
                    }
                }
                
                outfile.write(json.dumps(unified_doc) + "\n")
                total_chunks += 1
                
    print(f"✅ Generated {total_chunks} clean MetaKGP chunks.")

if __name__ == "__main__":
    process_metakgp()