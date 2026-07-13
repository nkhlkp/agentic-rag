"""
Data Cleaning Pipeline for IIT KGP Reddit Scrape
Cleans posts/comments, builds threads, chunks them for embedding.
"""

import json
import re
import hashlib
import random
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm

# ─── Paths ───────────────────────────────────────────────────────────────────

POSTS_PATH = "iitkgp_posts_reddit.jsonl"
COMMENTS_PATH = "iitkgp_comments.jsonl"

CLEAN_POSTS_PATH = "cleaned_posts.jsonl"
CLEAN_COMMENTS_PATH = "cleaned_comments.jsonl"

THREADS_PATH = "threads.jsonl"
CHUNKS_PATH = "thread_chunks.jsonl"
FILTERED_CHUNKS_PATH = "thread_chunks_filtered.jsonl"

MAX_CHARS = 2000
MIN_CHARS = 300
MIN_VALID_CHARS = 300

# ─── Utilities ───────────────────────────────────────────────────────────────

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)      # remove links
    text = re.sub(r"\s+", " ", text)         # normalize whitespace
    text = text.strip()
    return text


def convert_time(ts):
    try:
        return datetime.utcfromtimestamp(float(ts)).isoformat()
    except:
        return None


def text_hash(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def split_long_text(text, max_chars):
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

# ─── Step 1: Clean Posts ─────────────────────────────────────────────────────

def clean_posts():
    seen_hashes = set()
    total = 0
    kept = 0

    with open(CLEAN_POSTS_PATH, "w", encoding="utf-8") as out_file:
        for post in tqdm(load_jsonl(POSTS_PATH), desc="Cleaning posts"):
            total += 1

            title = post.get("title", "")
            selftext = post.get("selftext", "")
            author = post.get("author", "")

            if author == "[deleted]":
                continue
            if title in ["[deleted]", "[removed]"]:
                continue
            if selftext in ["[deleted]", "[removed]"]:
                continue
            if not post.get("is_self", True) and not selftext.strip():
                continue

            combined_text = f"{title} {selftext}"
            if len(combined_text) < 30:
                continue

            cleaned_title = clean_text(title)
            cleaned_body = clean_text(selftext)
            final_text = f"{cleaned_title} {cleaned_body}"

            if len(final_text) < 30:
                continue

            h = text_hash(final_text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            cleaned_post = {
                "id": post["id"],
                "created_utc": post.get("created_utc"),
                "created_iso": convert_time(post.get("created_utc")),
                "title": cleaned_title,
                "body": cleaned_body,
                "score": post.get("score"),
                "num_comments": post.get("num_comments"),
                "permalink": post.get("permalink"),
                "subreddit": post.get("subreddit"),
            }

            out_file.write(json.dumps(cleaned_post) + "\n")
            kept += 1

    print(f"Posts Before: {total}")
    print(f"Posts After:  {kept}")

# ─── Step 2: Clean Comments ──────────────────────────────────────────────────

def clean_comments():
    seen_hashes = set()
    total = 0
    kept = 0

    with open(CLEAN_COMMENTS_PATH, "w", encoding="utf-8") as out_file:
        for comment in tqdm(load_jsonl(COMMENTS_PATH), desc="Cleaning comments"):
            total += 1

            body = comment.get("body", "")
            author = comment.get("author", "")

            if author == "[deleted]":
                continue
            if body in ["[deleted]", "[removed]"]:
                continue
            if len(body) < 20:
                continue

            cleaned_body = clean_text(body)
            if len(cleaned_body) < 20:
                continue

            h = text_hash(cleaned_body)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            cleaned_comment = {
                "id": comment["id"],
                "post_id": comment.get("post_id"),
                "parent_id": comment.get("parent_id"),
                "created_utc": comment.get("created_utc"),
                "created_iso": convert_time(comment.get("created_utc")),
                "body": cleaned_body,
                "score": comment.get("score"),
                "depth": comment.get("depth"),
            }

            out_file.write(json.dumps(cleaned_comment) + "\n")
            kept += 1

    print(f"Comments Before: {total}")
    print(f"Comments After:  {kept}")

# ─── Step 3: Diagnostics ─────────────────────────────────────────────────────

def diagnostics(path):
    count = 0
    total_len = 0

    for item in load_jsonl(path):
        count += 1
        if "body" in item:
            total_len += len(item["body"])
        elif "title" in item:
            total_len += len(item["title"]) + len(item.get("body", ""))

    print(f"  Total Items:    {count}")
    print(f"  Average Length: {total_len / count if count > 0 else 0:.1f}")


def sample_entries(path, n=5):
    data = list(load_jsonl(path))
    for item in random.sample(data, min(n, len(data))):
        print(json.dumps(item, indent=2))
        print("=" * 60)

# ─── Step 4: Build Threads ───────────────────────────────────────────────────

def build_threads(cleaned_posts, comments_by_post):
    total_threads = 0

    with open(THREADS_PATH, "w", encoding="utf-8") as out_file:
        for post in tqdm(cleaned_posts, desc="Building threads"):
            post_id = post["id"]
            title = post.get("title", "")
            body = post.get("body", "")

            thread_text = []
            thread_text.append(f"Title: {title}")
            thread_text.append(f"Post: {body}")

            comments = comments_by_post.get(post_id, [])
            if comments:
                thread_text.append("Comments:")
                for c in comments:
                    depth = c.get("depth", 0)
                    indent = "  " * depth
                    comment_line = (
                        f"{indent}Comment (score: {c.get('score')}): "
                        f"{c.get('body')}"
                    )
                    thread_text.append(comment_line)

            final_text = "\n".join(thread_text)

            thread_doc = {
                "post_id": post_id,
                "created_iso": post.get("created_iso"),
                "score": post.get("score"),
                "num_comments": post.get("num_comments"),
                "permalink": post.get("permalink"),
                "subreddit": post.get("subreddit"),
                "text": final_text,
            }

            out_file.write(json.dumps(thread_doc) + "\n")
            total_threads += 1

    print(f"Total Threads Built: {total_threads}")

# ─── Step 5: Chunk Threads ───────────────────────────────────────────────────

def chunk_threads():
    total_chunks = 0

    with open(CHUNKS_PATH, "w", encoding="utf-8") as out_file:
        for thread in tqdm(load_jsonl(THREADS_PATH), desc="Chunking threads"):
            full_text = thread["text"]

            if len(full_text) <= MAX_CHARS:
                chunk_doc = thread.copy()
                chunk_doc["chunk_id"] = f"{thread['post_id']}_0"
                chunk_doc["text"] = full_text
                out_file.write(json.dumps(chunk_doc) + "\n")
                total_chunks += 1
                continue

            lines = full_text.split("\n")
            chunk_index = 0
            current_chunk = ""

            for line in lines:
                pieces = split_long_text(line, MAX_CHARS) if len(line) > MAX_CHARS else [line]

                for piece in pieces:
                    addition = piece + "\n"

                    if len(current_chunk) + len(addition) > MAX_CHARS:
                        if len(current_chunk) >= MIN_CHARS:
                            chunk_doc = thread.copy()
                            chunk_doc["chunk_id"] = f"{thread['post_id']}_{chunk_index}"
                            chunk_doc["text"] = current_chunk.strip()
                            out_file.write(json.dumps(chunk_doc) + "\n")
                            total_chunks += 1
                            chunk_index += 1
                        current_chunk = addition
                    else:
                        current_chunk += addition

            if len(current_chunk.strip()) >= MIN_CHARS:
                chunk_doc = thread.copy()
                chunk_doc["chunk_id"] = f"{thread['post_id']}_{chunk_index}"
                chunk_doc["text"] = current_chunk.strip()
                out_file.write(json.dumps(chunk_doc) + "\n")
                total_chunks += 1

    print(f"Total Chunks Created: {total_chunks}")

# ─── Step 6: Filter Small Chunks ─────────────────────────────────────────────

def filter_small_chunks():
    total = 0
    kept = 0

    with open(FILTERED_CHUNKS_PATH, "w", encoding="utf-8") as out_file:
        for chunk in load_jsonl(CHUNKS_PATH):
            total += 1
            if len(chunk["text"]) >= MIN_VALID_CHARS:
                out_file.write(json.dumps(chunk) + "\n")
                kept += 1

    print(f"Chunks Before: {total}")
    print(f"Chunks After:  {kept}")

# ─── Step 7: Chunk Stats ─────────────────────────────────────────────────────

def chunk_stats(path, label=""):
    lengths = []
    for chunk in load_jsonl(path):
        lengths.append(len(chunk["text"]))

    header = f"{label} " if label else ""
    print(f"  {header}Total Chunks:   {len(lengths)}")
    print(f"  {header}Average Length:  {sum(lengths)/len(lengths):.1f}")
    print(f"  {header}Max Length:      {max(lengths)}")
    print(f"  {header}Min Length:      {min(lengths)}")

# ─── Main Pipeline ───────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 1: Cleaning Posts")
    print("=" * 60)
    clean_posts()

    print("\n" + "=" * 60)
    print("STEP 2: Cleaning Comments")
    print("=" * 60)
    clean_comments()

    print("\n" + "=" * 60)
    print("STEP 3: Diagnostics")
    print("=" * 60)
    print("Cleaned Posts Stats:")
    diagnostics(CLEAN_POSTS_PATH)
    print("Cleaned Comments Stats:")
    diagnostics(CLEAN_COMMENTS_PATH)

    print("\n" + "=" * 60)
    print("STEP 4: Building Threads")
    print("=" * 60)
    cleaned_posts = list(load_jsonl(CLEAN_POSTS_PATH))
    cleaned_comments = list(load_jsonl(CLEAN_COMMENTS_PATH))
    print(f"Posts:    {len(cleaned_posts)}")
    print(f"Comments: {len(cleaned_comments)}")

    comments_by_post = defaultdict(list)
    for comment in cleaned_comments:
        post_id = comment.get("post_id")
        if post_id:
            comments_by_post[post_id].append(comment)
    print(f"Posts with comments: {len(comments_by_post)}")

    for post_id in comments_by_post:
        comments_by_post[post_id].sort(
            key=lambda x: (x.get("depth", 0), x.get("created_utc", 0))
        )

    build_threads(cleaned_posts, comments_by_post)

    print("\nThread Length Stats:")
    chunk_stats(THREADS_PATH)

    print("\n" + "=" * 60)
    print("STEP 5: Chunking Threads")
    print("=" * 60)
    chunk_threads()

    print("\nChunk Stats:")
    chunk_stats(CHUNKS_PATH)

    print("\n" + "=" * 60)
    print("STEP 6: Filtering Small Chunks")
    print("=" * 60)
    filter_small_chunks()

    print("\nFiltered Chunk Stats:")
    chunk_stats(FILTERED_CHUNKS_PATH)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
