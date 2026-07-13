import json
import time
import os
import requests
from tqdm import tqdm

# ---------------- CONFIG ----------------

INPUT_FILE = "iitkgp_posts_ids.jsonl"
OUTPUT_FILE = "iitkgp_comments.jsonl"
CHECKPOINT_FILE = "comments_checkpoint.txt"

SLEEP = 1.5          # base delay between posts
MAX_RETRIES = 5      # per post

HEADERS = {
    "User-Agent": "reddit-comment-scraper/1.0 (research)"
}

# ---------------- HELPERS ----------------

def load_post_ids():
    ids = []
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            ids.append(json.loads(line)["id"])
    # dedupe, preserve order
    return list(dict.fromkeys(ids))


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            return int(f.read().strip())
    return 0


def save_checkpoint(i):
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(str(i))


def fetch_comments(post_id):
    url = f"https://www.reddit.com/comments/{post_id}.json"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)

            if r.status_code == 200:
                data = r.json()
                return data[1]["data"]["children"]

            # 429 or other soft failures
            time.sleep(2 * attempt)

        except requests.exceptions.RequestException:
            time.sleep(2 * attempt)

    # give up on this post
    return []


def extract_comments(children, post_id, out):
    for c in children:
        if c.get("kind") != "t1":
            continue

        d = c["data"]

        comment = {
            "id": d.get("id"),
            "post_id": post_id,
            "parent_id": d.get("parent_id"),
            "author": d.get("author"),
            "body": d.get("body"),
            "created_utc": d.get("created_utc"),
            "score": d.get("score"),
            "depth": d.get("depth"),
        }

        out.write(json.dumps(comment, ensure_ascii=False) + "\n")

        if d.get("replies"):
            extract_comments(
                d["replies"]["data"]["children"],
                post_id,
                out
            )

# ---------------- MAIN ----------------

post_ids = load_post_ids()
start_index = load_checkpoint()

print(f"Total posts: {len(post_ids)}")
print(f"Resuming from index: {start_index}")

with open(OUTPUT_FILE, "a", encoding="utf-8") as out:
    for i in tqdm(range(start_index, len(post_ids)), desc="Scraping comments"):
        post_id = post_ids[i]

        children = fetch_comments(post_id)
        extract_comments(children, post_id, out)

        save_checkpoint(i + 1)
        time.sleep(SLEEP)

print("DONE")
print("All comments scraped safely.")
