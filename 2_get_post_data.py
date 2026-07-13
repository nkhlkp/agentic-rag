import json
import time
import os
import requests
from tqdm import tqdm

# ---------------- CONFIG ----------------

INPUT_FILE = "iitkgp_posts_ids.jsonl"
OUTPUT_FILE = "iitkgp_posts_reddit.jsonl"
CHECKPOINT_FILE = "posts_checkpoint.txt"

SLEEP = 1.5          # base delay between requests
MAX_RETRIES = 5

HEADERS = {
    "User-Agent": "reddit-post-hydrator/1.0 (research)"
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


def fetch_post(post_id):
    url = f"https://www.reddit.com/comments/{post_id}.json"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)

            if r.status_code == 200:
                data = r.json()
                return data[0]["data"]["children"][0]["data"]

            # soft failures
            time.sleep(2 * attempt)

        except requests.exceptions.RequestException:
            time.sleep(2 * attempt)

    return None  # give up on this post


def normalize_post(p):
    return {
        "id": p.get("id"),
        "created_utc": int(p.get("created_utc", 0)),
        "title": p.get("title"),
        "selftext": p.get("selftext"),
        "author": p.get("author"),
        "permalink": p.get("permalink"),
        "url": p.get("url"),
        "num_comments": p.get("num_comments"),
        "score": p.get("score"),
        "upvote_ratio": p.get("upvote_ratio"),
        "link_flair_text": p.get("link_flair_text"),
        "is_self": p.get("is_self"),
        "is_video": p.get("is_video"),
        "over_18": p.get("over_18"),
        "locked": p.get("locked"),
        "stickied": p.get("stickied"),
        "subreddit": p.get("subreddit"),
    }

# ---------------- MAIN ----------------

post_ids = load_post_ids()
start_index = load_checkpoint()

print(f"Total unique post IDs: {len(post_ids)}")
print(f"Resuming from index: {start_index}")

with open(OUTPUT_FILE, "a", encoding="utf-8") as out:
    for i in tqdm(range(start_index, len(post_ids)), desc="Hydrating posts"):
        post_id = post_ids[i]

        post = fetch_post(post_id)
        if post:
            out.write(
                json.dumps(normalize_post(post), ensure_ascii=False) + "\n"
            )

        save_checkpoint(i + 1)
        time.sleep(SLEEP)

print("DONE")
print("All posts hydrated safely.")
