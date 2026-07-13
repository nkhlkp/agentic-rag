import requests
import time
import math
from tqdm import tqdm
import json

BASE_URL = "https://api.pullpush.io/reddit/search/submission/"
SUBREDDIT = "iitkgp"

start = 1415002431  # first post
end = int(time.time())
step = 30 * 24 * 3600  # 90 days (safe for low-volume subreddits)

total_windows = math.ceil((end - start) / step)
    
with open("iitkgp_posts.jsonl", "w", encoding="utf-8") as f:
    with tqdm(total=total_windows, desc="Scraping windows") as pbar:
        while start < end:
            params = {
                "subreddit": SUBREDDIT,
                "after": start,
                "before": min(start + step, end),
                "size": 100,
                "sort": "asc",
                "sort_type": "created_utc"
            }

            r = requests.get(BASE_URL, params=params, timeout=30)
            r.raise_for_status()
            data = r.json().get("data", [])

            if data:
                for post in data:
                    post["created_utc"] = int(post["created_utc"])
                    f.write(json.dumps(post) + "\n")

                start = data[-1]["created_utc"] + 1
            else:
                start += step

            pbar.update(1)
            time.sleep(0.3)
