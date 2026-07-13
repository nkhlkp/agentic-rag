import requests
import json
from tqdm import tqdm
import time
from urllib.parse import quote

BASE_URL = "https://wiki.metakgp.org/api.php"

def get_all_page_titles():
    titles = []
    aplimit = 500
    apcontinue = None

    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "aplimit": aplimit,
            "format": "json",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue

        try:
            response = requests.get(BASE_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            pages = data["query"]["allpages"]
            titles.extend([p["title"] for p in pages])
            if "continue" in data:
                apcontinue = data["continue"]["apcontinue"]
            else:
                break
            time.sleep(0.2)
        except Exception as e:
            print(f"Error during title fetching: {e}")
            time.sleep(5)
    return titles

def get_page_content(title, depth=0):
    if depth > 2:  # Avoid infinite redirect loops
        print(f"Max redirect depth reached for {title}")
        return ""
    params = {
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "rvprop": "content",
        "format": "json",
    }
    try:
        response = requests.get(BASE_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        pages = data["query"]["pages"]
        for page_id, page_data in pages.items():
            revisions = page_data.get("revisions")
            if revisions and len(revisions) > 0:
                content = revisions[0].get("*", "")
                if content.strip().upper().startswith("#REDIRECT"):
                    try:
                        target = content.split("[[")[1].split("]]")[0]
                        print(f"Following redirect: {title} --> {target}")
                        return get_page_content(target, depth=depth+1)
                    except:
                        print(f"Malformed redirect in {title}")
                        return ""
                return content
            else:
                print(f"No revisions for {title}")
                return ""
    except Exception as e:
        print(f"Error fetching content for {title}: {e}")
        return ""

if __name__ == "__main__":
    titles = get_all_page_titles()
    print(f"Found {len(titles)} pages.")

    with open("metakgp_scraped_data.jsonl", "w", encoding="utf-8") as f:
        for title in tqdm(titles):
            content = get_page_content(title)
            if content and content.strip():
                record = {
                    "title": title,
                    "content": content,
                    "url": f"https://wiki.metakgp.org/{quote(title.replace(' ', '_'))}",
                    "source": "metakgp"
                }
                json.dump(record, f, ensure_ascii=False)
                f.write("\n")
            else:
                print(f"Skipped empty page: {title}")
            time.sleep(0.1)

    print("✅ MetaKGP scraping completed.")
