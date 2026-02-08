import csv
import os
import time
import requests

# ---------------- CONFIG ----------------
CSV_FILE = "car_dataset.csv"             # your CSV file
OUTPUT_DIR = "car_images"         # where images will be saved
PEXELS_API_KEY = "Vh4A1Q0DOlELsy9v9nVQnQFBiCfbBzouJI1JHlUIdODiwPqd52BEhdxr"
PER_PAGE = 1
MAX_RETRIES = 5
RETRY_BACKOFF = 3
# ----------------------------------------


def load_car_names(csv_path: str):
    """
    Loads unique car names using Brand + Model
    """
    names = set()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            brand = row.get("Brand", "").strip()
            model = row.get("Model", "").strip()

            if brand and model:
                full_name = f"{brand} {model}"
                names.add(full_name)

    return sorted(names)


def search_pexels_image(car_name: str):
    """
    Searches Pexels for the car image and returns the highest quality URL.
    """
    url = "https://api.pexels.com/v1/search"
    headers = {"Authorization": PEXELS_API_KEY}

    params = {
        "query": f"{car_name} car",
        "per_page": PER_PAGE
    }

    response = requests.get(url, headers=headers, params=params)
    response.raise_for_status()

    data = response.json()

    if data["total_results"] == 0:
        return None

    return data["photos"][0]["src"]["large2x"]


def download_image(url: str, file_path: str):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, stream=True, timeout=25)
            resp.raise_for_status()

            with open(file_path, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)

            return True

        except Exception as e:
            print(f"  Error downloading ({attempt}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF * attempt)
            else:
                return False


def process_car(car_name: str):
    clean_name = car_name.replace("/", "-")
    file_path = os.path.join(OUTPUT_DIR, f"{clean_name}.jpg")

    # Skip if already downloaded
    if os.path.exists(file_path):
        print(f"[SKIP] {car_name} already exists.")
        return

    print(f"Searching image for: {car_name}...")

    image_url = search_pexels_image(car_name)

    if not image_url:
        print(f"  No image found for {car_name}")
        return

    print(f"  Image found → Downloading...")

    success = download_image(image_url, file_path)

    if success:
        print(f"  Saved: {file_path}\n")
        time.sleep(1.2)
    else:
        print(f"  FAILED to download {car_name}\n")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    car_names = load_car_names(CSV_FILE)

    print(f"Total Cars Found: {len(car_names)}\n")

    for car in car_names:
        process_car(car)

    print("✔ Done. All images saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
