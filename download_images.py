"""
Image Downloader for Vehicle Training Dataset
----------------------------------------------
Downloads images for each vehicle make/model using Bing Image Search.
Uses decade-specific + angle-specific queries for maximum variety.

Requirements:
    pip install bing-image-downloader

Run:
    python3 download_images.py

Images will be saved to:
    dataset/<Make Model>/
"""

from bing_image_downloader import downloader
import os
import shutil
import time

# ── Configure your vehicles here ─────────────────────────────────────────────
VEHICLES = {
    "Ford F-150": [
        "Ford F-150 1990s truck",
        "Ford F-150 2000s truck",
        "Ford F-150 2010s truck",
        "Ford F-150 2020 2021 2022 truck",
        "Ford F-150 2023 2024 2025 truck",
        "Ford F-150 front view",
        "Ford F-150 rear view",
        "Ford F-150 side profile",
    ],
    "Toyota Camry": [
        "Toyota Camry 1990s sedan",
        "Toyota Camry 2000s sedan",
        "Toyota Camry 2010s sedan",
        "Toyota Camry 2020 2021 2022",
        "Toyota Camry 2023 2024 2025",
        "Toyota Camry front view",
        "Toyota Camry rear view",
        "Toyota Camry side profile",
    ],
    "Honda Civic": [
        "Honda Civic 1990s",
        "Honda Civic 2000s",
        "Honda Civic 2010s",
        "Honda Civic 2020 2021 2022",
        "Honda Civic 2023 2024 2025",
        "Honda Civic front view",
        "Honda Civic rear view",
        "Honda Civic side profile",
    ],
    "Chevrolet Silverado": [
        "Chevrolet Silverado 1990s truck",
        "Chevrolet Silverado 2000s truck",
        "Chevrolet Silverado 2010s truck",
        "Chevrolet Silverado 2020 2021 2022",
        "Chevrolet Silverado 2023 2024 2025",
        "Chevrolet Silverado front view",
        "Chevrolet Silverado rear view",
        "Chevrolet Silverado side profile",
    ],
    "Toyota RAV4": [
        "Toyota RAV4 1990s SUV",
        "Toyota RAV4 2000s SUV",
        "Toyota RAV4 2010s SUV",
        "Toyota RAV4 2020 2021 2022",
        "Toyota RAV4 2023 2024 2025",
        "Toyota RAV4 front view",
        "Toyota RAV4 rear view",
        "Toyota RAV4 side profile",
    ],
    "Honda CR-V": [
        "Honda CR-V 1990s SUV",
        "Honda CR-V 2000s SUV",
        "Honda CR-V 2010s SUV",
        "Honda CR-V 2020 2021 2022",
        "Honda CR-V 2023 2024 2025",
        "Honda CR-V front view",
        "Honda CR-V rear view",
        "Honda CR-V side profile",
    ],
    "Ford Mustang": [
        "Ford Mustang 1990s",
        "Ford Mustang 2000s",
        "Ford Mustang 2010s",
        "Ford Mustang 2020 2021 2022",
        "Ford Mustang 2023 2024 2025",
        "Ford Mustang front view",
        "Ford Mustang rear view",
        "Ford Mustang side profile",
    ],
    "Chevrolet Corvette": [
        "Chevrolet Corvette C4 1990s",
        "Chevrolet Corvette C5 2000s",
        "Chevrolet Corvette C6 2010s",
        "Chevrolet Corvette C7",
        "Chevrolet Corvette C8 2020 2021 2022 2023 2024",
        "Chevrolet Corvette front view",
        "Chevrolet Corvette rear view",
        "Chevrolet Corvette side profile",
    ],
    "Tesla Model 3": [
        "Tesla Model 3 2018 2019",
        "Tesla Model 3 2020 2021",
        "Tesla Model 3 2022 2023",
        "Tesla Model 3 2024 2025 Highland",
        "Tesla Model 3 exterior photo",
        "Tesla Model 3 front view",
        "Tesla Model 3 rear view",
        "Tesla Model 3 side profile",
    ],
    "Jeep Wrangler": [
        "Jeep Wrangler YJ 1990s",
        "Jeep Wrangler TJ 2000s",
        "Jeep Wrangler JK 2010s",
        "Jeep Wrangler JL 2020 2021 2022",
        "Jeep Wrangler 2023 2024 2025",
        "Jeep Wrangler front view",
        "Jeep Wrangler rear view",
        "Jeep Wrangler side profile",
    ],
}

IMAGES_PER_QUERY = 150    # 150 per query × 8 queries = ~1200 per vehicle
OUTPUT_DIR       = "dataset"
SLEEP_BETWEEN    = 2

# ─────────────────────────────────────────────────────────────────────────────

def download_vehicle_images():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_queries = sum(len(queries) for queries in VEHICLES.values())
    print("=" * 60)
    print("  Vehicle Image Downloader (Multi-Generation + Angles)")
    print(f"  {len(VEHICLES)} vehicles × ~{IMAGES_PER_QUERY} images × 8 queries")
    print(f"  Total queries: {total_queries}")
    print(f"  Target: ~{IMAGES_PER_QUERY * 8} images per vehicle")
    print("=" * 60)

    query_num = 0
    for vehicle_name, queries in VEHICLES.items():
        target_folder = os.path.join(OUTPUT_DIR, vehicle_name)
        os.makedirs(target_folder, exist_ok=True)

        print(f"\n{'─' * 60}")
        print(f"  {vehicle_name}")
        print(f"{'─' * 60}")

        for query in queries:
            query_num += 1
            print(f"  [{query_num}/{total_queries}] Searching: {query}")

            try:
                downloader.download(
                    query,
                    limit=IMAGES_PER_QUERY,
                    output_dir=OUTPUT_DIR,
                    adult_filter_off=True,
                    force_replace=False,
                    timeout=10,
                    verbose=False,
                )

                raw_folder = os.path.join(OUTPUT_DIR, query)
                if os.path.exists(raw_folder) and raw_folder != target_folder:
                    moved = 0
                    for f in os.listdir(raw_folder):
                        src = os.path.join(raw_folder, f)
                        dst = os.path.join(target_folder, f)
                        if os.path.exists(dst):
                            base, ext = os.path.splitext(f)
                            dst = os.path.join(target_folder, f"{base}_{query_num}{ext}")
                        shutil.move(src, dst)
                        moved += 1
                    try:
                        os.rmdir(raw_folder)
                    except OSError:
                        shutil.rmtree(raw_folder, ignore_errors=True)
                    print(f"           ✓ {moved} images")
                else:
                    print(f"           ✓ downloaded")

            except Exception as e:
                print(f"           ✗ Error: {e}")

            time.sleep(SLEEP_BETWEEN)

        count = len([
            f for f in os.listdir(target_folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ]) if os.path.exists(target_folder) else 0
        print(f"  ── {vehicle_name} total: {count} images")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Download complete — summary:")
    print("=" * 60)

    total = 0
    ready = []
    needs_more = []

    for folder in sorted(os.listdir(OUTPUT_DIR)):
        folder_path = os.path.join(OUTPUT_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        count = len([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ])
        total += count
        status = "✓" if count >= 500 else "⚠"
        print(f"  {status}  {folder:<35} {count} images")
        if count >= 500:
            ready.append(folder)
        else:
            needs_more.append(folder)

    print("-" * 60)
    print(f"  Total images: {total}")
    print(f"  Classes ready (500+): {len(ready)}")
    if needs_more:
        print(f"  Classes needing more images: {', '.join(needs_more)}")
    print(f"\n  Next steps:")
    print(f"    1. python3 clean_dataset.py")
    print(f"    2. python3 train_model.py")
    print("=" * 60)


if __name__ == "__main__":
    download_vehicle_images()
