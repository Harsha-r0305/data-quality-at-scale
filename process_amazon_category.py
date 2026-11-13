"""Modular category downloader, joiner, and converter for Amazon Reviews 2023.
Processes categories in bounded-memory chunks and outputs partitioned Parquet datasets
with review-metadata joins for subgroup analysis:
- category
- verified_purchase
- review_length
- price_bucket
- store (manufacturer/brand)
"""
import argparse
import os
import re
import time
import pandas as pd
import pyarrow.parquet as pq
from datasets import load_dataset


def parse_price(val):
    if val is None or str(val).lower() in ("none", "nan", ""):
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(val))
    if m:
        try:
            return float(m.group(1))
        except:
            return None
    return None


def price_to_bucket(p):
    if p is None:
        return "Unknown"
    if p < 15.0:
        return "$0-$15"
    elif p < 50.0:
        return "$15-$50"
    elif p < 150.0:
        return "$50-$150"
    else:
        return "$150+"


def process_category(category_name, out_root="data_unified/amazon_joined", chunk_size=100_000):
    t_start = time.time()
    out_dir = os.path.join(out_root, f"category={category_name}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f" PROCESSING AMAZON CATEGORY: {category_name}")
    print(f"{'='*70}")

    # 1. Load Item Metadata
    meta_name = f"raw_meta_{category_name}"
    print(f"Loading metadata: '{meta_name}'...")
    meta_ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", meta_name, trust_remote_code=True)["full"]
    print(f"Metadata loaded: {len(meta_ds):,} items ({time.time() - t_start:.2f}s)")

    # Build memory-efficient lookup map
    meta_map = {}
    for item in meta_ds:
        pasin = item.get("parent_asin")
        if pasin:
            p = parse_price(item.get("price"))
            meta_map[pasin] = (
                str(item.get("store") or "Unknown").strip(),
                float(item.get("average_rating") or 0.0),
                int(item.get("rating_number") or 0),
                p,
                price_to_bucket(p)
            )

    print(f"Built metadata lookup table with {len(meta_map):,} products ({time.time() - t_start:.2f}s)")

    # 2. Load Reviews
    rev_name = f"raw_review_{category_name}"
    print(f"Loading reviews: '{rev_name}'...")
    rev_ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", rev_name, trust_remote_code=True)["full"]
    total_reviews = len(rev_ds)
    print(f"Total reviews to process: {total_reviews:,} ({time.time() - t_start:.2f}s)")

    # 3. Stream & join in bounded chunks
    total_written = 0
    num_chunks = (total_reviews + chunk_size - 1) // chunk_size

    for i in range(num_chunks):
        c_start = i * chunk_size
        c_end = min(c_start + chunk_size, total_reviews)
        chunk = rev_ds.select(range(c_start, c_end))

        rows = []
        for r in chunk:
            pasin = r.get("parent_asin", "")
            m_info = meta_map.get(pasin)
            if m_info:
                store, avg_rating, rating_num, price, p_bucket = m_info
            else:
                store, avg_rating, rating_num, price, p_bucket = ("Unknown", None, 0, None, "Unknown")

            text = str(r.get("text") or "")
            rows.append({
                "category": category_name,
                "rating": float(r.get("rating") or 0.0),
                "title": str(r.get("title") or ""),
                "text": text,
                "review_length": len(text),
                "asin": str(r.get("asin") or ""),
                "parent_asin": str(pasin),
                "user_id": str(r.get("user_id") or ""),
                "timestamp": int(r.get("timestamp") or 0),
                "helpful_vote": int(r.get("helpful_vote") or 0),
                "verified_purchase": bool(r.get("verified_purchase", False)),
                "store": store,
                "average_rating": avg_rating,
                "rating_number": rating_num,
                "price": price,
                "price_bucket": p_bucket,
            })

        df_chunk = pd.DataFrame(rows)
        part_name = f"part_{i:04d}.parquet"
        part_path = os.path.join(out_dir, part_name)
        df_chunk.to_parquet(part_path, index=False, compression="snappy")
        total_written += len(df_chunk)
        print(f"  -> Wrote {part_name}: {len(df_chunk):,} rows (progress: {total_written:,} / {total_reviews:,}, {time.time() - t_start:.2f}s)")

    elapsed = time.time() - t_start
    print(f"\n[DONE] Finished {category_name}: {total_written:,} rows converted and joined in {elapsed:.2f}s.")
    return total_written, out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process and join Amazon Reviews 2023 category")
    parser.add_argument("--category", required=True, help="Category name")
    parser.add_argument("--chunk-size", type=int, default=100_000, help="Batch chunk size")
    parser.add_argument("--out-root", default="data_unified/amazon_joined", help="Output root directory")
    args = parser.parse_args()

    process_category(args.category, out_root=args.out_root, chunk_size=args.chunk_size)

