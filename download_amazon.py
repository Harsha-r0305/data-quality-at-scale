"""Automated Downloader and Converter for Amazon Reviews 2023 Dataset.

Retrieves Amazon Reviews 2023 and Item Metadata via Hugging Face datasets:
- raw_review_Appliances
- raw_meta_Appliances
And exports parquet files into data/ for high-performance offline pipeline execution.
"""
import argparse
import os
import pandas as pd
from datasets import load_dataset


def download_and_export_amazon(category="Appliances", max_reviews=200_000, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    
    review_subset = f"raw_review_{category}"
    meta_subset = f"raw_meta_{category}"
    
    print(f"Loading Amazon Reviews 2023: {review_subset} via Hugging Face...")
    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        review_subset,
        trust_remote_code=True,
    )
    
    print(f"Loading Amazon Item Metadata 2023: {meta_subset} via Hugging Face...")
    meta = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        meta_subset,
        trust_remote_code=True,
    )
    
    full_reviews = ds["full"]
    total_reviews = len(full_reviews)
    print(f"Total reviews available in {category}: {total_reviews:,}")
    
    if max_reviews and max_reviews < total_reviews:
        print(f"Sampling {max_reviews:,} representative reviews...")
        rev_df = full_reviews.select(range(max_reviews)).to_pandas()
    else:
        print(f"Exporting all {total_reviews:,} reviews...")
        rev_df = full_reviews.to_pandas()
        
    rev_path = os.path.join(out_dir, f"amazon_reviews_{category.lower()}.parquet")
    rev_df.to_parquet(rev_path, index=False)
    print(f"Saved {len(rev_df):,} reviews to {rev_path} ({os.path.getsize(rev_path) / 1024 / 1024:.2f} MB)")
    
    # Export metadata
    full_meta = meta["full"]
    print(f"Exporting {len(full_meta):,} item metadata records...")
    # Keep relevant columns to keep size compact and clean
    meta_cols = ["parent_asin", "main_category", "title", "average_rating", "rating_number", "price", "store"]
    meta_df = full_meta.select_columns(meta_cols).to_pandas()
    meta_df["store"] = meta_df["store"].fillna("Unknown").astype(str).str.strip()
    
    meta_path = os.path.join(out_dir, f"amazon_meta_{category.lower()}.parquet")
    meta_df.to_parquet(meta_path, index=False)
    print(f"Saved {len(meta_df):,} metadata items to {meta_path} ({os.path.getsize(meta_path) / 1024 / 1024:.2f} MB)")
    
    return rev_path, meta_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Amazon Reviews 2023 dataset")
    parser.add_argument("--category", default="Appliances", help="Amazon category name")
    parser.add_argument("--sample", type=int, default=200_000, help="Number of reviews to export (0 for all)")
    parser.add_argument("--out-dir", default="data", help="Output directory")
    args = parser.parse_args()
    
    max_rev = None if args.sample <= 0 else args.sample
    download_and_export_amazon(category=args.category, max_reviews=max_rev, out_dir=args.out_dir)

