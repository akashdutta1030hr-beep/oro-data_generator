#!/usr/bin/env python3
"""Fast backfill: build description index once, then fill missing find_product_calls."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Set, Tuple

from harvest_all_races_and_miners import (
    ANSWERS_FILE,
    DESCRIPTION_INDEX_CACHE,
    FIND_PRODUCTS_FILE,
    atomic_save_datasets,
    build_desc_index,
    build_description_index,
    fetch_trajectory,
    log,
    parse_trajectory,
    upsert_harvested_task,
)

PROCESSED_PROBLEMS_CACHE = "processed_problems_cache.json"


def load_processed_pids() -> Set[str]:
    if os.path.exists(PROCESSED_PROBLEMS_CACHE):
        try:
            with open(PROCESSED_PROBLEMS_CACHE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            pass
    return set()


def load_datasets() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Set[str]]:
    with open(ANSWERS_FILE, "r", encoding="utf-8") as f:
        answers = json.load(f)
    with open(FIND_PRODUCTS_FILE, "r", encoding="utf-8") as f:
        find_products = json.load(f)

    seen: Set[str] = set()
    for cat in ["Voucher", "Product", "shop"]:
        for item in answers.get(cat, []):
            seen.add(item["Description"])
    return answers, find_products, seen


def sync_find_products_from_answers(
    answers: Dict[str, List[Dict[str, Any]]],
    find_products: Dict[str, List[Dict[str, Any]]],
) -> int:
    desc_index = build_desc_index(find_products)
    added = 0
    for cat in ["Voucher", "Product", "shop"]:
        for item in answers.get(cat, []):
            desc = item["Description"]
            if desc not in desc_index:
                find_products[cat].append({
                    "Description": desc,
                    "Answers": item["Answers"],
                    "find_product_calls": [],
                })
                desc_index[desc] = (cat, len(find_products[cat]) - 1)
                added += 1
    return added


def main():
    log("=" * 70)
    log(" FAST BACKFILL find_product_calls")
    log("=" * 70)

    answers, find_products, seen = load_datasets()
    processed_pids = load_processed_pids()
    sync_find_products_from_answers(answers, find_products)

    desc_index = build_desc_index(find_products)
    targets = [
        item["Description"]
        for cat in ["Voucher", "Product", "shop"]
        for item in find_products.get(cat, [])
        if not item.get("find_product_calls")
    ]

    log(f"[*] Tasks needing backfill: {len(targets)}")
    if not targets:
        atomic_save_datasets(answers, find_products, processed_pids)
        return

    description_index = build_description_index()
    log(f"[+] Description index size: {len(description_index)}")

    upgraded = 0
    missing = 0

    def backfill_one(desc: str):
        entry = description_index.get(desc)
        if not entry:
            return None
        avid, eval_run_id, pid, cat_raw = entry
        steps = fetch_trajectory(avid, eval_run_id, pid, timeout=12)
        if not steps:
            return None
        parsed_desc, parsed_answers, find_calls = parse_trajectory(steps)
        if parsed_desc != desc or not find_calls:
            return None
        if "voucher" in cat_raw.lower():
            cat = "Voucher"
        elif "shop" in cat_raw.lower():
            cat = "shop"
        else:
            cat = "Product"
        return {
            "Description": desc,
            "category": cat,
            "Answers": parsed_answers,
            "find_product_calls": find_calls,
        }

    with ThreadPoolExecutor(max_workers=10) as executor:
        future_map = {executor.submit(backfill_one, desc): desc for desc in targets}
        done = 0
        for future in as_completed(future_map):
            done += 1
            res = future.result()
            if res:
                upsert_harvested_task(
                    answers,
                    find_products,
                    seen,
                    desc_index,
                    res["category"],
                    res["Description"],
                    res["Answers"],
                    res["find_product_calls"],
                )
                upgraded += 1
            else:
                missing += 1

            if done % 20 == 0 or done == len(targets):
                atomic_save_datasets(answers, find_products, processed_pids)
                log(f"    Progress: {done}/{len(targets)}. Backfilled: {upgraded}, not found: {missing}")

    atomic_save_datasets(answers, find_products, processed_pids)

    still_empty = sum(
        1
        for cat in ["Voucher", "Product", "shop"]
        for item in find_products[cat]
        if not item.get("find_product_calls")
    )
    log("=" * 70)
    log(f"[+] Backfill complete. Upgraded: {upgraded}")
    log(f"[+] Remaining empty find_product_calls: {still_empty}")
    log("=" * 70)


if __name__ == "__main__":
    main()
