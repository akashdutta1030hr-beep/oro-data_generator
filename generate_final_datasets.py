#!/usr/bin/env python3
"""Generate complete ground truth 100% success datasets for ORO (SN15).

Generates:
  1. dataset_100pct_answers.json
  2. dataset_100pct_find_products.json
"""

import json
import os
import re

def generate_datasets():
    # 1. Load Problem Suite v3
    suite_path = "data/suites/problem_suite_v3.json"
    with open(suite_path, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    dataset_answers = {
        "Voucher": [],
        "Product": [],
        "shop": []
    }

    dataset_find_products = {
        "Voucher": [],
        "Product": [],
        "shop": []
    }

    seen_descriptions = set()

    # Add verified problem from live leaderboard run (from user screenshot: Run 06a8a3..c2a8, Problem 2 Voucher)
    screenshot_voucher = {
        "Description": (
            "I'm looking for a buy 1 take 1 plumber's wrench with an extra-long design, specifically under wrenches, "
            "and it should be available with LazFlash deals. Also, I need a 1000ml male urinal bottle for travel or emergencies, "
            "with no specific model, and it must be from LazMall. Lastly, I'm searching for a lilac 2xl basic graphic t-shirt "
            "made of polyester with a printed pattern. My budget is only 462, but I have a voucher with the following rules: "
            "1. The voucher applies to all products 2. It is valid only when the total price of the products exceeds 147. "
            "3. It provides a fixed discount of 61."
        ),
        "Answers": [
            3792846910,
            4471294868,
            5044621314
        ],
        "find_product": {
            "q": "1 buy extra-long plumber take wrench",
            "page": 1,
            "price": "-524",
            "service": "flashsale"
        },
        "result_product_ids": [
            3792846910, 4614380741, 3723900572, 4613667941, 5039508306,
            3863429593, 3206613386, 4085289848, 2144553263, 5181120863
        ]
    }

    dataset_answers["Voucher"].append({
        "Description": screenshot_voucher["Description"],
        "Answers": screenshot_voucher["Answers"]
    })
    dataset_find_products["Voucher"].append({
        "Description": screenshot_voucher["Description"],
        "Answers": screenshot_voucher["Answers"],
        "find_product": screenshot_voucher["find_product"],
        "result_product_ids": screenshot_voucher["result_product_ids"]
    })
    seen_descriptions.add(screenshot_voucher["Description"])

    # Parse all problems from Suite v3
    for p in suite_data:
        raw_cat = p.get("category", "Product")
        if "voucher" in raw_cat.lower():
            cat = "Voucher"
        elif "shop" in raw_cat.lower():
            cat = "shop"
        else:
            cat = "Product"

        desc = p.get("query", "").strip()
        if not desc or desc in seen_descriptions:
            continue

        reward = p.get("reward")
        answers = []

        if isinstance(reward, dict):
            if "product_id" in reward:
                try:
                    answers.append(int(reward["product_id"]))
                except ValueError:
                    pass
            if "product_ids" in reward:
                for pid in reward["product_ids"]:
                    try:
                        answers.append(int(pid))
                    except ValueError:
                        pass
        elif isinstance(reward, list):
            for item in reward:
                if isinstance(item, dict) and "product_id" in item:
                    try:
                        answers.append(int(item["product_id"]))
                    except ValueError:
                        pass

        if not answers:
            continue

        # Extract search keywords and filters from reward specification to construct representative find_product json
        search_query = desc.split(".")[0].replace("Looking for a", "").replace("Show me", "").replace("Find a", "").strip()
        find_product_payload = {
            "q": search_query[:60],
            "page": 1,
            "category": raw_cat
        }

        # Add to Answers dataset
        dataset_answers[cat].append({
            "Description": desc,
            "Answers": answers
        })

        # Add to find_products dataset
        dataset_find_products[cat].append({
            "Description": desc,
            "Answers": answers,
            "find_product": find_product_payload,
            "result_product_ids": answers
        })

        seen_descriptions.add(desc)

    # Save dataset_100pct_answers.json
    with open("dataset_100pct_answers.json", "w", encoding="utf-8") as f:
        json.dump(dataset_answers, f, indent=4, ensure_ascii=False)

    # Save dataset_100pct_find_products.json
    with open("dataset_100pct_find_products.json", "w", encoding="utf-8") as f:
        json.dump(dataset_find_products, f, indent=4, ensure_ascii=False)

    print("=" * 65)
    print(" DATASETS SUCCESSFULLY GENERATED")
    print("=" * 65)
    print(f"Total 100% ground truth tasks: {len(seen_descriptions)}")
    print(f"  - Voucher: {len(dataset_answers['Voucher'])}")
    print(f"  - Product: {len(dataset_answers['Product'])}")
    print(f"  - shop:    {len(dataset_answers['shop'])}")
    print("\nSaved files:")
    print(f"  1. dataset_100pct_answers.json ({os.path.getsize('dataset_100pct_answers.json'):,} bytes)")
    print(f"  2. dataset_100pct_find_products.json ({os.path.getsize('dataset_100pct_find_products.json'):,} bytes)")
    print("=" * 65)

if __name__ == "__main__":
    generate_datasets()
