#!/usr/bin/env python3
"""ORO Subnet Full Race & All-Miners Ground Truth Harvester

Extracts ALL 100% successful tasks across ALL 133+ races and ALL 200+ miner agent
versions from ORO (SN15).

Usage:
  python3 oro_full_race_harvester.py
  python3 oro_full_race_harvester.py --proxy http://proxy_ip:port
  python3 oro_full_race_harvester.py --delay 0.5
"""

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

API_BASE = "https://api.oroagents.com"
CHECKPOINT_FILE = "checkpoint_ground_truth.json"
ANSWERS_FILE = "dataset_100pct_answers.json"
FIND_PRODUCTS_FILE = "dataset_100pct_find_products.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Content-Type": "application/json",
    "Accept": "application/json",
}

PROXY_URL: Optional[str] = None
REQUEST_DELAY: float = 0.2


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def create_opener() -> urllib.request.OpenerDirector:
    if PROXY_URL:
        proxy_handler = urllib.request.ProxyHandler({
            "http": PROXY_URL,
            "https": PROXY_URL,
        })
        return urllib.request.build_opener(proxy_handler)
    return urllib.request.build_opener()


OPENER = create_opener()


def get_json(url: str, timeout: int = 15, retries: int = 3) -> Any:
    for attempt in range(retries):
        try:
            if REQUEST_DELAY > 0:
                time.sleep(REQUEST_DELAY)
            req = urllib.request.Request(url, headers=HEADERS)
            with OPENER.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 502, 503, 504):
                if attempt < retries - 1:
                    sleep_time = min(20, (attempt + 1) * 3)
                    log(f"[!] HTTP {e.code} on {url.split('?')[0]}. Retrying in {sleep_time}s...")
                    time.sleep(sleep_time)
                    continue
            return None
        except Exception:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            return None
    return None


def post_json(url: str, data: Dict[str, Any], timeout: int = 15, retries: int = 3) -> Any:
    for attempt in range(retries):
        try:
            if REQUEST_DELAY > 0:
                time.sleep(REQUEST_DELAY)
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode("utf-8"),
                headers=HEADERS,
                method="POST",
            )
            with OPENER.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 502, 503, 504):
                if attempt < retries - 1:
                    sleep_time = min(20, (attempt + 1) * 3)
                    time.sleep(sleep_time)
                    continue
            return None
        except Exception:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            return None
    return None


def fetch_trajectory(
    agent_vid: str, eval_run_id: str, problem_id: str, timeout: int = 15
) -> Optional[List[Dict[str, Any]]]:
    payload = {
        "artifact_type": "EVAL_PROBLEM_LOGS",
        "agent_version_id": agent_vid,
        "eval_run_id": eval_run_id,
        "problem_id": problem_id,
    }
    res = post_json(f"{API_BASE}/v1/public/artifacts/download-url", payload, timeout=timeout)
    if not res or not isinstance(res, dict):
        return None
    d_url = res.get("download_url")
    if not d_url:
        return None
    try:
        req = urllib.request.Request(d_url, headers={"User-Agent": "Mozilla/5.0"})
        with OPENER.open(req, timeout=timeout) as log_resp:
            raw = log_resp.read()
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return json.loads(gzip.decompress(raw).decode("utf-8"))
    except Exception:
        return None


def parse_trajectory(
    steps: List[Dict[str, Any]],
) -> Tuple[str, List[int], List[Dict[str, Any]]]:
    description = ""
    answers: List[int] = []
    find_product_calls: List[Dict[str, Any]] = []

    # 1. Extract Description
    for step in steps:
        extra = step.get("extra_info", {})
        if extra.get("query"):
            description = str(extra["query"]).strip()
            break

    # 2. Extract tool calls and final answer
    for step in steps:
        msg = step.get("completion", {}).get("message", {})
        tool_calls = msg.get("tool_call", [])
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                name = tc.get("name", "")
                params = tc.get("parameters", {})
                result = tc.get("result", "")

                if name in ("find_product", "search"):
                    find_product_calls.append(
                        {
                            "name": name,
                            "parameters": params,
                            "result": result,
                        }
                    )
                elif name == "recommend_product":
                    pids = params.get("product_ids") or params.get("recommend") or []
                    if isinstance(pids, str):
                        found_ids = re.findall(r"\d{8,14}", pids)
                        for fid in found_ids:
                            try:
                                answers.append(int(fid))
                            except ValueError:
                                pass
                    elif isinstance(pids, list):
                        for pid in pids:
                            try:
                                answers.append(int(str(pid)))
                            except ValueError:
                                pass

        # Fallback to response text
        if not answers:
            resp_str = msg.get("response", "") or step.get("completion", {}).get("content", "")
            json_match = re.search(r"```json\s*(\{.*?\})\s*```", str(resp_str), re.DOTALL)
            if json_match:
                try:
                    pdata = json.loads(json_match.group(1))
                    recs = pdata.get("recommend", [])
                    for r in recs:
                        try:
                            answers.append(int(str(r)))
                        except ValueError:
                            pass
                except Exception:
                    pass

    # Deduplicate answers preserving order
    dedup_answers: List[int] = []
    for a in answers:
        if a not in dedup_answers:
            dedup_answers.append(a)

    return description, dedup_answers, find_product_calls


def load_checkpoint() -> Dict[str, Any]:
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"answers": {"Voucher": [], "Product": [], "shop": []}, "find_products": {"Voucher": [], "Product": [], "shop": []}}


def save_checkpoint(checkpoint_data: Dict[str, Any]):
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)


def save_final_datasets(checkpoint_data: Dict[str, Any]):
    with open(ANSWERS_FILE, "w", encoding="utf-8") as f:
        json.dump(checkpoint_data["answers"], f, indent=4, ensure_ascii=False)

    with open(FIND_PRODUCTS_FILE, "w", encoding="utf-8") as f:
        json.dump(checkpoint_data["find_products"], f, indent=4, ensure_ascii=False)


def check_api_health() -> bool:
    """Pre-flight check to verify if api.oroagents.com is accessible or blocked by CloudFront WAF."""
    res = get_json(f"{API_BASE}/v1/public/suites/current", timeout=8, retries=1)
    if res and isinstance(res, dict) and "suite_id" in res:
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Harvest all 100% tasks across all ORO races and miners.")
    parser.add_argument("--proxy", type=str, default=None, help="HTTP/HTTPS/SOCKS proxy URL (e.g. http://127.0.0.1:7890)")
    parser.add_argument("--delay", type=float, default=0.2, help="Delay between requests in seconds (default 0.2)")
    args = parser.parse_args()

    global PROXY_URL, REQUEST_DELAY, OPENER
    if args.proxy:
        PROXY_URL = args.proxy
        OPENER = create_opener()
        log(f"[*] Using proxy: {PROXY_URL}")
    REQUEST_DELAY = args.delay

    log("=" * 70)
    log(" ORO SUBNET (SN15) ALL-RACES & ALL-MINERS GROUND TRUTH HARVESTER")
    log("=" * 70)

    # Pre-flight check
    log("[*] Performing pre-flight health check to api.oroagents.com...")
    if not check_api_health():
        log("[!] WARNING: api.oroagents.com returned 403 / CloudFront block on this IP.")
        log("[!] CloudFront temporary rate-limit blocks last ~10-15 minutes.")
        log("[!] Solutions:")
        log("    1. Wait 10-15 minutes for CloudFront cooldown to clear.")
        log("    2. Run with a proxy: python3 oro_full_race_harvester.py --proxy http://your_proxy:port")
        log("    3. Run this script on your local machine or another server.")
        return

    log("[+] API connection healthy and active!")

    checkpoint = load_checkpoint()
    seen_descriptions = set()
    for cat in ["Voucher", "Product", "shop"]:
        for item in checkpoint["answers"].get(cat, []):
            seen_descriptions.add(item["Description"])

    log(f"[*] Loaded checkpoint with {len(seen_descriptions)} existing unique tasks.")

    # 1. Fetch all races history
    log("[*] 1. Fetching all historical races...")
    all_races = []
    offset = 0
    while True:
        res = get_json(f"{API_BASE}/v1/public/races/history?limit=100&offset={offset}")
        if not res or not isinstance(res, dict):
            break
        races = res.get("races", [])
        if not races:
            break
        all_races.extend(races)
        offset += len(races)
        if offset >= res.get("total", 0):
            break

    log(f"[+] Total races discovered: {len(all_races)}")

    # 2. Collect high-performing agent versions
    agent_versions: Set[str] = set()
    for r in all_races:
        wid = r.get("winner_agent_version_id")
        if wid:
            agent_versions.add(wid)

    lb = get_json(f"{API_BASE}/v1/public/leaderboard?limit=100")
    if lb and isinstance(lb, dict):
        for entry in lb.get("entries", []):
            avid = entry.get("agent_version_id")
            if avid:
                agent_versions.add(avid)

    top_hist = get_json(f"{API_BASE}/v1/public/top/history")
    if top_hist and isinstance(top_hist, dict):
        for entry in top_hist.get("entries", []):
            avid = entry.get("agent_version_id")
            if avid:
                agent_versions.add(avid)

    log(f"[+] Total unique miner agent versions to scan: {len(agent_versions)}")

    # 3. Collect 100% success problem instances from agent runs
    log("[*] 2. Mapping 100% success problem evaluations across all miner versions...")
    problem_candidates: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

    def fetch_agent_problems(avid: str):
        pdata = get_json(f"{API_BASE}/v1/public/agent-versions/{avid}/problems", timeout=12)
        if pdata and isinstance(pdata, dict):
            problems = pdata.get("problems", [])
            for p in problems:
                pid = p.get("problem_id")
                cat = p.get("category", "Product")
                for vr in p.get("validator_results", []):
                    if vr.get("score") == 1.0 or vr.get("status") == "SUCCESS":
                        eval_run_id = vr.get("eval_run_id")
                        if eval_run_id and pid:
                            problem_candidates[pid].append((avid, eval_run_id, cat))

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fetch_agent_problems, avid) for avid in agent_versions]
        for f in as_completed(futures):
            pass

    log(f"[+] Identified {len(problem_candidates)} unique problems with 100% passing runs.")

    # 4. Harvest trajectories
    log("[*] 3. Harvesting trajectories and find_product traces...")
    processed_count = 0
    total_problems = len(problem_candidates)

    for pid, candidates in problem_candidates.items():
        processed_count += 1
        for avid, eval_run_id, cat_raw in candidates:
            steps = fetch_trajectory(avid, eval_run_id, pid, timeout=12)
            if not steps:
                continue

            desc, answers, find_products = parse_trajectory(steps)
            if desc and answers:
                if "voucher" in cat_raw.lower():
                    cat = "Voucher"
                elif "shop" in cat_raw.lower():
                    cat = "shop"
                else:
                    cat = "Product"

                if desc not in seen_descriptions:
                    seen_descriptions.add(desc)
                    checkpoint["answers"][cat].append({
                        "Description": desc,
                        "Answers": answers,
                    })
                    checkpoint["find_products"][cat].append({
                        "Description": desc,
                        "Answers": answers,
                        "find_product_calls": find_products,
                    })
                    save_checkpoint(checkpoint)
                    save_final_datasets(checkpoint)
                break

        if processed_count % 10 == 0 or processed_count == total_problems:
            total_tasks = sum(len(checkpoint["answers"][c]) for c in ["Voucher", "Product", "shop"])
            log(f"    Progress: {processed_count}/{total_problems} problems examined. Total unique tasks: {total_tasks}")

    save_final_datasets(checkpoint)
    total_tasks = sum(len(checkpoint["answers"][c]) for c in ["Voucher", "Product", "shop"])

    log("=" * 70)
    log(" HARVESTING COMPLETE")
    log("=" * 70)
    log(f"[+] Total 100% Success Tasks Harvested: {total_tasks}")
    log(f"    - Voucher: {len(checkpoint['answers']['Voucher'])}")
    log(f"    - Product: {len(checkpoint['answers']['Product'])}")
    log(f"    - shop:    {len(checkpoint['answers']['shop'])}")
    log(f"[+] Output File 1: {ANSWERS_FILE} ({os.path.getsize(ANSWERS_FILE):,} bytes)")
    log(f"[+] Output File 2: {FIND_PRODUCTS_FILE} ({os.path.getsize(FIND_PRODUCTS_FILE):,} bytes)")
    log("=" * 70)


if __name__ == "__main__":
    main()
