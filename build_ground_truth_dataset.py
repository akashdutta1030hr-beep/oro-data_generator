#!/usr/bin/env python3
"""ORO Subnet Ground Truth Dataset Harvester

Extracts all 100% successful tasks (Product, Shop, Voucher) across all races,
leaderboards, and problem suites on ORO (SN15).
Generates:
  1. dataset_100pct_answers.json
  2. dataset_100pct_find_products.json
"""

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
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Content-Type": "application/json",
    "Accept": "application/json",
}


def log(msg: str):
    print(msg, flush=True)


def get_json(url: str, timeout: int = 15, retries: int = 3) -> Any:
    """Send GET request and return parsed JSON with retry & backoff."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise


def post_json(url: str, data: Dict[str, Any], timeout: int = 15, retries: int = 3) -> Any:
    """Send POST request and return parsed JSON with retry & backoff."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode("utf-8"),
                headers=HEADERS,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise


def fetch_trajectory(
    agent_vid: str, eval_run_id: str, problem_id: str, timeout: int = 15
) -> Optional[List[Dict[str, Any]]]:
    """Fetch and decompress trajectory logs for a specific problem evaluation."""
    payload = {
        "artifact_type": "EVAL_PROBLEM_LOGS",
        "agent_version_id": agent_vid,
        "eval_run_id": eval_run_id,
        "problem_id": problem_id,
    }
    try:
        res = post_json(f"{API_BASE}/v1/public/artifacts/download-url", payload, timeout=timeout)
        d_url = res.get("download_url")
        if not d_url:
            return None
        req = urllib.request.Request(d_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as log_resp:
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
    """Extract Description, Answers, and find_product calls from a trajectory log."""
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

        # Fallback to response text if not found in tool_call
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


def collect_suite_ground_truth() -> Dict[str, List[Dict[str, Any]]]:
    """Extract ground truth problems from official suites 1, 2, and 3."""
    suite_tasks: Dict[str, List[Dict[str, Any]]] = {
        "Voucher": [],
        "Product": [],
        "shop": [],
    }

    for suite_id in [1, 2, 3]:
        try:
            url = f"{API_BASE}/v1/public/suites/{suite_id}/problems"
            data = get_json(url)
            probs = data.get("problems", [])
            for p in probs:
                meta = p.get("metadata", {})
                query = meta.get("query", "").strip()
                cat_raw = meta.get("category", "Product")

                if "voucher" in cat_raw.lower():
                    cat = "Voucher"
                elif "shop" in cat_raw.lower():
                    cat = "shop"
                else:
                    cat = "Product"

                reward = meta.get("reward", {})
                answers: List[int] = []
                if isinstance(reward, dict):
                    pid = reward.get("product_id")
                    if pid:
                        try:
                            answers.append(int(str(pid)))
                        except ValueError:
                            pass
                    pids = reward.get("product_ids", [])
                    for x in pids:
                        try:
                            answers.append(int(str(x)))
                        except ValueError:
                            pass
                elif isinstance(reward, list):
                    for item in reward:
                        if isinstance(item, dict):
                            pid = item.get("product_id")
                            if pid:
                                try:
                                    answers.append(int(str(pid)))
                                except ValueError:
                                    pass

                if query and answers:
                    suite_tasks[cat].append({
                        "Description": query,
                        "Answers": answers,
                        "problem_id": p.get("problem_id"),
                        "category": cat,
                    })
        except Exception as e:
            log(f"[!] Error fetching suite {suite_id}: {e}")

    return suite_tasks


def main():
    log("=" * 70)
    log(" ORO SUBNET (SN15) GROUND TRUTH & 100% SUCCESS TASK EXTRACTOR")
    log("=" * 70)

    # 1. Fetch official suite ground truth problems (Suites 1, 2, 3)
    log("[*] 1. Extracting official suite ground truth definitions...")
    suite_tasks = collect_suite_ground_truth()
    total_suite_problems = sum(len(v) for v in suite_tasks.values())
    log(f"[+] Found {total_suite_problems} official ground truth tasks across suites.")

    # 2. Fetch all races history
    log("[*] 2. Fetching historical races...")
    all_races = []
    offset = 0
    while True:
        try:
            url = f"{API_BASE}/v1/public/races/history?limit=100&offset={offset}"
            res = get_json(url)
            races = res.get("races", [])
            if not races:
                break
            all_races.extend(races)
            offset += len(races)
            if offset >= res.get("total", 0):
                break
        except Exception as e:
            log(f"[-] Error fetching races: {e}")
            break

    log(f"[+] Total races fetched: {len(all_races)}")

    # 3. Collect high-performing agent versions
    agent_versions: Set[str] = set()
    for r in all_races:
        wid = r.get("winner_agent_version_id")
        if wid:
            agent_versions.add(wid)

    try:
        lb = get_json(f"{API_BASE}/v1/public/leaderboard?limit=100")
        for entry in lb.get("entries", []):
            avid = entry.get("agent_version_id")
            if avid:
                agent_versions.add(avid)
    except Exception as e:
        log(f"[-] Error fetching leaderboard: {e}")

    try:
        top_hist = get_json(f"{API_BASE}/v1/public/top/history")
        for entry in top_hist.get("entries", []):
            avid = entry.get("agent_version_id")
            if avid:
                agent_versions.add(avid)
    except Exception as e:
        log(f"[-] Error fetching top history: {e}")

    log(f"[+] Target unique agent versions to inspect: {len(agent_versions)}")

    # 4. Map each unique problem_id to its successful run candidates
    log("[*] 3. Collecting 100% success problem instances from agent runs...")
    # problem_id -> list of (agent_version_id, eval_run_id, category)
    problem_success_map: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

    def fetch_agent_problems(avid: str):
        try:
            pdata = get_json(f"{API_BASE}/v1/public/agent-versions/{avid}/problems", timeout=10)
            problems = pdata.get("problems", [])
            for p in problems:
                pid = p.get("problem_id")
                cat = p.get("category", "Product")
                for vr in p.get("validator_results", []):
                    if vr.get("score") == 1.0 or vr.get("status") == "SUCCESS":
                        eval_run_id = vr.get("eval_run_id")
                        if eval_run_id and pid:
                            problem_success_map[pid].append((avid, eval_run_id, cat))
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_agent_problems, avid) for avid in agent_versions]
        for f in as_completed(futures):
            pass

    log(f"[+] Found {len(problem_success_map)} unique evaluated problems with 100% success records.")

    # 5. Harvest 1 trajectory per unique problem
    log("[*] 4. Harvesting trajectories and find_product traces for unique problems...")

    dataset_answers: Dict[str, List[Dict[str, Any]]] = {
        "Voucher": [],
        "Product": [],
        "shop": [],
    }

    dataset_find_products: Dict[str, List[Dict[str, Any]]] = {
        "Voucher": [],
        "Product": [],
        "shop": [],
    }

    seen_descriptions: Set[str] = set()

    def process_problem(pid: str, candidates: List[Tuple[str, str, str]]) -> Optional[Tuple[str, str, List[int], List[Dict[str, Any]]]]:
        for avid, eval_run_id, cat_raw in candidates:
            steps = fetch_trajectory(avid, eval_run_id, pid, timeout=10)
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
                return cat, desc, answers, find_products

        return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_problem, pid, candidates): pid for pid, candidates in problem_success_map.items()}
        for future in as_completed(futures):
            try:
                res = future.result()
                if res:
                    cat, desc, answers, find_products = res
                    if desc not in seen_descriptions:
                        seen_descriptions.add(desc)
                        dataset_answers[cat].append({
                            "Description": desc,
                            "Answers": answers,
                        })
                        dataset_find_products[cat].append({
                            "Description": desc,
                            "Answers": answers,
                            "find_product_calls": find_products,
                        })
            except Exception:
                pass

    log(f"[+] Harvested {len(seen_descriptions)} unique problems with full execution trajectories.")

    # 6. Merge with official suite ground truths for any remaining problems
    log("[*] 5. Merging with official suite ground truth records...")
    added_from_suites = 0
    for cat, items in suite_tasks.items():
        for item in items:
            desc = item["Description"]
            if desc not in seen_descriptions:
                seen_descriptions.add(desc)
                dataset_answers[cat].append({
                    "Description": desc,
                    "Answers": item["Answers"],
                })
                dataset_find_products[cat].append({
                    "Description": desc,
                    "Answers": item["Answers"],
                    "find_product_calls": [],
                })
                added_from_suites += 1

    log(f"[+] Added {added_from_suites} additional unique problems from official suites.")

    # 7. Write output JSON files
    log("[*] 6. Writing final JSON files...")

    answers_file = "dataset_100pct_answers.json"
    find_products_file = "dataset_100pct_find_products.json"

    with open(answers_file, "w", encoding="utf-8") as f:
        json.dump(dataset_answers, f, indent=4, ensure_ascii=False)

    with open(find_products_file, "w", encoding="utf-8") as f:
        json.dump(dataset_find_products, f, indent=4, ensure_ascii=False)

    total_tasks = (
        len(dataset_answers["Voucher"])
        + len(dataset_answers["Product"])
        + len(dataset_answers["shop"])
    )

    log("\n" + "=" * 70)
    log(" EXTRACTION & DATASET CREATION COMPLETE")
    log("=" * 70)
    log(f"[+] Total 100% Success Ground Truth Tasks: {total_tasks}")
    log(f"    - Voucher: {len(dataset_answers['Voucher'])}")
    log(f"    - Product: {len(dataset_answers['Product'])}")
    log(f"    - shop:    {len(dataset_answers['shop'])}")
    log(f"[+] Output File 1: {answers_file} ({os.path.getsize(answers_file):,} bytes)")
    log(f"[+] Output File 2: {find_products_file} ({os.path.getsize(find_products_file):,} bytes)")
    log("=" * 70)


if __name__ == "__main__":
    main()
