#!/usr/bin/env python3
"""ORO Subnet (SN15) 100% Ground Truth Dataset Daemon (PM2 Ready)

Continuously harvests all 100% passing shopping tasks across all races, miner agent
versions, and benchmark suites on ORO Subnet (SN15).

Outputs:
  1. dataset_100pct_answers.json
  2. dataset_100pct_find_products.json
"""

import gzip
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

API_BASE = "https://api.oroagents.com"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANSWERS_FILE = os.path.join(SCRIPT_DIR, "dataset_100pct_answers.json")
FIND_PRODUCTS_FILE = os.path.join(SCRIPT_DIR, "dataset_100pct_find_products.json")
PROCESSED_PROBLEMS_CACHE = os.path.join(SCRIPT_DIR, "processed_problems_cache.json")
CANDIDATES_CACHE_FILE = os.path.join(SCRIPT_DIR, "problem_candidates_cache.json")
DESCRIPTION_INDEX_CACHE = os.path.join(SCRIPT_DIR, "description_index_cache.json")

# Polling interval between sync cycles (in seconds)
SYNC_INTERVAL_SECONDS = 600

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Content-Type": "application/json",
}

lock = threading.Lock()


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def get_json(url: str, timeout: int = 15, retries: int = 5) -> Any:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 502, 503, 504):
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


def post_json(url: str, data: Dict[str, Any], timeout: int = 15, retries: int = 5) -> Any:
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
            if e.code in (403, 429, 502, 503, 504):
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
        with urllib.request.urlopen(req, timeout=timeout) as log_resp:
            raw = log_resp.read()
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return json.loads(gzip.decompress(raw).decode("utf-8"))
    except Exception:
        return None


SEARCH_TOOL_NAMES = {
    "find_product",
    "search",
    "find_products_in_same_shop",
}


def _call_signature(name: str, params: Any) -> str:
    try:
        return json.dumps({"name": name, "parameters": params}, sort_keys=True, default=str)
    except Exception:
        return f"{name}:{params!r}"


def _extract_proxy_find_product_calls(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for step in steps:
        proxy_calls = (step.get("extra_info") or {}).get("proxy_calls") or []
        for pc in proxy_calls:
            if pc.get("kind") == "attempt":
                continue
            path = str(pc.get("path", ""))
            if "/search/find_product" not in path:
                continue

            params = pc.get("params") or {}
            result = pc.get("response")
            if result is None:
                result = pc.get("result_product_ids") or []

            sig = _call_signature("find_product", params)
            if sig in seen:
                continue
            seen.add(sig)
            calls.append(
                {
                    "name": "find_product",
                    "parameters": params,
                    "result": result,
                }
            )
    return calls


def parse_trajectory(
    steps: List[Dict[str, Any]],
) -> Tuple[str, List[int], List[Dict[str, Any]]]:
    description = ""
    answers: List[int] = []
    find_product_calls: List[Dict[str, Any]] = []
    seen_call_sigs: Set[str] = set()

    # 1. Extract Description
    for step in steps:
        extra = step.get("extra_info", {})
        if extra.get("query"):
            description = str(extra["query"]).strip()
            break

    # 2. Extract tool calls and final answers
    for step in steps:
        msg = step.get("completion", {}).get("message", {})
        tool_calls = msg.get("tool_call", [])
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                name = tc.get("name", "")
                params = tc.get("parameters", {})
                result = tc.get("result", "")

                if name in SEARCH_TOOL_NAMES:
                    sig = _call_signature(name, params)
                    if sig not in seen_call_sigs:
                        seen_call_sigs.add(sig)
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

        # Fallback to response text if not parsed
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

    # 3. Fallback: verified proxy calls when tool_call logs are missing/incomplete
    if not find_product_calls:
        find_product_calls = _extract_proxy_find_product_calls(steps)
    else:
        for call in _extract_proxy_find_product_calls(steps):
            sig = _call_signature(call["name"], call["parameters"])
            if sig not in seen_call_sigs:
                seen_call_sigs.add(sig)
                find_product_calls.append(call)

    # Deduplicate answers preserving order
    dedup_answers: List[int] = []
    for a in answers:
        if a not in dedup_answers:
            dedup_answers.append(a)

    return description, dedup_answers, find_product_calls


def build_desc_index(dataset_find_products: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Tuple[str, int]]:
    index: Dict[str, Tuple[str, int]] = {}
    for cat in ["Voucher", "Product", "shop"]:
        for idx, item in enumerate(dataset_find_products.get(cat, [])):
            index[item["Description"]] = (cat, idx)
    return index


def _extract_description_from_steps(steps: List[Dict[str, Any]]) -> str:
    for step in steps:
        query = (step.get("extra_info") or {}).get("query")
        if query:
            return str(query).strip()
    return ""


def build_description_index(force_refresh: bool = False) -> Dict[str, Tuple[str, str, str, str]]:
    """Map task Description -> (agent_version_id, eval_run_id, problem_id, category)."""
    if not force_refresh and os.path.exists(DESCRIPTION_INDEX_CACHE):
        try:
            with open(DESCRIPTION_INDEX_CACHE, "r", encoding="utf-8") as f:
                raw = json.load(f)
                return {k: tuple(v) for k, v in raw.items()}
        except Exception:
            pass

    if not os.path.exists(CANDIDATES_CACHE_FILE):
        log("[!] Missing problem_candidates_cache.json — cannot build description index.")
        return {}

    with open(CANDIDATES_CACHE_FILE, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    index: Dict[str, Tuple[str, str, str, str]] = {}
    items = list(candidates.items())
    total = len(items)

    def index_one(item: Tuple[str, List[Any]]):
        pid, cands = item
        if not cands:
            return None
        avid, eval_run_id, cat_raw = cands[0]
        steps = fetch_trajectory(avid, eval_run_id, pid, timeout=12)
        if not steps:
            return None
        desc = _extract_description_from_steps(steps)
        if not desc:
            return None
        return desc, (avid, eval_run_id, pid, cat_raw)

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(index_one, item) for item in items]
        done = 0
        for future in as_completed(futures):
            done += 1
            result = future.result()
            if result:
                desc, entry = result
                if desc not in index:
                    index[desc] = entry
            if done % 500 == 0 or done == total:
                log(f"    Indexing descriptions: {done}/{total} ({len(index)} unique)")

    with open(DESCRIPTION_INDEX_CACHE, "w", encoding="utf-8") as f:
        json.dump({k: list(v) for k, v in index.items()}, f)

    return index


def upsert_harvested_task(
    dataset_answers: Dict[str, List[Dict[str, Any]]],
    dataset_find_products: Dict[str, List[Dict[str, Any]]],
    seen_descriptions: Set[str],
    desc_index: Dict[str, Tuple[str, int]],
    cat: str,
    desc: str,
    answers: List[int],
    find_product_calls: List[Dict[str, Any]],
) -> bool:
    """Insert a new task or upgrade an existing one with missing find_product_calls."""
    if desc in desc_index:
        existing_cat, existing_idx = desc_index[desc]
        existing_item = dataset_find_products[existing_cat][existing_idx]
        if not existing_item.get("find_product_calls") and find_product_calls:
            existing_item["find_product_calls"] = find_product_calls
            if answers:
                existing_item["Answers"] = answers
                dataset_answers[existing_cat][existing_idx]["Answers"] = answers
        return False

    if desc in seen_descriptions:
        # Answers-only entry (e.g. suite ground truth) — add matching find_products row.
        dataset_find_products[cat].append({
            "Description": desc,
            "Answers": answers,
            "find_product_calls": find_product_calls,
        })
        desc_index[desc] = (cat, len(dataset_find_products[cat]) - 1)
        return False

    seen_descriptions.add(desc)
    dataset_answers[cat].append({
        "Description": desc,
        "Answers": answers,
    })
    dataset_find_products[cat].append({
        "Description": desc,
        "Answers": answers,
        "find_product_calls": find_product_calls,
    })
    desc_index[desc] = (cat, len(dataset_find_products[cat]) - 1)
    return True


def load_existing_data() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Set[str], Set[str]]:
    dataset_answers = {"Voucher": [], "Product": [], "shop": []}
    dataset_find_products = {"Voucher": [], "Product": [], "shop": []}
    seen_descriptions: Set[str] = set()
    processed_pids: Set[str] = set()

    if os.path.exists(ANSWERS_FILE):
        try:
            with open(ANSWERS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for cat in ["Voucher", "Product", "shop"]:
                    dataset_answers[cat] = data.get(cat, [])
                    for item in dataset_answers[cat]:
                        seen_descriptions.add(item["Description"])
        except Exception as e:
            log(f"[!] Warning reading answers file: {e}")

    if os.path.exists(FIND_PRODUCTS_FILE):
        try:
            with open(FIND_PRODUCTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for cat in ["Voucher", "Product", "shop"]:
                    dataset_find_products[cat] = data.get(cat, [])
        except Exception as e:
            log(f"[!] Warning reading find_products file: {e}")

    if os.path.exists(PROCESSED_PROBLEMS_CACHE):
        try:
            with open(PROCESSED_PROBLEMS_CACHE, "r", encoding="utf-8") as f:
                processed_pids = set(json.load(f))
        except Exception:
            pass

    return dataset_answers, dataset_find_products, seen_descriptions, processed_pids


def atomic_save_datasets(answers_data: Dict[str, List[Any]], find_products_data: Dict[str, List[Any]], processed_pids: Set[str]):
    with lock:
        answers_copy = {k: list(v) for k, v in answers_data.items()}
        find_copy = {k: list(v) for k, v in find_products_data.items()}
        pids_list = list(processed_pids)

    tmp_answers = f"{ANSWERS_FILE}.tmp"
    with open(tmp_answers, "w", encoding="utf-8") as f:
        json.dump(answers_copy, f, indent=4, ensure_ascii=False)
    os.replace(tmp_answers, ANSWERS_FILE)

    tmp_find = f"{FIND_PRODUCTS_FILE}.tmp"
    with open(tmp_find, "w", encoding="utf-8") as f:
        json.dump(find_copy, f, indent=4, ensure_ascii=False)
    os.replace(tmp_find, FIND_PRODUCTS_FILE)

    tmp_pids = f"{PROCESSED_PROBLEMS_CACHE}.tmp"
    with open(tmp_pids, "w", encoding="utf-8") as f:
        json.dump(pids_list, f)
    os.replace(tmp_pids, PROCESSED_PROBLEMS_CACHE)


def load_suite_ground_truth(dataset_answers: Dict[str, List[Any]], dataset_find_products: Dict[str, List[Any]], seen: Set[str]):
    suite_path = os.path.join(SCRIPT_DIR, "data", "suites", "problem_suite_v3.json")
    if os.path.exists(suite_path):
        try:
            with open(suite_path, "r", encoding="utf-8") as f:
                sdata = json.load(f)
                for p in sdata:
                    query = p.get("query", "").strip()
                    cat_raw = p.get("category", "Product")
                    if "voucher" in cat_raw.lower():
                        cat = "Voucher"
                    elif "shop" in cat_raw.lower():
                        cat = "shop"
                    else:
                        cat = "Product"

                    reward = p.get("reward", {})
                    answers = []
                    if isinstance(reward, dict):
                        if "product_id" in reward:
                            try:
                                answers.append(int(reward["product_id"]))
                            except:
                                pass
                        if "product_ids" in reward:
                            for x in reward["product_ids"]:
                                try:
                                    answers.append(int(x))
                                except:
                                    pass
                    elif isinstance(reward, list):
                        for item in reward:
                            if isinstance(item, dict) and "product_id" in item:
                                try:
                                    answers.append(int(item["product_id"]))
                                except:
                                    pass

                    if query and answers and query not in seen:
                        seen.add(query)
                        dataset_answers[cat].append({
                            "Description": query,
                            "Answers": answers,
                        })
                        # Suite entries only provide ground-truth answers.
                        # find_product_calls are filled later from harvested trajectories.
        except Exception:
            pass


def fetch_all_agent_versions() -> Set[str]:
    agent_versions: Set[str] = set()

    # 1. Historical races
    offset = 0
    while True:
        res = get_json(f"{API_BASE}/v1/public/races/history?limit=100&offset={offset}")
        if not res or not isinstance(res, dict):
            break
        races = res.get("races", [])
        if not races:
            break
        for r in races:
            wid = r.get("winner_agent_version_id")
            if wid:
                agent_versions.add(wid)
        offset += len(races)
        if offset >= res.get("total", 0):
            break
        time.sleep(0.1)

    # 2. Leaderboard
    lb = get_json(f"{API_BASE}/v1/public/leaderboard?limit=100")
    if lb and isinstance(lb, dict):
        for entry in lb.get("entries", []):
            avid = entry.get("agent_version_id")
            if avid:
                agent_versions.add(avid)

    # 3. Top history
    top_hist = get_json(f"{API_BASE}/v1/public/top/history")
    if top_hist and isinstance(top_hist, dict):
        for entry in top_hist.get("entries", []):
            avid = entry.get("agent_version_id")
            if avid:
                agent_versions.add(avid)

    return agent_versions


def run_harvest_cycle(
    dataset_answers: Dict[str, List[Dict[str, Any]]],
    dataset_find_products: Dict[str, List[Dict[str, Any]]],
    seen_descriptions: Set[str],
    processed_pids: Set[str],
):
    log("[*] Starting harvest cycle across ORO Subnet...")

    # Ensure suite baseline is loaded
    load_suite_ground_truth(dataset_answers, dataset_find_products, seen_descriptions)

    # Discover agent versions
    agent_versions = fetch_all_agent_versions()
    log(f"[+] Total active/historical agent versions discovered: {len(agent_versions)}")

    # Scan for 100% passing problem evaluations
    problem_candidates: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    agent_list = sorted(agent_versions)

    def scan_agent(avid: str):
        pdata = get_json(f"{API_BASE}/v1/public/agent-versions/{avid}/problems", timeout=12)
        results = []
        if pdata and isinstance(pdata, dict):
            for p in pdata.get("problems", []):
                pid = p.get("problem_id")
                cat = p.get("category", "Product")
                for vr in p.get("validator_results", []):
                    if vr.get("score") == 1.0 or vr.get("status") == "SUCCESS":
                        eval_run_id = vr.get("eval_run_id")
                        if eval_run_id and pid and pid not in processed_pids:
                            results.append((pid, avid, eval_run_id, cat))
        return results

    with ThreadPoolExecutor(max_workers=5) as executor:
        future_map = {executor.submit(scan_agent, avid): avid for avid in agent_list}
        for future in as_completed(future_map):
            for pid, avid, eval_run_id, cat in future.result():
                problem_candidates[pid].append((avid, eval_run_id, cat))

    new_pids_count = len(problem_candidates)
    log(f"[+] Found {new_pids_count} unharvested 100% passing problem instances.")

    if new_pids_count == 0:
        total_current = sum(len(dataset_answers[c]) for c in ["Voucher", "Product", "shop"])
        log(f"[+] Dataset is already 100% up to date ({total_current} tasks).")
        atomic_save_datasets(dataset_answers, dataset_find_products, processed_pids)
        return

    problem_items = list(problem_candidates.items())

    def process_problem(item: Tuple[str, List[Any]]):
        pid, candidates = item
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

                return {
                    "problem_id": pid,
                    "category": cat,
                    "Description": desc,
                    "Answers": answers,
                    "find_product_calls": find_products,
                }
        return {"problem_id": pid, "failed": True}

    completed_problems = 0
    new_tasks_added = 0
    upgraded_tasks = 0
    desc_index = build_desc_index(dataset_find_products)

    with ThreadPoolExecutor(max_workers=10) as executor:
        future_map = {executor.submit(process_problem, item): item for item in problem_items}
        for future in as_completed(future_map):
            completed_problems += 1
            res = future.result()
            if res and not res.get("failed"):
                pid = res["problem_id"]
                desc = res["Description"]
                cat = res["category"]
                with lock:
                    processed_pids.add(pid)
                    is_new = upsert_harvested_task(
                        dataset_answers,
                        dataset_find_products,
                        seen_descriptions,
                        desc_index,
                        cat,
                        desc,
                        res["Answers"],
                        res["find_product_calls"],
                    )
                    if is_new:
                        new_tasks_added += 1
                    elif res["find_product_calls"]:
                        upgraded_tasks += 1

            if completed_problems % 50 == 0 or completed_problems == len(problem_items):
                atomic_save_datasets(dataset_answers, dataset_find_products, processed_pids)
                total_current = sum(len(dataset_answers[c]) for c in ["Voucher", "Product", "shop"])
                log(
                    f"    Progress: {completed_problems}/{len(problem_items)} problems processed. "
                    f"Total tasks: {total_current} (+{new_tasks_added} new, {upgraded_tasks} upgraded)"
                )

    atomic_save_datasets(dataset_answers, dataset_find_products, processed_pids)
    total_final = sum(len(dataset_answers[c]) for c in ["Voucher", "Product", "shop"])
    log(f"[+] Cycle complete! Total Unique Tasks: {total_final} (Voucher: {len(dataset_answers['Voucher'])}, Product: {len(dataset_answers['Product'])}, shop: {len(dataset_answers['shop'])})")


def main():
    log("=" * 70)
    log(" ORO SUBNET (SN15) GROUND TRUTH HARVESTER DAEMON STARTED")
    log("=" * 70)

    dataset_answers, dataset_find_products, seen_descriptions, processed_pids = load_existing_data()
    log(f"[*] Loaded existing dataset: {len(seen_descriptions)} unique tasks across categories.")
    log(f"[*] Loaded {len(processed_pids)} already processed problem evaluation IDs.")

    while True:
        try:
            run_harvest_cycle(dataset_answers, dataset_find_products, seen_descriptions, processed_pids)
        except Exception as e:
            log(f"[!] Error during harvest cycle: {e}")

        log(f"[*] Sleeping for {SYNC_INTERVAL_SECONDS}s until next sync cycle...")
        time.sleep(SYNC_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
