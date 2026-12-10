#!/usr/bin/env python3
"""
AI Infra HC Radar - Official Career Feed Collector & HC Authenticity Scorer.
Zero external dependencies (Python 3.10+ stdlib only) for reliable GitHub Actions execution.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "scripts" / "hc-radar" / "companies.json"
HISTORY_PATH = ROOT / "scripts" / "hc-radar" / "history.json"
OUT_JOBS_PATH = ROOT / "hc-radar" / "data" / "jobs.json"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

# Keywords indicating a role is genuinely in AI Infra / Systems / Quant Infra
RELEVANT_TITLE_RE = re.compile(
    r"(ai\s*infra|infra|基础设施|基础架构|推理|训练|强化学习|\brl\b|存储|checkpoint|dataloader|"
    r"kv\s*cache|引擎|框架|集群|超算|分布式|高性能|算子|cuda|gpu|内核|编译|性能工程|机器学习平台|"
    r"策略系统|交易系统|harness|agent.*框架|agent.*系统|ml\s*platform|ml\s*infra|machine\s*learning.*infra)",
    re.IGNORECASE,
)

EXCLUDE_TITLE_RE = re.compile(
    r"(实习|intern|校招|应届|2027届|2028届|销售|市场|运营|商务|产品经理|项目经理|设计师|hr|人力|财务|法务|行政|客服|内容审核|标注)",
    re.IGNORECASE,
)

# Concrete, high-signal modern AI Infra terms that indicate a real, active engineering bottleneck
CONCRETE_TECH_TERMS = [
    "sglang", "vllm", "verl", "slime", "areal", "openrlhf", "mooncake", "megatron",
    "kv cache", "kvcache", "rollout", "checkpoint", "p/d", "pd分离", "prefill", "decode",
    "nccl", "rdma", "roce", "nvlink", "flashattention", "flashinfer", "triton", "cuda",
    "deepep", "moe", "fp8", "nsys", "profiler", "ray", "sandbox", "沙箱",
    "权重同步", "异步训练", "多轮", "长序列", "超节点", "异构", "向量检索",
]

# Personal profile skill weights (tailored for AI Infra / RL Rollout / Storage / Retrieval)
PROFILE_SKILL_WEIGHTS: list[tuple[str, list[str], int]] = [
    ("RL Rollout / 训推协同", ["rollout", "verl", "slime", "areal", "强化学习", "rl infra", "权重同步", "异步训练"], 22),
    ("推理引擎 / KV Cache", ["sglang", "vllm", "kv cache", "kvcache", "mooncake", "prefill", "decode", "推理加速", "推理引擎", "推理研发", "推理框架"], 22),
    ("Checkpoint / 分布式训练", ["checkpoint", "megatron", "dataloader", "分布式训练", "deepspeed", "fsdp", "多维并行", "moe"], 16),
    ("存储 / 检索 / Agent Runtime", ["存储", "检索", "向量", "rag", "memory", "沙箱", "sandbox", "agent", "harness", "上下文"], 14),
    ("系统底层 / GPU / C++", ["c++", "cuda", "triton", "nccl", "rdma", "linux", "kubernetes", "k8s", "集群", "调度", "性能"], 14),
]

TARGET_CITIES = ["上海", "杭州", "北京", "深圳"]


def http_request(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 12,
) -> str:
    headers = {"User-Agent": UA, "Accept": "application/json, text/html, */*"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def normalize_city(raw: str) -> str:
    if not raw:
        return "未标注"
    s = raw.replace("中国", "").replace("市", "").strip()
    found = [c for c in ["上海", "杭州", "北京", "深圳", "广州", "苏州", "成都", "南京", "新加坡", "香港"] if c in s]
    if found:
        return "/".join(dict.fromkeys(found))
    s = re.sub(r"[\s,;，；|]+", "/", s).strip("/")
    return s[:24] if s else "未标注"


def parse_date(val: Any) -> str | None:
    if not val:
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        if ts > 1e12:
            ts /= 1000.0
        if ts > 1e9:
            return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        return None
    s = str(val).strip()
    m = re.search(r"(202[0-9])[-年/.](\d{1,2})[-月/.](\d{1,2})", s)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return None


def is_relevant_job(title: str, desc: str, category: str) -> bool:
    if EXCLUDE_TITLE_RE.search(title):
        return False
    if category == "上海头部量化":
        return bool(re.search(r"(性能|平台|集群|系统|数据|网络|开发|infra|c\+\+|sre)", title, re.IGNORECASE))
    if RELEVANT_TITLE_RE.search(title):
        return True
    # Secondary check: engineering title with strong AI Infra keywords in JD
    if re.search(r"(工程师|专家|架构师|研发|engineer)", title, re.IGNORECASE):
        low = desc.lower()
        hits = sum(1 for kw in ["sglang", "vllm", "verl", "megatron", "kv cache", "rollout", "checkpoint", "nccl", "triton", "cuda"] if kw in low)
        if hits >= 2:
            return True
    return False


def classify_direction(title: str, desc: str, category: str) -> str:
    text = f"{title} {desc}".lower()
    if category == "上海头部量化":
        return "量化Infra"
    if category == "头部具身":
        return "具身Infra"
    if re.search(r"(\brl\b|rl\s*infra|强化学习|rollout|verl|slime|areal|openrlhf|harness)", text):
        return "RL Infra"
    if any(k in text for k in ["checkpoint", "dataloader", "分布式存储", "ai存储", "对象存储", "文件存储", "分布式缓存"]):
        return "存储与Checkpoint"
    if any(k in text for k in ["推理", "sglang", "vllm", "kv cache", "kvcache", "mooncake", "tensorrt", "量化压缩"]):
        return "推理与KV"
    return "通用AI Infra"


def fetch_tencent(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    ts = int(time.time() * 1000)
    for kw in company.get("queries", ["AI Infra"]):
        q = urllib.parse.quote(kw)
        url = (
            f"https://careers.tencent.com/tencentcareer/api/post/Query"
            f"?timestamp={ts}&countryId=&cityId=&bgIds=&productId=&categoryId=&parentCategoryId="
            f"&attrId=&keyword={q}&pageIndex=1&pageSize=25&language=zh-cn&area=cn"
        )
        try:
            data = json.loads(http_request(url))
            posts = (data.get("Data") or {}).get("Posts") or []
            for p in posts:
                post_id = str(p.get("PostId") or p.get("RecruitPostId") or "")
                title = (p.get("RecruitPostName") or "").strip()
                desc = (p.get("Responsibility") or "").strip()
                if not post_id or not is_relevant_job(title, desc, company["category"]):
                    continue
                city_raw = f"{p.get('LocationName', '')} {title}"
                jobs[post_id] = {
                    "job_id": post_id,
                    "title": title,
                    "department": p.get("BGName") or p.get("CategoryName") or "腾讯",
                    "city": normalize_city(city_raw),
                    "updated_at": parse_date(p.get("LastUpdateTime")),
                    "url": p.get("PostURL") or f"https://careers.tencent.com/jobdesc.html?postId={post_id}",
                    "summary": desc[:420],
                }
        except Exception as exc:
            print(f"  [warn] tencent kw={kw}: {exc}")
        time.sleep(0.25)
    return list(jobs.values())


def fetch_feishu(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    host = company["host"]
    portal_url = company.get("portal_url", f"https://{host}/index/position")
    url = f"https://{host}/api/v1/search/job/posts"
    for kw in company.get("queries", ["AI Infra"]):
        payload = {
            "keyword": kw,
            "limit": 20,
            "offset": 0,
            "job_category_id_list": [],
            "location_code_list": [],
            "portal_type": 2,
            "portal_entrance": 1,
        }
        try:
            data = json.loads(http_request(url, method="POST", payload=payload, extra_headers={"Referer": f"https://{host}/"}))
            posts = (data.get("data") or {}).get("job_post_list") or []
            for p in posts:
                post_id = str(p.get("id") or "")
                title = (p.get("title") or "").strip()
                desc = f"{p.get('description') or ''}\n{p.get('requirement') or ''}".strip()
                if not post_id or not is_relevant_job(title, desc, company["category"]):
                    continue
                city_info = p.get("city_info") or {}
                city_list = [c.get("name", "") for c in (p.get("city_list") or []) if isinstance(c, dict)]
                city_raw = "/".join(city_list) if city_list else (city_info.get("name") or "")
                dept = (p.get("job_subject") or {}).get("name") or (p.get("job_category") or {}).get("name") or company["name"]
                jobs[post_id] = {
                    "job_id": post_id,
                    "title": title,
                    "department": dept,
                    "city": normalize_city(f"{city_raw} {title}"),
                    "updated_at": parse_date(p.get("publish_time") or p.get("update_time")),
                    "url": f"{portal_url}/{post_id}/detail",
                    "summary": desc[:420],
                }
        except Exception as exc:
            print(f"  [warn] feishu {host} kw={kw}: {exc}")
        time.sleep(0.25)
    return list(jobs.values())


def fetch_xiaohongshu(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    url = "https://job.xiaohongshu.com/websiterecruit/position/pageQueryPosition"
    for kw in company.get("queries", ["AI Infra"]):
        payload = {"positionName": kw, "pageNum": 1, "pageSize": 20, "recruitType": "social"}
        try:
            data = json.loads(http_request(url, method="POST", payload=payload))
            posts = (data.get("data") or {}).get("list") or []
            for p in posts:
                post_id = str(p.get("positionId") or "")
                title = (p.get("positionName") or "").strip()
                desc = f"{p.get('duty') or ''}\n{p.get('qualification') or ''}".strip()
                if not post_id or not is_relevant_job(title, desc, company["category"]):
                    continue
                jobs[post_id] = {
                    "job_id": post_id,
                    "title": title,
                    "department": p.get("jobType") or "小红书技术",
                    "city": normalize_city(str(p.get("workplace") or "")),
                    "updated_at": parse_date(p.get("publishTime") or p.get("updateTime")),
                    "url": f"https://job.xiaohongshu.com/social/position/{post_id}",
                    "summary": desc[:420],
                }
        except Exception as exc:
            print(f"  [warn] xiaohongshu kw={kw}: {exc}")
        time.sleep(0.25)
    return list(jobs.values())


def fetch_netease(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    url = "https://hr.163.com/api/hr163/position/queryPage"
    for kw in company.get("queries", ["AI Infra"]):
        payload = {"currentPage": 1, "pageSize": 15, "keyword": kw}
        try:
            data = json.loads(http_request(url, method="POST", payload=payload))
            posts = (data.get("data") or {}).get("list") or []
            for p in posts:
                post_id = str(p.get("id") or "")
                title = (p.get("name") or "").strip()
                desc = f"{p.get('description') or ''}\n{p.get('requirement') or ''}".strip()
                if not post_id or not is_relevant_job(title, desc, company["category"]):
                    continue
                city_list = p.get("workPlaceNameList") or []
                city_raw = "/".join(city_list) if isinstance(city_list, list) else str(city_list)
                jobs[post_id] = {
                    "job_id": post_id,
                    "title": title,
                    "department": p.get("firstDepName") or p.get("productName") or "网易",
                    "city": normalize_city(city_raw),
                    "updated_at": parse_date(p.get("updateTime")),
                    "url": f"https://hr.163.com/job-detail.html?id={post_id}",
                    "summary": desc[:420],
                }
        except Exception as exc:
            print(f"  [warn] netease kw={kw}: {exc}")
        time.sleep(0.25)
    return list(jobs.values())


def fetch_wizardquant(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    try:
        html = http_request(company["career_url"])
        m = re.search(r"<script id=\"__NEXT_DATA__\" type=\"application/json\">(.*?)</script>", html, re.S)
        if not m:
            return jobs
        data = json.loads(m.group(1))
        # Recursively find list of job dicts containing title/name
        found: list[dict[str, Any]] = []

        def walk(obj: Any) -> None:
            if isinstance(obj, dict):
                if ("title" in obj or "jobName" in obj or "name" in obj) and (
                    "department" in obj or "category" in obj or "description" in obj or "location" in obj or "requirements" in obj
                ):
                    found.append(obj)
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

        walk(data)
        seen: set[str] = set()
        for item in found:
            title = str(item.get("title") or item.get("jobName") or item.get("name") or "").strip()
            if not title or len(title) > 60 or title in seen:
                continue
            desc = str(item.get("description") or item.get("responsibilities") or item.get("requirements") or "").strip()
            if not is_relevant_job(title, desc, company["category"]):
                continue
            seen.add(title)
            jid = str(item.get("id") or hashlib.md5(title.encode()).hexdigest()[:10])
            loc = str(item.get("location") or item.get("city") or "上海")
            jobs.append({
                "job_id": jid,
                "title": title,
                "department": str(item.get("department") or item.get("category") or "信息技术部"),
                "city": normalize_city(loc),
                "updated_at": parse_date(item.get("updatedAt") or item.get("createdAt")),
                "url": company["career_url"],
                "summary": desc[:420] if desc else "宽德投资上海信息技术部/AI集群热招岗位，详见官网。",
            })
        # Fallback: parse visible IT roles if Next.js schema is localized/nested differently
        if not jobs:
            for role in ["机器学习性能工程师", "机器学习平台工程师", "超算集群SRE工程师", "数据工程师", "策略系统工程师", "交易系统工程师"]:
                if role in html:
                    jobs.append({
                        "job_id": hashlib.md5(role.encode()).hexdigest()[:10],
                        "title": role,
                        "department": "信息技术部·无境计划",
                        "city": "上海",
                        "updated_at": None,
                        "url": company["career_url"],
                        "summary": "从低延迟基建到AI集群定制、自主编译优化、高效AI训练与极速推断（官网实时抓取）。",
                    })
    except Exception as exc:
        print(f"  [warn] wizardquant: {exc}")
    return jobs


def fetch_apple_ssr(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    try:
        html = http_request(company["career_url"])
        # Apple embeds structured search results in hydration script JSON
        for m in re.finditer(
            r'"positionId"\s*:\s*"(\d+)".*?"postingTitle"\s*:\s*"([^"]+)".*?"postDateInGMT"\s*:\s*"([^"]+)"',
            html,
            re.S,
        ):
            pid, title, post_date = m.group(1), m.group(2), m.group(3)
            if EXCLUDE_TITLE_RE.search(title):
                continue
            if not re.search(r"(machine learning|ml|ai|infra|platform|system|data|software)", title, re.IGNORECASE):
                continue
            # Look nearby for city
            ctx = html[max(0, m.start() - 100) : min(len(html), m.end() + 400)]
            city = "北京" if "北京" in ctx or "Beijing" in ctx else ("上海" if "上海" in ctx or "Shanghai" in ctx else "中国内地")
            jobs.append({
                "job_id": pid,
                "title": title,
                "department": "AIML Infrastructure",
                "city": city,
                "updated_at": parse_date(post_date),
                "url": f"https://jobs.apple.com/zh-cn/details/{pid}",
                "summary": f"Apple 中国内地 AIML 基础架构官网在招职位（发布日期 {parse_date(post_date) or '未知'}）。",
            })
    except Exception as exc:
        print(f"  [warn] apple_ssr: {exc}")
    # Deduplicate by job_id
    uniq = {j["job_id"]: j for j in jobs}
    return list(uniq.values())


def fetch_greenhouse(company: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    board = company["board"]
    allowed_locs = [x.lower() for x in company.get("locations", ["shanghai", "china"])]
    url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs"
    try:
        data = json.loads(http_request(url))
        for item in data.get("jobs") or []:
            title = (item.get("title") or "").strip()
            loc_name = ((item.get("location") or {}).get("name") or "").strip()
            loc_low = loc_name.lower()
            if not any(loc in loc_low for loc in allowed_locs):
                continue
            if EXCLUDE_TITLE_RE.search(title):
                continue
            if not re.search(
                r"(engineer|developer|infra|system|c\+\+|gpu|ml|ai|compute|platform|network|storage|hpc|quant.*dev|software)",
                title,
                re.IGNORECASE,
            ):
                continue
            city_norm = "上海" if "shanghai" in loc_low else ("香港" if "hong kong" in loc_low else ("新加坡" if "singapore" in loc_low else normalize_city(loc_name)))
            jobs.append({
                "job_id": str(item.get("id") or ""),
                "title": title,
                "department": "Core Engineering / Quant Infra",
                "city": city_norm,
                "updated_at": parse_date(item.get("updated_at")),
                "url": item.get("absolute_url") or company["career_url"],
                "summary": f"{company['name']} 官方 Greenhouse 在招岗位（地点：{loc_name}，更新于 {parse_date(item.get('updated_at')) or '未知'}）。",
            })
    except Exception as exc:
        print(f"  [warn] greenhouse {board}: {exc}")
    return jobs


ADAPTERS = {
    "tencent": fetch_tencent,
    "feishu": fetch_feishu,
    "xiaohongshu": fetch_xiaohongshu,
    "netease": fetch_netease,
    "wizardquant": fetch_wizardquant,
    "apple_ssr": fetch_apple_ssr,
    "greenhouse": fetch_greenhouse,
}


def score_job(job: dict[str, Any], hist_entry: dict[str, Any], today: dt.date, has_multi_day_history: bool) -> dict[str, Any]:
    title = job["title"]
    summary = job.get("summary", "")
    text_low = f"{title} {summary}".lower()
    city = job["city"]

    # 1. HC Authenticity Score (0-100)
    hc_score = 45
    hc_signals: list[str] = []

    updated_at = job.get("updated_at")
    days_since_update: int | None = None
    if updated_at:
        try:
            u_date = dt.date.fromisoformat(updated_at)
            days_since_update = (today - u_date).days
        except ValueError:
            pass

    if days_since_update is not None:
        if days_since_update <= 7:
            hc_score += 25
            hc_signals.append(f"近7天更新({updated_at})")
        elif days_since_update <= 14:
            hc_score += 18
            hc_signals.append(f"近14天更新({updated_at})")
        elif days_since_update <= 30:
            hc_score += 10
            hc_signals.append(f"近30天更新")
        elif days_since_update > 90:
            hc_score -= 22
            hc_signals.append(f"挂岗>{days_since_update}天(疑似存量)")
        elif days_since_update > 60:
            hc_score -= 12
            hc_signals.append(f"挂岗{days_since_update}天")

    days_alive = hist_entry.get("days_alive", 1)
    if has_multi_day_history:
        if days_alive <= 3:
            hc_score += 15
            hc_signals.append("新开HC")
        elif days_alive >= 60 and not hist_entry.get("content_changed"):
            hc_score -= 15
            hc_signals.append("长期未改文")

    concrete_hits = [t for t in CONCRETE_TECH_TERMS if t in text_low]
    if len(concrete_hits) >= 4:
        hc_score += 22
        hc_signals.append(f"痛点明确({len(concrete_hits)}个前沿词)")
    elif len(concrete_hits) >= 2:
        hc_score += 14
        hc_signals.append(f"方向具体({len(concrete_hits)}个前沿词)")
    elif len(concrete_hits) == 0 and len(summary) > 60:
        hc_score -= 8
        hc_signals.append("JD偏宽泛")

    if ("上海" in city or "杭州" in city) and ("北京" in city or "深圳" in city):
        hc_score += 8
        hc_signals.append("跨城放开沪杭")

    hc_score = max(10, min(98, hc_score))
    if hc_score >= 75:
        hc_level = "high"
    elif hc_score >= 55:
        hc_level = "medium"
    else:
        hc_level = "low"

    # 2. Personal Match Score (0-100)
    match_score = 18
    matched_skills: list[str] = []
    for label, kws, weight in PROFILE_SKILL_WEIGHTS:
        if any(k in text_low for k in kws):
            match_score += weight
            matched_skills.append(label)

    if "上海" in city or "杭州" in city:
        match_score += 12
    elif "北京" in city:
        match_score += 8

    match_score = max(15, min(99, match_score))

    job["hc_score"] = hc_score
    job["hc_level"] = hc_level
    job["hc_signals"] = hc_signals[:4]
    job["match_score"] = match_score
    job["matched_skills"] = matched_skills[:4]
    job["days_alive"] = days_alive
    job["first_seen_at"] = hist_entry["first_seen_at"]
    job["direction"] = classify_direction(title, summary, job["category"])
    return job


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    today = dt.date.today()
    today_str = today.isoformat()
    now_iso = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M CST")

    if HISTORY_PATH.exists():
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    else:
        history = {"first_run_date": today_str, "runs": 0, "jobs": {}}

    history["runs"] = history.get("runs", 0) + 1
    has_multi_day_history = history.get("first_run_date", today_str) != today_str
    hist_jobs: dict[str, dict[str, Any]] = history.get("jobs", {})

    active_keys: set[str] = set()
    collected: list[dict[str, Any]] = []
    manual_links: list[dict[str, Any]] = []
    adapter_stats: list[dict[str, Any]] = []

    for comp in cfg["companies"]:
        adapter_name = comp["adapter"]
        if adapter_name == "manual_link":
            manual_links.append({
                "id": comp["id"],
                "name": comp["name"],
                "tier": comp["tier"],
                "category": comp["category"],
                "career_url": comp["career_url"],
                "note": comp.get("note", ""),
            })
            continue

        fn = ADAPTERS.get(adapter_name)
        if not fn:
            continue
        print(f"Fetching {comp['name']} ({adapter_name})...")
        raw_jobs = fn(comp)
        print(f"  -> {len(raw_jobs)} relevant jobs")
        adapter_stats.append({
            "id": comp["id"],
            "name": comp["name"],
            "tier": comp["tier"],
            "category": comp["category"],
            "count": len(raw_jobs),
            "career_url": comp["career_url"],
        })

        for j in raw_jobs:
            key = f"{comp['id']}::{j['job_id']}"
            active_keys.add(key)
            jd_hash = hashlib.md5(f"{j['title']}|{j.get('summary','')[:200]}".encode()).hexdigest()[:12]

            if key not in hist_jobs:
                hist_jobs[key] = {
                    "first_seen_at": today_str,
                    "last_seen_at": today_str,
                    "jd_hash": jd_hash,
                    "content_changed": False,
                    "status": "active",
                }
            else:
                entry = hist_jobs[key]
                entry["last_seen_at"] = today_str
                entry["status"] = "active"
                if entry.get("jd_hash") != jd_hash:
                    entry["jd_hash"] = jd_hash
                    entry["content_changed"] = True

            first_dt = dt.date.fromisoformat(hist_jobs[key]["first_seen_at"])
            hist_jobs[key]["days_alive"] = max(1, (today - first_dt).days + 1)

            enriched = {
                "key": key,
                "company_id": comp["id"],
                "company": comp["name"],
                "tier": comp["tier"],
                "category": comp["category"],
                **j,
            }
            collected.append(score_job(enriched, hist_jobs[key], today, has_multi_day_history))

    # Mark disappeared jobs as closed (useful for measuring department hiring velocity)
    recently_closed = 0
    for key, entry in hist_jobs.items():
        if key not in active_keys and entry.get("status") == "active":
            entry["status"] = "closed"
            entry["closed_at"] = today_str
        if entry.get("status") == "closed":
            recently_closed += 1

    # Sort by: target tier first, then combined (hc_score * 0.55 + match_score * 0.45)
    collected.sort(
        key=lambda x: (
            1 if x["tier"] == "target" else 0,
            x["hc_score"] * 0.55 + x["match_score"] * 0.45,
        ),
        reverse=True,
    )

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)

    history["jobs"] = hist_jobs
    history["last_run_at"] = now_iso
    HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "generated_at": now_iso,
        "date": today_str,
        "stats": {
            "total": len(collected),
            "high_hc": sum(1 for j in collected if j["hc_level"] == "high"),
            "high_match": sum(1 for j in collected if j["match_score"] >= 70),
            "sh_hz_count": sum(1 for j in collected if ("上海" in j["city"] or "杭州" in j["city"])),
            "target_count": sum(1 for j in collected if j["tier"] == "target"),
            "practice_count": sum(1 for j in collected if j["tier"] == "practice"),
            "closed_tracked": recently_closed,
        },
        "adapters": adapter_stats,
        "manual_links": manual_links,
        "jobs": collected,
    }
    OUT_JOBS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(collected)} jobs to {OUT_JOBS_PATH}")


if __name__ == "__main__":
    main()
