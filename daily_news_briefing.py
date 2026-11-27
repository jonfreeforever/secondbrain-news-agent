#!/usr/bin/env python3
import asyncio
import datetime as dt
import html
import io
import json
import os
import re
import smtplib
import ssl
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.message import EmailMessage
from zoneinfo import ZoneInfo

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GDRIVE_SA_JSON = os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON", "").strip()
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
X_AUTH_TOKEN = os.environ.get("X_AUTH_TOKEN", "").strip()
X_CT0 = os.environ.get("X_CT0", "").strip()
X_LIST_ID = os.environ.get("X_LIST_ID", "").strip()

EMAIL_TO = "jongordon3000@gmail.com"
GEMINI_MODEL = "gemini-3.8-flash"
LOCAL_TZ = ZoneInfo("America/New_York")

X_HANDLES = [
    "karpathy",
    "AnthropicAI",
    "OpenAI",
    "GoogleDeepMind",
    "huggingface",
    "AravSrinivas",
    "DrJimFan",
    "ylecun",
]

X_SEARCH_QUERIES = [
    '("open weights" OR "benchmark" OR "LLM" OR "reasoning model") min_faves:200 -filter:replies',
    '("EEG" OR "BCI" OR "computer vision" OR "PyTorch") min_faves:100 -filter:replies',
]

WEB_FEEDS = [
    ("TechCrunch AI", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("The Verge AI", "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
    ("Hacker News", "https://hnrss.org/frontpage?count=8"),
    ("Hugging Face Blog", "https://huggingface.co/blog/feed.xml"),
    ("LocalLLaMA", "https://www.reddit.com/r/LocalLLaMA/top/.rss?t=day&limit=5"),
    ("arXiv AI & ML", "http://export.arxiv.org/rss/cs.AI"),
    ("arXiv Computer Vision", "http://export.arxiv.org/rss/cs.CV"),
    ("arXiv Neuro & Biosignals", "http://export.arxiv.org/rss/q-bio.NC"),
]


class DriveVault:
    def __init__(self, sa_json_str):
        if not sa_json_str:
            raise RuntimeError("GDRIVE_SERVICE_ACCOUNT_JSON secret is empty.")
        info = json.loads(sa_json_str)
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/drive"]
        )
        self.svc = build("drive", "v3", credentials=creds, cache_discovery=False)
        self.root_id = self._find_shared_root("SecondBrain")
        if not self.root_id:
            raise RuntimeError(
                "Could not find 'SecondBrain' folder. Confirm you shared 'SecondBrain' as Editor with: "
                + info.get("client_email", "your service account")
            )

    def _find_shared_root(self, name):
        safe_name = name.replace("'", "\\'")
        for scope in ("sharedWithMe = true", "'root' in parents"):
            q = f"name = '{safe_name}' and {scope} and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
            res = self.svc.files().list(
                q=q,
                fields="files(id, name)",
                pageSize=5,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            ).execute()
            files = res.get("files", [])
            if files:
                return files[0]["id"]
        return None

    def _find_item(self, name, parent_id, is_folder=None):
        safe_name = name.replace("'", "\\'")
        q = f"name = '{safe_name}' and '{parent_id}' in parents and trashed = false"
        if is_folder is True:
            q += " and mimeType = 'application/vnd.google-apps.folder'"
        elif is_folder is False:
            q += " and mimeType != 'application/vnd.google-apps.folder'"
        res = self.svc.files().list(
            q=q,
            fields="files(id, name)",
            pageSize=5,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        ).execute()
        files = res.get("files", [])
        return files[0]["id"] if files else None

    def ensure_folder(self, parts):
        curr = self.root_id
        for part in parts:
            found = self._find_item(part, curr, is_folder=True)
            if found:
                curr = found
            else:
                meta = {
                    "name": part,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [curr],
                }
                created = self.svc.files().create(
                    body=meta, fields="id", supportsAllDrives=True
                ).execute()
                curr = created["id"]
        return curr

    def read_text(self, path_parts):
        curr = self.root_id
        for folder in path_parts[:-1]:
            curr = self._find_item(folder, curr, is_folder=True)
            if not curr:
                return ""
        file_id = self._find_item(path_parts[-1], curr, is_folder=False)
        if not file_id:
            return ""
        req = self.svc.files().get_media(fileId=file_id, supportsAllDrives=True)
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, req)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue().decode("utf-8", errors="ignore")

    def write_text(self, path_parts, content, overwrite=True):
        parent_id = self.ensure_folder(path_parts[:-1])
        filename = path_parts[-1]
        existing_id = self._find_item(filename, parent_id, is_folder=False)
        media = MediaIoBaseUpload(io.BytesIO(content.encode("utf-8")), mimetype="text/markdown", resumable=False)
        if existing_id:
            if not overwrite:
                return False
            self.svc.files().update(
                fileId=existing_id, media_body=media, supportsAllDrives=True
            ).execute()
            return True
        meta = {"name": filename, "parents": [parent_id]}
        self.svc.files().create(
            body=meta, media_body=media, fields="id", supportsAllDrives=True
        ).execute()
        return True


def call_gemini(system_prompt, user_prompt):
    if not GEMINI_API_KEY:
        return ""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = json.dumps({
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def extract_json(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def fetch_article_text(url, max_chars=1400):
    if not url:
        return ""
    try:
        target_url = url.replace("/pdf/", "/abs/")
        req = urllib.request.Request(target_url, headers={"User-Agent": "Mozilla/5.0 SecondBrainAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
        cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
        return " ".join(cleaned.split())[:max_chars]
    except Exception:
        return ""


def fetch_rss_url(source, url, limit=3):
    out = []
    headers = {"User-Agent": "SecondBrainNewsBot/1.0"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            root = ET.fromstring(resp.read())
        for entry in root.findall(".//{http://www.w3.org/2005/Atom}entry")[:limit]:
            title = " ".join((entry.findtext("{http://www.w3.org/2005/Atom}title") or "").split())
            link_el = entry.find("{http://www.w3.org/2005/Atom}link")
            link = link_el.attrib.get("href", "") if link_el is not None else ""
            if title and link:
                out.append((source, title, link))
        for item in root.findall(".//item")[:limit]:
            title = " ".join((item.findtext("title") or "").split())
            link = (item.findtext("link") or "").strip()
            if title and link:
                out.append((source, title, link))
    except Exception:
        pass
    return out


async def fetch_x_with_cookies():
    from twikit import Client

    client = Client("en-US", impersonate="chrome124")
    client.set_cookies({"auth_token": X_AUTH_TOKEN, "ct0": X_CT0})
    if not await client.is_logged_in():
        raise RuntimeError("X cookies expired")

    x_items = []
    seen_ids = set()

    def add_tweets(label, tweets, cap=5):
        count = 0
        for t in tweets:
            if t.id in seen_ids:
                continue
            seen_ids.add(t.id)
            clean_text = " ".join((t.text or "").split())
            if len(clean_text) > 220:
                clean_text = clean_text[:217] + "..."
            handle = getattr(t.user, "screen_name", "x")
            url = f"https://x.com/{handle}/status/{t.id}"
            x_items.append((f"X · @{handle} ({label})", clean_text, url))
            count += 1
            if count >= cap:
                break

    if X_LIST_ID:
        list_tweets = await client.get_list_tweets(X_LIST_ID, count=15)
        add_tweets("AI List", list_tweets, cap=8)

    for query in X_SEARCH_QUERIES:
        results = await client.search_tweet(query, "Latest")
        add_tweets("Top AI Search", results, cap=5)

    return x_items[:12]


def fetch_x_fallback():
    x_items = []
    q = urllib.parse.quote("site:x.com (AI OR LLM OR OpenAI OR Anthropic OR DeepSeek OR Gemini) when:1d")
    gnews_x = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    x_items.extend(fetch_rss_url("X (Indexed 24h)", gnews_x, limit=6))

    for handle in X_HANDLES[:4]:
        x_items.extend(fetch_rss_url(f"X · @{handle}", f"https://fxtwitter.com/{handle}/feed.xml", limit=2))
    return x_items[:10]


def fetch_all_items():
    if X_AUTH_TOKEN and X_CT0:
        try:
            x_items = asyncio.run(fetch_x_with_cookies())
        except Exception as e:
            x_items = [("X Cookie Warning", f"Refresh X_AUTH_TOKEN/X_CT0 ({e}); using fallback", "")]
            x_items.extend(fetch_x_fallback())
    else:
        x_items = fetch_x_fallback()

    web_items = []
    for source, url in WEB_FEEDS:
        web_items.extend(fetch_rss_url(source, url, limit=3))

    return x_items, web_items[:20]


def run_news_agent(vault, x_items, web_items):
    ctx_parts = []
    for parts in (["wiki", "entities", "Yash Kant.md"], ["index.md"]):
        txt = vault.read_text(parts)
        if txt:
            ctx_parts.append(f"=== {'/'.join(parts)} ===\n{txt[:2500]}")
    vault_ctx = "\n\n".join(ctx_parts)

    all_items = [(s, t, u) for s, t, u in (x_items + web_items) if u]
    catalog = "\n".join(f"[{i}] ({s}) {t} — {u}" for i, (s, t, u) in enumerate(all_items))

    triage_sys = (
        "You are an autonomous Technical Research & AI News Agent for an engineer working on "
        "PRESAGE (EEG Parkinsonian tremor prediction on Raspberry Pi), Neuroclear (dry EEG concussion triage), "
        "Acne Biomarker CV, Constellations (Expo/React Native), Swing Biomechanics CV, and local LLMs on RTX 5090. "
        "Never infer or mention age, grade level, or school affiliations. "
        "Return ONLY valid JSON with keys: "
        '"top_picks" (list of up to 7 objects with "idx" int, "project" str, "score" int 1-10, "takeaway" str), '
        '"deep_dive_indices" (list of up to 3 ints from top_picks worth reading full text/abstract), '
        '"seed_concept" (null OR object with "title" str, "summary" str, "questions" list of 3 str if a major breakthrough directly upgrades one of the active projects).'
    )
    triage_usr = f"VAULT CONTEXT:\n{vault_ctx[:3000]}\n\nCANDIDATE FEED ITEMS:\n{catalog}"

    parsed = {}
    try:
        raw_triage = call_gemini(triage_sys, triage_usr)
        parsed = extract_json(raw_triage) or {}
    except Exception as e:
        print(f"Gemini triage warning: {e}")

    ranked_picks = []
    for entry in parsed.get("top_picks", []):
        idx = entry.get("idx")
        if isinstance(idx, int) and 0 <= idx < len(all_items):
            src, title, url = all_items[idx]
            ranked_picks.append({
                "source": src,
                "title": title,
                "url": url,
                "project": entry.get("project", "Tech & AI"),
                "score": entry.get("score", 7),
                "takeaway": entry.get("takeaway", ""),
            })

    if not ranked_picks:
        for src, title, url in all_items[:6]:
            ranked_picks.append({
                "source": src,
                "title": title,
                "url": url,
                "project": "Tech & AI",
                "score": 7,
                "takeaway": "",
            })

    deep_snippets = []
    for idx in parsed.get("deep_dive_indices", [])[:3]:
        if isinstance(idx, int) and 0 <= idx < len(all_items):
            src, title, url = all_items[idx]
            body = fetch_article_text(url)
            if body:
                deep_snippets.append(f"### {title} ({src})\nURL: {url}\nEXCERPT: {body}")

    tldr = ""
    try:
        synth_sys = (
            "Write a sharp 4-bullet Executive TL;DR of today's highest-signal AI/tech developments and "
            "2 concise Deep-Dive notes from the excerpts. Focus on engineering utility, benchmarks, and "
            "direct relevance to the user's stack. No fluff, no school/age references."
        )
        picks_txt = "\n".join(f"- [{p['project']}] {p['title']}: {p['takeaway']}" for p in ranked_picks[:6])
        synth_usr = f"RANKED PICKS:\n{picks_txt}\n\nDEEP DIVE EXCERPTS:\n" + "\n\n".join(deep_snippets)
        tldr = call_gemini(synth_sys, synth_usr)
    except Exception as e:
        print(f"Gemini synthesis warning: {e}")

    return {
        "engine": f"GitHub Actions + {GEMINI_MODEL}",
        "ranked_picks": ranked_picks,
        "tldr": tldr,
        "seed_concept": parsed.get("seed_concept"),
    }


def write_obsidian_drive(vault, today, now_hm, x_items, web_items, agent_out):
    note_title = f"{today} - Daily Briefing"
    lines = [
        "---",
        "type: source",
        f"date: {today}",
        "topic: daily-news",
        "tags:",
        "  - news",
        "  - twitter",
        "  - briefing",
        "  - agent-curated",
        "confidence: high",
        "ai-first: true",
        "---",
        "",
        f"# {note_title}",
        "",
        "## For future agent",
        f"Cloud agent-curated daily Tech & AI digest ({agent_out['engine']}) ingested on {today} for [[Yash Kant]].",
        "",
    ]

    if agent_out["tldr"]:
        lines += ["## Executive Synthesis", agent_out["tldr"], ""]

    lines.append("## High-Signal Project & Stack Matches")
    for p in agent_out["ranked_picks"]:
        note = f" — {p['takeaway']}" if p["takeaway"] else ""
        lines.append(f"- **[{p['project']} | {p['score']}/10]** [{p['title']}]({p['url']}) ({p['source']}){note}")

    lines += ["", "## X (Twitter) AI Pulse (Raw Feed)"]
    for source, title, link in x_items:
        lines.append(f"- **{source}:** [{title}]({link})" if link else f"- **{source}:** {title}")

    lines += ["", "## Web & Research Headlines (Raw Feed)"]
    for source, title, link in web_items:
        lines.append(f"- **{source}:** [{title}]({link})" if link else f"- **{source}:** {title}")

    vault.write_text(["Research", "Web", f"{note_title}.md"], "\n".join(lines) + "\n", overwrite=True)

    seed = agent_out.get("seed_concept")
    created_seed = ""
    if isinstance(seed, dict) and seed.get("title") and seed.get("summary"):
        safe_title = re.sub(r'[\\/:*?"<>|]', "-", seed["title"]).strip()
        qs = "\n".join(f"- {q}" for q in seed.get("questions", [])[:3])
        seed_md = (
            f"---\ntype: concept\ndate: {today}\nmaturity: seed\ntags:\n  - concept\n  - news-lead\nai-first: true\n---\n\n"
            f"# {safe_title}\n\n## For future agent\nAutonomous research lead surfaced from [[{note_title}]].\n\n"
            f"## Summary\n{seed['summary']}\n\n## Adversarial Interrogation\n{qs}\n"
        )
        if vault.write_text(["wiki", "concepts", f"{safe_title}.md"], seed_md, overwrite=False):
            created_seed = safe_title

    daily_parts = ["wiki", "daily", f"{today}.md"]
    daily_text = vault.read_text(daily_parts)
    if not daily_text:
        daily_text = (
            f"---\ntype: daily\ndate: {today}\ntags:\n  - daily\nai-first: true\n---\n\n"
            f"# {today}\n\n## For future agent\nDaily operational log and schedule snapshot for {today}.\n"
        )
    if "## Daily News" not in daily_text:
        top_bullets = "\n".join(
            f"- **[{p['project']}]** [{p['title']}]({p['url']}) — {p['takeaway']}"
            for p in agent_out["ranked_picks"][:4]
        )
        vault.write_text(
            daily_parts,
            daily_text.rstrip() + f"\n\n## Daily News\nFull agent briefing: [[{note_title}]]\n{top_bullets}\n",
            overwrite=True,
        )

    idx = vault.read_text(["index.md"])
    if idx:
        entry = f"- [[{note_title}]] - Cloud agent-curated X + Web Tech & AI briefing ({today})"
        if entry not in idx:
            idx = idx.rstrip() + f"\n{entry}\n"
        if created_seed:
            seed_entry = f"- [[{created_seed}]] - Seed concept surfaced from {today} briefing"
            if seed_entry not in idx:
                idx = idx.rstrip() + f"\n{seed_entry}\n"
        vault.write_text(["index.md"], idx, overwrite=True)

    log_parts = ["Logs", f"{today}.md"]
    log_text = vault.read_text(log_parts) or f"---\ntype: log\ndate: {today}\ntags: [log]\nai-first: true\n---\n\n"
    extra = f" + seed [[{created_seed}]]" if created_seed else ""
    log_text = log_text.rstrip() + f"\n**{now_hm}** - cloud-agent-ingest | Saved [[{note_title}]] ({agent_out['engine']}){extra}\n"
    vault.write_text(log_parts, log_text, overwrite=True)
    print("Obsidian Drive sync COMPLETE.")


def send_email(today, x_items, agent_out):
    if not GMAIL_APP_PASSWORD:
        print("Email SKIPPED: GMAIL_APP_PASSWORD secret missing.")
        return
    msg = EmailMessage()
    msg["Subject"] = f"AI Agent Briefing (X + Web) — {today}"
    msg["From"] = EMAIL_TO
    msg["To"] = EMAIL_TO
    body_lines = [f"Cloud AI News Agent Briefing ({today}) · {agent_out['engine']}", ""]
    if agent_out["tldr"]:
        body_lines += ["=== EXECUTIVE SYNTHESIS & DEEP DIVES ===", agent_out["tldr"], ""]
    body_lines.append("=== TOP PROJECT & STACK MATCHES ===")
    for p in agent_out["ranked_picks"]:
        body_lines.append(f"[{p['project']} · {p['score']}/10] {p['title']} ({p['source']})\n{p['takeaway']}\n{p['url']}\n")
    body_lines.append("=== FULL X (TWITTER) PULSE ===")
    for source, title, link in x_items:
        body_lines.append(f"[{source}] {title}\n{link}\n")
    msg.set_content("\n".join(body_lines))
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context()) as smtp:
        smtp.login(EMAIL_TO, GMAIL_APP_PASSWORD)
        smtp.send_message(msg)
    print(f"Email SENT to {EMAIL_TO}")


def send_ntfy(today, agent_out):
    if not NTFY_TOPIC:
        print("Push SKIPPED: NTFY_TOPIC secret missing.")
        return
    picks = agent_out["ranked_picks"][:4]
    if not picks:
        return
    bullets = "\n\n".join(
        f"• [{p['project']}] {p['title']}" + (f"\n  → {p['takeaway']}" if p["takeaway"] else "") + f"\n  {p['url']}"
        for p in picks
    )
    req = urllib.request.Request(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=bullets.encode("utf-8"),
        headers={
            "Title": f"AI Agent Briefing ({today})",
            "Priority": "default",
            "Tags": "robot,newspaper",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        resp.read()
    print(f"iPhone push SENT to ntfy topic {NTFY_TOPIC}")


if __name__ == "__main__":
    now_local = dt.datetime.now(LOCAL_TZ)
    today = now_local.date().isoformat()
    now_hm = now_local.strftime("%H:%M")

    vault = DriveVault(GDRIVE_SA_JSON)
    x_items, web_items = fetch_all_items()
    agent_out = run_news_agent(vault, x_items, web_items)
    write_obsidian_drive(vault, today, now_hm, x_items, web_items, agent_out)

    errors = []
    try:
        send_email(today, x_items, agent_out)
    except Exception as e:
        print(f"Email FAILED: {e}", file=sys.stderr)
        errors.append(f"Email: {e}")

    try:
        send_ntfy(today, agent_out)
    except Exception as e:
        print(f"Push FAILED: {e}", file=sys.stderr)
        errors.append(f"Push: {e}")

    if errors:
        sys.exit(1)
    print(f"Cloud run complete: {len(agent_out['ranked_picks'])} curated picks.")
