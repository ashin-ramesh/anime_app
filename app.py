import os
import random
import re
from flask import Flask, jsonify, render_template, request
import requests
from openai import OpenAI
from requests.exceptions import RequestException, Timeout

app = Flask(__name__)

# Read key from env (PowerShell):
#   $env:OPENAI_API_KEY="your_key"     (temporary; current terminal only)
#   setx OPENAI_API_KEY "your_key"     (permanent; open NEW terminal after)
openai_api_key = os.environ.get("OPENAI_API_KEY")
client = OpenAI(api_key=openai_api_key) if openai_api_key else None

def normalize_level(level: str):
    level = (level or "fast").strip().lower()
    if level in {"fast", "balanced", "accurate"}:
        return level
    return "fast"

# -------- Jikan helpers --------
JIKAN_BASE = "https://api.jikan.moe/v4"


def jikan_get_json(url: str, params=None, timeout_s: int = 10):
    try:
        res = requests.get(url, params=params, timeout=timeout_s)
        if res.status_code == 429:
            return None, "Jikan API rate limited (429). Please wait 10-20 seconds and try again."
        res.raise_for_status()
        return res.json(), None
    except Timeout:
        return None, "Jikan API timeout. Please try again."
    except ValueError:
        return None, "Jikan API returned invalid JSON. Please try again."
    except RequestException:
        return None, "Jikan API request failed. Please check your internet and try again."


def fetch_character_full(character_id: int):
    # /characters/{id}/full includes about + images
    payload, err = jikan_get_json(f"{JIKAN_BASE}/characters/{character_id}/full")
    if err or not payload:
        return None
    return payload.get("data")


def fetch_characters_any(pool_size: int = 20):
    payload, err = jikan_get_json(f"{JIKAN_BASE}/characters", params={"page": 1})
    if err:
        return None, err
    data = (payload or {}).get("data") or []
    if not data:
        return None, "No characters found from Jikan API."
    size = min(pool_size, len(data))
    return random.sample(data, size), None


def fetch_characters_from_verse(anime_query: str, pool_size: int = 12):
    anime_query = (anime_query or "").strip()
    if not anime_query:
        return None, "Please enter an anime name."

    # 1) Search anime by name → take top result
    payload, err = jikan_get_json(f"{JIKAN_BASE}/anime", params={"q": anime_query, "limit": 1})
    if err:
        return None, err
    anime_list = (payload or {}).get("data") or []
    if not anime_list:
        return None, f"No anime found for '{anime_query}'. Try a different name."
    anime_id = anime_list[0].get("mal_id")
    if not anime_id:
        return None, "Anime ID missing from Jikan. Please try again."

    # 2) Get character list for that anime
    payload, err = jikan_get_json(f"{JIKAN_BASE}/anime/{anime_id}/characters")
    if err:
        return None, err
    rows = (payload or {}).get("data") or []
    if not rows:
        return None, f"No characters found for '{anime_query}'."

    # 3) Sample character IDs, fetch full details (so we get `about`)
    size = min(pool_size, len(rows))
    sampled = random.sample(rows, size)
    full_chars = []
    for row in sampled:
        char = row.get("character") or {}
        cid = char.get("mal_id")
        if not cid:
            continue
        full = fetch_character_full(cid)
        if full:
            full_chars.append(full)

    if not full_chars:
        return None, f"Couldn't load character details for '{anime_query}'. Try again."
    return full_chars, None


# 🔥 trait scoring map (fast logic)
trait_keywords = {
    # base traits
    "calm": ["calm", "quiet", "composed", "peaceful"],
    "aggressive": ["anger", "rage", "fight", "violent"],
    "smart": ["genius", "intelligent", "strategy", "tactical", "clever"],
    "funny": ["funny", "playful", "jokes", "comic", "goofy"],
    "leader": ["leader", "captain", "commander", "in charge"],
    "emotional": ["kind", "caring", "empathetic", "sensitive"],
    # extra advanced traits
    "introvert": ["shy", "reserved", "quiet", "keeps to themselves"],
    "extrovert": ["outgoing", "social", "talkative", "energetic"],
    "serious": ["serious", "focused", "disciplined"],
    "optimistic": ["hopeful", "positive", "optimistic"],
    "chaotic": ["unpredictable", "chaotic", "wild"],
    "protective": ["protect", "guardian", "protective", "defend"],
}

def ai_refinement_settings(level: str):
    """
    level:
      fast      -> only keyword matching (0 AI calls)
      balanced  -> AI refine top 2 candidates
      accurate  -> AI refine top 4 candidates
    """
    level = normalize_level(level)
    if level == "balanced":
        return {"ai_top_k": 2}
    if level == "accurate":
        return {"ai_top_k": 4}
    return {"ai_top_k": 0}

def parse_int_from_text(text: str):
    if not text:
        return None
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else None

def get_best_match(traits, level: str, verse: str = ""):
    if not traits:
        return None, None, "Please select at least 1 trait."

    verse = (verse or "").strip()
    if verse:
        characters, err = fetch_characters_from_verse(verse, pool_size=12)
        if err:
            return None, None, err
    else:
        characters, err = fetch_characters_any(pool_size=20)
        if err:
            return None, None, err

    keyword_results = []
    for char in characters:
        about = (char.get("about") or "").lower()[:500]
        score = 0
        for trait in traits:
            for word in trait_keywords.get(trait, []):
                if word in about:
                    score += 1
        keyword_results.append((char, score, about))

    keyword_results.sort(key=lambda x: x[1], reverse=True)

    settings = ai_refinement_settings(level)
    ai_top_k = settings["ai_top_k"]

    # Start with keyword score, then add AI scores to top candidates (if enabled)
    best_match = None
    best_score = -10**9

    # Precompute AI refined scores for top_k
    ai_scores = {}  # id(char) -> ai_score
    if ai_top_k > 0:
        if client is None:
            # Fallback to fast mode if key isn't configured (avoid hard failure in UI)
            ai_top_k = 0

        user_text = ", ".join(traits)
        for char, kw_score, about in keyword_results[:ai_top_k]:
            prompt = f"""
User personality traits: {user_text}
Character bio: {about}
Return ONLY a single integer from 1 to 10 indicating similarity.
Do not include any extra text.
""".strip()
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                )
                ai_score = parse_int_from_text(response.choices[0].message.content.strip())
                if ai_score is None:
                    ai_score = 0
            except Exception:
                ai_score = 0
            ai_scores[id(char)] = ai_score

    # Choose best match among all candidates
    for char, kw_score, _about in keyword_results:
        total_score = kw_score + ai_scores.get(id(char), 0)
        if total_score > best_score:
            best_score = total_score
            best_match = char

    if not best_match:
        return None, None, "No match found. Try different traits."

    result = {
        "name": best_match.get("name") or "Unknown",
        "image": (best_match.get("images") or {}).get("jpg", {}).get("image_url"),
        "about": best_match.get("about") or "",
    }
    level_norm = normalize_level(level)
    if level_norm in {"balanced", "accurate"} and client is None:
        verse_txt = f", verse: {verse}" if verse else ""
        explanation = f"You match with {result['name']} based on traits: {', '.join(traits)}{verse_txt} (requested: {level_norm}, used: fast – set OPENAI_API_KEY for AI)."
    else:
        verse_txt = f", verse: {verse}" if verse else ""
        explanation = f"You match with {result['name']} based on traits: {', '.join(traits)}{verse_txt} (level: {level_norm})."
    return result, explanation, None

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    explanation = None
    error = None
    selected_traits = []
    selected_level = "fast"
    selected_verse = ""

    if request.method == "POST":
        traits = request.form.getlist("traits")
        level = normalize_level(request.form.get("level", "fast"))
        verse = request.form.get("verse", "").strip()
        selected_traits = traits
        selected_level = level
        selected_verse = verse
        result, explanation, error = get_best_match(traits, level, verse)

    return render_template(
        "index.html",
        result=result,
        explanation=explanation,
        error=error,
        selected_traits=selected_traits,
        selected_level=selected_level,
        selected_verse=selected_verse,
    )


@app.route("/api/match", methods=["POST"])
def api_match():
    # Accept JSON payload:
    # { "traits": ["calm","smart"], "level": "balanced" }
    payload = request.get_json(silent=True) or {}
    traits = payload.get("traits") or []
    level = normalize_level(payload.get("level", "fast"))
    verse = (payload.get("verse") or "").strip()

    result, explanation, error = get_best_match(traits, level, verse)
    if error:
        return jsonify({"ok": False, "error": error}), 400
    return jsonify({"ok": True, "result": result, "explanation": explanation, "level": level, "verse": verse})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)