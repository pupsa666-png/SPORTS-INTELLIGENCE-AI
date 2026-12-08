import json
import math
import urllib.parse
import urllib.request
import urllib.error
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Встроенные базовые функции: приложение не требует отдельного пакета sports_ai.
def elo_probabilities(rating_a, rating_b):
    """Вероятности победы A/B по классической формуле Elo."""
    expected_a = 1.0 / (1.0 + 10 ** ((float(rating_b) - float(rating_a)) / 400.0))
    return np.array([expected_a, 1.0 - expected_a], dtype=float)


def implied_probabilities(odds):
    """Перевод десятичных коэффициентов в вероятности без маржи."""
    inverse = np.array([1.0 / float(value) for value in odds], dtype=float)
    total = inverse.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Некорректные коэффициенты.")
    return inverse / total


def value_edge(model_probabilities, market_probabilities):
    """Разница вероятностей модели и рынка."""
    return np.asarray(model_probabilities) - np.asarray(market_probabilities)


def summarize_matches(frame):
    """Краткая сводка исторической таблицы."""
    participants = set()
    for column in ("participant_a", "participant_b"):
        if column in frame.columns:
            participants.update(frame[column].dropna().astype(str).tolist())
    sports = (
        int(frame["sport"].nunique())
        if "sport" in frame.columns else 0
    )
    return {
        "matches": int(len(frame)),
        "participants": len(participants),
        "sports": sports,
    }


def poisson_score_matrix(expected_a, expected_b, max_goals=8):
    """Матрица совместных вероятностей счёта для независимых Пуассонов."""
    expected_a = float(expected_a)
    expected_b = float(expected_b)
    if expected_a < 0 or expected_b < 0:
        raise ValueError("Ожидаемые голы не могут быть отрицательными.")

    def pmf(lam, goals):
        return math.exp(-lam) * (lam ** goals) / math.factorial(goals)

    probs_a = np.array([pmf(expected_a, i) for i in range(max_goals + 1)])
    probs_b = np.array([pmf(expected_b, i) for i in range(max_goals + 1)])
    matrix = np.outer(probs_a, probs_b)
    return pd.DataFrame(
        matrix,
        index=range(max_goals + 1),
        columns=range(max_goals + 1),
    )

st.set_page_config(
    page_title="Sports Intelligence AI",
    page_icon="🏟️",
    layout="wide",
)

st.title("🏟️ SPORTS INTELLIGENCE AI")
st.caption("Мультиспортивная аналитическая платформа")

# --------------------------------------------------
# API-FOOTBALL
# --------------------------------------------------

API_URL = "https://v3.football.api-sports.io"


# --------------------------------------------------
# AUTOMATIC DATA: BASKETBALL / HOCKEY / TENNIS
# --------------------------------------------------

def read_secret(name, fallback=None):
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    if not value and fallback:
        try:
            value = st.secrets.get(fallback, "")
        except Exception:
            value = ""
    return str(value).strip() if value else ""



API_SPORT_RU_BASE = "https://api.api-sport.ru/v2"


def api_sport_ru_get(path, params=None):
    """GET helper for the unified API-SPORT.ru service."""
    api_key = read_secret("API_SPORT_RU_KEY")
    if not api_key:
        raise RuntimeError(
            "Не найден API_SPORT_RU_KEY. Добавь ключ API-SPORT.ru "
            "в .streamlit/secrets.toml."
        )
    query = urllib.parse.urlencode(params or {})
    url = f"{API_SPORT_RU_BASE}/{path.lstrip('/')}"
    if query:
        url += "?" + query
    request = urllib.request.Request(
        url,
        headers={"Authorization": api_key, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        if exc.code == 401:
            raise RuntimeError(
                "API-SPORT.ru не принял ключ. Проверь API_SPORT_RU_KEY "
                "в secrets.toml и доступность тарифа."
            ) from exc
        raise RuntimeError(f"API-SPORT.ru HTTP {exc.code}: {details[:500]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Не удалось подключиться к API-SPORT.ru: {exc.reason}"
        ) from exc
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(f"API-SPORT.ru: {payload['error']}")
    return payload


def api_sport_ru_matches(sport_slug, selected_date):
    payload = api_sport_ru_get(
        f"{sport_slug}/matches",
        {
            "date": selected_date,
            "tz": "Europe/Stockholm",
            "exclude_amateur": "true",
            "page_size": 500,
        },
    )
    if isinstance(payload, dict):
        return payload.get("matches", [])
    return payload if isinstance(payload, list) else []


def normalize_api_sport_football_match(item):
    home = item.get("homeTeam") or {}
    away = item.get("awayTeam") or {}
    tournament = item.get("tournament") or {}
    season = item.get("season") or {}
    status = str(item.get("status") or "").lower()
    status_map = {
        "notstarted": "NS", "inprogress": "LIVE", "finished": "FT",
        "canceled": "CANC", "postponed": "PST", "interrupted": "INT",
        "suspended": "SUSP", "delayed": "DELAY", "willcontinue": "LIVE",
    }
    home_score = item.get("homeScore") or {}
    away_score = item.get("awayScore") or {}
    return {
        "fixture": {
            "id": item.get("id"),
            "date": item.get("dateEvent") or "",
            "status": {"short": status_map.get(status, status.upper())},
        },
        "league": {
            "name": tournament.get("name", "Турнир"),
            "season": season.get("year"),
        },
        "teams": {
            "home": {"id": home.get("id"), "name": home.get("name", "Хозяева")},
            "away": {"id": away.get("id"), "name": away.get("name", "Гости")},
        },
        "goals": {
            "home": home_score.get("current"),
            "away": away_score.get("current"),
        },
    }


def calculate_team_form_from_api_sport(payload):
    """Считает общую и раздельную домашнюю/выездную форму по последним матчам."""
    matches = payload.get("matches", []) if isinstance(payload, dict) else []
    goals_for, goals_against, results = [], [], []
    home_for, home_against, away_for, away_against = [], [], [], []
    for match in matches:
        if not isinstance(match, dict):
            continue
        score = str(match.get("score") or "")
        if ":" not in score:
            continue
        try:
            scored_text, conceded_text = score.split(":", 1)
            scored, conceded = int(scored_text), int(conceded_text)
        except (TypeError, ValueError):
            continue
        goals_for.append(scored)
        goals_against.append(conceded)
        results.append({"W": "П", "D": "Н", "L": "ПР"}.get(match.get("result"), "—"))
        venue = str(match.get("homeAway", "")).lower()
        if venue == "home":
            home_for.append(scored)
            home_against.append(conceded)
        elif venue == "away":
            away_for.append(scored)
            away_against.append(conceded)
    if not goals_for:
        raise ValueError(
            "API-SPORT.ru не вернул завершённые матчи с результатами для этой команды."
        )
    return {
        "matches": len(goals_for),
        "gf_avg": float(np.mean(goals_for)),
        "ga_avg": float(np.mean(goals_against)),
        "results": results,
        "home_matches": len(home_for),
        "home_gf_avg": float(np.mean(home_for)) if home_for else None,
        "home_ga_avg": float(np.mean(home_against)) if home_against else None,
        "away_matches": len(away_for),
        "away_gf_avg": float(np.mean(away_for)) if away_for else None,
        "away_ga_avg": float(np.mean(away_against)) if away_against else None,
    }


def api_sport_ru_history_table(payload, team_name):
    """Преобразует историю формы API-SPORT.ru в читаемую таблицу."""
    matches = payload.get("matches", []) if isinstance(payload, dict) else []
    rows = []
    result_labels = {"W": "Победа", "D": "Ничья", "L": "Поражение",
                     "win": "Победа", "draw": "Ничья", "loss": "Поражение"}
    venue_labels = {"home": "Дома", "away": "В гостях"}
    for item in matches:
        item = item if isinstance(item, dict) else {}
        home = item.get("homeTeam") or item.get("home_team") or {}
        away = item.get("awayTeam") or item.get("away_team") or {}
        opponent = item.get("opponent") or item.get("opponentName") or item.get("opponent_name")
        if isinstance(opponent, dict):
            opponent = opponent.get("name") or opponent.get("fullName")
        if not opponent:
            home_name = home.get("name") if isinstance(home, dict) else None
            away_name = away.get("name") if isinstance(away, dict) else None
            opponent = away_name if home_name and team_name.lower() in home_name.lower() else home_name

        score = item.get("score") or item.get("resultScore") or item.get("result_score") or "—"
        if isinstance(score, dict):
            hscore = score.get("home") or score.get("homeScore")
            ascore = score.get("away") or score.get("awayScore")
            score = f"{hscore}:{ascore}" if hscore is not None and ascore is not None else "—"

        # В ответе /teams/{id}/form дата приходит как Unix timestamp в миллисекундах.
        date_value = item.get("dateEvent") or item.get("date") or item.get("startDate") or item.get("start_date")
        timestamp = item.get("startTimestamp") or item.get("start_timestamp")
        if timestamp is not None:
            try:
                timestamp = float(timestamp)
                unit = "ms" if abs(timestamp) >= 100_000_000_000 else "s"
                date_value = pd.to_datetime(timestamp, unit=unit, utc=True).strftime("%d.%m.%Y %H:%M UTC")
            except (TypeError, ValueError, OverflowError):
                date_value = date_value or "Дата не указана"
        elif date_value:
            try:
                date_value = pd.to_datetime(date_value, utc=True).strftime("%d.%m.%Y %H:%M UTC")
            except (TypeError, ValueError):
                date_value = str(date_value)
        else:
            date_value = "Дата не указана"

        tournament = item.get("tournament") or item.get("league") or {}
        if isinstance(tournament, dict):
            tournament = tournament.get("name") or tournament.get("title") or "Нет данных в ответе API"
        elif not tournament:
            tournament = "Нет данных в ответе API"

        result = item.get("result") or item.get("outcome") or "—"
        result = result_labels.get(str(result), str(result))
        venue = venue_labels.get(str(item.get("homeAway", "")).lower(), "Не указано")
        rows.append({
            "Дата и время": str(date_value),
            "Соперник": opponent or "Не указан",
            "Место": venue,
            "Счёт (для команды)": score,
            "Результат": result,
            "Турнир": tournament,
        })
    return pd.DataFrame(rows)

def sports_api_get(base_url, endpoint, params=None):
    """GET helper for API-Sports Basketball and Hockey."""
    api_key = read_secret("API_SPORTS_KEY", "API_FOOTBALL_KEY")
    if not api_key:
        raise RuntimeError(
            "Не найден API_SPORTS_KEY. Добавьте ключ API-Sports в "
            ".streamlit/secrets.toml. Можно использовать тот же ключ "
            "API-Sports, что и для футбола."
        )
    query = urllib.parse.urlencode(params or {})
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}?{query}"
    request = urllib.request.Request(
        url, headers={"x-apisports-key": api_key}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API-Sports HTTP {exc.code}: {details[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ошибка подключения к API-Sports: {exc.reason}") from exc
    if payload.get("errors"):
        raise RuntimeError(f"API-Sports сообщил об ошибке: {payload['errors']}")
    return payload.get("response", [])


def tennis_api_get(endpoint, params=None):
    """GET helper for Live Tennis API (separate provider/key)."""
    api_key = read_secret("LIVETENNISAPI_KEY")
    if not api_key:
        raise RuntimeError(
            "Не найден LIVETENNISAPI_KEY. Для тенниса нужен отдельный ключ "
            "Live Tennis API; добавьте его в .streamlit/secrets.toml."
        )
    query = urllib.parse.urlencode(params or {})
    url = "https://api.livetennisapi.com/api/public/v1/" + endpoint.lstrip("/")
    if query:
        url += "?" + query
    request = urllib.request.Request(
        url, headers={"X-API-Key": api_key, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Live Tennis API HTTP {exc.code}: {details[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ошибка подключения к Tennis API: {exc.reason}") from exc
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(str(payload["error"]))
    return payload.get("data", payload.get("matches", payload))


@st.cache_data(ttl=300)
def load_basketball_games(selected_date):
    return sports_api_get(
        "https://v1.basketball.api-sports.io",
        "games",
        {"date": selected_date, "timezone": "Europe/Stockholm"},
    )


@st.cache_data(ttl=300)
def load_hockey_games(selected_date):
    return sports_api_get(
        "https://v1.hockey.api-sports.io",
        "games",
        {"date": selected_date, "timezone": "Europe/Stockholm"},
    )


@st.cache_data(ttl=300)
def load_tennis_matches(status):
    return tennis_api_get("matches", {"status": status})


@st.cache_data(ttl=180)
def load_basketball_game_stats(game_id):
    return sports_api_get(
        "https://v1.basketball.api-sports.io",
        "games/statistics/teams",
        {"id": int(game_id)},
    )


@st.cache_data(ttl=180)
def load_hockey_game_events(game_id):
    return sports_api_get(
        "https://v1.hockey.api-sports.io",
        "games/events",
        {"game": int(game_id)},
    )


def api_sport_ru_records_to_frame(records):
    """Flatten API-SPORT.ru match objects into human-readable table columns."""
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return pd.DataFrame()

    def translated_name(obj):
        if not isinstance(obj, dict):
            return obj or ""
        translations = obj.get("translations") or {}
        return translations.get("ru") or obj.get("name") or obj.get("fullName") or ""

    rows = []
    for match in records:
        if not isinstance(match, dict):
            continue
        home = match.get("homeTeam") or match.get("home") or {}
        away = match.get("awayTeam") or match.get("away") or {}
        tournament = match.get("tournament") or match.get("league") or {}
        category = match.get("category") or {}
        home_score = match.get("homeScore") or {}
        away_score = match.get("awayScore") or {}
        if not isinstance(home_score, dict):
            home_score = {"current": home_score}
        if not isinstance(away_score, dict):
            away_score = {"current": away_score}
        timestamp = match.get("startTimestamp")
        match_time = ""
        if timestamp:
            try:
                match_time = pd.to_datetime(timestamp, unit="ms", utc=True).tz_convert("Europe/Stockholm").strftime("%H:%M")
            except Exception:
                match_time = ""
        date_event = match.get("dateEvent") or match.get("date") or ""
        status = match.get("statusDescription") or match.get("status") or ""
        rows.append({
            "Дата": date_event,
            "Время": match_time,
            "Хозяева": translated_name(home),
            "Гости": translated_name(away),
            "Счёт": f"{home_score.get('current', '')} : {away_score.get('current', '')}" if home_score.get("current") is not None or away_score.get("current") is not None else "—",
            "Турнир": translated_name(tournament),
            "Страна / категория": translated_name(category),
            "Статус": status,
            "ID матча": match.get("id", ""),
        })
    return pd.DataFrame(rows)


def records_to_frame(records):
    """Convert API list/dict payload into a readable dataframe."""
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return pd.DataFrame()
    cleaned = []
    for item in records:
        if isinstance(item, dict):
            cleaned.append({
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list)) else value
                for key, value in item.items()
            })
        else:
            cleaned.append({"Данные": str(item)})
    return pd.DataFrame(cleaned)


def api_get(endpoint, params):
    try:
        api_key = st.secrets["API_FOOTBALL_KEY"]
    except Exception as exc:
        raise RuntimeError(
            "Не найден API_FOOTBALL_KEY. Добавьте ключ в .streamlit/secrets.toml."
        ) from exc

    if not api_key:
        raise RuntimeError(
            "API_FOOTBALL_KEY пуст. Добавьте действующий ключ в secrets.toml."
        )

    query = urllib.parse.urlencode(params)
    url = f"{API_URL}/{endpoint}?{query}"

    request = urllib.request.Request(
        url,
        headers={"x-apisports-key": api_key},
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"API вернул HTTP {exc.code}: {details[:500]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Не удалось подключиться к API: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("Превышено время ожидания ответа API.") from exc

    if data.get("errors"):
        raise ValueError(str(data["errors"]))

    return data.get("response", [])


@st.cache_data(ttl=300)
def load_football_matches(selected_date):
    records = api_sport_ru_matches("football", selected_date)
    return [normalize_api_sport_football_match(item) for item in records]


@st.cache_data(ttl=900)
def load_team_recent_matches(team_id, season=None):
    """Последняя форма команды через API-SPORT.ru; сезонный фильтр не нужен."""
    return api_sport_ru_get(
        f"football/teams/{int(team_id)}/form",
        {"limit": 10},
    )



def prediction_log_path():
    from pathlib import Path
    Path("data").mkdir(parents=True, exist_ok=True)
    return Path("data/prediction_log.csv")


def load_prediction_log():
    path = prediction_log_path()
    if not path.exists():
        return pd.DataFrame(columns=[
            "match_id", "match_date", "home_team", "away_team",
            "p_home", "p_draw", "p_away", "expected_home", "expected_away",
            "pred_home_goals", "pred_away_goals", "over_25", "btts",
            "best_score", "created_at_utc", "actual_home", "actual_away",
            "actual_outcome", "settled_at_utc"
        ])
    return pd.read_csv(path)


def save_prediction_record(record):
    df = load_prediction_log()
    match_id = str(record["match_id"])
    if not df.empty and (df["match_id"].astype(str) == match_id).any():
        return False
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    df.to_csv(prediction_log_path(), index=False)
    return True


def save_actual_result(match_id, home_goals, away_goals):
    df = load_prediction_log()
    if df.empty:
        raise ValueError("Журнал прогнозов пока пуст.")
    mask = df["match_id"].astype(str) == str(match_id)
    if not mask.any():
        raise ValueError("Прогноз не найден в журнале.")
    if pd.notna(df.loc[mask, "actual_home"]).any():
        raise ValueError("Фактический результат для этого матча уже сохранён.")
    if home_goals > away_goals:
        outcome = "home"
    elif home_goals == away_goals:
        outcome = "draw"
    else:
        outcome = "away"
    df.loc[mask, "actual_home"] = int(home_goals)
    df.loc[mask, "actual_away"] = int(away_goals)
    df.loc[mask, "actual_outcome"] = outcome
    df.loc[mask, "settled_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    df.to_csv(prediction_log_path(), index=False)


def calculate_team_form(team_id, fixtures):
    finished_statuses = {"FT", "AET", "PEN"}
    goals_for = []
    goals_against = []
    results = []

    # API возвращает матчи за период; сортируем по дате и берём
    # пять последних завершённых встреч.
    fixtures = sorted(
        fixtures,
        key=lambda item: item.get("fixture", {}).get("date", ""),
        reverse=True,
    )
    recent_finished = [
        match for match in fixtures
        if isinstance(match, dict)
        and match.get("fixture", {}).get("status", {}).get("short") in finished_statuses
    ][:5]

    for match in recent_finished:
        status = match["fixture"]["status"]["short"]

        if status not in finished_statuses:
            continue

        home_id = match["teams"]["home"]["id"]
        away_id = match["teams"]["away"]["id"]

        home_goals = match["goals"]["home"]
        away_goals = match["goals"]["away"]

        if home_goals is None or away_goals is None:
            continue

        if team_id == home_id:
            scored = int(home_goals)
            conceded = int(away_goals)
        elif team_id == away_id:
            scored = int(away_goals)
            conceded = int(home_goals)
        else:
            continue

        goals_for.append(scored)
        goals_against.append(conceded)

        if scored > conceded:
            results.append("П")
        elif scored == conceded:
            results.append("Н")
        else:
            results.append("ПР")

    if not goals_for:
        raise ValueError(
            "Не удалось найти завершённые матчи этой команды."
        )

    return {
        "matches": len(goals_for),
        "gf_avg": float(np.mean(goals_for)),
        "ga_avg": float(np.mean(goals_against)),
        "results": results,
    }


def calculate_football_prediction(
    home_form,
    away_form,
):
    # Базовая оценка ожидаемых голов по форме команд
    # Если в выборке есть хотя бы два матча нужного типа, используем
    # отдельную домашнюю/выездную статистику; иначе — общие средние.
    home_attack = home_form.get("home_gf_avg") if home_form.get("home_matches", 0) >= 2 else None
    away_defence = away_form.get("away_ga_avg") if away_form.get("away_matches", 0) >= 2 else None
    away_attack = away_form.get("away_gf_avg") if away_form.get("away_matches", 0) >= 2 else None
    home_defence = home_form.get("home_ga_avg") if home_form.get("home_matches", 0) >= 2 else None

    expected_home = ((home_attack if home_attack is not None else home_form["gf_avg"])
                     + (away_defence if away_defence is not None else away_form["ga_avg"])) / 2
    expected_away = ((away_attack if away_attack is not None else away_form["gf_avg"])
                     + (home_defence if home_defence is not None else home_form["ga_avg"])) / 2

    # Небольшая поправка на преимущество домашнего поля
    expected_home *= 1.08

    # Защита от чрезмерных значений
    expected_home = max(0.2, min(expected_home, 4.0))
    expected_away = max(0.2, min(expected_away, 4.0))

    matrix = poisson_score_matrix(
        expected_home,
        expected_away,
        max_goals=8,
    )

    probabilities = matrix.to_numpy(dtype=float, copy=True)

    # Нормализация: учитываем ограниченную матрицу 0–8 голов
    probabilities /= probabilities.sum()

    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    over_25 = 0.0
    btts = 0.0

    for home_goals in range(probabilities.shape[0]):
        for away_goals in range(probabilities.shape[1]):
            p = probabilities[home_goals, away_goals]

            if home_goals > away_goals:
                home_win += p
            elif home_goals == away_goals:
                draw += p
            else:
                away_win += p

            if home_goals + away_goals >= 3:
                over_25 += p

            if home_goals > 0 and away_goals > 0:
                btts += p

    best_score_index = np.unravel_index(
        np.argmax(probabilities),
        probabilities.shape,
    )

    best_score = (
        int(best_score_index[0]),
        int(best_score_index[1]),
    )

    return {
        "home_goals": expected_home,
        "away_goals": expected_away,
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
        "over_25": over_25,
        "btts": btts,
        "best_score": best_score,
        "matrix": pd.DataFrame(
            probabilities,
            index=[f"Хозяева {i}" for i in range(9)],
            columns=[f"Гости {i}" for i in range(9)],
        ),
    }




# --------------------------------------------------
# MULTI-SPORT MODELS
# --------------------------------------------------

def normal_cdf(value, mean=0.0, std=1.0):
    """CDF нормального распределения без внешних зависимостей."""
    if std <= 0:
        raise ValueError("Стандартное отклонение должно быть больше нуля.")
    z = (value - mean) / (std * math.sqrt(2))
    return 0.5 * (1.0 + math.erf(z))


def basketball_prediction(
    expected_a, expected_b, margin_std, total_line
):
    """Оценка победителя и тотала через нормальную модель разницы очков."""
    if margin_std <= 0:
        raise ValueError("Отклонение разницы очков должно быть больше нуля.")

    expected_margin = expected_a - expected_b
    win_a = 1.0 - normal_cdf(0, expected_margin, margin_std)
    win_b = 1.0 - win_a
    expected_total = expected_a + expected_b

    # Приближение: разброс общего тотала задаётся тем же параметром.
    over = 1.0 - normal_cdf(total_line, expected_total, margin_std)
    return {
        "win_a": win_a,
        "win_b": win_b,
        "expected_margin": expected_margin,
        "expected_total": expected_total,
        "over": over,
        "under": 1.0 - over,
    }


def hockey_prediction(expected_a, expected_b, max_goals=10):
    """Двухсторонняя модель Пуассона для хоккейного счёта."""
    if expected_a <= 0 or expected_b <= 0:
        raise ValueError("Ожидаемые голы должны быть больше нуля.")

    matrix = poisson_score_matrix(
        expected_a, expected_b, max_goals=max_goals
    ).to_numpy(dtype=float, copy=True)

    total_probability = float(matrix.sum())
    if not np.isfinite(total_probability) or total_probability <= 0:
        raise ValueError("Не удалось нормализовать матрицу счёта.")
    matrix /= total_probability

    win_a = float(np.tril(matrix, k=-1).sum())
    draw = float(np.trace(matrix))
    win_b = float(np.triu(matrix, k=1).sum())

    # Вероятности тоталов рассчитываются по всем ячейкам матрицы.
    over_4_5 = 0.0
    both_score = 0.0
    for goals_a in range(matrix.shape[0]):
        for goals_b in range(matrix.shape[1]):
            probability = matrix[goals_a, goals_b]
            if goals_a + goals_b >= 5:
                over_4_5 += probability
            if goals_a > 0 and goals_b > 0:
                both_score += probability

    best = np.unravel_index(np.argmax(matrix), matrix.shape)
    return {
        "win_a": win_a,
        "draw": draw,
        "win_b": win_b,
        "over_4_5": over_4_5,
        "both_score": both_score,
        "best_score": (int(best[0]), int(best[1])),
        "matrix": pd.DataFrame(
            matrix,
            index=[f"A: {i}" for i in range(max_goals + 1)],
            columns=[f"B: {i}" for i in range(max_goals + 1)],
        ),
    }


def tennis_prediction(rating_a, rating_b, best_of=3):
    """
    Elo-оценка матча и приближённые вероятности счёта по сетам.
    best_of=3 означает матч до двух выигранных сетов, best_of=5 — до трёх.
    """
    match_probabilities = np.asarray(
        elo_probabilities(rating_a, rating_b), dtype=float
    ).reshape(-1)

    if len(match_probabilities) < 2:
        raise ValueError("Функция Elo должна вернуть две вероятности.")

    match_win_a = float(match_probabilities[0])
    match_win_a = min(max(match_win_a, 0.000001), 0.999999)

    # Подбираем вероятность выигрыша отдельного сета так, чтобы
    # вероятность выигрыша матча соответствовала Elo-оценке.
    target = match_win_a
    low, high = 0.000001, 0.999999
    sets_to_win = 2 if best_of == 3 else 3

    def match_probability_from_set_probability(q):
        if sets_to_win == 2:
            return q * q * (3 - 2 * q)
        return (
            q**3
            + 3 * q**3 * (1 - q)
            + 6 * q**3 * (1 - q)**2
        )

    for _ in range(80):
        middle = (low + high) / 2
        if match_probability_from_set_probability(middle) < target:
            low = middle
        else:
            high = middle

    set_prob_a = (low + high) / 2
    set_prob_b = 1.0 - set_prob_a

    if best_of == 3:
        a_2_0 = set_prob_a**2
        a_2_1 = 2 * set_prob_a**2 * set_prob_b
        b_2_0 = set_prob_b**2
        b_2_1 = 2 * set_prob_b**2 * set_prob_a
        scorelines = {
            "A 2:0": a_2_0,
            "A 2:1": a_2_1,
            "B 0:2": b_2_0,
            "B 1:2": b_2_1,
        }
    else:
        a_3_0 = set_prob_a**3
        a_3_1 = 3 * set_prob_a**3 * set_prob_b
        a_3_2 = 6 * set_prob_a**3 * set_prob_b**2
        b_3_0 = set_prob_b**3
        b_3_1 = 3 * set_prob_b**3 * set_prob_a
        b_3_2 = 6 * set_prob_b**3 * set_prob_a**2
        scorelines = {
            "A 3:0": a_3_0,
            "A 3:1": a_3_1,
            "A 3:2": a_3_2,
            "B 0:3": b_3_0,
            "B 1:3": b_3_1,
            "B 2:3": b_3_2,
        }

    return {
        "win_a": match_win_a,
        "win_b": 1.0 - match_win_a,
        "set_win_a": set_prob_a,
        "set_win_b": set_prob_b,
        "scorelines": scorelines,
        "best_score": max(scorelines, key=scorelines.get),
    }


def table_tennis_prediction(rating_a, rating_b, best_of=5):
    """Elo-based table-tennis match estimate with best-of-5 or best-of-7 scorelines."""
    probs = np.asarray(elo_probabilities(rating_a, rating_b), dtype=float).reshape(-1)
    p_set_a = float(np.clip(probs[0], 0.000001, 0.999999))
    p_set_b = 1.0 - p_set_a
    sets_to_win = 3 if int(best_of) == 5 else 4

    # Probability of winning a best-of-N match, given set-win probability.
    def match_win_probability(p):
        q = 1.0 - p
        return sum(
            math.comb(sets_to_win + k - 1, k) * (p ** sets_to_win) * (q ** k)
            for k in range(sets_to_win)
        )

    p_match_a = match_win_probability(p_set_a)
    p_match_b = 1.0 - p_match_a
    scorelines = {}
    for loser_sets in range(sets_to_win):
        ways = math.comb(sets_to_win + loser_sets - 1, loser_sets)
        scorelines[f"Игрок A {sets_to_win}:{loser_sets}"] = ways * (p_set_a ** sets_to_win) * (p_set_b ** loser_sets)
        scorelines[f"Игрок B {loser_sets}:{sets_to_win}"] = ways * (p_set_b ** sets_to_win) * (p_set_a ** loser_sets)
    return {
        "win_a": p_match_a,
        "win_b": p_match_b,
        "set_win_a": p_set_a,
        "set_win_b": p_set_b,
        "scorelines": scorelines,
        "best_score": max(scorelines, key=scorelines.get),
    }


def table_tennis_matches_frame(matches):
    rows = []
    for item in matches or []:
        home = item.get("homeTeam") or {}
        away = item.get("awayTeam") or {}
        tournament = item.get("tournament") or {}
        hs = item.get("homeScore") or {}
        aws = item.get("awayScore") or {}
        stamp = item.get("startTimestamp")
        try:
            match_time = pd.to_datetime(int(stamp), unit="ms", utc=True).strftime("%d.%m.%Y %H:%M UTC") if stamp else str(item.get("dateEvent", "—"))
        except Exception:
            match_time = str(item.get("dateEvent", "—"))
        tt = item.get("tableTennis") or {}
        rows.append({
            "Дата и время": match_time,
            "Игрок 1": home.get("name", "—"),
            "Игрок 2": away.get("name", "—"),
            "Турнир": tournament.get("name", "—"),
            "Статус": item.get("statusDescription") or item.get("status", "—"),
            "Счёт по партиям": f"{hs.get('current', '—')} : {aws.get('current', '—')}",
            "Формат": f"Best of {tt.get('bestOf')}" if tt.get("bestOf") else "Не указан",
            "ID": item.get("id"),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("Параметры анализа")

    sport = st.selectbox(
        "Вид спорта",
        [
            "Футбол",
            "Баскетбол",
            "Хоккей",
            "Теннис",
            "Киберспорт",
            "Другой",
        ],
    )

    st.info(
        "Футбольные матчи и форма команд загружаются через API-SPORT.ru. ""Баскетбол, хоккей и теннис "
        "получили отдельные модели с ручным вводом исходных параметров."
    )


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
    [
        "Обзор",
        "Анализ события",
        "Загрузка данных",
        "AI-прогноз футбола",
        "Другие виды спорта",
        "Автоданные",
        "API-SPORT.ru",
        "Настольный теннис",
    ]
)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

with tab1:
    st.subheader("Рабочее пространство")

    try:
        df = pd.read_csv("data/matches.csv")
    except Exception:
        df = pd.DataFrame()

    if not df.empty:
        summary = summarize_matches(df)

        a, b, c = st.columns(3)
        a.metric("Матчей в базе", summary["matches"])
        b.metric("Команд / участников", summary["participants"])
        c.metric("Видов спорта", summary["sports"])

        if "sport" in df.columns:
            st.plotly_chart(
                px.histogram(
                    df,
                    x="sport",
                    title="Матчи по видам спорта",
                ),
                use_container_width=True,
            )

        st.dataframe(df.tail(20), use_container_width=True)
    else:
        st.warning(
            "Пока нет исторических данных. "
            "Добавьте CSV на вкладке «Загрузка данных»."
        )


# --------------------------------------------------
# EVENT ANALYSIS
# --------------------------------------------------

with tab2:
    st.subheader("Калькулятор вероятностей")

    col1, col2 = st.columns(2)

    with col1:
        home = st.text_input("Участник A", "Команда А")
        rating_a = st.number_input(
            "Рейтинг участника A (Elo)",
            value=1500,
            step=25,
        )
        odds_a = st.number_input(
            "Коэффициент на A",
            min_value=1.01,
            value=2.10,
            step=0.05,
        )

    with col2:
        away = st.text_input("Участник B", "Команда Б")
        rating_b = st.number_input(
            "Рейтинг участника B (Elo)",
            value=1500,
            step=25,
        )
        odds_b = st.number_input(
            "Коэффициент на B",
            min_value=1.01,
            value=2.10,
            step=0.05,
        )

    if st.button("Рассчитать Elo", type="primary"):
        probs = elo_probabilities(rating_a, rating_b)
        market = implied_probabilities([odds_a, odds_b])
        edges = value_edge(probs, market)

        out = pd.DataFrame({
            "Исход": [home, away],
            "Модель": probs,
            "Рынок без маржи": market,
            "Разница, п.п.": [x * 100 for x in edges],
        })

        st.dataframe(
            out.style.format({
                "Модель": "{:.1%}",
                "Рынок без маржи": "{:.1%}",
                "Разница, п.п.": "{:+.2f}",
            }),
            use_container_width=True,
        )

        st.caption(
            "Elo здесь рассчитывает два исхода. "
            "Для футбольного 1X2 используйте отдельную модель ниже."
        )

    if sport == "Футбол":
        st.divider()
        st.subheader("Демонстрационная матрица голов")

        x, y = st.columns(2)

        lam_a = x.number_input(
            "Ожидаемые голы A",
            min_value=0.1,
            value=1.45,
            step=0.05,
        )

        lam_b = y.number_input(
            "Ожидаемые голы B",
            min_value=0.1,
            value=1.10,
            step=0.05,
        )

        if st.button("Построить матрицу счёта"):
            matrix = poisson_score_matrix(
                lam_a,
                lam_b,
                max_goals=6,
            )

            st.dataframe(
                matrix.style.format("{:.1%}"),
                use_container_width=True,
            )


# --------------------------------------------------
# CSV IMPORT
# --------------------------------------------------

with tab3:
    st.subheader("Импорт исторических матчей")

    st.markdown("""
CSV должен содержать столбцы:

`date,sport,participant_a,participant_b,score_a,score_b`
""")

    uploaded = st.file_uploader(
        "Выберите CSV",
        type=["csv"],
    )

    if uploaded:
        incoming = pd.read_csv(uploaded)

        required = {
            "date",
            "sport",
            "participant_a",
            "participant_b",
            "score_a",
            "score_b",
        }

        missing = required - set(incoming.columns)

        if missing:
            st.error(
                "Не хватает столбцов: "
                + ", ".join(sorted(missing))
            )
        else:
            st.dataframe(
                incoming.head(10),
                use_container_width=True,
            )

            if st.button("Сохранить в локальную базу"):
                from pathlib import Path
                Path("data").mkdir(parents=True, exist_ok=True)
                incoming.to_csv(
                    "data/matches.csv",
                    index=False,
                )
                st.success(
                    f"Сохранено строк: {len(incoming)}"
                )


# --------------------------------------------------
# AI FOOTBALL PREDICTOR
# --------------------------------------------------

with tab4:
    st.header("⚽ AI Football Predictor")

    st.write(
        "Выбери дату, загрузи матчи и выбери предстоящую игру "
        "для анализа последних пяти завершённых матчей каждой команды (запрос истории выполняется по диапазону дат, без параметра last)."
    )

    selected_date = st.date_input(
        "Дата матчей",
        value=date.today(),
        key="ai_match_date",
    )

    if st.button(
        "Загрузить реальные матчи",
        key="load_ai_matches",
    ):
        try:
            fixtures = load_football_matches(
                selected_date.strftime("%Y-%m-%d")
            )

            st.session_state["api_matches"] = fixtures

            st.success(
                f"Получено матчей: {len(fixtures)}"
            )
            if not fixtures:
                st.info(
                    "На выбранную дату API не вернул матчи. "
                    "Попробуй выбрать другую дату — например, ближайший игровой день."
                )

        except Exception as error:
            st.error(f"Ошибка загрузки матчей: {error}")

    fixtures = st.session_state.get("api_matches", [])

    if fixtures:
        match_options = {}

        for match in fixtures:
            home_team = match["teams"]["home"]
            away_team = match["teams"]["away"]

            label = (
                f'{home_team["name"]} — {away_team["name"]} '
                f'| {match["league"]["name"]} '
                f'| ID {match["fixture"]["id"]}'
            )

            match_options[label] = match

        selected_label = st.selectbox(
            "Выбери матч",
            list(match_options.keys()),
        )

        selected_match = match_options[selected_label]

        home_team = selected_match["teams"]["home"]
        away_team = selected_match["teams"]["away"]

        match_status = selected_match["fixture"]["status"]["short"]

        st.write(
            f'**{home_team["name"]} — {away_team["name"]}**'
        )

        if match_status != "NS":
            st.warning(
                "Этот матч уже начался или завершён. "
                "Выбери предстоящий матч со статусом NS."
            )

        if st.button(
            "Рассчитать AI-прогноз",
            type="primary",
            disabled=(match_status != "NS"),
        ):
            try:
                with st.spinner(
                    "Загружаем последние матчи команд..."
                ):
                    # API-SPORT.ru возвращает последние завершённые матчи
                    # команд без необходимости указывать сезон.
                    home_history = load_team_recent_matches(home_team["id"])
                    away_history = load_team_recent_matches(away_team["id"])
                    home_form = calculate_team_form_from_api_sport(home_history)
                    away_form = calculate_team_form_from_api_sport(away_history)

                    prediction = calculate_football_prediction(
                        home_form,
                        away_form,
                    )

                    # Сохраняем прогноз до начала матча; повторный расчёт
                    # не перезаписывает первоначальную оценку.
                    match_id = selected_match["fixture"].get("id")
                    if match_id is not None:
                        saved_new = save_prediction_record({
                            "match_id": str(match_id),
                            "match_date": selected_match["fixture"].get("date", ""),
                            "home_team": home_team["name"],
                            "away_team": away_team["name"],
                            "p_home": prediction["home_win"],
                            "p_draw": prediction["draw"],
                            "p_away": prediction["away_win"],
                            "expected_home": prediction["home_goals"],
                            "expected_away": prediction["away_goals"],
                            "pred_home_goals": prediction["best_score"][0],
                            "pred_away_goals": prediction["best_score"][1],
                            "over_25": prediction["over_25"],
                            "btts": prediction["btts"],
                            "best_score": f'{prediction["best_score"][0]}:{prediction["best_score"][1]}',
                            "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                            "actual_home": np.nan,
                            "actual_away": np.nan,
                            "actual_outcome": "",
                            "settled_at_utc": "",
                        })
                        if saved_new:
                            st.session_state["last_prediction_saved"] = str(match_id)

                st.success("Расчёт прогноза завершён")
                if st.session_state.get("last_prediction_saved") == str(selected_match["fixture"].get("id")):
                    st.info("Прогноз сохранён в журнал до начала матча. Повторный расчёт не заменит первоначальную запись.")

                st.subheader("Вероятности исходов")

                p1, px, p2 = st.columns(3)

                p1.metric(
                    "Победа хозяев",
                    f'{prediction["home_win"]:.1%}',
                )

                px.metric(
                    "Ничья",
                    f'{prediction["draw"]:.1%}',
                )

                p2.metric(
                    "Победа гостей",
                    f'{prediction["away_win"]:.1%}',
                )

                st.subheader("Ожидаемые голы")

                g1, g2 = st.columns(2)

                g1.metric(
                    home_team["name"],
                    f'{prediction["home_goals"]:.2f}',
                )

                g2.metric(
                    away_team["name"],
                    f'{prediction["away_goals"]:.2f}',
                )

                st.subheader("Дополнительные вероятности")

                v1, v2, v3 = st.columns(3)

                v1.metric(
                    "Тотал больше 2.5",
                    f'{prediction["over_25"]:.1%}',
                )

                v2.metric(
                    "Обе забьют",
                    f'{prediction["btts"]:.1%}',
                )

                v3.metric(
                    "Наиболее вероятный счёт",
                    (
                        f'{prediction["best_score"][0]} : '
                        f'{prediction["best_score"][1]}'
                    ),
                )

                st.subheader("Последняя форма команд")

                f1, f2 = st.columns(2)

                f1.write(f'**{home_team["name"]}**')
                f1.write(
                    "Последние результаты: "
                    + " — ".join(home_form["results"])
                )
                f1.write(
                    f'Забито в среднем: {home_form["gf_avg"]:.2f}'
                )
                f1.write(
                    f'Пропущено в среднем: {home_form["ga_avg"]:.2f}'
                )

                f2.write(f'**{away_team["name"]}**')
                f2.write(
                    "Последние результаты: "
                    + " — ".join(away_form["results"])
                )
                f2.write(
                    f'Забито в среднем: {away_form["gf_avg"]:.2f}'
                )
                f2.write(
                    f'Пропущено в среднем: {away_form["ga_avg"]:.2f}'
                )

                st.subheader("Домашняя и выездная форма")
                split1, split2 = st.columns(2)
                with split1:
                    st.markdown(f'**{home_team["name"]} — дома**')
                    if home_form.get("home_matches", 0):
                        st.write(f'Матчей: {home_form["home_matches"]}; забито в среднем: {home_form["home_gf_avg"]:.2f}; пропущено: {home_form["home_ga_avg"]:.2f}')
                    else:
                        st.info("В последних матчах нет домашних игр для отдельного расчёта.")
                with split2:
                    st.markdown(f'**{away_team["name"]} — в гостях**')
                    if away_form.get("away_matches", 0):
                        st.write(f'Матчей: {away_form["away_matches"]}; забито в среднем: {away_form["away_gf_avg"]:.2f}; пропущено: {away_form["away_ga_avg"]:.2f}')
                    else:
                        st.info("В последних матчах нет выездных игр для отдельного расчёта.")

                sample_size = min(home_form["matches"], away_form["matches"])
                if sample_size >= 8:
                    st.success(f"Объём данных: хороший — по {home_form['matches']} и {away_form['matches']} матчей. Это оценка полноты выборки, а не гарантия точности прогноза.")
                elif sample_size >= 4:
                    st.warning(f"Объём данных: ограниченный — по {home_form['matches']} и {away_form['matches']} матчей. Прогноз следует считать ориентировочным.")
                else:
                    st.warning(f"Мало данных: по {home_form['matches']} и {away_form['matches']} матчей. Надёжность оценки низкая.")

                st.subheader("Последние матчи команд (до 10)")
                history_col1, history_col2 = st.columns(2)
                with history_col1:
                    st.markdown(f"**{home_team['name']}**")
                    home_history_frame = api_sport_ru_history_table(
                        home_history, home_team["name"]
                    )
                    if not home_history_frame.empty:
                        st.dataframe(home_history_frame, hide_index=True, use_container_width=True)
                    else:
                        st.info("API вернул статистику формы, но не передал отдельные поля соперника/даты для таблицы.")
                    with st.expander("Исходные данные истории хозяев"):
                        st.json(home_history)
                with history_col2:
                    st.markdown(f"**{away_team['name']}**")
                    away_history_frame = api_sport_ru_history_table(
                        away_history, away_team["name"]
                    )
                    if not away_history_frame.empty:
                        st.dataframe(away_history_frame, hide_index=True, use_container_width=True)
                    else:
                        st.info("API вернул статистику формы, но не передал отдельные поля соперника/даты для таблицы.")
                    with st.expander("Исходные данные истории гостей"):
                        st.json(away_history)

                st.subheader("Матрица вероятностей счёта")

                st.dataframe(
                    prediction["matrix"].style.format("{:.1%}"),
                    use_container_width=True,
                )

                st.caption(
                    "Модель использует средние голы последних "
                    "завершённых матчей и независимое распределение "
                    "Пуассона. Это экспериментальная базовая модель, "
                    "не гарантия результата. Она пока не учитывает "
                    "составы, травмы, силу соперников и качество лиг."
                )

            except Exception as error:
                st.error(
                    f"Не удалось рассчитать прогноз: {error}"
                )

    else:
        st.info(
            "Сначала выбери дату и нажми "
            "«Загрузить реальные матчи»."
        )

    # Журнал прогнозов и ручная фиксация фактических результатов.
    st.divider()
    st.subheader("Журнал прогнозов и проверка качества")
    log_df = load_prediction_log()
    if log_df.empty:
        st.info("Журнал пока пуст. Рассчитай прогноз для предстоящего матча — он будет сохранён автоматически до начала игры.")
    else:
        pending_df = log_df[log_df["actual_home"].isna()]
        settled_df = log_df[log_df["actual_home"].notna()].copy()
        m1, m2, m3 = st.columns(3)
        m1.metric("Сохранено прогнозов", len(log_df))
        m2.metric("Матчей завершено и внесено", len(settled_df))
        m3.metric("Ожидают результата", len(pending_df))

        if not pending_df.empty:
            st.markdown("**Внести фактический счёт завершившегося матча**")
            pending_options = {
                f'{row["match_date"]} | {row["home_team"]} — {row["away_team"]} | ID {row["match_id"]}': str(row["match_id"])
                for _, row in pending_df.iterrows()
            }
            chosen_pending_label = st.selectbox("Матч без результата", list(pending_options.keys()), key="eval_pending_match")
            chosen_pending_id = pending_options[chosen_pending_label]
            actual1, actual2 = st.columns(2)
            with actual1:
                actual_home_goals = st.number_input("Голы хозяев", min_value=0, max_value=30, value=0, step=1, key="eval_actual_home")
            with actual2:
                actual_away_goals = st.number_input("Голы гостей", min_value=0, max_value=30, value=0, step=1, key="eval_actual_away")
            if st.button("Сохранить фактический результат", type="primary", key="save_actual_result"):
                try:
                    save_actual_result(chosen_pending_id, actual_home_goals, actual_away_goals)
                    st.success("Результат сохранён. Метрики качества обновятся.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Не удалось сохранить результат: {error}")

        if not settled_df.empty:
            def actual_class(row):
                if row["actual_home"] > row["actual_away"]:
                    return "home"
                if row["actual_home"] == row["actual_away"]:
                    return "draw"
                return "away"
            settled_df["actual_outcome_calc"] = settled_df.apply(actual_class, axis=1)
            settled_df["predicted_outcome"] = settled_df[["p_home", "p_draw", "p_away"]].astype(float).idxmax(axis=1).map({"p_home":"home", "p_draw":"draw", "p_away":"away"})
            settled_df["исход угадан"] = settled_df["predicted_outcome"] == settled_df["actual_outcome_calc"]
            accuracy = float(settled_df["исход угадан"].mean())
            brier_values = (
                (settled_df["p_home"].astype(float) - (settled_df["actual_outcome_calc"] == "home").astype(float)) ** 2
                + (settled_df["p_draw"].astype(float) - (settled_df["actual_outcome_calc"] == "draw").astype(float)) ** 2
                + (settled_df["p_away"].astype(float) - (settled_df["actual_outcome_calc"] == "away").astype(float)) ** 2
            )
            brier = float(brier_values.mean())
            exact_score = float(((settled_df["pred_home_goals"].astype(int) == settled_df["actual_home"].astype(int)) & (settled_df["pred_away_goals"].astype(int) == settled_df["actual_away"].astype(int))).mean())
            k1, k2, k3 = st.columns(3)
            k1.metric("Точность исхода 1X2", f"{accuracy:.1%}")
            k2.metric("Brier Score (меньше лучше)", f"{brier:.3f}")
            k3.metric("Угадан точный счёт", f"{exact_score:.1%}")
            st.caption("Метрики предварительные и становятся содержательнее на большой выборке. Для первичной оценки желательно не менее 20–50 завершённых матчей.")
            display_cols = ["match_date", "home_team", "away_team", "p_home", "p_draw", "p_away", "actual_home", "actual_away", "исход угадан"]
            st.dataframe(settled_df[display_cols].rename(columns={"match_date":"Дата", "home_team":"Хозяева", "away_team":"Гости", "p_home":"P(1)", "p_draw":"P(X)", "p_away":"P(2)", "actual_home":"Голы хозяев", "actual_away":"Голы гостей"}), hide_index=True, use_container_width=True)

        st.markdown("**Все сохранённые прогнозы**")
        st.dataframe(log_df, hide_index=True, use_container_width=True)
        st.download_button("Скачать журнал CSV", data=log_df.to_csv(index=False).encode("utf-8-sig"), file_name="prediction_log.csv", mime="text/csv")


# --------------------------------------------------
# BASKETBALL / HOCKEY / TENNIS
# --------------------------------------------------

with tab5:
    st.header("🏀🏒🎾 Аналитика других видов спорта")
    st.write(
        "Здесь доступны отдельные базовые модели для баскетбола, "
        "хоккея и тенниса. Вводимые значения — исходные оценки пользователя, "
        "а не автоматически загруженная статистика."
    )

    selected_sport = st.selectbox(
        "Выбери дисциплину",
        ["Баскетбол", "Хоккей", "Теннис"],
        key="multisport_kind",
    )

    name_a_col, name_b_col = st.columns(2)
    with name_a_col:
        participant_a = st.text_input(
            "Участник A", "Участник A", key="multi_name_a"
        )
    with name_b_col:
        participant_b = st.text_input(
            "Участник B", "Участник B", key="multi_name_b"
        )

    if selected_sport == "Баскетбол":
        st.subheader("Модель баскетбольного матча")
        st.caption(
            "Оценка основана на ожидаемых очках и стандартном отклонении "
            "разницы. Для более точной модели позже подключим темп, "
            "offensive/defensive rating и составы."
        )
        c1, c2 = st.columns(2)
        with c1:
            points_a = st.number_input(
                f"Ожидаемые очки: {participant_a}",
                min_value=1.0, max_value=200.0,
                value=110.0, step=1.0, key="basket_points_a"
            )
        with c2:
            points_b = st.number_input(
                f"Ожидаемые очки: {participant_b}",
                min_value=1.0, max_value=200.0,
                value=106.0, step=1.0, key="basket_points_b"
            )
        c3, c4 = st.columns(2)
        with c3:
            margin_std = st.number_input(
                "Стандартное отклонение разницы очков",
                min_value=1.0, max_value=40.0,
                value=12.0, step=0.5, key="basket_std"
            )
        with c4:
            total_line = st.number_input(
                "Линия общего тотала",
                min_value=50.0, max_value=300.0,
                value=215.5, step=0.5, key="basket_total"
            )

        if st.button(
            "Рассчитать баскетбольный прогноз",
            type="primary", key="run_basketball"
        ):
            try:
                result = basketball_prediction(
                    points_a, points_b, margin_std, total_line
                )
                left, right = st.columns(2)
                left.metric(
                    f"Победа: {participant_a}",
                    f'{result["win_a"]:.1%}'
                )
                right.metric(
                    f"Победа: {participant_b}",
                    f'{result["win_b"]:.1%}'
                )
                x, y, z = st.columns(3)
                x.metric("Ожидаемая разница", f'{result["expected_margin"]:+.1f}')
                y.metric("Ожидаемый тотал", f'{result["expected_total"]:.1f}')
                z.metric(f"Тотал больше {total_line:g}", f'{result["over"]:.1%}')
                st.metric(f"Тотал меньше {total_line:g}", f'{result["under"]:.1%}')
            except Exception as error:
                st.error(f"Ошибка расчёта: {error}")

    elif selected_sport == "Хоккей":
        st.subheader("Модель хоккейного матча")
        st.caption(
            "Для хоккея используется распределение Пуассона по ожидаемым "
            "голам. Ничья показана для основного времени; овертайм и буллиты "
            "пока не моделируются отдельно."
        )
        c1, c2 = st.columns(2)
        with c1:
            goals_a = st.number_input(
                f"Ожидаемые голы: {participant_a}",
                min_value=0.1, max_value=10.0,
                value=3.1, step=0.1, key="hockey_goals_a"
            )
        with c2:
            goals_b = st.number_input(
                f"Ожидаемые голы: {participant_b}",
                min_value=0.1, max_value=10.0,
                value=2.7, step=0.1, key="hockey_goals_b"
            )

        if st.button(
            "Рассчитать хоккейный прогноз",
            type="primary", key="run_hockey"
        ):
            try:
                result = hockey_prediction(goals_a, goals_b)
                x, y, z = st.columns(3)
                x.metric(f"Победа {participant_a}", f'{result["win_a"]:.1%}')
                y.metric("Ничья", f'{result["draw"]:.1%}')
                z.metric(f"Победа {participant_b}", f'{result["win_b"]:.1%}')
                x, y, z = st.columns(3)
                x.metric("Тотал больше 4.5", f'{result["over_4_5"]:.1%}')
                y.metric("Обе забьют", f'{result["both_score"]:.1%}')
                z.metric("Самый вероятный счёт", f'{result["best_score"][0]} : {result["best_score"][1]}')
                st.subheader("Матрица вероятностей счёта")
                st.dataframe(
                    result["matrix"].style.format("{:.1%}"),
                    use_container_width=True
                )
            except Exception as error:
                st.error(f"Ошибка расчёта: {error}")

    elif selected_sport == "Теннис":
        st.subheader("Elo-модель теннисного матча")
        st.caption(
            "Вероятность матча рассчитывается по Elo. Вероятности точного "
            "счёта по сетам — приближение, полученное из вероятности победы "
            "в матче; статистика подачи и приёма пока не учитывается."
        )
        c1, c2 = st.columns(2)
        with c1:
            tennis_rating_a = st.number_input(
                f"Elo-рейтинг: {participant_a}",
                min_value=500, max_value=3000,
                value=1600, step=25, key="tennis_elo_a"
            )
        with c2:
            tennis_rating_b = st.number_input(
                f"Elo-рейтинг: {participant_b}",
                min_value=500, max_value=3000,
                value=1550, step=25, key="tennis_elo_b"
            )
        best_of = st.radio(
            "Формат матча",
            options=[3, 5],
            format_func=lambda value: (
                "До 2 выигранных сетов (Best of 3)"
                if value == 3 else
                "До 3 выигранных сетов (Best of 5)"
            ),
            horizontal=True,
            key="tennis_best_of"
        )

        if st.button(
            "Рассчитать теннисный прогноз",
            type="primary", key="run_tennis"
        ):
            try:
                result = tennis_prediction(
                    tennis_rating_a, tennis_rating_b, best_of
                )
                x, y = st.columns(2)
                x.metric(f"Победа {participant_a}", f'{result["win_a"]:.1%}')
                y.metric(f"Победа {participant_b}", f'{result["win_b"]:.1%}')
                x, y = st.columns(2)
                x.metric(
                    f"Победа в сете: {participant_a}",
                    f'{result["set_win_a"]:.1%}'
                )
                y.metric(
                    f"Победа в сете: {participant_b}",
                    f'{result["set_win_b"]:.1%}'
                )
                st.subheader("Вероятности точного счёта по сетам")
                score_df = pd.DataFrame(
                    [
                        {"Счёт": score, "Вероятность": probability}
                        for score, probability in result["scorelines"].items()
                    ]
                ).sort_values("Вероятность", ascending=False)
                st.dataframe(
                    score_df.style.format({"Вероятность": "{:.1%}"}),
                    use_container_width=True
                )
                st.success(f'Наиболее вероятный счёт: {result["best_score"]}')
            except Exception as error:
                st.error(f"Ошибка расчёта: {error}")

    st.divider()
    st.caption(
        "Важно: модели экспериментальные. Они не являются гарантией "
        "результата и не должны использоваться как единственное основание "
        "для финансовых решений. Для автоматических прогнозов на основе "
        "реальной статистики потребуется подключить соответствующие API "
        "для каждого вида спорта."
    )


# --------------------------------------------------
# AUTOMATIC DATA TAB
# --------------------------------------------------

with tab6:
    st.header("📡 Автоматическая загрузка матчей и статистики")
    st.caption(
        "Расписание и доступные данные загружаются напрямую из спортивных API. "
        "Доступность отдельных статистических полей зависит от лиги и тарифа API."
    )
    auto_sport = st.selectbox(
        "Вид спорта для загрузки",
        ["Баскетбол", "Хоккей", "Теннис"],
        key="auto_data_sport",
    )

    if auto_sport in ("Баскетбол", "Хоккей"):
        auto_date = st.date_input(
            "Дата матчей",
            value=date.today(),
            key="auto_data_date",
        )
        if st.button("Загрузить расписание", type="primary", key="auto_load_games"):
            try:
                with st.spinner("Получаем матчи из API-Sports..."):
                    date_text = auto_date.strftime("%Y-%m-%d")
                    if auto_sport == "Баскетбол":
                        auto_matches = load_basketball_games(date_text)
                    else:
                        auto_matches = load_hockey_games(date_text)
                st.session_state["auto_matches"] = auto_matches
                st.session_state["auto_matches_sport"] = auto_sport
                st.success(f"Получено матчей: {len(auto_matches)}")
                if not auto_matches:
                    st.info(
                        "На эту дату API не вернул матчей. "
                        "Проверь другую дату. Если хоккей загружается, а баскетбол нет, "
                        "убедись, что бесплатный доступ Basketball активирован в кабинете API-Sports."
                    )
            except Exception as error:
                st.error(f"Не удалось загрузить матчи: {error}")

        auto_matches = st.session_state.get("auto_matches", [])
        stored_sport = st.session_state.get("auto_matches_sport")
        if auto_matches and stored_sport == auto_sport:
            auto_df = records_to_frame(auto_matches)
            st.subheader("Расписание / результаты")
            st.dataframe(auto_df, use_container_width=True, hide_index=True)

            def _extract_game_id(item):
                """Find a match ID in common and nested API-Sports response shapes."""
                if not isinstance(item, dict):
                    return None

                id_keys = ("game_id", "gameId", "fixture_id", "fixtureId",
                           "match_id", "matchId", "event_id", "eventId", "id")

                def as_int(value):
                    if value is None or isinstance(value, bool):
                        return None
                    try:
                        # API identifiers are numeric; reject arbitrary labels.
                        text = str(value).strip()
                        return int(text) if text.isdigit() else None
                    except (TypeError, ValueError):
                        return None

                # First inspect explicit match/event containers, avoiding team/player IDs.
                for parent_key in ("game", "fixture", "match", "event", "data"):
                    parent = item.get(parent_key)
                    if isinstance(parent, dict):
                        for key in id_keys:
                            found = as_int(parent.get(key))
                            if found is not None:
                                return found

                # Then inspect identifiers on the record itself.
                for key in id_keys:
                    found = as_int(item.get(key))
                    if found is not None:
                        return found

                # Finally walk nested objects, but only under event-like keys.
                for parent_key in ("game", "fixture", "match", "event", "data"):
                    parent = item.get(parent_key)
                    if isinstance(parent, dict):
                        for key in ("game", "fixture", "match", "event"):
                            nested = parent.get(key)
                            if isinstance(nested, dict):
                                for id_key in id_keys:
                                    found = as_int(nested.get(id_key))
                                    if found is not None:
                                        return found
                return None

            def _game_label(item):
                game = item.get("game") or item.get("fixture") or item.get("match") or item.get("event") or {}
                teams = item.get("teams", {})
                if not isinstance(teams, dict):
                    teams = {}
                home_data = teams.get("home") or item.get("home") or {}
                away_data = teams.get("away") or item.get("away") or {}
                home = home_data.get("name", home_data.get("team", "Команда A")) if isinstance(home_data, dict) else str(home_data)
                away = away_data.get("name", away_data.get("team", "Команда B")) if isinstance(away_data, dict) else str(away_data)
                status_data = game.get("status", {}) if isinstance(game, dict) else {}
                status = status_data.get("long", status_data.get("short", "")) if isinstance(status_data, dict) else str(status_data)
                game_id = _extract_game_id(item)
                return f"{home} — {away} | {status} | ID {game_id}"

            valid_matches = [
                item for item in auto_matches
                if isinstance(item, dict) and _extract_game_id(item) is not None
            ]
            if valid_matches:
                chosen = st.selectbox(
                    "Выбери матч для подробных данных",
                    valid_matches,
                    format_func=_game_label,
                    key=f"auto_selected_game_{auto_sport}",
                )
                game_id = _extract_game_id(chosen)
                if auto_sport == "Баскетбол":
                    if st.button("Загрузить статистику команд", key="auto_basket_stats"):
                        try:
                            stats = load_basketball_game_stats(game_id)
                            st.session_state["auto_game_details"] = stats
                            st.session_state["auto_game_details_sport"] = auto_sport
                        except Exception as error:
                            st.error(f"Не удалось получить статистику: {error}")
                    if (
                        st.session_state.get("auto_game_details") is not None
                        and st.session_state.get("auto_game_details_sport") == auto_sport
                    ):
                        st.subheader("Статистика команд")
                        st.dataframe(
                            records_to_frame(st.session_state["auto_game_details"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                else:
                    if st.button("Загрузить события матча", key="auto_hockey_events"):
                        try:
                            events = load_hockey_game_events(game_id)
                            st.session_state["auto_game_details"] = events
                            st.session_state["auto_game_details_sport"] = auto_sport
                        except Exception as error:
                            st.error(f"Не удалось получить события: {error}")
                    if (
                        st.session_state.get("auto_game_details") is not None
                        and st.session_state.get("auto_game_details_sport") == auto_sport
                    ):
                        st.subheader("События матча")
                        st.dataframe(
                            records_to_frame(st.session_state["auto_game_details"]),
                            use_container_width=True,
                            hide_index=True,
                        )
            else:
                st.warning("Матчи получены, но в их ответе не найден числовой ID события. "
                           "Проверь структуру ответа API ниже и пришли скриншот — "
                           "по нему можно точно настроить извлечение ID.")
                with st.expander("Показать исходный ответ API (диагностика)"):
                    st.code(json.dumps(auto_matches[:3], ensure_ascii=False, indent=2)[:12000], language="json")

    else:
        tennis_status = st.radio(
            "Какие матчи показать",
            ["upcoming", "live"],
            format_func=lambda value: (
                "Предстоящие" if value == "upcoming" else "Идут сейчас"
            ),
            horizontal=True,
            key="auto_tennis_status",
        )
        if st.button("Загрузить теннисные матчи", type="primary", key="auto_load_tennis"):
            try:
                with st.spinner("Получаем теннисные матчи..."):
                    tennis_matches = load_tennis_matches(tennis_status)
                st.session_state["auto_tennis_matches"] = tennis_matches
                tennis_count = (
                    len(tennis_matches)
                    if isinstance(tennis_matches, list)
                    else (1 if tennis_matches else 0)
                )
                st.success(f"Получено записей: {tennis_count}")
                if tennis_count == 0:
                    st.info(
                        "Сервис не вернул матчи с выбранным фильтром. "
                        "Для режима «Идут сейчас» это нормально, если в данный момент нет live-матчей."
                    )
            except Exception as error:
                st.error(f"Не удалось загрузить теннисные матчи: {error}")
        tennis_matches = st.session_state.get("auto_tennis_matches", [])
        if tennis_matches:
            st.subheader("Теннисное расписание / live-счёт")
            st.dataframe(
                records_to_frame(tennis_matches),
                use_container_width=True,
                hide_index=True,
            )
        st.info(
            "Теннис подключается через отдельный сервис Live Tennis API. "
            "Бесплатный ключ даёт доступ к предстоящим и live-матчам; "
            "расширенная статистика матча зависит от уровня подписки."
        )

    st.divider()
    st.markdown(
        "**Настройка ключей:** добавь ключи в `.streamlit/secrets.toml`. "
        "Не публикуй этот файл и не отправляй API-ключи в открытый чат."
    )
    st.code(
        'API_FOOTBALL_KEY = "твой_ключ_API_Football"\n'
        'API_SPORTS_KEY = "твой_ключ_API_Sports"\n'
        'LIVETENNISAPI_KEY = "твой_ключ_Live_Tennis_API"',
        language="toml",
    )

# --------------------------------------------------
# UNIFIED API-SPORT.RU
# --------------------------------------------------

with tab7:
    st.header("🌐 Единый источник спортивных данных — API-SPORT.ru")
    st.caption(
        "Загрузка расписания и результатов через один API для футбола, "
        "баскетбола, хоккея, тенниса и настольного тенниса."
    )
    api_sport_name_to_slug = {
        "Футбол": "football",
        "Баскетбол": "basketball",
        "Хоккей": "ice-hockey",
        "Теннис": "tennis",
        "Настольный теннис": "table-tennis",
    }
    chosen_api_sport = st.selectbox(
        "Вид спорта",
        list(api_sport_name_to_slug.keys()),
        key="api_sport_ru_kind",
    )
    api_sport_date = st.date_input(
        "Дата матчей",
        value=date.today(),
        key="api_sport_ru_date",
    )
    if st.button(
        "Загрузить матчи из API-SPORT.ru",
        type="primary",
        key="api_sport_ru_load",
    ):
        try:
            with st.spinner("Подключаемся к API-SPORT.ru..."):
                api_sport_records = api_sport_ru_matches(
                    api_sport_name_to_slug[chosen_api_sport],
                    api_sport_date.strftime("%Y-%m-%d"),
                )
            st.session_state["api_sport_ru_records"] = api_sport_records
            st.session_state["api_sport_ru_sport"] = chosen_api_sport
            st.success(f"Получено матчей: {len(api_sport_records)}")
        except Exception as error:
            st.error(f"Не удалось загрузить данные API-SPORT.ru: {error}")

    stored_api_sport = st.session_state.get("api_sport_ru_sport")
    stored_api_records = st.session_state.get("api_sport_ru_records", [])
    if stored_api_sport == chosen_api_sport and stored_api_records:
        st.subheader("Матчи и доступные данные")
        st.dataframe(
            api_sport_ru_records_to_frame(stored_api_records),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Показать исходный ответ API (диагностика)"):
            st.code(
                json.dumps(stored_api_records[:3], ensure_ascii=False, indent=2)[:15000],
                language="json",
            )
    elif stored_api_sport == chosen_api_sport and not stored_api_records:
        st.info("На выбранную дату API-SPORT.ru не вернул матчей.")

    st.caption(
        "Ключ API хранится локально в .streamlit/secrets.toml. "
        "Не вставляй его в код и не отправляй в чат."
    )



# --------------------------------------------------
# TABLE TENNIS — API-SPORT.RU + BASELINE MODEL
# --------------------------------------------------
with tab8:
    st.header("🏓 Настольный теннис — матчи и прогноз")
    st.caption(
        "Матчи загружаются из API-SPORT.ru (table-tennis). Первая версия прогноза "
        "использует Elo-рейтинги, которые можно задать вручную; автоматическая "
        "история формы игроков будет следующим этапом после проверки доступности данных."
    )
    tt_date = st.date_input("Дата матчей", value=date.today(), key="tt_date")
    if st.button("Загрузить матчи настольного тенниса", type="primary", key="tt_load"):
        try:
            with st.spinner("Загружаем настольный теннис из API-SPORT.ru..."):
                records = api_sport_ru_matches("table-tennis", tt_date.strftime("%Y-%m-%d"))
            st.session_state["tt_matches"] = records
            st.session_state["tt_matches_date"] = tt_date.isoformat()
            st.success(f"Получено матчей: {len(records)}")
        except Exception as error:
            st.error(f"Не удалось загрузить матчи: {error}")

    tt_records = st.session_state.get("tt_matches", [])
    if tt_records:
        st.subheader("Расписание и результаты")
        st.dataframe(table_tennis_matches_frame(tt_records), use_container_width=True, hide_index=True)
        valid_tt = [m for m in tt_records if isinstance(m, dict) and m.get("id") is not None]
        if valid_tt:
            def tt_label(m):
                h = (m.get("homeTeam") or {}).get("name", "Игрок 1")
                a = (m.get("awayTeam") or {}).get("name", "Игрок 2")
                return f"{h} — {a} | ID {m.get('id')}"
            chosen_tt = st.selectbox("Выбери матч для прогноза", valid_tt, format_func=tt_label, key="tt_selected_match")
            home_name = (chosen_tt.get("homeTeam") or {}).get("name", "Игрок 1")
            away_name = (chosen_tt.get("awayTeam") or {}).get("name", "Игрок 2")
            st.subheader("Оценка силы игроков")
            st.info("Пока нет подтверждённой автоматической истории рейтингов для игроков. До подключения такой истории Elo задаётся вручную; не считай этот прогноз обученным на последних матчах.")
            c1, c2 = st.columns(2)
            with c1:
                elo_a = st.number_input(f"Elo: {home_name}", min_value=500, max_value=3000, value=1500, step=25, key="tt_elo_a")
            with c2:
                elo_b = st.number_input(f"Elo: {away_name}", min_value=500, max_value=3000, value=1500, step=25, key="tt_elo_b")
            best_of = st.radio("Формат матча", [5, 7], format_func=lambda n: f"До {3 if n == 5 else 4} выигранных партий (Best of {n})", horizontal=True, key="tt_best_of")
            if st.button("Рассчитать прогноз настольного тенниса", type="primary", key="tt_predict"):
                result = table_tennis_prediction(elo_a, elo_b, best_of)
                a, b = st.columns(2)
                a.metric(f"Победа {home_name}", f"{result['win_a']:.1%}")
                b.metric(f"Победа {away_name}", f"{result['win_b']:.1%}")
                a, b = st.columns(2)
                a.metric(f"Победа в партии: {home_name}", f"{result['set_win_a']:.1%}")
                b.metric(f"Победа в партии: {away_name}", f"{result['set_win_b']:.1%}")
                st.metric("Наиболее вероятный счёт по партиям", result["best_score"])
                score_df = pd.DataFrame([{"Счёт серии": k, "Вероятность": v} for k, v in result["scorelines"].items()]).sort_values("Вероятность", ascending=False)
                st.dataframe(score_df.style.format({"Вероятность": "{:.1%}"}), use_container_width=True, hide_index=True)
    elif st.session_state.get("tt_matches") == []:
        st.info("На выбранную дату матчей не найдено. Попробуй другую дату.")
