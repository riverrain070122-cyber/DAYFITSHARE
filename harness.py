import math

ALLOWED_TOOLS = {
    "search_travel_docs",
    "filter_spots",
    "optimize_itinerary",
    "build_schedule_table",
    "draw_budget_chart",
}
MAX_STEPS = 8
TOOL_DEPENDENCIES = {
    "search_travel_docs": set(),
    "filter_spots": set(),
    "optimize_itinerary": {"candidates", "docs"},
    "build_schedule_table": {"plans"},
    "draw_budget_chart": {"plans"},
}

def validate_inputs(city, budget, count, preferences="", indoor_only=False,
                    exclude="", max_hours=10):
    if city not in {"서울", "부산", "대전"}:
        raise ValueError("여행 지역을 서울·부산·대전 중에서 선택해 주세요.")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(float(budget)):
        raise ValueError("예산을 숫자로 입력해 주세요.")
    if budget < 10_000 or budget > 120_000:
        raise ValueError("예산은 10,000원부터 120,000원까지 입력해 주세요.")
    if isinstance(count, bool) or not isinstance(count, int) or count < 4 or count > 6:
        raise ValueError("방문 장소 수는 4~6개로 선택해 주세요.")
    if isinstance(max_hours, bool) or not isinstance(max_hours, (int, float)) or not math.isfinite(float(max_hours)):
        raise ValueError("일정 시간 한도를 숫자로 입력해 주세요.")
    if max_hours < 5 or max_hours > 14:
        raise ValueError("일정 시간 한도는 5~14시간으로 입력해 주세요.")
    if not isinstance(preferences, str) or len(preferences) > 100:
        raise ValueError("선호 키워드는 100자 이내로 입력해 주세요.")
    if not isinstance(exclude, str) or len(exclude) > 200:
        raise ValueError("제외 키워드는 200자 이내로 입력해 주세요.")
    if not isinstance(indoor_only, bool):
        raise ValueError("실내 장소 선택값이 올바르지 않습니다.")
    return True

def check_permission(tool_name):
    return isinstance(tool_name, str) and tool_name in ALLOWED_TOOLS

def missing_dependencies(tool_name, state):
    return TOOL_DEPENDENCIES.get(tool_name, set()) - set(state)

def record(log, step, thought, action, observation):
    log.append({
        "단계": step,
        "판단": str(thought)[:240],
        "도구": str(action)[:80],
        "관찰": str(observation)[:500],
    })
