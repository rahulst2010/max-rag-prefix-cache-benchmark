import json

from common import DATA

TOPICS = {
    "lockdown": [
        "How did people react to the lockdown?",
        "What were people saying about staying at home during lockdown?",
        "How did the lockdown affect daily life?",
        "What did people think about the stay-at-home orders?",
        "How are people coping with lockdown restrictions?",
    ],
    "masks": [
        "What did people say about wearing masks?",
        "How did people feel about mask mandates?",
        "What was the public opinion on face coverings?",
        "Were people supportive of wearing masks in public?",
        "What debates came up about masks?",
    ],
    "vaccine": [
        "What were people saying about a COVID-19 vaccine?",
        "How did people feel about vaccine development?",
        "What hopes did people express about a vaccine?",
        "What concerns did people raise about a future vaccine?",
        "What was the discussion around vaccine trials?",
    ],
    "grocery": [
        "How did the pandemic affect grocery shopping?",
        "What did people say about panic buying in stores?",
        "What problems did supermarkets face during the outbreak?",
        "How did shopping habits change during the pandemic?",
        "What did people tweet about empty shelves?",
    ],
    "schools": [
        "How did the pandemic affect schools and students?",
        "What did people say about school closures?",
        "How did parents handle online learning?",
        "What concerns were raised about reopening schools?",
        "How did students cope with remote classes?",
    ],
    "work_from_home": [
        "How did people adapt to working from home?",
        "What did people say about remote work?",
        "What challenges came with working from home?",
        "How did the pandemic change the workplace?",
        "What did employees tweet about home offices?",
    ],
    "hospitals": [
        "What did people say about hospitals and ICU capacity?",
        "How were healthcare workers coping?",
        "What was being said about patients in intensive care?",
        "What measures supported COVID-19 patients in hospitals?",
        "How did people thank frontline medical staff?",
    ],
    "testing": [
        "What did people say about COVID-19 testing?",
        "How did people feel about testing availability?",
        "What were the concerns about test results and delays?",
        "What was the discussion around testing and tracing?",
        "How did people talk about getting tested?",
    ],
    "economy": [
        "How did the pandemic affect jobs and the economy?",
        "What did people say about unemployment during the outbreak?",
        "How were small businesses affected by the crisis?",
        "What worries did people express about the economy?",
        "What did people tweet about financial hardship?",
    ],
    "mental_health": [
        "How did isolation affect people emotionally?",
        "What did people say about loneliness during quarantine?",
        "How did people look after their mental health in the pandemic?",
        "What emotions did people express during the lockdown?",
        "What did people tweet about staying positive?",
    ],
    "travel": [
        "How did the pandemic affect travel?",
        "What did people say about cancelled flights and trips?",
        "How did people feel about travel restrictions?",
        "What was being said about borders and quarantine for travelers?",
        "What did people tweet about holidays and tourism?",
    ],
    "hygiene": [
        "What did people say about hand washing and sanitizer?",
        "How did people talk about hygiene during the pandemic?",
        "What did people say about social distancing?",
        "What precautions did people recommend to stay safe?",
        "What advice did people share about staying safe?",
    ],
}

queries = []
for topic, qs in TOPICS.items():
    for q in qs:
        queries.append({"qid": f"q{len(queries) + 1:02d}", "topic": topic, "text": q})

(DATA / "queries.json").write_text(json.dumps(queries, indent=1))
print(f"Saved {len(queries)} questions to data/queries.json")
