import json

with open("data/tickets/practice_tickets.json", "r", encoding="utf-8") as f:
    data = json.load(f)

with open("my_tickets.jsonl", "w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item["input"], ensure_ascii=False) + "\n")

print(f"Successfully created my_tickets.jsonl with {len(data)} tickets.")