import json

with open("/tmp/distill_v18/v18_rent_a.jsonl", "r", encoding="utf-8") as f:
    lines = [json.loads(line) for line in f if line.strip()]

print(f"Current count: {len(lines)}")

extra_item = {
    "ary": "المالك ديال العمارة حاول يفرض علينا زيادة خيالية فكرا الشهر الجاي بدون مراعاة للبنود اللي كتجمعنا ف الكونطرا، الشي اللي دفعنا باش نلجؤوا للمحكمة ونديرو مسطرة قانونية واضحة تحمي حقوقنا كاملين.",
    "en": "The building owner tried to impose an imaginative rent increase on us next month without considering the clauses that bind us in the contract, which prompted us to resort to court and initiate a clear legal procedure protecting all our rights."
}

lines.append(extra_item)

with open("/tmp/distill_v18/v18_rent_a.jsonl", "w", encoding="utf-8") as f:
    for item in lines:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"New count: {len(lines)}")
