#!/usr/bin/env python3
"""Prepare the hard-300k training curriculum (train_v8_hard_300k.parquet),
carve out a 500-pair stratified held-out hard benchmark (hard_300k_test.jsonl),
and generate a 30-sentence custom unseen hard test suite (custom_hard_generated.jsonl).
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

HARD_CSV = ROOT / "data" / "drive_hard_zip" / "extracted" / "darija_to_en_us_hard_300k.csv"
PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"

# 30 brand-new unseen custom hard Moroccan Darija -> US English test sentences
# (covering idioms, stacked negation, FR/ES code-switching, acronyms, sarcasm, polysemy, multi-clause)
CUSTOM_HARD_TESTS = [
    {"id": 1, "ary": "ماشي حيت سكتت ليك يعني خايف منك، غير ما بغيتش ندير الصداع قدام الناس.", "en": "Just because I stayed quiet doesn't mean I'm afraid of you; I just didn't want to cause a scene in front of people.", "category": "negation_ellipsis"},
    {"id": 2, "ary": "مول الحانوت عطاه الكريدي بالنية ولكن فالأخير غبر وما بقاش كيبان فالحومة.", "en": "The corner-store owner gave him credit on good faith, but in the end he disappeared and stopped showing up in the neighborhood.", "category": "cultural_untranslatable"},
    {"id": 3, "ary": "تكونيكطا معايا ف Zoom مع العشرة باش نفاليديو الكود قبل ما نصيفطو ال API للكليان.", "en": "Hop on Zoom with me at ten so we can validate the code before sending the API to the client.", "category": "code_switch_french"},
    {"id": 4, "ary": "الله يعطيك الصحة، هاد البسطيلة بالحوت جات بنينة بزاف بحال ديال العراسات.", "en": "Props to the chef, this seafood pastilla turned out super delicious, just like at weddings.", "category": "idiom_proverb"},
    {"id": 5, "ary": "كون غير سمعتي لهضرتي من اللول، ما كنتيش غادي توحل فهاد الروينة كاملة.", "en": "If only you had listened to me from the start, you wouldn't have gotten stuck in this whole mess.", "category": "nested_syntax"},
    {"id": 6, "ary": "البيسو اللي كرينا فطنجة زوين ولكن الطوموبيل بقات حاصلة فالكراج حيث الرويضة تفشات.", "en": "The apartment we rented in Tangier is nice, but the car stayed stuck in the garage because the tire went flat.", "category": "code_switch_spanish"},
    {"id": 7, "ary": "تبارك الله على هاد الزهر اللي عندي، غير وصلت لمحطة ONCF والقطار مشى ليا قدام عيني.", "en": "What amazing luck I have—the moment I arrived at the ONCF station, the train left right in front of my eyes.", "category": "sarcasm_irony"},
    {"id": 8, "ary": "خاصني نمشي ل CNSS غدا فالصباح باش نبدل الوراق ديال التغطية الصحية قبل ما يسالي الأجل.", "en": "I need to go to CNSS tomorrow morning to update my health insurance paperwork before the deadline expires.", "category": "legal_admin_tech"},
    {"id": 9, "ary": "ما دارش غير هاد الغلطة، راه عاد زاد كملها ملي كذب على المدير قدام التيم كامل.", "en": "He didn't just make that mistake; he made it even worse when he lied to the manager in front of the whole team.", "category": "negation_ellipsis"},
    {"id": 10, "ary": "صافي ألعشير، أنا حازق هاد السيمانة وما عندي حتى ريال فالحساب ديال CIH.", "en": "Alright bro, I'm dead broke this week and don't have a single cent in my CIH account.", "category": "street_slang"},
    {"id": 11, "ary": "باقي كيقلب على باقي الفلوس اللي سلفو لصاحبو العام اللي فات.", "en": "He's still looking for the rest of the money he lent to his friend last year.", "category": "polysemy"},
    {"id": 12, "ary": "حشومة ندخلو عند الوالدين ويدينا خاويين، خلينا نشريو شي حلوة من الباتيسري.", "en": "It's disrespectful to show up at our parents' house empty-handed; let's buy some pastries from the bakery.", "category": "cultural_untranslatable"},
    {"id": 13, "ary": "على راسي وعيني، غير صيفط ليا الفيشي PDF ف WhatsApp ودابا نقادو ليك.", "en": "My pleasure, just send me the PDF file on WhatsApp and I'll sort it out for you right away.", "category": "idiom_proverb"},
    {"id": 14, "ary": "قريب يخرج من الدار ولكن القرايب اللي ساكنين قريب مازال ما وصلوش.", "en": "He's about to leave the house, but the relatives who live nearby still haven't arrived.", "category": "polysemy"},
    {"id": 15, "ary": "واش بصح شريتي داك GPU RTX 4090 من Jumia ولا غير كتضحك عليا؟", "en": "Did you really buy that RTX 4090 GPU from Jumia, or are you just messing with me?", "category": "code_switch_french"},
    {"id": 16, "ary": "ملي بدات الشتا كتصب بالجهد، قررنا نأجلو السفر لمراكش حتى للويكاند الجاي.", "en": "When it started raining heavily, we decided to postpone the trip to Marrakech until next weekend.", "category": "nested_syntax"},
    {"id": 17, "ary": "الوقت كيطير بالزربة وما حسيتش براسي حتى لقيت الليل طاح وأنا مازال ما ساليتش الخدمة.", "en": "Time flies so fast—I didn't even realize until night fell and I still hadn't finished work.", "category": "idiom_proverb"},
    {"id": 18, "ary": "ما كاين لاش تكذب على راسك، هاد البروجي خاصو ميزانية كبر ووقت أكثر باش ينجح.", "en": "There's no point lying to yourself; this project needs a bigger budget and more time to succeed.", "category": "legal_admin_tech"},
    {"id": 19, "ary": "إلا ما بغيتيش تمشي معانا للبحر، غير قولها نيشان وما تبقاش تقلب على السبايب.", "en": "If you don't want to come to the beach with us, just say it straight and stop making up excuses.", "category": "idiom_proverb"},
    {"id": 20, "ary": "عيط ليا الطبيب وقال ليا باللي التحاليل ديال الدم خرجو مزيانين والحمد لله.", "en": "The doctor called me and told me that the blood test results came back good, thank God.", "category": "emotions_health"},
    {"id": 21, "ary": "خليها على الله، اللي فيها الخير راه غادي تجي فوقتها بلا ما تعصب راسك.", "en": "Leave it in God's hands—whatever is meant to be will come in its own time, so don't stress yourself out.", "category": "idiom_proverb"},
    {"id": 22, "ary": "الويفي تقطع وسط الاجتماع المهم واضطريت نكمل بال 5G ديال التيليفون.", "en": "The Wi-Fi cut out in the middle of the important meeting and I had to continue using my phone's 5G.", "category": "code_switch_french"},
    {"id": 23, "ary": "عطيتو الساروت ديال الدار ووصيتو يسد السرجم مزيان قبل ما يخرج.", "en": "I gave him the house key and reminded him to close the window tightly before leaving.", "category": "nested_syntax"},
    {"id": 24, "ary": "شحال من مرة قلت ليك ما تحكمش على الناس غير من المظهر ديالهم؟", "en": "How many times have I told you not to judge people just by their appearance?", "category": "negation_ellipsis"},
    {"id": 25, "ary": "هاد الخدمة الجديدة مزيانة ولكن الطريق بعيدة بزاف والزحام فالصباح كيهلك.", "en": "This new job is good, but the commute is super far and the morning traffic is exhausting.", "category": "daily_life_home"},
    {"id": 26, "ary": "سمح ليا تعطلت عليك شوية، الطوبيس ما جاش فوقتو واضطريت ناخد طاكسي.", "en": "Sorry I'm a bit late for you; the bus didn't show up on time so I had to take a cab.", "category": "travel_transport"},
    {"id": 27, "ary": "واش ممكن تصيفط ليا الفاكتورة وال RIB فالإيميل قبل الخمسة ديال العشية؟", "en": "Could you please email me the invoice and RIB before five in the afternoon?", "category": "legal_admin_tech"},
    {"id": 28, "ary": "بصحتك التيليفون الجديد، راه زوين بزاف والكاميرا ديالو واعرة!", "en": "Congrats on the new phone—it's really nice and its camera is awesome!", "category": "cultural_untranslatable"},
    {"id": 29, "ary": "أنا ما فهمتش علاش كيتعصبو على حاجة بسيطة نقدر نحلوها فخمسة دقايق.", "en": "I don't understand why they get worked up over a simple thing we can solve in five minutes.", "category": "emotions_health"},
    {"id": 30, "ary": "رغم أن الجو كان بارد بزاف ففاس، دوزنا عطلة زوينة وتلاقينا مع العائلة كاملة.", "en": "Even though the weather was freezing in Fez, we had a great vacation and caught up with the whole family.", "category": "regional_variation"},
]


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_frozen_keys() -> Set[str]:
    blocked: Set[str] = set()
    for item in CUSTOM_HARD_TESTS:
        blocked.add(nk(normalize_darija(item["ary"])))
        blocked.add(nk(normalize_english(item["en"])))
    for p in BENCH_DIR.glob("*.jsonl"):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "ary" in r:
                blocked.add(nk(normalize_darija(r["ary"])))
            if "en" in r:
                blocked.add(nk(normalize_english(r["en"])))
    return blocked


def main() -> None:
    rng = random.Random(2026)

    # 1. Save custom unseen 30 hard tests
    custom_path = BENCH_DIR / "custom_hard_generated.jsonl"
    with custom_path.open("w", encoding="utf-8") as f:
        for item in CUSTOM_HARD_TESTS:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(CUSTOM_HARD_TESTS)} custom unseen hard tests -> {custom_path}")

    blocked = load_frozen_keys()
    print(f"Loaded {len(blocked):,} frozen benchmark keys.")

    # 2. Read hard 300k CSV and group by (category + first 3 words) skeleton for max diversity
    df = pd.read_csv(HARD_CSV, usecols=["darija_arab", "en_us", "category", "difficulty", "hardness_score", "source_type"])
    skel_buckets: Dict[str, List[Dict]] = defaultdict(list)
    gold_seeds: List[Dict] = []

    for ary_r, en_r, cat, diff, hs, st in zip(
        df["darija_arab"], df["en_us"], df["category"], df["difficulty"], df["hardness_score"], df["source_type"]
    ):
        ary = normalize_darija(str(ary_r))
        en = normalize_english(str(en_r))
        if not ary or not en or nk(ary) in blocked or nk(en) in blocked:
            continue
        row = {"en": en, "ary": ary, "source": f"hard300k:{cat}:{diff}", "quality": 3}
        if st == "gold_seed":
            gold_seeds.append(row)
            continue
        words = ary.split()
        prefix = " ".join(words[:3]) if len(words) >= 3 else ary
        skel_buckets[f"{cat}|{prefix}"].append(row)

    print(f"Hard-300k: {len(skel_buckets):,} distinct (category+prefix) skeletons + {len(gold_seeds)} gold seeds.")

    # Round-robin sample 40,500 maximally diverse hard pairs -> 500 held-out test + 40,000 train
    for k in skel_buckets:
        rng.shuffle(skel_buckets[k])
    keys = list(skel_buckets.keys())
    rng.shuffle(keys)

    diverse_hard: List[Dict] = []
    round_i = 0
    while len(diverse_hard) < 40500:
        added = 0
        for k in keys:
            if round_i < len(skel_buckets[k]):
                diverse_hard.append(skel_buckets[k][round_i])
                added += 1
                if len(diverse_hard) >= 40500:
                    break
        if added == 0:
            break
        round_i += 1

    rng.shuffle(diverse_hard)
    hard_test = diverse_hard[:500]
    hard_train = gold_seeds * 10 + diverse_hard[500:]

    hard_test_p = BENCH_DIR / "hard_300k_test.jsonl"
    with hard_test_p.open("w", encoding="utf-8") as f:
        for i, r in enumerate(hard_test, 1):
            f.write(json.dumps({"id": i, "ary": r["ary"], "en": r["en"], "source": r["source"]}, ensure_ascii=False) + "\n")
    print(f"Saved 500 held-out hard_300k test pairs -> {hard_test_p}")

    # Blend: 40,000 hard-300k (q3) + 10,000 Drive-2M (q2) + 10,000 natural/targeted v5 (q2) = 60,000 pairs
    t_v7 = pq.read_table(PROC_DIR / "train_v7_2m_deep.parquet").to_pylist()
    d2m = [dict(r, quality=2) for r in t_v7 if r["source"].startswith("drive2m:")]
    nat = [dict(r, quality=2) for r in t_v7 if not r["source"].startswith("drive2m:")]
    rng.shuffle(d2m)
    rng.shuffle(nat)

    v8_rows = hard_train[:40000] + d2m[:10000] + nat[:10000]
    rng.shuffle(v8_rows)

    out_p = PROC_DIR / "train_v8_hard_300k.parquet"
    pq.write_table(pa.Table.from_pylist(v8_rows), out_p, compression="zstd")
    print(f"Saved {len(v8_rows):,} v8 hard-300k blended pairs -> {out_p}")


if __name__ == "__main__":
    main()
