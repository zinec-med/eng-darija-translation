#!/usr/bin/env python3
"""Save the 15 Extreme Benchmark V2 stress tests (strictly frozen, NEVER train on them)
to data/benchmarks/adversarial_15_v2.jsonl so all 25 stress tests (10 V1 + 15 V2)
and 100 Gold sentences form a unified zero-leakage evaluation suite.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"

ADVERSARIAL_15_V2 = [
    {
        "id": 1,
        "category": "contrast_idiom",
        "ary": "ماشي حيث ما جاوبتكش فداك الوقت يعني ما فهمتش شنو كنتي كتحاول توصل ليا، بالعكس فهمت مزيان، غير فضلت ما نجاوبش حتى نشوف واش غادي تبدل كلامك بوحدك ولا غادي تبقى مصر على نفس الرواية.",
        "en": "Just because I didn't reply to you at the time doesn't mean I didn't understand what you were trying to get across to me; on the contrary, I understood completely—I just chose not to answer until I saw whether you'd change your tune on your own or keep insisting on the same story.",
    },
    {
        "id": 2,
        "category": "sarcasm_rhetorical",
        "ary": "إلا كنتي فعلاً مقتانع بلي ما درتي والو، علاش كل مرة كنرجعو لنفس الموضوع كتبدل التفاصيل؟ واش الحقيقة تبدلات ولا غير الذاكرة ديالك ولات كتخدم حسب المصلحة؟",
        "en": "If you're really convinced you did nothing wrong, why do you change the details every time we come back to the same topic? Did the truth change, or has your memory just started working according to what suits your interests?",
    },
    {
        "id": 3,
        "category": "figurative_idiom",
        "ary": "ماشي اللي ضحك معاك كان فرحان ليك، وماشي اللي سكت عليك كان ضدك، حيث كاين اللي كيبين ليك المحبة غير باش يعرف منين يدخل ليك، وكاين اللي كيبعد عليك حيث ما بغاش يزيد يوجعك.",
        "en": "Not everyone who laughed with you was happy for you, and not everyone who stayed quiet about you was against you, because some people show you affection just to figure out how to get close enough to take advantage of you, while others distance themselves because they don't want to hurt you any further.",
    },
    {
        "id": 4,
        "category": "counterfactual_contrast",
        "ary": "كنت غادي نصدقك كون ما كنتش عارف شنو وقع من قبل، ولكن المشكل أنني عارف شنو قلتي ليا وشنو قلتي ليهم، وهاد الجوج ما عندهم حتى علاقة ببعضياتهم.",
        "en": "I would have believed you if I hadn't known what happened before, but the problem is I know what you told me and what you told them, and those two have nothing to do with each other.",
    },
    {
        "id": 5,
        "category": "negation_logic",
        "ary": "ما قلتش ليك ما تثقش فيه، قلت ليك غير ما تعطيهش ثقة أكثر من اللي عطاك، حيث اللي ما كيحافظش على كلمتو مع الناس ما عندك حتى ضمانة أنه غادي يحافظ عليها معاك.",
        "en": "I didn't tell you not to trust him—I just told you not to give him more trust than he gave you, because when someone doesn't keep their word with others, you have no guarantee they'll keep it with you.",
    },
    {
        "id": 6,
        "category": "emotional_clauses",
        "ary": "منين كتولي كتشرح للواحد علاش تصرفاتو وجعاتك، وهو كيرجع يشرح ليك علاش ما كانش خاصك تحس بهاد الطريقة، كتفهم بلي المشكل ماشي فالتصرف بوحدو، ولكن حتى فغياب الرغبة باش يفهم الأثر ديالو.",
        "en": "When you end up explaining to someone why their actions hurt you, and they turn around and explain why you shouldn't feel that way, you realize the problem isn't just the behavior itself, but also the lack of willingness to understand its impact.",
    },
    {
        "id": 7,
        "category": "manipulation_subtle",
        "ary": "هو ما كذبش عليا مباشرة، غير خلاّني نفهم واحد الحاجة ما كانتش صحيحة، ومن بعد ملي بان العكس، تصرف بحال إلا أنا اللي فهمت غلط، مع أنه كان عارف مزيان شنو خلاّني نعتقد.",
        "en": "He didn't lie to me directly; he just let me believe something that wasn't true, and later when the opposite came out, he acted as if I was the one who misunderstood, even though he knew very well what he led me to believe.",
    },
    {
        "id": 8,
        "category": "counterfactual_nested",
        "ary": "كون ما كانش عارف بلي أنا عارف الحقيقة، كون ما كانش بدل الطريقة اللي كيهضر بها معايا من نهار سمع بلي الموضوع وصل عندي.",
        "en": "If he hadn't known that I knew the truth, he wouldn't have changed the way he spoke to me from the day he heard the matter had reached me.",
    },
    {
        "id": 9,
        "category": "emotional_forgiveness",
        "ary": "كاين فرق بين أنك تسامح شي واحد حيث اقتانعتي بالاعتذار ديالو، وبين أنك تسامحو حيث عييت من أنك تبقى كل مرة كتعاود تشرح ليه نفس الوجع، ومرات حتى هوما كيخلطو بين الجوج.",
        "en": "There's a difference between forgiving someone because you were convinced by their apology and forgiving them because you're tired of having to explain the same hurt over and over—and sometimes even they confuse the two.",
    },
    {
        "id": 10,
        "category": "contrast_actions",
        "ary": "ماشي حيت رجع يهضر معاك يعني ندم، يمكن غير ما لقا حتى واحد آخر يسمعو، ويمكن حتى ندم فعلاً، ولكن هاد المرة خاصك تشوف شنو تبدل فالأفعال ماشي شنو تبدل فالكلام.",
        "en": "Just because he started talking to you again doesn't mean he regrets it; maybe he just couldn't find anyone else to listen to him, or maybe he actually does regret it—but this time you need to look at what changed in his actions, not in his words.",
    },
    {
        "id": 11,
        "category": "multi_actor_responsibility",
        "ary": "أنا ما كنتش باغي نعرف شكون قال شنو، كنت باغي غير نعرف علاش كل واحد فيكم كان متأكد أن الآخر هو اللي غادي يتحمل المسؤولية، مع أن القرار كان مشترك من الأول.",
        "en": "I didn't want to know who said what; I just wanted to know why each of you was so sure the other would take responsibility, even though it was a joint decision from the start.",
    },
    {
        "id": 12,
        "category": "conditional_rhetorical",
        "ary": "إلى كان السكوت ديالي هو اللي خلاك تفهم بلي موافق، علاش ما سولتينيش قبل ما تدير داكشي؟ ولا كنتي محتاج غير شي تفسير من بعد باش ما تبقاش المسؤولية كاملة عليك؟",
        "en": "If my silence is what made you think I agreed, why didn't you ask me before doing that? Or did you just need an excuse afterward so the whole responsibility wouldn't fall on you?",
    },
    {
        "id": 13,
        "category": "logic_perspective",
        "ary": "اللي وقع ما كانش سوء تفاهم بسيط، حيث كل واحد كان عارف جزء من الحقيقة، ولكن كل واحد اختار الجزء اللي كيخدم الموقف ديالو، حتى ولات الحقيقة كاملة ما عند حتى واحد فيكم.",
        "en": "What happened wasn't a simple misunderstanding, because everyone knew part of the truth, yet each person chose only the part that served their own position, until none of you had the full truth left.",
    },
    {
        "id": 14,
        "category": "lexical_idiom",
        "ary": "ماشي أنا اللي تبدلت، غير وليت كنشوف بعض التصرفات اللي كنت كنبررها ليك على أساس أنها أخطاء عابرة، ولكن ملي كيتعاود نفس الشي بزاف ديال المرات، كيولي صعيب تبقى تسميه غير صدفة.",
        "en": "I'm not the one who changed; I just started seeing certain behaviors that I used to excuse for you as passing mistakes, but when the same thing repeats so many times, it becomes hard to keep calling it a coincidence.",
    },
    {
        "id": 15,
        "category": "intent_vs_consequence",
        "ary": "تقدر تكون عندك النية مزيانة، ولكن هادشي ما كيعنيش بالضرورة أن الأثر ديال تصرفاتك كان مزيان، وكونك ما كنتيش قاصد تضرني ما كيمحيش الضرر اللي وقع، ولا كيخليني ملزم نتعامل معاك بحال والو ما وقع.",
        "en": "You may have good intentions, but that doesn't necessarily mean the impact of your actions was good; the fact that you didn't mean to hurt me doesn't erase the harm that was done, nor does it obligate me to treat you as if nothing happened.",
    },
]


def main() -> None:
    p = BENCH_DIR / "adversarial_15_v2.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in ADVERSARIAL_15_V2:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(ADVERSARIAL_15_V2)} frozen V2 adversarial stress tests -> {p}")


if __name__ == "__main__":
    main()
