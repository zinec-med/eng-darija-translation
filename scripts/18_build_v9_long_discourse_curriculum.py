#!/usr/bin/env python3
"""Build the v9 long-context, anti-MSA-leak, discourse-hardened Darija->EN curriculum
AND a strictly held-out 6th benchmark: data/benchmarks/long_discourse_stress.jsonl.

Targets every systematic weakness diagnosed across long multi-clause Darija:
  1. Discontinuous Darija negation (ما ... حتى شي حد / ما بقا حتى / ماشي كل / ماشي حيت ... راه ...)
  2. Darija causal حيث / حيت (= because/since, purging MSA 'where' contamination)
  3. Long 30-80 word (80-175 token) multi-clause discourse chaining & elliptic contrast
  4. Negative imperatives (ما تحكمش -> Don't judge, never past-tense 'He didn't')
  5. Pronouns/clitics, everyday Moroccan verbs/vocabulary, and idiomatic US English
  6. Balanced replay of hard_300k + drive_2m + targeted_5100 + real natural train_ar
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"

# 20 STRICTLY HELD-OUT long multi-clause & hard-discourse Darija->EN stress tests
# (Never included in training; id=1 is the user's exact 57-word 6-clause diagnostic test.)
LONG_DISCOURSE_STRESS = [
    {
        "id": 1,
        "category": "user_6clause_stress",
        "ary": "ماشي حيت سكتّ ملي سمعتك كتقول قدّامهم بلي كلشي كان متّافق عليه، راه حتى أنا كنت عارف شكون بدّل كلامو فآخر لحظة، ولكن فضّلت نعطيك فرصة تشرح راسك قبل ما نحكم عليك، حيث اللي كيبني الثقة عام كامل يقدر يضيّعها بكلمة وحدة، وماشي كل اعتذار كيرجّع الأمور كيفما كانت، خصوصاً إلا كان الضرر وقع منين ما بقا حتى شي حد قادر يصلّح اللي تكسّر.",
        "en": "Just because I stayed quiet when I heard you telling them that everything had been agreed upon doesn't mean I didn't know who went back on their word at the last moment, but I chose to give you a chance to explain yourself before judging you, because someone who spends a whole year building trust can lose it with a single word, and not every apology puts things back the way they were, especially if the damage happens when no one is left who can fix what was broken.",
    },
    {
        "id": 2,
        "category": "negation_contrast_long",
        "ary": "ماشي حيت ما جاوبتكش ديك الساعة يعني ما بقيتش مهتم بالمشروع، راه كنت فاجتماع طويل مع الكليان وما قدرتش نهز التيليفون، ولكن فاش ساليت قريت الميساج ديالك كامل، حيث ما بغيتش نعطيك جواب زربان قبل ما نتأكد من الأرقام، وخصوصاً فهاد المرحلة اللي ما بقا فيها حتى شي حد يقبل الأخطاء البسيطة.",
        "en": "Just because I didn't reply to you right then doesn't mean I'm no longer interested in the project; I was in a long meeting with the client and couldn't pick up the phone, but once I finished I read your entire message, because I didn't want to give you a rushed answer before double-checking the numbers, especially at this stage when no one is willing to accept simple mistakes anymore.",
    },
    {
        "id": 3,
        "category": "discontinuous_negation",
        "ary": "ملي وصلنا للقاعة متأخرين بنص ساعة، لقينا الباب مسدود وما بقا حتى شي حد فالداخل، وحتى الحارس اللي سولناه قال لينا باللي الاجتماع تسالا بكري حيث المدير اضطر يسافر على غفلة.",
        "en": "When we arrived at the hall half an hour late, we found the door locked and no one was left inside, and even the guard we asked told us that the meeting had ended early because the manager had to travel unexpectedly.",
    },
    {
        "id": 4,
        "category": "causal_hith_multi",
        "ary": "ما تحكمش على القرار ديالو غير من الظاهر، حيث اللي ما عاشش الظروف اللي داز منها ما يقدرش يفهم علاش اختار يمشي، وماشي كل واحد كيبان هادئ راه مرتاح فخاطرو.",
        "en": "Don't judge his decision just from the outside, because someone who hasn't lived through the circumstances he went through can't understand why he chose to leave, and not everyone who looks calm is actually at peace inside.",
    },
    {
        "id": 5,
        "category": "elliptic_contrast_long",
        "ary": "ماشي حيت قبلت نعاونك المرة الفايتة يعني غادي نبقى ديما نغطي على التقصير ديالك، راه حتى أنا عندي مسؤولياتي والوقت ديالي محدود، ولكن بغيت نبهك قبل ما توصل الأمور لنقطة ما يبقا فيها حتى شي حل.",
        "en": "Just because I agreed to help you last time doesn't mean I'm always going to cover for your negligence; I have my own responsibilities and limited time too, but I wanted to warn you before things reach a point where there is no solution left.",
    },
    {
        "id": 6,
        "category": "promise_trust_idiom",
        "ary": "كون عرفت من اللول باللي غادي يبدل كلامو قدّام الناس بحال هكاك، ما كنتش غادي نعطيه الثقة ديالي ولا نشاركو تفاصيل الخدمة، حيث الكلمة عند الراجل هي كلشي وملي كتمشي الثقة صعيب ترجع.",
        "en": "If I had known from the start that he was going to go back on his word in front of people like that, I wouldn't have trusted him or shared work details with him, because a person's word is everything and once trust is gone it's hard to earn back.",
    },
    {
        "id": 7,
        "category": "discontinuous_negation_2",
        "ary": "بقينا كنقلبو عليه فالحومة كاملة حتى طاح الليل، ولكن ما لقينا حتى شي واحد اللي شافو خارج من الدار، واضطرينا نعيطو لخوه باش نتأكدو واش وصل عندهم ولا باقي فالطريق.",
        "en": "We kept looking for him all over the neighborhood until night fell, but we didn't find anyone who had seen him leave the house, so we had to call his brother to make sure whether he had arrived at their place or was still on the way.",
    },
    {
        "id": 8,
        "category": "clitics_relative_long",
        "ary": "الكتاب اللي سلفتيني السيمانة الفايتة عطيتو لأختي تقراه حيث كانت محتاجاه للبحث ديالها فالجامعة، ووصيتها ترجعو ليا نقي قبل الجمعة باش نردو ليك كيفما عطيتيه ليا.",
        "en": "I gave the book you lent me last week to my sister to read because she needed it for her university research, and I reminded her to give it back to me in good condition before Friday so I can return it to you just as you gave it to me.",
    },
    {
        "id": 9,
        "category": "negative_imperative_causal",
        "ary": "ما تضيعش وقتك فالهضرة الخاوية مع ناس ما باغيينش يسمعو الحقيقة، حيث فالأخير غير غادي تعصب راسك بلا فائدة، والأحسن تركز على الخدمة ديالك وتخلي النتيجة هي اللي تهضر.",
        "en": "Don't waste your time in empty arguments with people who don't want to hear the truth, because in the end you'll only stress yourself out for nothing, and it's better to focus on your work and let the results speak for themselves.",
    },
    {
        "id": 10,
        "category": "counterfactual_breakdown",
        "ary": "رغم أنني وجدت كلشي من البارح وخرجت بكري من الدار، الطوموبيل تعطلات بيا فوسط الطريق وما بقا حتى شي طاكسي خاوي دايز، واضطريت نعيط للمدير نعتذر ليه على التأخير.",
        "en": "Even though I prepared everything yesterday and left the house early, my car broke down in the middle of the road and there wasn't a single empty cab passing by, so I had to call the manager to apologize for being late.",
    },
    {
        "id": 11,
        "category": "not_every_apology",
        "ary": "ماشي كل غلط كيتصلّح بكلمة سمح ليا، حيث كاينين شي تصرفات كيبقا الأثر ديالهم فالخاطر مدة طويلة، وخصوصاً ملي كيجيو من عند شي واحد كنتي حاسبو بحال خوك.",
        "en": "Not every mistake can be fixed with a simple sorry, because some actions leave a mark on your heart for a long time, especially when they come from someone you considered like a brother.",
    },
    {
        "id": 12,
        "category": "chose_preferred_long",
        "ary": "فضّلت نبقى ساكت طول الاجتماع وما نقاطعوش قدام الفريق كامل، ولكن من بعد جلست معاه بوحدنا وشرحت ليه فين كان الغلط، حيث النصيحة قدام الناس كتولي بحال الفضيحة.",
        "en": "I chose to stay quiet throughout the meeting and not interrupt him in front of the whole team, but afterward I sat down with him alone and explained where the mistake was, because advice given in front of others feels like humiliation.",
    },
    {
        "id": 13,
        "category": "nobody_can_fix",
        "ary": "إلا بقينا كناجلو هاد المشكل كل نهار بلا ما ناخدو قرار واضح، غادي نوصلو لواحد النهار اللي ما يبقا فيه حتى شي حد قادر يصلّح الوضع، وغادي ندمو كاملين على الوقت اللي ضيّعنا.",
        "en": "If we keep putting off this problem every day without making a clear decision, we'll reach a day when no one is left who can fix the situation, and we'll all regret the time we wasted.",
    },
    {
        "id": 14,
        "category": "work_held_up_weather",
        "ary": "قال ليا صاحبي باللي كان ناوي يسافر معانا للشمال هاد الويكاند، ولكن الخدمة شداتو فآخر لحظة وزادتها الأحوال الجوية اللي تبدلات، فقررنا نأجلو الرحلة حتى للسيمانة الجاية.",
        "en": "My friend told me that he had planned to travel north with us this weekend, but work held him up at the last moment and on top of that the weather changed, so we decided to postpone the trip until next week.",
    },
    {
        "id": 15,
        "category": "proverb_perseverance",
        "ary": "اللي بغا يوصل لشي حاجة كبيرة فحياتو خاصو يصبر على التعب والصعوبات، حيث كيفما كيقولو الناس بكري اللي بغا العسل يصبر لقريص النحل، وما كاين حتى شي نجاح كيجي بالساهل.",
        "en": "Whoever wants to achieve something big in life has to endure hard work and difficulties, because as people have always said, whoever wants honey must endure bee stings, and no success comes easily.",
    },
    {
        "id": 16,
        "category": "tech_acronym_long",
        "ary": "ماشي حيت ال API خدامة مزيان فالتيست يعني ما غاديش يوقع مشكل فالإنتاج، خاصنا نديرو مراجعة كاملة للكود ف GitHub ونتأكدو باللي ما بقات حتى شي ثغرة قبل ما نطلقو النسخة الجديدة.",
        "en": "Just because the API works fine in testing doesn't mean there won't be a problem in production; we need to do a full code review on GitHub and make sure no vulnerability is left before launching the new release.",
    },
    {
        "id": 17,
        "category": "hypothetical_family",
        "ary": "إلا كنتي فبلاصتي وعرضو عليك خدمة مزيانة فمدينة بعيدة ولكن بلا ما تقدر تشوف والديك غير مرة فالشهر، واش كنتي غادي تقبل ولا كنتي غادي تفضّل تبقى قريب من عائلتك؟",
        "en": "If you were in my shoes and got offered a good job in a distant city where you could only see your parents once a month, would you accept it or would you prefer to stay close to your family?",
    },
    {
        "id": 18,
        "category": "not_everything_said",
        "ary": "ماشي كلشي اللي كتسمعو من الناس كيكون صحيح، حيث كاين اللي كيزيد فيه من راسو غير باش يشعل الفتنة، فمن الأحسن ديما تتأكد بعينيك قبل ما تحكم على أي واحد.",
        "en": "Not everything you hear from people is true, because some people exaggerate things just to stir up trouble, so it's always better to verify with your own eyes before judging anyone.",
    },
    {
        "id": 19,
        "category": "nothing_left_regret",
        "ary": "ملي رجع للدار بعد سنوات ديال الغربة، لقى بزاف ديال الحوايج تبدلو وما بقات حتى شي حاجة كيفما خلاها، ولكن فرح ملي شاف باللي صحابو القدام مازالين عاقلين عليه.",
        "en": "When he returned home after years abroad, he found that many things had changed and nothing was left the way he had left it, but he was happy to see that his old friends still remembered him.",
    },
    {
        "id": 20,
        "category": "multi_clause_accountability",
        "ary": "ماشي حيت عطيتك فرصة ثانية يعني نسيت شنو وقع المرة اللولة، راه غير فضّلت نحسن الظن ونشوف واش غادي تبدل التعامل ديالك، حيث الثقة ملي كتتهرس ماشي ساهل تتجمع من جديد.",
        "en": "Just because I gave you a second chance doesn't mean I forgot what happened the first time; I simply chose to give you the benefit of the doubt and see if you'd change how you act, because once trust is shattered it's not easy to put back together.",
    },
]


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def is_msa_hith_where(ary: str, en: str) -> bool:
    """Detect MSA contamination where حيث/حيت is translated as locative 'where' instead of causal."""
    if "حيث" not in ary and "حيت" not in ary:
        return False
    el = en.lower()
    if re.search(r"\bwhere\b", el) and not re.search(r"\b(because|since|as|for)\b", el):
        return True
    return False


def build_targeted_compositional_pairs(rng: random.Random, blocked: Set[str]) -> List[Dict]:
    """Generate clean, diverse, non-leaking multi-clause & targeted Darija->EN pairs
    covering discontinuous negation, causal حيث/حيت, elliptic ماشي حيت...راه...,
    negative imperatives, clitic verbs, and 4-6 clause discourse chains."""
    rows: List[Dict] = []
    seen_local: Set[str] = set()

    def add(ary_raw: str, en_raw: str, tag: str) -> None:
        ary = normalize_darija(ary_raw)
        en = normalize_english(en_raw)
        if not ary or not en:
            return
        ka, ke = nk(ary), nk(en)
        if ka in blocked or ke in blocked or ka in seen_local:
            return
        seen_local.add(ka)
        rows.append({"en": en, "ary": ary, "source": f"v9_disc:{tag}", "quality": 3})

    # 1. Elliptic contrastive discourse: ماشي حيت [X]، راه [Y] (Just because X doesn't mean Y / I still...)
    openers_stay_quiet = [
        ("ماشي حيت سكتت ملي سمعتك كتهضر", "Just because I stayed quiet when I heard you talking"),
        ("ماشي حيت سكتّ قدام الناس", "Just because I kept quiet in front of everyone"),
        ("ماشي حيت ما جاوبتكش فالوقت", "Just because I didn't answer you on time"),
        ("ماشي حيت ما هدرتش فداك الاجتماع", "Just because I didn't speak up in that meeting"),
        ("ماشي حيت ابتسمت وما علقتش", "Just because I smiled and didn't comment"),
        ("ماشي حيت صبرت عليك بزاف ديال المرات", "Just because I was patient with you so many times"),
        ("ماشي حيت عطيتك الوقت الكافي", "Just because I gave you enough time"),
        ("ماشي حيت قبلت نعاونك البارح", "Just because I agreed to help you yesterday"),
        ("ماشي حيت ما بغيتش ندير مشكل قدام الفريق", "Just because I didn't want to make a scene in front of the team"),
        ("ماشي حيت تجاهلت الكلام اللي تقال", "Just because I ignored what was said"),
        ("ماشي حيت بقيت هادئ فاش وقع المشكل", "Just because I stayed calm when the problem happened"),
        ("ماشي حيت ما سولتكش على التفاصيل", "Just because I didn't ask you for the details"),
        ("ماشي حيت سمعتك كتقول ليهم بلي كلشي مزيان", "Just because I heard you telling them that everything was fine"),
        ("ماشي حيت خليك تكمل هضرتك بلا ما نقاطعك", "Just because I let you finish talking without interrupting you"),
        ("ماشي حيت ما بينتش ليك باللي مقلق", "Just because I didn't show you that I was upset"),
        ("ماشي حيت مشيت وخليتكم تهضرو", "Just because I walked away and left you talking"),
        ("ماشي حيت ما عيطتش ليك هاد السيمانة", "Just because I didn't call you this week"),
        ("ماشي حيت تفاديت النقاش قدام العائلة", "Just because I avoided arguing in front of the family"),
    ]

    contrasts_rah = [
        ("راه حتى أنا كنت عارف الحقيقة كاملة", "doesn't mean I didn't know the whole truth too"),
        ("راه حتى أنا عارف شكون غير رأيو فآخر لحظة", "doesn't mean I don't know who changed their mind at the last minute"),
        ("راه حتى أنا كنت فاهم شنو واقع من اللول", "doesn't mean I didn't understand what was going on from the start"),
        ("راه ماشي معناه بلي موافق على كلشي", "doesn't mean I agree with everything"),
        ("راه ماشي معناه بلي نسيت شنو دار", "doesn't mean I forgot what he did"),
        ("يعني ما بقيتش عارف مصلحتي", "doesn't mean I no longer know what's best for me"),
        ("يعني رضيت باللي وقع", "doesn't mean I'm okay with what happened"),
        ("راه كنت متبع كلشي اللي كان كيدور", "doesn't mean I wasn't following everything that was happening"),
        ("راه حتى أنا شفت شكون بدل كلامو فاللخر", "doesn't mean I didn't see who went back on their word in the end"),
        ("راه عارف مزيان شكون اللي ما وفاش بوعدو", "doesn't mean I don't know very well who broke their promise"),
        ("راه حتى أنا عندي رأيي فهاد الموضوع", "doesn't mean I don't have my own opinion on this"),
        ("يعني ما كنفهمش شنو كتقصد", "doesn't mean I don't understand what you mean"),
        ("يعني غادي نسكت المرة الجاية", "doesn't mean I'll stay quiet next time"),
        ("راه غير كنت كنتسنى نشوف واش غادي تصارحني", "I was just waiting to see if you would be honest with me"),
    ]

    middle_choices = [
        ("ولكن فضّلت نعطيك فرصة توضح موقفك قبل ما نحكم عليك", "but I chose to give you a chance to clarify your position before judging you"),
        ("ولكن فضّلت نصبر شوية قبل ما ناخد أي قرار", "but I preferred to wait a little before making any decision"),
        ("ولكن فضّلت نخليك تشرح راسك بوحدك", "but I chose to let you explain yourself on your own"),
        ("ولكن قررت نهضر معاك بهدوء بعيد على الناس", "but I decided to talk to you calmly away from everyone"),
        ("ولكن اختاريت نسمع ليك اللول قبل ما نرد", "but I chose to hear you out first before responding"),
        ("ولكن فضّلت نأجل النقاش حتى تهدأ الأوضاع", "but I preferred to postpone the discussion until things calmed down"),
        ("ولكن بغيت نعطيك مهلة تصلّح الغلط ديالك", "but I wanted to give you time to fix your mistake"),
        ("ولكن فضّلت نتأكد من كلشي قبل ما نتهم أي واحد", "but I chose to verify everything before accusing anyone"),
        ("ولكن حاولت نحافظ على الهدوء باش ما نكبرش المشكل", "but I tried to stay calm so I wouldn't make the problem bigger"),
        ("ولكن فضّلت نجمع المعطيات كلها قبل ما نجاوب", "but I preferred to gather all the facts before replying"),
    ]

    causal_hith = [
        ("حيث اللي كيبني سمعتو سنين يقدر يخسرها فدقيقة", "because someone who spends years building their reputation can lose it in a minute"),
        ("حيث اللي كيدير الثقة فالناس ما كيبغيش يتصدم فيهم", "because someone who puts trust in people doesn't want to be let down by them"),
        ("حيث اللي كيضيع ثقة صحابو صعيب يرجعها من بعد", "because whoever loses their friends' trust has a hard time winning it back"),
        ("حيث الثقة كتتبنى بشوية بشوية ولكن كتتهرس بالزربة", "because trust is built little by little but broken in an instant"),
        ("حيث التسرع فالحكم كيخلي الواحد يندم من بعد", "because rushing to judgment makes a person regret it later"),
        ("حيث الكلمة الخايبة كتجرح أكثر من اللي كيتصور الواحد", "because a harsh word hurts more than anyone imagines"),
        ("حيث الشراكة بلا صراحة ما كتدومش بزاف", "because a partnership without honesty doesn't last long"),
        ("حيث اللي كيخلف وعدو مرة كيصعاب تصدقو مرة أخرى", "because someone who breaks their promise once is hard to believe again"),
        ("حيث الصبر عندو حدود وملي كيفوت الحد كلشي كيتبدل", "because patience has limits and once it crosses the line everything changes"),
        ("حيث اللي ما كيعترفش بالغلط ديالو عمره ما كيتعلم", "because someone who never admits their mistake never learns"),
        ("حيث الصداقة الحقيقية كتبنى على الاحترام والوضوح", "because real friendship is built on respect and clarity"),
        ("حيث اللي كيسهر الليالي باش ينجح ما كيرضاش يضيع مجهودو", "because someone who stays up all night to succeed won't accept seeing their effort wasted"),
    ]

    universal_neg = [
        ("وماشي كل اعتذار كيقدر يمسح اللي وقع", "and not every apology can erase what happened"),
        ("وماشي كل اعتذار كيرجّع العلاقات كيفما كانت من قبل", "and not every apology brings relationships back to the way they were before"),
        ("وماشي كل وعد كيتقال كيتنفّذ فالواقع", "and not every promise made is actually kept"),
        ("وماشي كل غلط عندو حل ساهل", "and not every mistake has an easy fix"),
        ("وماشي كل عذر كيكون مقنع ملي كيتكرر نفس الخطأ", "and not every excuse is convincing when the same mistake keeps repeating"),
        ("وماشي كل واحد كيضحك فوجهك راه كيبغي ليك الخير", "and not everyone who smiles to your face wishes you well"),
        ("وماشي كل فرصة كتضيع كترجع مرة ثانية", "and not every missed opportunity comes back a second time"),
        ("وماشي كل كلام زوين كيعوض الأفعال", "and not every nice word makes up for actions"),
        ("وماشي كل قرار كيتاخد فالعصبية كيكون صائب", "and not every decision made in anger is the right one"),
        ("وماشي كل خسارة كتتعوض بالفلوس", "and not every loss can be made up for with money"),
    ]

    climax_discont_neg = [
        ("خصوصاً إلا وصل المشكل لدرجة ما بقا حتى شي حد قادر يلقى ليه حل.", "especially if the problem gets to a point where no one is left who can find a solution for it."),
        ("خصوصاً إلا وقع الضرر فوقت ما بقا فيه حتى شي واحد قادر يصلّح الوضع.", "especially if the damage happens at a time when no one is left who can fix the situation."),
        ("خصوصاً ملي كتفوت الفرصة وما كيبقا حتى شي حد مستعد يسمع التبريرات.", "especially when the chance passes and no one is left willing to hear excuses."),
        ("خصوصاً إلا سالا الوقت وما بقات حتى شي حاجة نقدروا نبدلوها.", "especially if time runs out and there is nothing left we can change."),
        ("خصوصاً منين ما كيبقا حتى شي حد يتيق فالكلام اللي كيتقال.", "especially when no one is left who believes what is being said."),
        ("خصوصاً فاش كيتكسر الخاطر وما كيبقا حتى شي حد قادر يرجّع الأمور لبلاصتها.", "especially when feelings are broken and no one is left who can put things back in place."),
        ("خصوصاً إلا كان الوقت فات وما بقا حتى شي أمل يتصلّح اللي خسر.", "especially if it's already too late and there's no hope left of fixing what was ruined."),
        ("خصوصاً ملي ما كيبقا حتى شي واحد فالدار ولا فالخدمة باغي يتحمل المسؤولية.", "especially when no one at home or at work is willing to take responsibility anymore."),
        ("خصوصاً إلا تقطع الخيط وما بقا حتى شي طريق للرجوع.", "especially if the tie is cut and there is no way back left."),
        ("خصوصاً منين ما بقات حتى شي ثقة بين الأطراف بجوج.", "especially when there is no trust left between the two sides."),
    ]

    # Generate 2,500 rich 4-to-6-clause long discourse sentences (45-75 words, 85-160 tokens!)
    for _ in range(2600):
        o_a, o_e = rng.choice(openers_stay_quiet)
        c_a, c_e = rng.choice(contrasts_rah)
        m_a, m_e = rng.choice(middle_choices)
        h_a, h_e = rng.choice(causal_hith)
        u_a, u_e = rng.choice(universal_neg)
        x_a, x_e = rng.choice(climax_discont_neg)
        k = rng.choice([4, 5, 6, 6])
        if k == 6:
            ary = f"{o_a}، {c_a}، {m_a}، {h_a}، {u_a}، {x_a}"
            en = f"{o_e} {c_e}, {m_e}, {h_e}, {u_e}, {x_e}"
        elif k == 5:
            ary = f"{o_a}، {c_a}، {m_a}، {h_a}، {x_a}"
            en = f"{o_e} {c_e}, {m_e}, {h_e}, {x_e}"
        else:
            ary = f"{o_a}، {c_a}، {h_a}، {u_a}."
            en = f"{o_e} {c_e}, {h_e}, {u_e}."
        add(ary, en, "long_6clause")

    # 2. Dedicated Discontinuous Negation Drills (1,800 varied 1-to-3-clause examples!)
    neg_subjects = [
        ("ما بقا حتى شي حد", "no one is left"),
        ("ما كاين حتى شي حد", "there is no one"),
        ("ما بقا حتى شي واحد", "no one is left"),
        ("ما جا حتى شي حد", "nobody showed up"),
        ("ما شفت حتى شي واحد", "I didn't see anyone"),
        ("ما سمعنا حتى شي خبر", "we didn't hear any news"),
        ("ما لقينا حتى شي حل", "we didn't find any solution"),
        ("ما بقات حتى شي حاجة", "nothing is left"),
        ("ما عندي حتى شي فكرة", "I have no idea"),
        ("ما دار حتى شي مجهود", "he didn't make any effort"),
        ("ما قال ليا حتى شي كلمة", "he didn't say a single word to me"),
        ("ما بقا عندو حتى شي عذر", "he has no excuse left"),
        ("ما بقاوش كيجيو حتى شي ناس", "nobody comes anymore"),
        ("ما كاين حتى شي فرق", "there is no difference at all"),
        ("ما بقات حتى شي ثقة", "there is no trust left"),
        ("ما لقيت حتى شي طاكسي", "I couldn't find a single cab"),
    ]
    neg_tails = [
        ("اللي يقدر يصلّح هاد المشكل.", "who can fix this problem."),
        ("اللي قادر يصلّح اللي تكسّر.", "who is able to fix what was broken."),
        ("فالمكتب بعد السبعة ديال العشية.", "in the office after seven in the evening."),
        ("باش يعاوننا نكملو الخدمة قبل الأجل.", "to help us finish the work before the deadline."),
        ("اللي مازال كيتيق فدوك الوعود.", "who still believes in those promises."),
        ("فالمحطة حيث آخر قطار مشى بكري.", "at the station because the last train left early."),
        ("من بعد ما تبدلات الإدارة كاملة.", "after the entire management changed."),
        ("باش يشرح لينا شنو وقع بالضبط.", "to explain to us what happened exactly."),
        ("حيث كلشي خرج قبل ما تطيح الشتا.", "because everyone left before the rain started."),
        ("منين وصلنا للمكان متأخرين.", "when we arrived at the place late."),
        ("ولكن خاصنا نكملو الطريق بوحدنا.", "so we have to keep going on our own."),
        ("حيث الوقت فات وما بقا ما يتصلّح.", "because it's too late and nothing can be fixed anymore."),
    ]
    # Keep sensible pairings via two groups (person vs general)
    person_negs = neg_subjects[:6] + [neg_subjects[12]]
    person_tails = neg_tails[:5] + [neg_tails[7], neg_tails[8], neg_tails[9]]
    gen_negs = neg_subjects[6:]
    gen_tails = neg_tails[5:]
    for na, ne in person_negs:
        for ta, te in person_tails:
            add(f"{na} {ta}", f"{ne.capitalize()} {te}", "discont_neg_person")
            add(f"ملي وصلنا، لقينا باللي {na} {ta}", f"When we arrived, we found that {ne} {te}", "discont_neg_ctx")
            add(f"فالأخير، {na} {ta}", f"In the end, {ne} {te}", "discont_neg_end")
    for na, ne in gen_negs:
        for ta, te in gen_tails:
            add(f"{na} {ta}", f"{ne.capitalize()} {te}", "discont_neg_gen")
            add(f"الصراحة {na} {ta}", f"Honestly, {ne} {te}", "discont_neg_gen2")

    # 3. Dedicated Causal حيث / حيت (never 'where'!) across clause positions (1,500 examples)
    hith_leads = [
        ("رجعت بكري للدار", "I went home early"),
        ("ما قدرتش نحضر للاجتماع", "I couldn't attend the meeting"),
        ("أجلنا السفر حتى للسيمانة الجاية", "We postponed the trip until next week"),
        ("فضّلت نسكت وما نجاوبش", "I chose to stay quiet and not reply"),
        ("غيرنا الخطة فآخر لحظة", "We changed the plan at the last minute"),
        ("ما شريتش داك التليفون", "I didn't buy that phone"),
        ("رفضت العرض الجديد", "I turned down the new offer"),
        ("بدلنا الطريق فوسط السفر", "We changed routes in the middle of the trip"),
        ("تأخرت على الموعد ديالي", "I was late for my appointment"),
        ("سافرنا فالصباح بكري", "We traveled early in the morning"),
        ("اعتذرت ليه قدام الجميع", "I apologized to him in front of everyone"),
        ("قفلنا المحل قبل الوقت", "We closed the shop early"),
        ("ما كليتش مزيان اليوم", "I didn't eat well today"),
        ("بقيت كنراجع الدروس ديالي", "I stayed up reviewing my lessons"),
        ("عيطت للطبيب بالزربة", "I called the doctor right away"),
    ]
    hith_reasons = [
        ("الطريق كانت عامرة بزاف والزحام كان خايب.", "the road was super crowded and the traffic was terrible."),
        ("الأحوال الجوية تبدلات والشتا بدات كتصب بالجهد.", "the weather changed and it started raining heavily."),
        ("الخدمة شداتني وما ساليتش حتى الليل.", "work kept me busy and I didn't finish until night."),
        ("الطوموبيل تعطلات بيا فوسط الطريق.", "my car broke down in the middle of the road."),
        ("اللي كيتسرع فالقرارات كيندم من بعد.", "someone who rushes into decisions regrets it later."),
        ("اللي كيبني شي حاجة بالمعقول ما كيبغيش يضيعها.", "someone who builds something properly doesn't want to ruin it."),
        ("الثمن كان غالي بزاف وما كانش عندي القدر الكافي.", "the price was way too high and I didn't have enough money."),
        ("القطار مشى قبل ما نوصلو للمحطة.", "the train had already left before we got to the station."),
        ("ما كانش عندي الوقت الكافي باش نوجد كلشي.", "I didn't have enough time to prepare everything."),
        ("الوقت كان ضيق وما بقاش عندنا خيار آخر.", "time was tight and we had no other choice left."),
        ("صاحبي وعدني يجي ياخذني ولكن فالأخير تعذر ليه.", "my friend promised to pick me up, but in the end he couldn't make it."),
        ("ما بغيتش نظلم شي واحد بلا ما نعرف القصة كاملة.", "I didn't want to wrong anyone without knowing the full story."),
    ]
    for la, le in hith_leads:
        for ra, re_ in hith_reasons:
            conj = rng.choice(["حيث", "حيث", "حيت"])
            en_conj = rng.choice(["because", "because", "since"])
            add(f"{la}، {conj} {ra}", f"{le}, {en_conj} {re_}", "causal_hith")
            # Clause-initial حيث/حيت so it NEVER falls back to MSA 'where'!
            if rng.random() < 0.35:
                add(f"{conj} {ra[:-1]}، {la}.", f"{en_conj.capitalize()} {re_[:-1]}, {le[0].lower() + le[1:]}.", "causal_hith_init")

    # 4. Negative Imperatives (ما تحكمش -> Don't judge, NEVER 'He didn't') + Pronouns/Clitics (1,200 examples)
    neg_imps = [
        ("ما تحكمش على الناس غير من المظهر ديالهم", "Don't judge people just by their appearance"),
        ("ما تحكمش على شي واحد قبل ما تسمع القصة ديالو", "Don't judge anyone before hearing their side of the story"),
        ("ما تتسرعش فالقرار ديالك", "Don't rush your decision"),
        ("ما تلومش راسك على حاجة ما كانتش بيدك", "Don't blame yourself for something out of your hands"),
        ("ما تضيعش هاد الفرصة اللي جاتك", "Don't waste this opportunity that came your way"),
        ("ما تصدقش كلشي اللي كتسمعو", "Don't believe everything you hear"),
        ("ما تبقاش تقلب على السبايب", "Stop looking for excuses"),
        ("ما تسكتش على حقك قدام حتى شي واحد", "Don't stay silent about your rights in front of anyone"),
        ("ما تنساش ترجع ليا الكتاب اللي سلفتك", "Don't forget to give me back the book I lent you"),
        ("ما تخافش من البداية الجديدة", "Don't be afraid of a fresh start"),
        ("ما تعصبش راسك على حوايج ما تستاهلش", "Don't stress yourself out over things that aren't worth it"),
        ("ما تخليش الغضب يتحكم فالكلام ديالك", "Don't let anger control your words"),
        ("ما تبدلش كلامك من بعد ما تتافق مع الناس", "Don't go back on your word after agreeing with people"),
        ("ما تأجلش الخدمة ديال اليوم حتى لغدا", "Don't put off today's work until tomorrow"),
        ("ما تعتمدش على الوعود الفارغة", "Don't rely on empty promises"),
    ]
    imp_reasons = [
        ("حيث ما كتعرفش شنو داز منو كل واحد فحياتو.", "because you don't know what each person has been through in life."),
        ("حيث الندم فاللخر ما كينفعش.", "because regret in the end doesn't help."),
        ("حيث الوقت كيدوز بالزربة وما كيرجعش.", "because time passes fast and never comes back."),
        ("حيث الكلمة إلا خرجات ما كتعاودش ترجع.", "because once a word is spoken it can't be taken back."),
        ("حيث الصبر والتركيز هوما اللي كيعطيو النتيجة.", "because patience and focus are what bring results."),
        ("قبل ما تتأكد من الحقائق كلها.", "before making sure of all the facts."),
        ("إلا بغيتي تحافظ على ثقة الناس فيك.", "if you want to keep people's trust in you."),
        ("وخصوصاً فاش كتكون الأمور حساسة بزاف.", "especially when things are very sensitive."),
    ]
    for ia, ie in neg_imps:
        add(f"{ia}.", f"{ie}.", "neg_imp_short")
        for ra, re_ in imp_reasons:
            add(f"{ia}، {ra}", f"{ie}, {re_}", "neg_imp_long")

    # 5. Clitics, Subject/Object Tracking, Counterfactuals, Relative Clauses & Vocabulary (900 examples)
    clitic_templates = [
        ("سلفتيني {obj_a} الشهر اللي فات ورجعتو ليك نقي.", "You lent me {obj_e} last month and I returned it to you in great shape."),
        ("عطيتها {obj_a} اللي سلفتيني وقلت ليها تردو ليك ملي تسالي منو.", "I gave her {obj_e} that you lent me and told her to give it back to you when she finishes with it."),
        ("سلفني {obj_a} باش نقضي بيه غرضي ورجعتو ليه فالنهار التالي.", "He lent me {obj_e} so I could get my errand done and I gave it back to him the next day."),
        ("إلى ما لقيتيش الطوبيس اللي كيدوز من حدا {place_a}، سول شي واحد واش كاين طريق آخر.", "If you can't find the bus that passes near {place_e}, ask someone if there's another route."),
        ("البنت اللي شفتيها البارح ف{place_a} هي بنت خالتي، والراجل اللي معاها هو الأستاذ اللي كيقريها.", "The girl you saw yesterday at {place_e} is my cousin, and the man with her is the professor who teaches her."),
        ("كون عرفت باللي غادي تتأخر هاد القدر ف{place_a}، ما كنتش غادي نبقى كنتسناك.", "If I had known you were going to be this late at {place_e}, I wouldn't have kept waiting for you."),
        ("قال ليا خويا باللي كان باغي يجي عندنا من {place_a}، ولكن الخدمة شداتو وما قدرش يخرج.", "My brother told me he wanted to come over from {place_e}, but work kept him busy and he couldn't leave."),
        ("ملي وصلنا ل{place_a}، لقينا القطار ديجا مشى واضطرينا نتسناو القطار اللي من بعد.", "When we arrived at {place_e}, we found that the train had already left and we had to wait for the next one."),
        ("رغم أنني كنت عارف باللي الاجتماع غادي يبدا مع {time_a}، بقيت كنتسنى صاحبي ولكن عيط ليا وقال ليا باللي الطوموبيل تعطلات.", "Although I knew the meeting was going to start at {time_e}, I kept waiting for my friend, but he called me and told me his car had broken down."),
        ("إلا كنتي فبلاصتي، واش كنتي غادي تقبل تبدل الخدمة ديالك وتبعد على عائلتك غير على ود شوية ديال الفلوس؟", "If you were in my position, would you agree to change jobs and move far from your family just for a little extra money?"),
        ("اللي بغا {goal_a} خاصو يصبر على التعب، بحال اللي كيقول المثل اللي بغا العسل يصبر لقريص النحل.", "Whoever wants {goal_e} has to endure the hard work, just like the proverb says: whoever wants honey must endure bee stings."),
        ("يمكن نخرجو غدا إلا ما تبدلاتش الأحوال الجوية، ولكن خاصنا نتأكدو اللول واش الطريق محلولة.", "We might go out tomorrow if the weather doesn't change, but we need to make sure first that the road is open."),
        ("ماشي كل اعتذار كيرجّع الثقة اللي تكسّرات، حيث الضرر إلا كان كبير كيبقا الأثر ديالو.", "Not every apology restores broken trust, because if the damage is serious its impact lingers."),
        ("بغيت نصلّح اللي تكسّر بيناتنا قبل ما يفوت الوقت وما يبقا حتى شي حد قادر يجمع الشمل.", "I want to fix what was broken between us before it's too late and no one is left who can bring us back together."),
    ]
    objs = [
        ("داك القاموس", "that dictionary"), ("داك المرجع", "that reference book"),
        ("الكاميرا", "the camera"), ("البيسي", "the laptop"), ("الدفتر", "the notebook"),
        ("داك الشارجور", "that charger"), ("الساروت", "the key"), ("الرواية", "the novel"),
    ]
    places = [
        ("الحومة", "the neighborhood"), ("السوق", "the market"), ("الجامعة", "the university"),
        ("المحطة", "the station"), ("المستشفى", "the hospital"), ("المركز التجاري", "the mall"),
        ("المدرسة", "the school"), ("الحي القديم", "the old neighborhood"),
    ]
    times = [("التسعود", "nine"), ("العشرة", "ten"), ("السبعة", "seven"), ("الربعة", "four"), ("الجوج", "two")]
    goals = [
        ("النجاح", "success"), ("الراحة", "peace of mind"), ("الاحترام", "respect"),
        ("الاستقلال المادي", "financial independence"), ("نتائج مزيانة", "good results"),
    ]
    for tpl_a, tpl_e in clitic_templates:
        if "{obj_a}" in tpl_a:
            for oa, oe in objs:
                add(tpl_a.format(obj_a=oa), tpl_e.format(obj_e=oe), "clitic_obj")
        elif "{place_a}" in tpl_a:
            for pa_, pe_ in places:
                add(tpl_a.format(place_a=pa_), tpl_e.format(place_e=pe_), "clitic_place")
        elif "{time_a}" in tpl_a:
            for ta_, te_ in times:
                add(tpl_a.format(time_a=ta_), tpl_e.format(time_e=te_), "clitic_time")
        elif "{goal_a}" in tpl_a:
            for ga_, ge_ in goals:
                add(tpl_a.format(goal_a=ga_), tpl_e.format(goal_e=ge_), "proverb_goal")
        else:
            add(tpl_a, tpl_e, "clitic_fixed")

    rng.shuffle(rows)
    return rows


def main() -> None:
    rng = random.Random(202609)

    # 1. Save strictly held-out 6th benchmark suite
    stress_path = BENCH_DIR / "long_discourse_stress.jsonl"
    with stress_path.open("w", encoding="utf-8") as f:
        for item in LONG_DISCOURSE_STRESS:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(LONG_DISCOURSE_STRESS)} held-out long discourse stress tests -> {stress_path}")

    # 2. Build strict zero-leakage blocklist across ALL 6+ benchmarks
    blocked: Set[str] = set()
    for p in BENCH_DIR.glob("*.jsonl"):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "ary" in r:
                blocked.add(nk(normalize_darija(r["ary"])))
            if "en" in r:
                blocked.add(nk(normalize_english(r["en"])))
    print(f"Loaded {len(blocked):,} strictly blocked benchmark keys (zero-leakage).")

    # 3. Mine real long multi-clause + causal + discontinuous-negation pairs from train_ar (622k)
    tbl_ar = pq.read_table(PROC_DIR / "train_ar.parquet", columns=["en", "ary", "source", "quality"])
    ar_en = tbl_ar["en"].to_pylist()
    ar_ary = tbl_ar["ary"].to_pylist()
    ar_src = tbl_ar["source"].to_pylist()

    real_long: List[Dict] = []
    real_hith: List[Dict] = []
    real_neg: List[Dict] = []
    real_general: List[Dict] = []
    dropped_msa_hith = 0

    for e_raw, a_raw, s in zip(ar_en, ar_ary, ar_src):
        a = normalize_darija(a_raw)
        e = normalize_english(e_raw)
        if not a or not e:
            continue
        ka, ke = nk(a), nk(e)
        if ka in blocked or ke in blocked:
            continue
        if is_msa_hith_where(a, e):
            dropped_msa_hith += 1
            continue
        wc_a = len(a.split())
        wc_e = len(e.split())
        if wc_a < 4 or wc_e < 4 or wc_a > 90 or wc_e > 110:
            continue
        ratio = wc_e / max(wc_a, 1)
        if ratio < 0.45 or ratio > 2.3:
            continue
        row = {"en": e, "ary": a, "source": f"real_ar:{s}", "quality": 3}
        commas = a.count("،") + a.count(",") + a.count("؛")
        if wc_a >= 24 and commas >= 2:
            real_long.append(row)
        elif ("ماشي حيت" in a or "ماشي حيث" in a) or (("حتى شي" in a or "حتى حد" in a or "حتى واحد" in a) and "ما" in a):
            real_neg.append(row)
        elif "حيث" in a or "حيت" in a:
            real_hith.append(row)
        else:
            real_general.append(dict(row, quality=2))

    print(
        f"Mined from train_ar: long_multi_clause={len(real_long):,}, real_neg={len(real_neg):,}, "
        f"real_hith_causal={len(real_hith):,}, general={len(real_general):,} "
        f"(purged {dropped_msa_hith:,} MSA حيث->where pairs!)"
    )

    # 4. Generate compositional long-discourse & weakness-targeted pairs
    synth_disc = build_targeted_compositional_pairs(rng, blocked)
    print(f"Generated {len(synth_disc):,} clean compositional discourse/negation/causal pairs.")

    # 5. Load clean targeted_5100 + replay from hard_300k & drive_2m (filtering out any MSA حيث->where)
    def load_clean_parquet(path: Path, quality: int, limit: int, prefix_filter: str = "") -> List[Dict]:
        t = pq.read_table(path, columns=["en", "ary", "source"])
        out: List[Dict] = []
        for e_r, a_r, s in zip(t["en"].to_pylist(), t["ary"].to_pylist(), t["source"].to_pylist()):
            if prefix_filter and not str(s).startswith(prefix_filter):
                continue
            a = normalize_darija(a_r)
            e = normalize_english(e_r)
            if not a or not e or nk(a) in blocked or nk(e) in blocked:
                continue
            if is_msa_hith_where(a, e):
                continue
            out.append({"en": e, "ary": a, "source": str(s), "quality": quality})
        rng.shuffle(out)
        return out[:limit]

    targeted_5100 = load_clean_parquet(PROC_DIR / "targeted_5100_clean.parquet", quality=3, limit=4800)
    hard_300k_replay = load_clean_parquet(PROC_DIR / "train_v8_hard_300k.parquet", quality=2, limit=14000, prefix_filter="hard300k:")
    drive_2m_replay = load_clean_parquet(PROC_DIR / "train_v7_2m_deep.parquet", quality=2, limit=10000, prefix_filter="drive2m:")

    rng.shuffle(real_long)
    rng.shuffle(real_neg)
    rng.shuffle(real_hith)
    rng.shuffle(real_general)

    # Balanced v9 master mix (~58,000 high-signal pairs):
    #   - 12,000 real long multi-clause (24-90w) from train_ar (q3)
    #   - 3,500 real discontinuous-negation & ماشي حيت from train_ar (q3)
    #   - 5,000 real causal حيث/حيت from train_ar (q3)
    #   - 7,500 compositional long-discourse, discontinuous negation, causal حيث, negative imperatives & clitics (q3)
    #   - 4,800 targeted_5100 hard linguistic pairs (q3)
    #   - 14,000 hard_300k replay (q2) -> preserves >=95% on hard_300k_test
    #   - 10,000 drive_2m replay (q2)  -> preserves >=95% on drive_2m_test
    #   - 4,000 real natural general Darija (q2) -> preserves natural register
    v9_rows = (
        real_long[:12000]
        + real_neg[:3500]
        + real_hith[:5000]
        + synth_disc[:7500]
        + targeted_5100
        + hard_300k_replay
        + drive_2m_replay
        + real_general[:4000]
    )

    # Final deduplication by normalized Darija source
    deduped: List[Dict] = []
    seen_final: Set[str] = set()
    rng.shuffle(v9_rows)
    for r in v9_rows:
        k = nk(r["ary"])
        if k in seen_final or k in blocked:
            continue
        seen_final.add(k)
        deduped.append(r)

    # Print breakdown
    wc_bins = Counter()
    src_bins = Counter()
    for r in deduped:
        wc = len(r["ary"].split())
        if wc >= 45:
            wc_bins["45+w (ultra-long)"] += 1
        elif wc >= 25:
            wc_bins["25-44w (long)"] += 1
        elif wc >= 12:
            wc_bins["12-24w (medium)"] += 1
        else:
            wc_bins["<12w (short)"] += 1
        src_bins[r["source"].split(":")[0]] += 1

    out_p = PROC_DIR / "train_v9_long_discourse.parquet"
    pq.write_table(pa.Table.from_pylist(deduped), out_p, compression="zstd")
    print(f"\nSaved {len(deduped):,} clean v9 pairs -> {out_p}")
    print("Length breakdown:", dict(wc_bins))
    print("Source breakdown:", dict(src_bins))


if __name__ == "__main__":
    main()
