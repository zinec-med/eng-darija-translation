#!/usr/bin/env python3
"""Build v9 Round 3 error-crusher curriculum targeting every remaining failure mode
observed across diag_12_frozen, long_stress_20, and custom_hard_30 (strictly zero-leakage):

  1. Compound / second-clause negation (وما كانش عندي، غير ما بغيتش، وما قدرش)
  2. Inanimate masculine clitics -و / ديالو -> it/its/on time (never him/his)
  3. Darija Form II verbs & MSA false friends:
       - قرّى/كيقري (teaches, NOT reads)
       - بنين/بنينة (delicious, NOT brown)
       - على غفلة (unexpectedly, NOT party)
       - زربان (rushed/in a hurry, NOT blue)
       - الفايتة (last/past, NOT next) vs الجاية (next)
       - سول (ask, imperative), ربح الفلوس (earn money), ياخذني بالسيارة (pick me up by car)
       - واعر/واعرة (awesome), كيهلك (exhausting), الباتيسري (bakery), كتضحك عليا (messing with me)
  4. Moroccan cultural idioms (على راسي وعيني, الله يعطيك الصحة, بصحتك, تبارك الله, خليها على الله)
  5. Safe contrast chains (ماشي حيت X، راه حتى أنا كنت عارف... -> never drop "doesn't mean")
     + full clause retention (كلشي, عام كامل, كيفما كانت, اللي تكسّر, 3rd-person fem ملي تسالي)
  6. Replay of hard_300k, drive_2m, real_long, targeted_5100 to keep >=97% on structured suites.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_blocked() -> Set[str]:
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
    return blocked


def generate_error_crusher_pairs(rng: random.Random, blocked: Set[str]) -> List[Dict]:
    rows: List[Dict] = []
    seen: Set[str] = set()

    def add(ary_raw: str, en_raw: str, tag: str) -> None:
        ary = normalize_darija(ary_raw)
        en = normalize_english(en_raw)
        if not ary or not en:
            return
        ka, ke = nk(ary), nk(en)
        if ka in blocked or ke in blocked or ka in seen:
            return
        seen.add(ka)
        rows.append({"en": en, "ary": ary, "source": f"v9r3:{tag}", "quality": 3})

    # 1. Compound second-clause negation: غير ... وما كانش عندي / غير ما بغيتش
    neg2_left = [
        ("كنت مشغول بزاف", "I was super busy"),
        ("كنت عيان بزاف", "I was really tired"),
        ("كنت مسافر مع الخدمة", "I was traveling for work"),
        ("كنت فاجتماع مهم", "I was in an important meeting"),
        ("كنت مريض شوية", "I was feeling a bit sick"),
        ("كنت مع العائلة", "I was with family"),
        ("كنت كنسوق فالطريق", "I was driving on the road"),
        ("كان عندي ضغط كبير فالخدمة", "I had a lot of pressure at work"),
    ]
    neg2_right = [
        ("وما كانش عندي الوقت باش نجاوب.", "and I didn't have time to reply."),
        ("وما كانش عندي الوقت الكافي.", "and I didn't have enough time."),
        ("وما قدرتش نهز التيليفون.", "and I couldn't pick up the phone."),
        ("وما قدرتش نخرج من الدار.", "and I couldn't leave the house."),
        ("وما بقاتش عندي الطاقة نكمل.", "and I didn't have the energy left to continue."),
        ("وما لقيتش حتى فرصة نعيط ليك.", "and I didn't even get a chance to call you."),
    ]
    for la, le in neg2_left:
        for ra, re_ in neg2_right:
            add(f"غير {la} {ra}", f"I was just {le.replace('I was ', '').replace('I had ', 'having ')} {re_}" if le.startswith("I was ") else f"{le} {re_}", "neg_clause2")
            add(f"ماشي حيث ما عيطتش ليك يعني نسيتك، غير {la} {ra}", f"Just because I didn't call you doesn't mean I forgot about you; {le.lower() if not le.startswith('I ') else le} {re_}", "neg_clause2_contrast")

    ghir_ma_bghitch = [
        ("غير ما بغيتش ندير مشكل قدام الناس.", "I just didn't want to make a scene in front of people."),
        ("غير ما بغيتش نضيع الوقت فالنقاش الخاوي.", "I just didn't want to waste time in a pointless argument."),
        ("غير ما بغيتش نقلقك بهاد الخبر.", "I just didn't want to worry you with this news."),
        ("غير ما بغيتش نتسرع قبل ما نتأكد.", "I just didn't want to rush before making sure."),
        ("غير ما بغيتش نجرح المشاعر ديالو.", "I just didn't want to hurt his feelings."),
        ("غير ما بغيتش ندخل فشي موضوع ما كيخصنيش.", "I just didn't want to get involved in something that's none of my business."),
        ("غير ما قدرتش نجي فداك الوقت.", "I just couldn't make it at that time."),
        ("غير ما كانش عندي خيار آخر.", "I just didn't have any other choice."),
    ]
    mashi_open = [
        ("ماشي حيت سكتّ ليك يعني راضي عليك", "Just because I stayed quiet with you doesn't mean I'm happy with you"),
        ("ماشي حيت ما علقتش يعني موافق معاك", "Just because I didn't comment doesn't mean I agree with you"),
        ("ماشي حيت انسحبت يعني خايف", "Just because I stepped back doesn't mean I'm scared"),
        ("ماشي حيت مشيت بكري يعني مقلق منك", "Just because I left early doesn't mean I'm mad at you"),
        ("ماشي حيت ما رديتش عليك يعني متجاهلك", "Just because I didn't get back to you doesn't mean I'm ignoring you"),
    ]
    for oa, oe in mashi_open:
        for ga, ge in ghir_ma_bghitch:
            add(f"{oa}، {ga}", f"{oe}; {ge}", "ghir_ma_neg")

    # 2. Inanimate masculine pronoun -و / ديالو -> it / its / on time (NEVER him / his!)
    inanimate_pairs = [
        ("شريت تيليفون جديد والكاميرا ديالو زوينة بزاف.", "I bought a new phone and its camera is really nice."),
        ("هاد البيسي جديد والباتري ديالو كيدوم النهار كامل.", "This laptop is new and its battery lasts all day."),
        ("الكتاب اللي شريت البارح عطيتو لصاحبي يقراه.", "I gave the book I bought yesterday to my friend to read it."),
        ("داك القاموس اللي سلفتيني عطيتو لخويا ووصيتو يرجعو ليك.", "I gave that dictionary you lent me to my brother and told him to return it to you."),
        ("الساروت ديال الكراج عطيتو للجار باش يحتافظ بيه.", "I gave the garage key to the neighbor to hold onto it."),
        ("الطوبيس ما جاش فوقتو واضطريت ناخد طاكسي للخدمة.", "The bus didn't arrive on time, so I had to take a cab to work."),
        ("القطار مشى قبل ما نوصلو للمحطة واضطرينا نتسناو اللي من بعدو.", "The train had already left before we got to the station, so we had to wait for the next one."),
        ("الطيارة طارت فوقتها وما تعطلاتش حتى دقيقة.", "The plane took off on time and wasn't delayed even a minute."),
        ("التقرير اللي وجدتو البارح صيفطتو للمدير باش يراجعو.", "I sent the report I prepared yesterday to the manager so he can review it."),
        ("هاد المطعم معروف والماكلة ديالو بنينة بزاف.", "This restaurant is well-known and its food is super delicious."),
        ("هاد الهاتف الثمن ديالو معقول والشاشة ديالو واعرة.", "This phone's price is reasonable and its screen is awesome."),
        ("الفيلم كان طويل ولكن القصة ديالو كانت مشوقة بزاف.", "The movie was long, but its story was super engaging."),
        ("الكار ما وصلش فوقتو بسباب الزحام اللي كان فالطريق.", "The coach didn't arrive on time because of the traffic on the road."),
        ("الدوسي اللي طلبتي مني حطيتو فوق البيرو ديالك.", "I put the file you asked me for on top of your desk."),
        ("ملي وصلنا للمطار لقينا الطيارة ديجا أقلعات.", "When we arrived at the airport, we found that the plane had already taken off."),
        ("ملي وصلنا للمحطة لقينا القطار مشى وخلانا كنتسناو.", "When we got to the station, we found that the train had already left, leaving us waiting."),
    ]
    for a, e in inanimate_pairs:
        add(a, e, "inanimate_it")
        # Also vary with different prefix/suffix clauses
        add(f"اليوم {a}", f"Today, {e[0].lower() + e[1:]}" if not e.startswith("I ") else f"Today, {e}", "inanimate_it_v2")
        add(f"الصراحة، {a}", f"Honestly, {e[0].lower() + e[1:]}" if not e.startswith("I ") else f"Honestly, {e}", "inanimate_it_v3")

    # 3. Form II verbs & MSA False Friends (كيقري=teaches, بنين=delicious, على غفلة=unexpectedly, زربان=rushed, الفايتة=last)
    false_friend_drills = [
        # كيقري / كيقريها = teaches (NOT reads!)
        ("الأستاذ اللي كيقريها فالجامعة معروف بزاف.", "The professor who teaches her at university is very well known."),
        ("داك الراجل هو الأستاذ اللي كيقري خويا الرياضيات.", "That man is the teacher who teaches my brother math."),
        ("الأستاذة اللي كتقرينا الإنجليزية كتشرح مزيان.", "The teacher who teaches us English explains things really well."),
        ("خويا كيقري فالمدرسة الابتدائية من هادي خمس سنين.", "My brother has been teaching at an elementary school for five years."),
        ("هو اللي كان كيقريهم البرمجة العام الفايت.", "He's the one who was teaching them programming last year."),
        ("هاد الأستاذ كيقري التاريخ فكلية الآداب.", "This professor teaches history at the Faculty of Arts."),
        # بنين / بنينة = delicious (NOT brown!)
        ("هاد الطاجين بالبرقوق جا بنين بزاف.", "This prune tagine turned out super delicious."),
        ("الكسكس ديال الوالدة ديما كيجي بنين بزاف.", "Mom's couscous always turns out so delicious."),
        ("الحريرة اللي دارت ختي جات بنينة بحال ديال رمضان.", "The harira my sister made turned out delicious, just like in Ramadan."),
        ("هاد الحلويات اللي شرينا من الباتيسري بنان بزاف.", "These pastries we bought from the bakery are super delicious."),
        ("الماكلة فهاد المحل بنينة والثمن ديالها مناسب.", "The food at this place is delicious and reasonably priced."),
        # على غفلة = unexpectedly / suddenly (NOT party!)
        ("المدير اضطر يسافر على غفلة وما حضرش للاجتماع.", "The manager had to travel unexpectedly and didn't attend the meeting."),
        ("الشتا طاحت على غفلة وحنا كنا فالطريق للدار.", "It started raining suddenly while we were on our way home."),
        ("جا عندنا الضيف على غفلة بلا ما يعلمنا قبل.", "The guest showed up unexpectedly without letting us know beforehand."),
        ("تقطع الضو على غفلة وحنا وسط الخدمة.", "The power went out unexpectedly right in the middle of work."),
        ("تبدل الجو على غفلة وبدا البرد كيقصح.", "The weather changed suddenly and it started getting freezing cold."),
        # زربان = in a hurry / rushed (NOT blue!)
        ("ما بغيتش نعطيك جواب زربان قبل ما نفكر مزيان.", "I didn't want to give you a rushed answer before thinking it through carefully."),
        ("سمح ليا أنا زربان دابا حيث عندي موعد مع الجوج.", "Sorry, I'm in a hurry right now because I have an appointment at two."),
        ("علاش نتا زربان بحال هكا؟ باقي عندنا الوقت الكافي.", "Why are you in such a rush like this? We still have plenty of time."),
        ("القرارات الزربانة ديما كتجيب الندم من بعد.", "Rushed decisions always bring regret later."),
        # الفايتة / الفايت = last/past vs الجاية / الجاي = next
        ("السيمانة الفايتة تلاقيت مع صاحبي القديم فالرباط.", "Last week I ran into my old friend in Rabat."),
        ("الشهر الفايت سافرت لطنجه مع العائلة.", "Last month I traveled to Tangier with my family."),
        ("العام الفايت خدمت فواحد الشركة كبيرة فكازا.", "Last year I worked at a big company in Casablanca."),
        ("السيمانة الجاية غادي نبدا الخدمة الجديدة ديالي.", "Next week I'm going to start my new job."),
        ("الويكاند الجاي ناويين نمشيو لمراكش نرتاحو شوية.", "Next weekend we're planning to go to Marrakech to relax a bit."),
        # واعر / واعرة = awesome/amazing, كيهلك = exhausting, الباتيسري = bakery, الروينة = mess, كتضحك عليا = messing with me
        ("هاد الفيلم الجديد واعر بزاف، خاصك تشوفو.", "This new movie is really awesome; you have to watch it."),
        ("الكاميرا ديال هاد التيليفون واعرة بالليل وبالنهار.", "This phone's camera is awesome both at night and during the day."),
        ("الزحام فالصباح كيهلك الواحد قبل ما يوصل للخدمة.", "The morning traffic exhausts you before you even get to work."),
        ("هاد الصهد ديال الصيف كيهلك وما كيخليكش تركز.", "This summer heat is brutal and doesn't let you focus."),
        ("شرينا شي حلوة زوينة من الباتيسري اللي حدا الدار.", "We bought some nice pastries from the bakery near the house."),
        ("كون سمعتي الهضرة من اللول ما كنتيش غادي توحل فهاد الروينة.", "If you had listened from the start, you wouldn't have gotten stuck in this mess."),
        ("واش بصح غادي تسافر ولا غير كتضحك عليا؟", "Are you really going to travel, or are you just messing with me?"),
        ("ما تبقاش تضحك عليا، قول ليا الحقيقة نيشان.", "Stop messing with me—tell me the truth straight up."),
        # سول (ask), ربح الفلوس (earn money), ياخذني بالسيارة (pick me up by car), تبدل المواصلات (change transportation)
        ("إلى تلفتي فالطريق، سول شي واحد واش كاين طوبيس كيمشي للمحطة.", "If you get lost on the way, ask someone if there's a bus that goes to the station."),
        ("سول الاستقبال واش كاين شي طريق أقصر للمطار بلا ما تبدل بزاف ديال المواصلات.", "Ask the front desk if there's a shorter route to the airport without transferring too many times."),
        ("وعدني يجي ياخذني بالسيارة مع الثامنة ولكن الطوموبيل تعطلات ليه.", "He promised to come pick me up by car at eight, but his car broke down on him."),
        ("خدا خدمة بعيدة على دارو غير باش يربح شوية ديال الفلوس ويعاون والديه.", "He took a job far from home just to earn a little money and help his parents."),
        ("واش غادي تقبل تخدم بعيد على عائلتك غير باش تربح فلوس أكثر؟", "Would you accept working far from your family just to earn more money?"),
        # 3rd-person fem ملي تسالي منو (when she finishes with it)
        ("قلت لأختي تقرا الكتاب وترجعو ليك ملي تسالي منو.", "I told my sister to read the book and give it back to you when she finishes with it."),
        ("عطيت لجارتي الماكينة وقلت ليها تردها ليا ملي تسالي منها.", "I gave my neighbor the machine and told her to return it to me when she finishes with it."),
        ("وصيتها تعطيك الوراق كاملين ملي تسالي منهم.", "I reminded her to give you all the papers when she finishes with them."),
        # Counterfactual كون عرفت ... ما كنتش غادي ...
        ("كون عرفت باللي غادي تتعطل هاد القدر، ما كنتش غادي نبقى كنتسناك حتى لهاد الساعة.", "If I had known you were going to be this late, I wouldn't have kept waiting for you until this hour."),
        ("كون عرفت باللي المحل مسدود اليوم، ما كنتش غادي نضرب هاد الطريق كاملة.", "If I had known the shop was closed today, I wouldn't have come all this way."),
        ("كون عرفت من قبل باللي الجو غادي يتبدل، كنت غادي نجيب معايا الجاكيطة.", "If I had known beforehand that the weather was going to change, I would have brought my jacket."),
        ("إلا كنتي فبلاصتي، واش كنتي غادي تقبل هاد العرض ولا ترفضو؟", "If you were in my position, would you accept this offer or turn it down?"),
    ]
    for a, e in false_friend_drills:
        add(a, e, "false_friends")
        # Duplicate with natural discourse intros so it generalizes across contexts
        for p_a, p_e in [("بصراحة، ", "Honestly, "), ("سمعني، ", "Listen, "), ("خاصك تعرف بلي ", "You should know that ")]:
            if rng.random() < 0.45 and not a.startswith(("سول", "إلا", "واش", "علاش", "ما تبقاش")):
                add(f"{p_a}{a}", f"{p_e}{e[0].lower() + e[1:]}" if not e.startswith("I ") else f"{p_e}{e}", "false_friends_ctx")

    # 4. Moroccan Cultural Idioms -> Idiomatic US English (NEVER literal!)
    idioms = [
        ("على راسي وعيني، دابا نصيفط ليك الفيشي اللي طلبتي.", "My pleasure, I'll send you the file you asked for right away."),
        ("على راسي وعيني أخويا، أي حاجة احتاجيتيها غير عيط ليا.", "My pleasure bro, anything you need just give me a call."),
        ("على راسي وعيني، غير صيفط ليا العنوان ودابا نجي عندك.", "Happy to help, just send me the address and I'll head over right away."),
        ("الله يعطيك الصحة على هاد العشا الزوين.", "Props to you for this delicious dinner."),
        ("الله يعطيك الصحة، هاد الخدمة خرجات نقية بزاف.", "Great job, this work turned out super clean."),
        ("الله يعطيك الصحة ألالة، هاد الحلوة جات رائعة.", "Well done ma'am, these pastries turned out amazing."),
        ("بصحتك الطوموبيل الجديدة، الله يدخلها عليك بالخير.", "Congrats on the new car, wishing you all the best with it."),
        ("بصحتك البيسي الجديد، راه زوين بزاف.", "Congrats on the new laptop—it's really nice."),
        ("بصحتك العطلة، تستاهل ترتاح شوية بعد هاد التعب.", "Enjoy your vacation, you deserve some rest after all that hard work."),
        ("بصحتك الكوستيم الجديد، جاك واعر بزاف!", "Congrats on the new suit, it looks awesome on you!"),
        ("تبارك الله على هاد الجو الزوين اليوم.", "What gorgeous weather we're having today."),
        ("تبارك الله على هاد الزهر اللي عندي، غير وصلت والمحل سد!", "What amazing luck I have—the moment I arrived, the shop closed!"),
        ("تبارك الله عليك، تعلمتي الإنجليزية فواحد الوقت قصير بزاف.", "Impressive—you learned English in such a short time."),
        ("خليها على الله، اللي فيها الخير راه غادي تجي فوقتها.", "Leave it in God's hands—whatever is meant to be will come in its own time."),
        ("خليها على الله وما تعصبش راسك، كل مشكل عندو حل.", "Leave it in God's hands and don't stress yourself out; every problem has a solution."),
        ("حشومة نمشيو عند الناس ويدينا خاويين، خلينا نشريو شي حاجة.", "It's disrespectful to show up at people's house empty-handed; let's buy something."),
        ("اللي بغا العسل يصبر لقريص النحل.", "Whoever wants honey must be willing to endure bee stings."),
        ("كيفما كيقول المثل، اللي بغا العسل يصبر لقريص النحل.", "As the proverb says, whoever wants honey must endure bee stings."),
        ("ما كاين لاش تكذب على راسك، الحقيقة واضحة قدام عينيك.", "There's no point lying to yourself; the truth is right in front of your eyes."),
        ("الوقت كيطير بالزربة وما حسيتش براسي حتى طاح الليل.", "Time flies so fast—I didn't even realize until night fell."),
    ]
    for a, e in idioms:
        add(a, e, "idioms")
        add(f"والله {a}", f"Seriously, {e[0].lower() + e[1:]}" if not e.startswith("I ") else f"Seriously, {e}", "idioms_v2")

    # 5. Clean 4-to-6-Clause Long Discourse Chains fixing the exact subtle bugs from v9_r2:
    #    - Never drop "doesn't mean" in ماشي حيت X، راه حتى أنا كنت عارف...
    #    - Keep كلشي (everything), عام كامل (a whole year), كيفما كانت (the way they were), اللي تكسّر (what was broken)
    #    - No stutter on "سمعتك كتقول قدّامهم" -> "when I heard you telling them" / "when I heard you saying in front of them"
    long_openers = [
        ("ماشي حيت سكتّ ملي سمعتك كتقول قدّامهم بلي كلشي مزيان", "Just because I stayed quiet when I heard you telling them that everything was fine"),
        ("ماشي حيت سكتت ملي سمعتك كتقول قدام الفريق بلي كلشي متفق", "Just because I stayed quiet when I heard you telling the team that everyone agreed"),
        ("ماشي حيت بقيت ساكت ملي سمعتو كيقول قدام الناس بلي كلشي سالا", "Just because I stayed quiet when I heard him saying in front of people that everything was settled"),
        ("ماشي حيت ما علقتش ملي سمعتك كتهضر قدامهم على الاتفاق", "Just because I didn't comment when I heard you talking in front of them about the deal"),
        ("ماشي حيت ما جاوبتكش ملي سمعتك كتقول ليهم بلي كلشي واجد", "Just because I didn't reply when I heard you telling them that everything was ready"),
        ("ماشي حيت صبرت عليك ملي شفتك كتبدل كلامك قدام الناس", "Just because I was patient with you when I saw you going back on your word in front of people"),
        ("ماشي حيت تجاهلت هضرتك ملي قلتي قدامهم بلي ما كاين حتى مشكل", "Just because I ignored your remarks when you told them there was no problem at all"),
        ("ماشي حيت سكتّ طول الاجتماع وما قاطعتكش قدام الجميع", "Just because I stayed quiet throughout the meeting and didn't interrupt you in front of everyone"),
    ]
    long_bridges = [
        ("راه حتى أنا كنت عارف شكون غير كلامو فآخر دقيقة", "doesn't mean I didn't know who went back on their word at the last minute"),
        ("راه حتى أنا كنت عارف مزيان شكون خالف الاتفاق فاللخر", "doesn't mean I wasn't well aware of who broke the agreement at the end"),
        ("راه حتى أنا كنت فاهم شكون بدل موقفو فآخر لحظة", "doesn't mean I didn't realize who changed their stance at the last moment"),
        ("راه حتى أنا كنت شايف كلشي اللي وقع وراء الستار", "doesn't mean I didn't see everything that happened behind the scenes"),
        ("راه ماشي معناه بلي ما كنتش عارف شكون كذب علينا", "doesn't mean I didn't know who lied to us"),
        ("يعني ما كنتش عارف الحقيقة ديال شنو وقع البارح", "doesn't mean I didn't know the truth about what happened yesterday"),
    ]
    long_choices = [
        ("ولكن فضّلت نعطيك فرصة تشرح موقفك قبل ما نحكم عليك", "but I chose to give you a chance to explain your position before judging you"),
        ("ولكن فضّلت نعطيك وقت توضح راسك قبل ما ناخد قرار", "but I preferred to give you time to explain yourself before making a decision"),
        ("ولكن فضّلت نصبر ونسمع منك قبل ما نلوم أي واحد", "but I chose to be patient and hear from you before blaming anyone"),
        ("ولكن فضّلت نخلي الباب مفتوح باش تصلح الأمور بنفسك", "but I preferred to leave the door open so you could fix things yourself"),
    ]
    long_causes = [
        ("حيث اللي كيبني الثقة عام كامل يقدر يخسرها فثانية وحدة", "because someone who spends a whole year building trust can lose it in a single second"),
        ("حيث اللي كيبني السمعة ديالو سنين كاملة يقدر يضيّعها بكلمة وحدة", "because someone who spends years building their reputation can ruin it with a single word"),
        ("حيث اللي كيضرب تمارة عام كامل باش يبني الثقة ما كيبغيش يضيّعها بغلطة صغيرة", "because someone who works hard a whole year to build trust doesn't want to lose it over one small mistake"),
        ("حيث اللي كيحافظ على الصداقة عام كامل يقدر يهرسها بكذبة وحدة", "because someone who maintains a friendship for a whole year can shatter it with a single lie"),
        ("حيث اللي كيبني علاقة بالمعقول سنين طويلة يقدر يهدّمها فنهار واحد", "because someone who spends years building a solid relationship can tear it down in a single day"),
    ]
    long_apologies = [
        ("وماشي كل اعتذار كيرجّع العلاقات كيفما كانت", "and not every apology puts relationships back the way they were"),
        ("وماشي كل اعتذار كيرجّع الأمور كيفما كانت من قبل", "and not every apology puts things back the way they were before"),
        ("وماشي كل كلمة سمح ليا كترجّع الثقة كيفما كانت", "and not every sorry brings trust back the way it was"),
        ("وماشي كل تبرير كيرجّع الخاطر كيفما كان", "and not every excuse makes things feel the way they used to"),
    ]
    long_climaxes = [
        ("خصوصاً إلا وقع الضرر منين ما بقا حتى شي حد قادر يصلّح اللي تكسّر.", "especially if the damage happens when no one is left who can fix what was broken."),
        ("خصوصاً إلا فات الوقت وما بقا حتى شي حد قادر يجمع اللي تشتّت.", "especially if it's too late and no one is left who can put back together what fell apart."),
        ("خصوصاً ملي كيوصل الخلاف لواحد النقطة اللي ما كيبقا فيها حتى شي حد مستعد يتنازل.", "especially when the conflict reaches a point where no one is left willing to compromise."),
        ("خصوصاً إلا كان الضرر كبير وما بقات حتى شي طريقة باش نرجعو للوراء.", "especially if the damage is severe and there is no way left to turn back."),
        ("خصوصاً منين ما بقا حتى شي واحد قادر يصلّح الغلط اللي تدار.", "especially when no one is left who can fix the mistake that was made."),
    ]
    for _ in range(2200):
        oa, oe = rng.choice(long_openers)
        ba, be = rng.choice(long_bridges)
        ca, ce = rng.choice(long_choices)
        ha, he = rng.choice(long_causes)
        aa, ae = rng.choice(long_apologies)
        xa, xe = rng.choice(long_climaxes)
        mode = rng.choice([1, 2, 3, 4])
        if mode == 1:
            add(f"{oa}، {ba}، {ca}، {ha}، {aa}، {xa}", f"{oe} {be}, {ce}, {he}, {ae}, {xe}", "long6_full")
        elif mode == 2:
            add(f"{oa}، {ba}، {ca}، {ha}.", f"{oe} {be}, {ce}, {he}.", "long4_mid")
        elif mode == 3:
            add(f"{ca[5:].strip()}، {ha}، {aa}، {xa}", f"{ce[4:].strip().capitalize()}, {he}, {ae}, {xe}", "long4_tail")
        else:
            add(f"{oa}، {ba}، {aa}، {xa}", f"{oe} {be}, {ae}, {xe}", "long4_neg")

    rng.shuffle(rows)
    return rows


def main() -> None:
    rng = random.Random(20260903)
    blocked = load_blocked()
    print(f"Loaded {len(blocked):,} blocked benchmark keys (zero-leakage).")

    crusher = generate_error_crusher_pairs(rng, blocked)
    print(f"Generated {len(crusher):,} clean Round 3 error-crusher pairs.")

    # Blend with v9 base (real_long + targeted_5100 + hard_300k + drive_2m) so ALL 6 suites rise together
    t_v9 = pq.read_table(PROC_DIR / "train_v9_long_discourse.parquet").to_pylist()
    buckets: Dict[str, List[Dict]] = {"hard300k": [], "drive2m": [], "real_ar": [], "targeted5100": [], "v9_disc": []}
    for r in t_v9:
        pref = str(r["source"]).split(":")[0]
        if pref in buckets:
            buckets[pref].append(r)
    for k in buckets:
        rng.shuffle(buckets[k])

    # Carefully balanced 32,000-row high-impact Round 3 mix (runs ~1 full epoch in 8-10 min!)
    r3_rows = (
        crusher[:6000]                                                       # q3: exact error crushers!
        + [dict(r, quality=3) for r in buckets["targeted5100"][:3500]]       # q3: targeted grammar/idioms
        + [dict(r, quality=3) for r in buckets["real_ar"][:8500]]            # q3: real long & natural Darija
        + [dict(r, quality=3) for r in buckets["v9_disc"][:1500]]            # q3: discontinuous negation/causal
        + [dict(r, quality=2) for r in buckets["hard300k"][:7500]]           # q2: keep hard_300k >= 97%
        + [dict(r, quality=2) for r in buckets["drive2m"][:5000]]            # q2: keep drive_2m >= 97%
    )

    deduped: List[Dict] = []
    seen: Set[str] = set()
    rng.shuffle(r3_rows)
    for r in r3_rows:
        k = nk(r["ary"])
        if k in seen or k in blocked:
            continue
        seen.add(k)
        deduped.append(r)

    out_p = PROC_DIR / "train_v9_r3_error_crusher.parquet"
    pq.write_table(pa.Table.from_pylist(deduped), out_p, compression="zstd")
    src_counts = Counter(r["source"].split(":")[0] for r in deduped)
    print(f"Saved {len(deduped):,} clean Round 3 pairs -> {out_p}")
    print("Sources:", dict(src_counts))


if __name__ == "__main__":
    main()
