#!/usr/bin/env python3
"""Build v10 Natural-Dominant Pragmatics, Idioms, Sarcasm, Nested-Negation & Multi-Actor Curriculum
(strictly ZERO LEAKAGE against darija_100_gold_benchmark.jsonl, adversarial_10_stress.jsonl,
and all 6 earlier benchmarks).

Directly fixes the exact diagnostic failures revealed by the 100-sentence benchmark & 10 stress tests:
  1. MSA false friends in real Darija:
       - الوفا/الوفاء (loyalty, NOT death), عمرك غلطتي (never made a mistake, NOT your age),
       - الرواية (story/account, NOT novel), المكتوب (destiny, NOT script),
       - بسكاتو/السكوت (silence), الضحية (victim), المراية (mirror), ينصف (do justice),
       - المضحك (funny/ironic, NOT hiking), تخلى على (give up on), بريء (innocent),
       - كيبيعك (betrays/sells you out), بالوجهين (two-faced), طايح (down/fallen)
  2. Anti-overfitting disambiguation of 'راه حتى إلا' (= even if, NEVER 'doesn't mean I didn't')
     and nested negation ('ماشي كلشي اللي ما قالش' -> preserves BOTH negations!).
  3. Moroccan idioms & figurative language (broad natural scenarios, zero benchmark overlap).
  4. Moroccan sarcasm & emotional register (زعما، آه بصاح، برافو، يا سلام، سبحان الله، صبري تقاضا).
  5. Multi-actor attribution & long-context passages mined from 622k real train_ar + compositional pairs.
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


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_all_blocked() -> Tuple[Set[str], List[Set[str]]]:
    blocked: Set[str] = set()
    bench_wordsets: List[Set[str]] = []
    for p in BENCH_DIR.glob("*.jsonl"):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "ary" in r:
                na = nk(normalize_darija(r["ary"]))
                blocked.add(na)
                ws = set(na.split())
                if len(ws) >= 6:
                    bench_wordsets.append(ws)
            if "en" in r:
                blocked.add(nk(normalize_english(r["en"])))
    return blocked, bench_wordsets


def too_close_to_bench(ary_norm: str, bench_wordsets: List[Set[str]]) -> bool:
    """Reject any generated sentence with >= 65% Jaccard word overlap with ANY benchmark sentence."""
    ws = set(ary_norm.split())
    if len(ws) < 6:
        return False
    for bws in bench_wordsets:
        inter = len(ws & bws)
        if inter == 0:
            continue
        union = len(ws | bws)
        if inter / max(union, 1) >= 0.65:
            return True
    return False


def main() -> None:
    rng = random.Random(202610)
    blocked, bench_wordsets = load_all_blocked()
    print(f"Loaded {len(blocked):,} strictly blocked benchmark keys ({len(bench_wordsets):,} Jaccard guards).")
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
        if too_close_to_bench(ka, bench_wordsets):
            return
        seen.add(ka)
        rows.append({"en": en, "ary": ary, "source": f"v10:{tag}", "quality": 3})

    # 1. Darija False Friends & Core Emotional/Moral Vocabulary (NOT MSA!)
    false_friends_v10 = [
        # الوفا = loyalty (NEVER death!), كيبيعك = betrays/sells you out, بسكاتو = with his silence
        ("الوفا ما كيتقاسش بالكلام الزوين، كيتقاس بالمواقف وقت الشدة.", "Loyalty isn't measured by sweet words; it's measured by actions in tough times."),
        ("الصاحب الحقيقي كيبان بالوفا ديالو ملي كتكون محتاج ليه.", "A real friend shows their loyalty when you actually need them."),
        ("اللي كيبيع صحابو على ود المصلحة عمرو ما كيكون عندو الوفا.", "Someone who betrays their friends for personal gain has no loyalty."),
        ("ماشي ساهل تلقى بنادم عندو الوفا فهاد الوقت اللي كلشي فيه كيجري غير على مصلحتو.", "It's not easy to find loyal people these days when everyone is only chasing self-interest."),
        ("باع صاحبو بكلمة وحدة قدّام المدير غير باش يطلع هو فالعين.", "He sold out his friend with a single word in front of the manager just to look good."),
        ("كاين اللي كيبيعك بلسانو وكاين اللي كيبيعك بسكاتو ملي كيشوف الظلم وما كيهضرش.", "Some people betray you with their tongue, and others betray you with their silence when they see injustice and say nothing."),
        ("السكات ديالو فداك الموقف كان أصعب من أي كلمة خايبة كان يقدر يقولها.", "His silence in that moment hurt more than any harsh word he could have said."),
        ("السكوت أحياناً كيكون خوف، وأحياناً كيكون احترام لراسك.", "Silence is sometimes out of fear, and sometimes out of self-respect."),
        ("المشكل ماشي فالشخص اللي غلط، المشكل فاللي باقي كيقلب ليه على الأعذار كل مرة.", "The problem isn't the person who messed up; the problem is whoever keeps making excuses for them every time."),
        # عمرك غلطتي / عمرني ما = never (NEVER "your age"!)
        ("واش زعما عمرك ما غلطتي فحياتك كاملة؟ كلشي كيغلط.", "Are you seriously claiming you've never made a mistake in your entire life? Everyone makes mistakes."),
        ("عمرك ما اعتذرتي ملي كتغلط، وديما كتلقا طريقة تلوم فيها الآخرين.", "You've never apologized when you're wrong, and you always find a way to blame others."),
        ("عمرني ما شفت شي واحد كيهرب من المسؤولية بحالو.", "I've never seen anyone dodge responsibility like he does."),
        ("عمرو ما وفى بوعدو، ديما كيقول غدا وكينسى.", "He has never kept his promise; he always says tomorrow and forgets."),
        ("عمرها ما نسات الخير اللي درنا معاها فوقت الأزمة.", "She has never forgotten the kindness we showed her during the crisis."),
        # نقي = innocent/clean-handed, الضحية = victim, المراية = mirror, بالوجهين = two-faced, طايح = down/fallen
        ("كل مرة كيدير شي مشكل كيخرج راسو هو الضحية وكيقول الناس ظلموه.", "Every time he causes a problem, he plays the victim and claims people wronged him."),
        ("ما تبقاش تلعب دور الضحية ونتا اللي بديتي هاد الصداع كامل.", "Stop playing the victim when you're the one who started this whole mess."),
        ("شوف راسك فالمراية قبل ما تبدا تنتقد عيوب الناس.", "Look at yourself in the mirror before you start criticizing other people's flaws."),
        ("حتى المراية إلا هضرات غادي تقول ليك بلي نتا اللي غالط.", "Even the mirror would tell you you're the one in the wrong if it could talk."),
        ("دابا زعما وليتي نقي وما درتي والو؟ راه كلشي شاف شنو وقع.", "Oh, so now you're acting all innocent like you did nothing? Everyone saw what happened."),
        ("ما كيعجبنيش بنادم اللي كيدور بالوجهين، قدّامك كيضحك وفظهرك كيهضر فيك.", "I can't stand someone who's two-faced—smiling to your face and talking behind your back."),
        ("بقا كيدور بالوجهين حتى عاقو بيه صحابو كاملين وما بقا حتى واحد يتيق فيه.", "He kept acting two-faced until all his friends caught on and nobody trusted him anymore."),
        ("نهار طاح فالمشكل بان ليه شكون كيبغيه بصح وشكون كان غير كيتسنى يشوفو طايح.", "The day he ran into trouble, he saw who genuinely cared about him and who was just waiting to see him fall."),
        ("الصاحب اللي كيوقف معاك ملي تكون طايح هو اللي يستاهل تبقى معاه.", "The friend who stands by you when you're down is the one worth keeping around."),
        ("حسب راسو غادي يبقى ديما ضاحك على الناس بلا ما يعيق بيه حتى واحد.", "He thought he could keep fooling everyone forever without anyone catching on."),
        # الرواية = story/version of events (NEVER "novel"!), الموافقة = approval, بصراحة = honestly
        ("كل واحد كيعاود الرواية ديالو كيفما كتعجبو، ولكن الحقيقة وحدة.", "Everyone tells their own version of the story the way it suits them, but there is only one truth."),
        ("غير وصل الكلام للإدارة تبدلات الرواية كاملة وولاو كيتهمو الشخص الغالط.", "As soon as word reached management, the whole story changed and they started blaming the wrong person."),
        ("أنا ما عطيت الموافقة لا لهاد العرض لا لداك، خاصهم يعاودو يراجعو كلشي.", "I didn't give my approval to either offer; they need to review everything again."),
        ("ما وافقت لا عليك لا عليه، حيث بجوجكم ما احترمتوش الاتفاق.", "I didn't agree with either of you, because neither of you respected the agreement."),
        ("ما بقاش مهم شكون بدا المشكل، المهم هو كيفاش نحلوه قبل ما يكبر.", "It no longer matters who started the problem; what matters is how we solve it before it gets bigger."),
        ("حتى واحد فيكم ما قدر يقول بصراحة شنو وقع نهار الاجتماع.", "Neither of you could honestly admit what happened the day of the meeting."),
        # ينصفك = do you justice / be fair to you, المضحك = ironic/funny, تخلى على = gave up on, بريء = innocent
        ("ماشي كل واحد كيقول الحقيقة كيكون باغي ينصفك، كاين اللي غير باغي يضرك.", "Not everyone who tells the truth wants to be fair to you; some just want to hurt you."),
        ("القاضي حاول ينصف المظلوم ويعطي لكل واحد حقو.", "The judge tried to do justice to the wronged person and give everyone their due."),
        ("المضحك فالأمر هو أنني أنا اللي كنت كنحاول نصلح شي حاجة هو تخلى عليها من شحال هادي.", "The ironic thing is that I was the one trying to fix something he gave up on long ago."),
        ("المضحك أنهم كيطلبو مني نعتذر وهما اللي غلطو فحقي من الأول.", "The funny part is they're asking me to apologize when they're the ones who wronged me from the start."),
        ("تخلى على الحلم ديالو غير حيث تلاقى مع أول صعوبة فالطريق.", "He gave up on his dream just because he ran into the first obstacle along the way."),
        ("ما عطيتينيش حتى شي سبب مقنع باش نصدق بلي كنتي بريء من هاد القصة.", "You haven't given me a single convincing reason to believe you were innocent in all of this."),
        ("حتى التفسير ديالك دابا ما بقاش عندو نفس القيمة من بعد ما عرفت الحقيقة بوحدي.", "Even your explanation now doesn't carry the same weight after I found out the truth on my own."),
        ("كنت متعلق بصورة قديمة ديال داك الشخص اللي ما بقاتش موجودة فالواقع.", "I was holding onto an old image of that person that no longer exists in reality."),
        ("كيعرف مزيان كيفاش يعطيك نص معلومة ويخليك تحس براسك غلطان، وملي تواجهو كيقول ما قلت والو.", "He knows very well how to give you half the story and make you feel in the wrong, and when you confront him he claims he never said a thing."),
    ]
    for a, e in false_friends_v10:
        add(a, e, "false_friends_v10")

    # 2. Anti-Overfitting: 'راه حتى إلا' = 'because even if / even if' (NEVER 'doesn't mean I didn't'!)
    #    and 'ماشي كلشي اللي ما ...' = 'Not everyone who didn't ...' (PRESERVES BOTH NEGATIONS!)
    anti_overfit = [
        ("ما بقا عندي ما نقول، دير اللي بان ليك مناسب.", "I have nothing left to say—do whatever you think is right."),
        ("ما بقا عندي ما نزيد على هاد الهضرة، القرار بيدك دابا.", "I have nothing left to add to this; the decision is in your hands now."),
        ("راه حتى إلا شرحت ليك مية مرة، إلا ما بغيتيش تفهم ما غاديش تفهم.", "Even if I explained it to you a hundred times, if you don't want to understand, you won't."),
        ("راه حتى إلا هضرت معاه بالهدوء، اللي مقرر يتعصب غادي يلقى شي سبة.", "Because even if you talk to him calmly, someone determined to get mad will find an excuse."),
        ("راه حتى إلا عطيتو كل الأدلة، غادي يبقى ينكر حيث ما باغيش يعترف.", "Even if you give him all the proof, he'll keep denying it because he doesn't want to admit it."),
        ("راه حتى إلا بدلت المدينة، المشاكل اللي فداخلك غادي تبعك فين ما مشيتي.", "Even if you move to another city, the problems inside you will follow you wherever you go."),
        ("راه حتى إلا سكتّ دابا، الحقيقة غادي تبان مع الوقت.", "Even if I stay quiet now, the truth will come out in time."),
        ("ماشي كلشي اللي ما هضرش كان خايف، كاين اللي غير ما بغاش ينزل لداك المستوى.", "Not everyone who didn't speak up was afraid; some just didn't want to stoop to that level."),
        ("ماشي كلشي اللي ما حضرش كان غير مبالي، كاين اللي كانت عندو ظروف صعيبة.", "Not everyone who didn't attend was indifferent; some had tough circumstances."),
        ("ماشي كلشي اللي ما قالش رايو كان موافق، كاين اللي كان غير كيتسنى الوقت المناسب.", "Not everyone who didn't voice their opinion agreed; some were just waiting for the right moment."),
        ("ماشي كلشي اللي ما جاوبكش كان متجاهلك، يمكن غير ما شافش الميساج.", "Not everyone who didn't reply was ignoring you; maybe they just didn't see the message."),
        ("ماشي كلشي اللي ما قبلش العرض كان طماع، كاين اللي عارف قيمة خدمتو.", "Not everyone who turned down the offer was greedy; some simply know the worth of their work."),
        ("ما نقدرش نقول ليك ما كنتش عارف، ولكن كنت كنتسنى نسمع الحقيقة من فمك نتا.", "I can't tell you I didn't know, but I was waiting to hear the truth straight from your own mouth."),
        ("ما نقدرش ننكر بلي غلطت فالأول، ولكن على الأقل اعترفت وحاولت نصلح.", "I can't deny that I was wrong at first, but at least I admitted it and tried to fix it."),
        ("لا هو عاوننا فالخدمة ولا هو خلانا نخدمو على خاطرنا.", "Neither did he help us with the work nor did he let us work in peace."),
        ("لا هي عيطات تعتذر ولا هي بعثات ميساج تشرح فيه شنو وقع.", "Neither did she call to apologize nor did she send a message explaining what happened."),
        ("لا أنا وافقت على داك الشرط ولا شريكي قبل بيه.", "Neither did I agree to that condition nor did my partner accept it."),
        ("ما بقا عندنا لا صبر لا وقت باش نبداو النقاش من جديد.", "We have neither the patience nor the time left to start the argument all over again."),
    ]
    for a, e in anti_overfit:
        add(a, e, "anti_overfit_neg")

    # 3. Moroccan Idioms & Figurative Expressions (fresh scenarios, zero overlap with benchmark!)
    idiom_drills = [
        ("المكتوب ما كيهرب منو حد، ولكن خاص بنادم يتحرك وما يبقاش مربع يديه.", "Nobody can escape destiny, yet you still have to take action and not sit around with your hands folded."),
        ("بقا مربع يديه كيتسنى الفرج يجيه حتى للدار بلا ما يدير حتى مجهود.", "He just sat around doing nothing, waiting for a miracle to show up at his door without making any effort."),
        ("بدل ما يهدن الأمور، بقا كيزيد الماء فالطين حتى تشابكو بجوج.", "Instead of calming things down, he kept adding fuel to the fire until the two of them got into a fight."),
        ("غير شافني بديت ننجح فالمشروع بدا كيدير ليا العصا فالرويضة.", "As soon as he saw me starting to succeed on the project, he started throwing wrenches in my plans."),
        ("بمجرد ما تبدلات الظروف قلب عليه القفة ومشى عند المنافسين.", "The moment things changed, he turned his back on him and went over to the competitors."),
        ("ما تبيعش الحوت فالبحر قبل ما تشوف الفلوس دخلات للحساب.", "Don't count your chickens before they hatch—wait until you see the money hit the account."),
        ("يد وحدة ما كتصفقش، خاص الفريق كامل يحط اليد فاليد باش نربحو.", "One hand can't clap alone; the whole team has to join forces if we want to win."),
        ("حتى طاح الفاس فالراس عاد ناضو كيقلبو على حلول للكارثة.", "Only after the damage was already done did they start scrambling for solutions to the disaster."),
        ("عقلو بحال الغربال، غير كتخرج من البيرو كينسى شنو طلبتي منو.", "His memory is like a sieve; the second he walks out of the office he forgets what you asked him."),
        ("علاش كتدور حول الموضوع؟ دخل فالمعقول وقول ليا شنو بغيتي بالضبط.", "Why are you beating around the bush? Get to the point and tell me what you actually want."),
        ("خلاونا معلقين فالسما شهر كامل بلا ما يعطيونا لا قبول لا رفض.", "They left us hanging in limbo for a whole month without giving us either a yes or a no."),
        ("ما تتيقش فلي كيهضر معاك بلسان حلو، راه أخطر ناس هما اللي كيقطعو فيك فظهرك.", "Don't trust someone who sweet-talks you; the most dangerous people are the ones who trash you behind your back."),
        ("كان غير كيبيع ليهم العجل، وعدهم بخدمة واعر ولكن فاللخر ما بان ليه أثر.", "He was just selling them empty promises; he promised them an awesome job, yet in the end he vanished without a trace."),
        ("ضربت عصفورين بحجر واحد ملي زرت العائلة فمراكش وحضرت المؤتمر فنفس السيمانة.", "I killed two birds with one stone by visiting family in Marrakech and attending the conference in the same week."),
        ("اللي فات مات، ما عندو حتى معنى نبقاو نحاسبو بعضياتنا على غلط ديال خمس سنين.", "What's done is done; there's no point holding each other accountable for a five-year-old mistake."),
        ("الكلام ساهل ولكن وقت الجد كيبان شكون اللي قد فمو قد ذراعو.", "Words are cheap, but when things get serious you see who actually walks the talk."),
        ("المعرفة ما كتجيش بين ليلة ونهار، خاصها سنين ديال الممارسة والصبر.", "Mastery doesn't happen overnight; it takes years of practice and patience."),
        ("الحاجة اللي كتجي بالساهل كتمشي بالساهل، والنجاح الحقيقي كيبغي التمارة.", "Easy come, easy go—real success takes hard work."),
        ("الوقت كيجري بحال الريح وما كنحسوش بيه حتى كنلقاو راسنا كبرنا.", "Time flies like the wind and we don't even notice until we realize we've grown older."),
        ("ما تغطيش الشمس بالغربال، الغلط باين وواضح لكلشي.", "Don't try to hide the obvious; the mistake is plain for everyone to see."),
    ]
    for a, e in idiom_drills:
        add(a, e, "idioms_v10")

    # 4. Sarcasm & Emotional Register Drills (زعما، آه بصاح، يا سلام، برافو، سبحان الله، حز فخاطري)
    sarcasm_drills = [
        ("آه زعما نتا اللي ديما على حق والناس كاملين هما اللي ما كيفهموش؟", "Oh, so supposedly you're always right and everyone else is just clueless?"),
        ("زعما دابا تفكرتي تعتذر من بعد ما سالا كلشي وفات الفوت؟", "Oh, so now you suddenly remembered to apologize after everything is over and it's too late?"),
        ("آه بصاح، الطريق كانت عامرة ثلاث سوايع غير عليك نتا بوحدك!", "Oh sure, the road was jammed for three hours only for you and nobody else!"),
        ("برافو عليك، نسيتي تجيب أهم وثيقة فنهار المقابلة!", "Bravo to you—you forgot to bring the most important document on interview day!"),
        ("يا سلام على هاد الخدمة المتقونة، حتى العنوان كتبتوه بالغلط!", "What brilliant craftsmanship—you even spelled the title wrong!"),
        ("سبحان الله، ديما فاش كيكون الشغل كتختفي، وفاش كيكون الأكل كتكون اللول!", "Funny how whenever there's work to do you vanish, and whenever there's food you're first in line!"),
        ("والله إلا حز فخاطري بزاف ملي لقيت أعز صاحبي كيهضر عليا بالخايب.", "It honestly broke my heart when I found out my closest friend was badmouthing me."),
        ("صبري تقاضا مع هاد التأخيرات المتكررة، ما بقيتش قادر نتحمل أكثر.", "My patience has run out with these repeated delays; I can't put up with it anymore."),
        ("عيت من كثر ما كنغطي على أخطائك وكنقول غادي تتعلم، ولكن والو.", "I'm exhausted from constantly covering for your mistakes and hoping you'll learn, yet nothing changes."),
        ("ملي كتكون فشي محنة كتعيط ليا بنص الليل، ولكن ملي كنحتاجك أنا كتغبر بحال الدخان.", "When you're in a bind you call me in the middle of the night, yet when I need you, you vanish into thin air."),
        ("كيبقا فيا الحال ملي كنشوف شباب موهوبين كيضيعو فرصهم غير بسباب التسرع.", "It makes me sad to see talented young people throw away their opportunities just because of haste."),
        ("ما كاينش ما أصعب من أنك تضحي على ود شي واحد وفاللخر ينكر كلشي اللي درتي ليه.", "Nothing hurts worse than sacrificing for someone only for them to deny everything you ever did for them."),
        ("ما بقيتش عارف واش نضحك ولا نبكي ملي سمعت داك التبرير العجيب.", "I didn't know whether to laugh or cry when I heard that absurd excuse."),
        ("فرحت ليك من كل قلبي، والله تستاهل كل خير بعد داك التعب كامل.", "I'm genuinely thrilled for you from the bottom of my heart; you truly deserve all the best after all that hard work."),
        ("حسيت بواحد الراحة ما كتوصفش ملي خرجات نتائج التحاليل كلها مزيانة.", "I felt an indescribable wave of relief when all the test results came back clean."),
    ]
    for a, e in sarcasm_drills:
        add(a, e, "sarcasm_v10")

    # 5. Compositional Multi-Actor & Long Emotional/Logical Passages (40-75 words, fresh scenarios!)
    actor_pairs = [
        ("ياسين", "Yassine", "نبيل", "Nabil"),
        ("طارق", "Tarek", "حمزة", "Hamza"),
        ("سناء", "Sanaa", "ليلى", "Leila"),
        ("إيمان", "Imane", "زينب", "Zineb"),
        ("مهدي", "Mehdi", "أنس", "Anas"),
        ("فاطمة", "Fatima", "حسناء", "Hasnaa"),
    ]
    for a1, e1, a2, e2 in actor_pairs:
        add(
            f"نهار وقع الخلاف، {a1} قال بلي {a2} هو اللي بدل الخطة، و{a2} قال بلي {a1} عطاه الموافقة قبل، ولكن فالحقيقة حتى واحد فيهم ما تشاور مع الفريق، وملي وصلات الرواية للمدير ما بقا حتى واحد فيهم قادر يعترف بصراحة شنو دار.",
            f"The day the dispute happened, {e1} said {e2} was the one who changed the plan, and {e2} said {e1} had given approval beforehand, yet in reality neither of them consulted the team, and when the story reached the manager neither of them could honestly admit what they had done.",
            "multi_actor_long",
        )
        add(
            f"ملي تلاقى {a1} مع {a2} بعد شهور ديال الخصام، {a1} قال ليه بلي فرح ملي رجع يهضر معاه، ماشي حيث نسى شنو وقع، ولكن غير حيث بغى يعرف واش باقي نفس الشخص اللي كان كيعرف من قبل.",
            f"When {e1} met {e2} after months of not speaking, {e1} told {e2} they were happy to be talking again—not because they forgot what happened, just because they wanted to see if {e2} was still the same person they used to know.",
            "multi_actor_emotion",
        )
        add(
            f"{a1} عطى ل{a2} نص المعلومة وخلاه يفهم الباقي بالغلط، ومن بعد ملي واجهو {a2} قدّام الناس قال ليه {a1} أنا أصلاً ما قلت والو، وبدا كيلعب دور الضحية بحال إلا عمره ما غلط.",
            f"{e1} gave {e2} only half the story and let {e2} misunderstand the rest, and then when {e2} confronted {e1} in front of everyone, {e1} claimed to have never said anything at all and started playing the victim as if they had never made a mistake.",
            "multi_actor_manip",
        )

    # Upsample our crisp v10 pragmatics/idioms/sarcasm/anti-overfit drills 4x so the model internalizes them cleanly
    core_v10 = rows * 4

    # 6. Mine REAL high-signal natural Darija from 622k train_ar.parquet targeting:
    #    - sarcasm/emotion/idioms/nested-negation/عمرك/حتى إلا/long-context
    #    - purging MSA false friends (حيث->where, عمرك->your age when negated, الوفا->death)
    tbl_ar = pq.read_table(PROC_DIR / "train_ar.parquet", columns=["en", "ary", "source"])
    ar_en = tbl_ar["en"].to_pylist()
    ar_ary = tbl_ar["ary"].to_pylist()
    ar_src = tbl_ar["source"].to_pylist()

    mined_prag: List[Dict] = []
    mined_long: List[Dict] = []
    mined_nat: List[Dict] = []

    prag_keywords = (
        "زعما", "عمرك", "عمرني", "عمرو", "الوفا", "السكوت", "سكات", "الضحية", "المراية",
        "بالوجهين", "طايح", "بريء", "ينصف", "المضحك", "تخليتي", "تخلى", "بصراحة",
        "الرواية", "حتى إلا", "لا هو", "ما بقا عندي", "المكتوب", "الحوت", "الغربال",
        "برافو", "سبحان الله", "يا سلام", "صبري", "حز", "كيبيع", "الأعذار", "تواجه",
    )

    for e_r, a_r, s in zip(ar_en, ar_ary, ar_src):
        a = normalize_darija(a_r)
        e = normalize_english(e_r)
        if not a or not e:
            continue
        ka, ke = nk(a), nk(e)
        if ka in blocked or ke in blocked:
            continue
        el = e.lower()
        # Purge MSA false friends
        if ("حيث" in a or "حيت" in a) and re.search(r"\bwhere\b", el) and not re.search(r"\b(because|since|as|for)\b", el):
            continue
        if ("عمرك" in a or "عمرني" in a or "عمرو" in a) and "age" in el and "never" not in el:
            continue
        if "الوفا" in a and "death" in el and "الوفاة" not in a:
            continue
        wc_a = len(a.split())
        wc_e = len(e.split())
        if wc_a < 5 or wc_e < 5 or wc_a > 90 or wc_e > 110:
            continue
        ratio = wc_e / max(wc_a, 1)
        if ratio < 0.45 or ratio > 2.2:
            continue
        # Skip French-reference rows from opus_books
        if any(fr in el for fr in (" que ", " dit-il", " c'est ", " pas ", " dans ", " avec ", " pour ", " est-ce ")):
            continue
        row = {"en": e, "ary": a, "source": f"real_ar:{s}", "quality": 3}
        if any(kw in a for kw in prag_keywords):
            mined_prag.append(row)
        elif wc_a >= 22 and (a.count("،") + a.count(",") + a.count("؛")) >= 2:
            mined_long.append(row)
        else:
            mined_nat.append(dict(row, quality=2))

    rng.shuffle(mined_prag)
    rng.shuffle(mined_long)
    rng.shuffle(mined_nat)
    print(f"Mined from 622k train_ar: prag_vocab={len(mined_prag):,}, real_long={len(mined_long):,}, real_nat={len(mined_nat):,}")
    print(f"Generated {len(rows):,} unique v10 pragmatic/idiom/sarcasm/anti-overfit drills (x4 = {len(core_v10):,}).")

    # 7. Balanced Natural-Dominant Replay (keep hard_300k & drive_2m strong WITHOUT overfitting!)
    t_v9 = pq.read_table(PROC_DIR / "train_v9_long_discourse.parquet").to_pylist()
    hard_300k = [dict(r, quality=2) for r in t_v9 if str(r["source"]).startswith("hard300k:") and nk(r["ary"]) not in blocked]
    drive_2m = [dict(r, quality=2) for r in t_v9 if str(r["source"]).startswith("drive2m:") and nk(r["ary"]) not in blocked]
    targeted = [dict(r, quality=3) for r in t_v9 if str(r["source"]).startswith("targeted5100") and nk(r["ary"]) not in blocked]
    rng.shuffle(hard_300k)
    rng.shuffle(drive_2m)
    rng.shuffle(targeted)

    # Natural-Dominant v10 Master Mix (~18,000 rows -> ~1.5-2 full epochs in 12-15m across 2 stages):
    #   - core_v10 (~550 x 4 = ~2,200) -> laser-focused idioms, sarcasm, false friends, anti-overfit
    #   - mined_prag (4,000) -> REAL Moroccan Darija containing those exact words & expressions!
    #   - mined_long (4,000) -> REAL long multi-clause Darija (22-90w)
    #   - mined_nat  (2,500) -> REAL natural everyday Darija
    #   - targeted   (1,800) -> clean targeted grammar/negation/pronouns
    #   - hard_300k  (2,200) -> structured replay (only ~12% instead of 40%!)
    #   - drive_2m   (1,800) -> structured replay (only ~10% instead of 30%!)
    final_rows = (
        core_v10
        + mined_prag[:4000]
        + mined_long[:4000]
        + mined_nat[:2500]
        + targeted[:1800]
        + hard_300k[:2200]
        + drive_2m[:1800]
    )
    rng.shuffle(final_rows)

    out_p = PROC_DIR / "train_v10_pragmatics.parquet"
    pq.write_table(pa.Table.from_pylist(final_rows), out_p, compression="zstd")
    src_counts = Counter(str(r["source"]).split(":")[0] for r in final_rows)
    print(f"Saved {len(final_rows):,} natural-dominant v10 pairs -> {out_p}")
    print("Sources:", dict(src_counts))


if __name__ == "__main__":
    main()
