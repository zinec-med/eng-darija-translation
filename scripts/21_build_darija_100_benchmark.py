#!/usr/bin/env python3
"""Create the strictly held-out 100-sentence Moroccan Darija -> US English Gold Benchmark
(data/benchmarks/darija_100_gold_benchmark.jsonl) structured into 6 diagnostic categories:
  - 20 everyday Moroccan Darija
  - 20 idioms and figurative expressions
  - 15 negation and logical constructions
  - 15 sarcasm and emotional language
  - 15 multi-speaker and pronoun tracking
  - 15 long-context passages

Also saves the 10-sentence frozen adversarial stress test (adversarial_10_stress.jsonl)
from stress_test_results.jsonl with natural gold US English references.
NEVER train on either benchmark.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"

DARIJA_100 = [
    # ==================== 1. EVERYDAY MOROCCAN DARIJA (20) ====================
    {"id": 1, "category": "everyday", "ary": "صباح الخير، واش فطرتي ولا باقي كتسنى أتاي يتشحر؟", "en": "Good morning, have you had breakfast yet or are you still waiting for the tea to steep?"},
    {"id": 2, "category": "everyday", "ary": "دوز عندي للحانوت فالعشية باش نخلصك فداك الشي اللي بقى ليك.", "en": "Stop by my shop this evening so I can pay you the rest of what I owe you."},
    {"id": 3, "category": "everyday", "ary": "الطريق للمطار عامرة بالزحام اليوم، من الأحسن تخرج قبل الوقت بساعة.", "en": "The road to the airport is packed with traffic today; you'd better leave an hour early."},
    {"id": 4, "category": "everyday", "ary": "واش شفتي السوارت ديال الطوموبيل؟ كنت حاطهم فوق الطبلة وما لقيتهمش.", "en": "Have you seen the car keys? I left them on the table and can't find them."},
    {"id": 5, "category": "everyday", "ary": "الخبز ديال الفران باقي سخون، جيب معاك شوية ديال زيت العود.", "en": "The bread from the bakery is still warm; bring some olive oil with you."},
    {"id": 6, "category": "everyday", "ary": "غدا عندي موعد مع الطبيب مع العشرة ديال الصباح، خاصني نفيق بكري.", "en": "I have a doctor's appointment tomorrow at ten in the morning, so I need to wake up early."},
    {"id": 7, "category": "everyday", "ary": "الويفي تقيل بزاف هاد النهار، ما قدرتش حتى نفتح الإيميل ديال الخدمة.", "en": "The Wi-Fi is super slow today; I couldn't even open my work email."},
    {"id": 8, "category": "everyday", "ary": "شحال كيدير كيلو ديال الليمون اليوم؟ راه بان ليا الثمن طلع شوية.", "en": "How much is a kilo of oranges today? Looks like the price went up a bit."},
    {"id": 9, "category": "everyday", "ary": "سمح ليا تعطلت عليك، كان الطوبيس عامر واضطريت نتسنى اللي من بعدو.", "en": "Sorry I kept you waiting; the bus was full so I had to wait for the next one."},
    {"id": 10, "category": "everyday", "ary": "فين مشيتي البارح بالليل؟ عيطت ليك جوج مرات وتيليفونك كان طافي.", "en": "Where did you go last night? I called you twice and your phone was turned off."},
    {"id": 11, "category": "everyday", "ary": "هاد الكرا فكازا ولا غالي بزاف، صعيب تلقا برطمة مزيانة بثمن معقول.", "en": "Rent in Casablanca has gotten way too expensive; it's hard to find a decent apartment at a reasonable price."},
    {"id": 12, "category": "everyday", "ary": "سد السرجم عافاك، البرد بدا كيدخل والشتا غادي تطيح دابا شوية.", "en": "Close the window please, the cold air is coming in and it's about to start raining."},
    {"id": 13, "category": "everyday", "ary": "خويا الصغير نجح فالباك بميزة حسن جداً، والعائلة كاملة فرحانة بيه.", "en": "My little brother passed his baccalaureate with high honors, and the whole family is thrilled for him."},
    {"id": 14, "category": "everyday", "ary": "عافاك واش تقدر تصيفط ليا اللوكاليزاسيون ف WhatsApp باش ما نتلفش فالطريق؟", "en": "Could you please send me the location on WhatsApp so I don't get lost on the way?"},
    {"id": 15, "category": "everyday", "ary": "اليوم غادي نتغداو عند الوالدة، دارت لينا الكسكس بالخضرة والتفاية.", "en": "Today we're having lunch at Mom's; she made us couscous with vegetables and caramelized onions."},
    {"id": 16, "category": "everyday", "ary": "خاصني نمشي للمقاطعة غدا باش نخرج شهادة السكنى ونكمل الوراق ديال الباسبور.", "en": "I need to go to the local district office tomorrow to get a proof of residence and finish my passport paperwork."},
    {"id": 17, "category": "everyday", "ary": "تبارك الله هاد الصباح الجو زوين ومشمش، مزيان للخرجة حدا البحر.", "en": "What gorgeous sunny weather this morning—perfect for going out by the beach."},
    {"id": 18, "category": "everyday", "ary": "الشارجور ديال البيسي تحرق ليا البارح، خاصني نشري واحد جديد قبل الاجتماع.", "en": "My laptop charger burned out yesterday; I need to buy a new one before the meeting."},
    {"id": 19, "category": "everyday", "ary": "غير سالي الخدمة ديالك وعيط ليا باش نتلاقاو فالقهوة اللي حدا المحطة.", "en": "Just finish up your work and call me so we can meet at the cafe near the station."},
    {"id": 20, "category": "everyday", "ary": "البارح سهرت حتى لثلاثة ديال الصباح كنوجد العرض، واليوم ما قديتش نحل عيني.", "en": "Last night I stayed up until three in the morning preparing the presentation, and today I can barely keep my eyes open."},

    # ==================== 2. IDIOMS & FIGURATIVE EXPRESSIONS (20) ====================
    {"id": 21, "category": "idioms_figurative", "ary": "على راسي وعيني، غير قول ليا شنو محتاج ودابا نقادو ليك.", "en": "My pleasure, just tell me what you need and I'll take care of it for you right away."},
    {"id": 22, "category": "idioms_figurative", "ary": "اللي فات مات، خلينا نبداو صفحة جديدة وما نبقاوش نجبدو القديم.", "en": "What's past is past; let's turn over a new leaf and stop bringing up old issues."},
    {"id": 23, "category": "idioms_figurative", "ary": "اللي بغا العسل يصبر لقريص النحل، والنجاح ما كيجيش غير بالتمني.", "en": "Whoever wants honey must endure bee stings; success doesn't come from wishful thinking alone."},
    {"id": 24, "category": "idioms_figurative", "ary": "ضرب عصفورين بحجر واحد ملي مشى يخدم فطنجة ولقى فرصة يكمل قرايتو تما.", "en": "He killed two birds with one stone when he went to work in Tangier and found a chance to finish his studies there."},
    {"id": 25, "category": "idioms_figurative", "ary": "ما تبيعش الحوت فالبحر، تسنى حتى توقع الكونطرا عاد احتافل.", "en": "Don't count your chickens before they hatch; wait until you sign the contract before celebrating."},
    {"id": 26, "category": "idioms_figurative", "ary": "يد وحدة ما كتصفقش، إلا ما تعاوناش كاملين هاد المشروع ما غاديش ينجح.", "en": "One hand can't clap on its own; if we don't all work together, this project won't succeed."},
    {"id": 27, "category": "idioms_figurative", "ary": "دار ليا العصا فالرويضة غير حيث شاف الخدمة ديالي غادية مزيان.", "en": "He threw a wrench in my plans just because he saw my work going well."},
    {"id": 28, "category": "idioms_figurative", "ary": "الهضرة ساهلة ولكن وقت المعقول كيبان شكون اللي قد فمو قد ذراعو.", "en": "Talk is cheap, but when it's crunch time you see who actually backs up their words with action."},
    {"id": 29, "category": "idioms_figurative", "ary": "بقا كيزيد الماء فالطين حتى كبر المشكل وخرج على السيطرة.", "en": "He kept adding fuel to the fire until the problem blew up out of control."},
    {"id": 30, "category": "idioms_figurative", "ary": "صاحبك غير كيبيع ليك العجل، ما عندو لا معارف لا قدرة يعاونك.", "en": "Your friend is just selling you empty promises; he has neither the connections nor the ability to help you."},
    {"id": 31, "category": "idioms_figurative", "ary": "قلب عليه القفة بمجرد ما لقى مصلحتو فبلاصة أخرى.", "en": "He turned his back on him the moment he found a better deal elsewhere."},
    {"id": 32, "category": "idioms_figurative", "ary": "فاش طاح الفاس فالراس عاد بدا كيقول كون غير سمعت النصيحة.", "en": "Only after the damage was already done did he start saying he wished he had listened to the advice."},
    {"id": 33, "category": "idioms_figurative", "ary": "عقلو بحال الغربال، كتقول ليه الحاجة الصباح وكينساها فالعشية.", "en": "He has a memory like a sieve; you tell him something in the morning and he forgets it by evening."},
    {"id": 34, "category": "idioms_figurative", "ary": "الوقت كيطير بحال الريح، بحال البارح عاد بدينا السنة ودابا سالات.", "en": "Time flies like the wind; it feels like we just started the year yesterday and now it's already over."},
    {"id": 35, "category": "idioms_figurative", "ary": "كيهضر بلسان حلو قدامك ولكن فظهرك كيقطع فيك.", "en": "He sweet-talks you to your face, but behind your back he trashes you."},
    {"id": 36, "category": "idioms_figurative", "ary": "ماشي غير كتحط رجليك فالسوق كتولي معلم، الصنعة خاصها سنين ديال الصبر.", "en": "You don't become a master the moment you step into the trade; a craft takes years of patience."},
    {"id": 37, "category": "idioms_figurative", "ary": "خلاه معلق فالسما لا هو قال ليه آه لا هو قال ليه لا.", "en": "He left him hanging in limbo—neither saying yes nor saying no."},
    {"id": 38, "category": "idioms_figurative", "ary": "المكتوب ما منو هروب، ولكن الواحد خاصو يدير السبب وما يبقاش مربع يديه.", "en": "You can't escape destiny, yet a person still has to put in the effort and not just sit around doing nothing."},
    {"id": 39, "category": "idioms_figurative", "ary": "كان كيدور حول الموضوع بلا ما يدخل فالمعقول حيث خايف من الجواب.", "en": "He kept beating around the bush without getting to the point because he was afraid of the answer."},
    {"id": 40, "category": "idioms_figurative", "ary": "الله يعطيك الصحة على هاد الطياب، الماكلة جات بنينة وكتشهي.", "en": "Props to the chef for this cooking—the food turned out delicious and mouthwatering."},

    # ==================== 3. NEGATION & LOGICAL CONSTRUCTIONS (15) ====================
    {"id": 41, "category": "negation_logic", "ary": "ماشي كل من ضحك فوجهك راه كيبغي ليك الخير، وماشي كل من نصحك بقساوة راه عدوك.", "en": "Not everyone who smiles to your face wishes you well, and not everyone who gives you harsh advice is your enemy."},
    {"id": 42, "category": "negation_logic", "ary": "عمرني ما قلت ليك بلي القرار ساهل، ولكن ما كاين حتى شي سبب يخليك تأجلو أكثر.", "en": "I never told you the decision was easy, yet there's no reason at all to keep putting it off."},
    {"id": 43, "category": "negation_logic", "ary": "ما بقا حتى شي واحد فالفريق مستعد يتحمل مسؤولية أخطاء ما دارهاش.", "en": "No one on the team is willing anymore to take responsibility for mistakes they didn't make."},
    {"id": 44, "category": "negation_logic", "ary": "لا هو جا فالوقت ولا هو اعتذر، وحتى الميساج ما كلفش راسو يجاوب عليه.", "en": "Neither did he show up on time nor did he apologize, and he didn't even bother replying to the message."},
    {"id": 45, "category": "negation_logic", "ary": "ماشي حيت ما وافقتش على الفكرة ديالك يعني ضدك، غير بان ليا فيها مخاطرة كبيرة.", "en": "Just because I didn't agree with your idea doesn't mean I'm against you; I just saw a big risk in it."},
    {"id": 46, "category": "negation_logic", "ary": "كون ما كانش التدخل ديال الجيران، ما كناش غادي نعرفو شنو وقع حتى لغد ليه.", "en": "If it hadn't been for the neighbors stepping in, we wouldn't have known what happened until the next day."},
    {"id": 47, "category": "negation_logic", "ary": "ما يمكنش تحكم على الكتاب من الغلاف ديالو، ولا تحكم على بنادم من أول لقاء.", "en": "You can't judge a book by its cover, nor judge a person from a first meeting."},
    {"id": 48, "category": "negation_logic", "ary": "ماشي كلشي اللي سكت كان راضي، كاين اللي سكت غير حيث عيا من التكرار.", "en": "Not everyone who stayed quiet was satisfied; some stayed quiet simply because they were tired of repeating themselves."},
    {"id": 49, "category": "negation_logic", "ary": "ما لقيت حتى شي دليل كيثبت بلي هو اللي سرب المعلومات، داكشي علاش ما قدرتش نتهمو.", "en": "I didn't find a single piece of evidence proving he was the one who leaked the information, which is why I couldn't accuse him."},
    {"id": 50, "category": "negation_logic", "ary": "إلا ما تبدلش أسلوب الخدمة هاد الشهر، ما غاديش نقدر نكمل معاهم العام الجاي.", "en": "Unless the way work is handled changes this month, I won't be able to stay with them next year."},
    {"id": 51, "category": "negation_logic", "ary": "ماشي غير نسيت الموعد، راه أصلاً ما عمر شي واحد ما أكد ليا الساعة بالضبط.", "en": "It's not just that I forgot the appointment—nobody ever confirmed the exact time with me in the first place."},
    {"id": 52, "category": "negation_logic", "ary": "ما بقا عندنا لا وقت لا ميزانية باش نعاودو المشروع من الصفر.", "en": "We have neither the time nor the budget left to restart the project from scratch."},
    {"id": 53, "category": "negation_logic", "ary": "ما نقدرش ننكر بلي عاونني فالبداية، ولكن هادشي ما كيعطيهش الحق يتحكم فقراراتي.", "en": "I can't deny that he helped me at the beginning, but that doesn't give him the right to control my decisions."},
    {"id": 54, "category": "negation_logic", "ary": "حتى إلا اعتذر قدّام الجميع، كاينين حوايج إلا تهرسو ما كيرجعوش كيفما كانو.", "en": "Even if he apologizes in front of everyone, there are some things that once broken never go back to the way they were."},
    {"id": 55, "category": "negation_logic", "ary": "ماشي حيث الخطأ صغير يعني نغضو عليه الطرف، حيث الأخطاء الصغيرة هي اللي كتجيب الكوارث.", "en": "Just because a mistake is small doesn't mean we should overlook it, since small mistakes are what lead to disasters."},

    # ==================== 4. SARCASM & EMOTIONAL LANGUAGE (15) ====================
    {"id": 56, "category": "sarcasm_emotional", "ary": "آه تبارك الله عليك، جاي معطل بساعتين وباغي نرحبو بيك بالتصفيق!", "en": "Oh, bravo to you—showing up two hours late and expecting us to greet you with applause!"},
    {"id": 57, "category": "sarcasm_emotional", "ary": "زعما نتا بوحدك اللي عندك الخدمة والالتزامات، وحنا كاملين جالسين ما عندنا ما نديرو؟", "en": "So supposedly you're the only one with work and commitments, and the rest of us are just sitting around with nothing to do?"},
    {"id": 58, "category": "sarcasm_emotional", "ary": "والله إلا حز فخاطري بزاف ملي سمعتك كتهضر عليا بداك الأسلوب قدّام البراني.", "en": "It honestly hurt me deeply when I heard you talking about me like that in front of strangers."},
    {"id": 59, "category": "sarcasm_emotional", "ary": "يا سلام على هاد الزهر اللي عندي، غير شريت الصباط الجديد طاحت الشتا والغيس!", "en": "What amazing luck I have—the moment I bought new shoes, it started pouring and turned muddy!"},
    {"id": 60, "category": "sarcasm_emotional", "ary": "عيت من كثر ما كنبرر ليك وكنقول غدا يتبدل، ولكن الصراحة صبري تقاضا.", "en": "I'm exhausted from constantly making excuses for you and telling myself you'll change tomorrow, but honestly my patience has run out."},
    {"id": 61, "category": "sarcasm_emotional", "ary": "آه بصاح، العالم كامل ظالمك ونتا بوحدك اللي عمرك ما درتي حتى شي غلطة!", "en": "Oh sure, the whole world is unfair to you and you're the only one who has never made a single mistake!"},
    {"id": 62, "category": "sarcasm_emotional", "ary": "ملي كتكون محتاجني كتلقاني ديما واقف معاك، ولكن ملي كنحتاجك أنا كتغبر بحال الدخان.", "en": "Whenever you need me I'm always there standing by you, yet the moment I need you, you vanish into thin air."},
    {"id": 63, "category": "sarcasm_emotional", "ary": "فرحت ليك من قلبي، حيث شفت شحال ضربتي ديال التمارة باش توصل لهاد النتيجة.", "en": "I'm genuinely happy for you from the bottom of my heart, because I saw how hard you worked to reach this result."},
    {"id": 64, "category": "sarcasm_emotional", "ary": "ما بقيتش كنعرف واش نضحك ولا نبكي على هاد الوضع اللي وصلنا ليه.", "en": "I don't even know whether to laugh or cry at the situation we've ended up in."},
    {"id": 65, "category": "sarcasm_emotional", "ary": "برافو على هاد التنظيم الرائع، ثلاثة د السوايع وحنا واقفين فالصف وبلا نتيجة!", "en": "Bravo on this brilliant organization—three hours standing in line and nothing to show for it!"},
    {"id": 66, "category": "sarcasm_emotional", "ary": "كيبقا فيا الحال ملي كنشوف شي ناس كينساو الخير اللي دار معاهم فأول فرصة.", "en": "It makes me sad to see people forget the kindness shown to them at the very first opportunity."},
    {"id": 67, "category": "sarcasm_emotional", "ary": "زعما دابا فقتي وتفكرتي تسول فيا من بعد ست شهور ديال الغياب؟", "en": "Oh, so now you suddenly woke up and remembered to check on me after six months of disappearing?"},
    {"id": 68, "category": "sarcasm_emotional", "ary": "حسيت بواحد الراحة كبيرة ملي سالا داك الامتحان اللي كان مخليني ما كنعسش الليل.", "en": "I felt such a huge wave of relief once that exam was over—it had been keeping me up all night."},
    {"id": 69, "category": "sarcasm_emotional", "ary": "ما كاينش شي حاجة كتقهر قد أنك تعطي كلشي لشي واحد وفالأخير يقول ليك شنو درتي ليا أصلاً.", "en": "Nothing hurts more than giving everything to someone, only for them to ask in the end what you ever did for them."},
    {"id": 70, "category": "sarcasm_emotional", "ary": "سبحان الله، ديما فاش كيكون الربح كتولي صاحب الفكرة، وفاش كتكون الخسارة كتقول أنا ما كنتش عارف!", "en": "Funny how whenever there's profit it's suddenly your idea, and whenever there's a loss you claim you had no idea!"},

    # ==================== 5. MULTI-SPEAKER & PRONOUN TRACKING (15) ====================
    {"id": 71, "category": "multi_speaker_pronoun", "ary": "سارة عطات لخوها الكتاب اللي سلفاتها صاحبتها، ووصاتو يرجعو ليها قبل نهار التنين.", "en": "Sara gave her brother the book her friend had lent her, and told him to return it to her before Monday."},
    {"id": 72, "category": "multi_speaker_pronoun", "ary": "أمين قال لرشيد بلي المدير عيط ليه باش يشرح ليه علاش التقرير ديالو تأخر.", "en": "Amine told Rachid that the manager had called him to explain why his report was late."},
    {"id": 73, "category": "multi_speaker_pronoun", "ary": "ملي تلاقاو كريم ويوسف فالقهوة، كريم فكرو فالوعد اللي عطاه ليه الشهر الفايت ولكن يوسف دار راسو ناسي.", "en": "When Karim and Youssef met at the cafe, Karim reminded him of the promise he had made him last month, but Youssef pretended to forget."},
    {"id": 74, "category": "multi_speaker_pronoun", "ary": "نادية سولات أمها واش خالتها غادي تجي عندهم العشية، وجاوباتها بلي عيطات ليها وقالت ليها ما غاديش تقدر.", "en": "Nadia asked her mother if her aunt was coming over to their place this evening, and she answered that she had called her and said she wouldn't be able to make it."},
    {"id": 75, "category": "multi_speaker_pronoun", "ary": "البنت اللي شفتيها كتتكلم مع الأستاذ هي خت صاحبي، وهو اللي كان كيقريها العام اللي فات.", "en": "The girl you saw talking to the professor is my friend's sister, and he's the one who taught her last year."},
    {"id": 76, "category": "multi_speaker_pronoun", "ary": "أنا قلت ليك ما تعولش عليه، ونتا قلتي ليا بلي كتعرفو مزيان، ودابا هو خلاك بوحدك فالنص ديال الطريق.", "en": "I told you not to count on him, and you told me you knew him well, and now he's left you all alone halfway through."},
    {"id": 77, "category": "multi_speaker_pronoun", "ary": "المهندس شرح للتقنيين فين كاين العطب، وطلب منهم يصلحوه قبل ما يوصل الكليان يشوف النتيجة.", "en": "The engineer explained to the technicians where the fault was and asked them to fix it before the client arrived to inspect the result."},
    {"id": 78, "category": "multi_speaker_pronoun", "ary": "مريم صيفطات للمديرة الوراق اللي طلباتها منها، ولكن المديرة قالت ليها باقي خاصها نسخة مصادق عليها.", "en": "Meryem sent the director the documents she had asked her for, but the director told her she still needed a certified copy."},
    {"id": 79, "category": "multi_speaker_pronoun", "ary": "خالد قال ليا بلي نتا اللي عطيتيه العنوان الغالط، ولكن أنا متأكد بلي هو اللي ما قراش الميساج ديالك مزيان.", "en": "Khalid told me that you were the one who gave him the wrong address, but I'm sure he's the one who didn't read your message properly."},
    {"id": 80, "category": "multi_speaker_pronoun", "ary": "الوالد عطى لولدو الساروت ديال الدار وقال ليه يسدها مزيان حيث هما مسافرين حتى للحد.", "en": "The father gave his son the house key and told him to lock it properly because they are traveling until Sunday."},
    {"id": 81, "category": "multi_speaker_pronoun", "ary": "سلمى وهدى تافقو يتلاقاو مع الخمسة، ولكن سلمى تعطلات عليها بسباب الطوبيس وهدى مشات بلا ما تسناها.", "en": "Salma and Hoda agreed to meet at five, but Salma was late for her because of the bus, and Hoda left without waiting for her."},
    {"id": 82, "category": "multi_speaker_pronoun", "ary": "هو سولني واش عرفت شنو قالو عليه فغيابو، فقلت ليه ما بغيتش ندخل بيناتهم ولكن الأحسن يواجههم.", "en": "He asked me if I knew what they had said about him in his absence, so I told him I didn't want to get in between them, though it's better for him to confront them."},
    {"id": 83, "category": "multi_speaker_pronoun", "ary": "الطبيبة طمئنات الأم على ولدها وقالت ليها يعطيوه الدوا فوقتو ويرجعو عندها من بعد سيمانة.", "en": "The doctor reassured the mother about her son and told her to give him his medicine on time and come back to see her in a week."},
    {"id": 84, "category": "multi_speaker_pronoun", "ary": "الشاف عيط لعمر وسولو علاش ما عاونش سمير فالمشروع، فعمر شرح ليه بلي سمير أصلاً ما طلبش منو المساعدة.", "en": "The boss called Omar and asked him why he hadn't helped Samir on the project, so Omar explained to him that Samir had never asked him for help in the first place."},
    {"id": 85, "category": "multi_speaker_pronoun", "ary": "هي عطاتو فرصة أخرى باش يثبت ليها حسن النية ديالو، ولكن هو ضيعها ملي عاود نفس التصرف.", "en": "She gave him another chance to prove his good intentions to her, but he blew it when he repeated the exact same behavior."},

    # ==================== 6. LONG-CONTEXT PASSAGES (15) ====================
    {"id": 86, "category": "long_context", "ary": "ملي بديت الخدمة فهاد الشركة قبل ثلاث سنين، كنت كنظن بلي الاجتهاد بوحدو كافي باش تطلع فالدرجة، ولكن مع الوقت اكتاشفت بلي التواصل الواضح والقدرة على الدفاع على المجهود ديالك مهمين بزاف، حيث كاينين ناس كيهضرو أكثر ما كيخدمو وكيبانو قدام الإدارة حسن من اللي ساكت وخدام.", "en": "When I started working at this company three years ago, I thought hard work alone was enough to get promoted, but over time I discovered that clear communication and being able to advocate for your own effort matter hugely, because some people talk more than they work and end up looking better to management than someone who quietly gets the job done."},
    {"id": 87, "category": "long_context", "ary": "البارح كنا معولين نمشيو للبحر بكري قبل ما يسخن الحال، ولكن خويا تعطل فالفيقان وزادت الطوموبيل ما بغاتش تديماري، واضطرينا نعيطو للميكانيسيان اللي جا مع الطناش وصلح لينا الباتري، وفالأخير وصلنا للبحر مع الجوج ولقينا البلايص الزوينين كاملين عامرين.", "en": "Yesterday we had planned to head to the beach early before it got hot, but my brother overslept and on top of that the car wouldn't start, so we had to call the mechanic who came at noon and fixed the battery, and in the end we arrived at the beach at two to find all the good spots completely packed."},
    {"id": 88, "category": "long_context", "ary": "رغم أننا تافقنا من الأول على الميزانية والوقت اللي غادي ياخدو المشروع، الكليان بدا كيزيد طلبات جديدة كل سيمانة بلا ما يهضر على الزيادة فالأجر، وملي قلت ليه خاصنا نراجعو الاتفاق قبل ما نكملو، تقلق وبدا كيقول بلي ما بغيناش نتعاونو معاه.", "en": "Even though we agreed from the very start on the budget and timeline for the project, the client kept adding new requests every week without mentioning any extra pay, and when I told him we needed to revise the agreement before continuing, he got upset and started claiming we didn't want to cooperate with him."},
    {"id": 89, "category": "long_context", "ary": "ماشي حيت قررت نبدل المدينة ونبعد شوية يعني ما بقيتش باغي نعرف حتى شي واحد، غير حسيت براسي محتاج فترة ديال الهدوء باش نرتب أفكاري ونعرف شنو باغي ندير فالمستقبل، حيث الضغط اليومي والروتين خلاوني ننسى الأهداف اللي كنت حاطها لراسي.", "en": "Just because I decided to move to another city and take some distance doesn't mean I don't want to stay in touch with anyone anymore; I just felt I needed a quiet period to sort out my thoughts and figure out what I want for the future, because the daily pressure and routine had made me lose sight of the goals I had set for myself."},
    {"id": 90, "category": "long_context", "ary": "فاش سافرت لأول مرة بوحدي على برا، النهار اللول حسيت بالخوف والغربة حيث ما كنعرف حتى شي حد واللغة كانت شوية صعيبة عليا، ولكن غير دازت السيمانة اللولة بديت كنتأقلم وتعرفت على ناس طيبين عاونوني بزاف، وديك التجربة علماتني نعتمد على راسي أكثر.", "en": "When I traveled abroad alone for the first time, on the first day I felt scared and homesick because I didn't know anyone and the language was a bit tough for me, but as soon as the first week passed I started adapting and met kind people who helped me a lot, and that experience taught me to rely on myself much more."},
    {"id": 91, "category": "long_context", "ary": "كون جاوبني بصراحة من النهار اللول وقال ليا بلي ما غاديش يقدر يسالي الجزء ديالو فالوقت، كنا غادي نوزعو الخدمة على باقي الفريق ونعتقو الموقف، ولكن بقا ساكت حتى لليلة التسليم عاد صيفط لينا ميساج كيعتذر فيه، وهادشي خلا الفريق كامل فموقف محرج قدام الإدارة.", "en": "If he had been honest with me from day one and told me he wouldn't be able to finish his part on time, we would have split the work across the rest of the team and saved the situation, but he stayed silent until the night before delivery and only then sent an apology text, putting the entire team in an embarrassing spot in front of management."},
    {"id": 92, "category": "long_context", "ary": "الجار ديالنا الحاج محمد كان ديما كيعاون الناس ديال الحومة بلا ما ينتظر منهم مقابل، سواء فالمناسبات ولا فوقت الشدة، وملي مرض الشهر الفايت ودخل للسبيطار، الحومة كاملة تحركات باش تسول فيه وتوقف مع عائلتو، حيث الخير اللي كيديرو الإنسان ديما كيرجع ليه.", "en": "Our neighbor Haj Mohammed always helped everyone in the neighborhood without expecting anything in return, both on happy occasions and in hard times, and when he fell ill last month and went to the hospital, the entire neighborhood rallied to check on him and stand by his family, because the good a person does always comes back to them."},
    {"id": 93, "category": "long_context", "ary": "بغيت نصحك نصيحة من القلب: قبل ما تدخل فشراكة مالية مع أي واحد، حتى لو كان أقرب صاحب ليك، ضروري تكتبو كلشي فورقة واضحة وتحددو مسؤولية كل طرف، حيث الثقة زوينة ولكن الفلوس إلا ما كانتش مضبوطة كتفرق حتى الخوت.", "en": "I want to give you a piece of advice from the heart: before entering a financial partnership with anyone, even your closest friend, you must write everything down clearly on paper and define each side's responsibilities, because trust is great, but when money isn't properly accounted for it can tear even brothers apart."},
    {"id": 94, "category": "long_context", "ary": "ملي وصلنا لمحطة القطار ففاس لقينا بلي الرحلة ديالنا تأجلات بساعة ونص بسباب عطب تقني فالسكة، فمشينا جلسنا فواحد القهوة قريبة نشربو أتاي ونهضرو، والغريب أن داك التأخير كان فيه خير حيث تلاقيت تما بواحد الأستاذ قديم ديالي وعرض عليا فرصة خدمة زوينة.", "en": "When we arrived at the train station in Fez, we found out our trip had been delayed by an hour and a half due to a technical issue on the tracks, so we went and sat at a nearby cafe to drink tea and chat, and strangely that delay turned out to be a blessing in disguise because I ran into an old professor of mine there who offered me a great job opportunity."},
    {"id": 95, "category": "long_context", "ary": "كاين فرق كبير بين واحد كينتقدك باش يعاونك تطور راسك، وواحد كينتقدك غير باش ينقص من القيمة ديالك قدام الناس؛ اللول كيجي يهضر معاك بوحدكم وكيعطيك حلول عملية، أما الثاني غير كيتسنى أي غلطة صغيرة باش يفضحك ويبان هو اللي فاهم كلشي.", "en": "There's a huge difference between someone who criticizes you to help you improve and someone who criticizes you just to belittle you in front of others; the first one talks to you privately and offers practical solutions, while the second just waits for any tiny mistake to expose you and look like the one who knows everything."},
    {"id": 96, "category": "long_context", "ary": "هاد العام تعلمت درس مهم بزاف وهو أنني ما نبقاش نقول آه لكلشي غير باش نرضي الناس على حساب راحتي وصحتي، حيث ملي كتقول ديما آه كينساو بلي حتى نتا عندك طاقة محدودة، وبمجرد ما تقول لا مرة وحدة كينساو كلشي اللي درتي قبل.", "en": "This year I learned a very important lesson, which is to stop saying yes to everything just to please people at the expense of my own peace and health, because when you always say yes they forget you have limited energy too, and the very first time you say no they forget everything you ever did before."},
    {"id": 97, "category": "long_context", "ary": "فاش قررنا نفتحو المحل الصغير ديال القهوة فالحي، بزاف ديال الناس قالو لينا السوق عامر وما غاديش تنجحو، ولكن حنا ركزنا على الجودة والمعاملة الزوينة والنظافة، وبعد ست شهور ديال التعب والالتزام، ولاو عندنا كليان دائمين كيجيو من أحياء بعيدة غير على قبلنا.", "en": "When we decided to open our little coffee shop in the neighborhood, lots of people told us the market was saturated and we wouldn't succeed, yet we focused on quality, friendly service, and cleanliness, and after six months of hard work and dedication, we gained loyal regulars who come from distant neighborhoods just for us."},
    {"id": 98, "category": "long_context", "ary": "الاجتماع كان خاصو يبدا مع التسعود ولكن المدير ما دخلش حتى للعشرة بلا ما يعطي حتى تفسير، وملي بدا النقاش ما خلاش حتى شي واحد يكمل الفكرة ديالو، وفالأخير خرجنا من القاعة بعد ساعتين بلا ما ناخدو حتى قرار واضح يخلينا نعرفو شنو غادي نديرو السيمانة الجاية.", "en": "The meeting was supposed to start at nine, yet the manager didn't walk in until ten without giving any explanation, and once the discussion began he didn't let anyone finish their point, so in the end we walked out of the room after two hours without making a single clear decision about what we're supposed to do next week."},
    {"id": 99, "category": "long_context", "ary": "الوالدة ديما كتقول ليا الصبر مفتاح الفرج، ولكن الصراحة ملي كيدوز الوقت ونتا كتحاول وما كتبانش النتيجة دغيا، الواحد كيضعاف شوية، غير هو ملي كتراجع الطريق اللي قطعتيها كتلقا راسك تعلمتي بزاف ديال الحوايج اللي ما كنتيش غادي تفهمهم بلا ديك المرحلة الصعيبة.", "en": "My mother always tells me patience is the key to relief, though honestly when time goes by and you keep trying without seeing quick results, it's easy to lose heart; still, when you look back at how far you've come, you realize you learned so many things you never would have understood without going through that tough phase."},
    {"id": 100, "category": "long_context", "ary": "قبل ما نحكمو على علاقة ولا صداقة بلي سالات، خاصنا نكونو صريحين مع ريوسنا ونعرفو واش فعلاً درنا المجهود الكافي باش نتواصلو ونفهمو الطرف الآخر، حيث بزاف ديال الخلافات الكبيرة كتبدا غير من سوء فهم بسيط كان ممكن يتحل فخمسة دقايق ديال الحوار الهادئ.", "en": "Before declaring that a relationship or friendship is over, we need to be honest with ourselves and ask whether we truly made enough effort to communicate and understand the other person, because so many major fallouts start from a simple misunderstanding that could have been resolved in five minutes of calm conversation."},
]

# Exact 10 adversarial stress tests from user's stress_test_results.jsonl with natural US English references
ADVERSARIAL_10 = [
    {
        "id": 1,
        "category": "idiom_betrayal",
        "ary": "ماشي أنا اللي غادي نعلّمك شنو هو الوفا، ولكن غير باش تكون عارف، اللي كيبيعك بنص كلمة اليوم، غدا يقدر يبيعك بسكاتو، والمشكل ماشي فلي دارها، المشكل فلي باقي كيقلب ليه على الأعذار.",
        "en": "I'm not the one to teach you what loyalty is, but just so you know, someone who betrays you with half a word today could betray you with their silence tomorrow—and the problem isn't the one who did it, the problem is the one still making excuses for them.",
    },
    {
        "id": 2,
        "category": "sarcasm",
        "ary": "آه زعما دابا وليتي نقي وعمرك غلطتي، غير هو الغريب أن كل مرة كتكون فيها شي مشكلة كتلقا راسك ديما الضحية، وديما الناس كاملين فاهمينك بالغلط، واش حتى المراية ولات ضدك؟",
        "en": "Oh, so now you're suddenly innocent and you've never made a mistake? It's just strange how every time there's a problem you always end up the victim and everyone else is misunderstanding you—has even the mirror turned against you?",
    },
    {
        "id": 3,
        "category": "two_faced_idiom",
        "ary": "بقا كيدور معايا بالوجهين حتى حسب راسو غادي يبقى ضاحك على الجميع، ولكن نهار تحط فالموقف بان ليه شكون كيعرف يوقف معاه وشكون غير كان كيتسنى الفرصة باش يشوفو طايح.",
        "en": "He kept acting two-faced with me until he thought he could keep fooling everyone, but the day he was actually put to the test, he saw who really stands by him and who was just waiting for a chance to watch him fall.",
    },
    {
        "id": 4,
        "category": "nested_negation",
        "ary": "ما نقدرش نقول ليك ما كنتش عارف بلي ماشي كلشي اللي قالوه عليك كان صحيح، ولكن حتى نتا ما عطيتينيش سبب باش نصدق بلي كنتي بريء من كلشي.",
        "en": "I can't tell you I didn't know that not everything they said about you was true, but you haven't given me any reason to believe you were completely innocent of everything either.",
    },
    {
        "id": 5,
        "category": "counterfactual",
        "ary": "كون غير قلتي ليا الحقيقة من الأول، ما كنتش غادي نوصل لهاد المرحلة، ولكن حيث خليتيني نكتاشف كلشي بوحدي، حتى التفسير ديالك دابا ما بقاش عندو نفس القيمة اللي كان يقدر تكون عندو قبل.",
        "en": "If only you had told me the truth from the start, I wouldn't have reached this point, but because you left me to find everything out on my own, even your explanation now no longer carries the same weight it could have had before.",
    },
    {
        "id": 6,
        "category": "truth_silence_negation",
        "ary": "ماشي كلشي اللي ما قالش الحقيقة كان باغي يكذب، وماشي كل واحد قال الحقيقة كان باغي ينصفك، حيث مرات السكوت كيكون خوف، والكلام كيكون غير وسيلة باش الواحد يحمي راسو.",
        "en": "Not everyone who withheld the truth intended to lie, and not everyone who told the truth wanted to do you justice, because sometimes silence comes from fear, and speaking up is just a way for someone to protect themselves.",
    },
    {
        "id": 7,
        "category": "emotional_contradiction",
        "ary": "فرحت ملي رجعتي، ولكن ماشي حيث نسيت شنو وقع، غير حيث كنت باغي نتأكد واش باقي فيك شي حاجة من داك الإنسان اللي كنت كنعرف، ولكن يمكن أنا اللي كنت متعلق بصورة ما بقاتش موجودة.",
        "en": "I was happy when you came back, not because I forgot what happened, just because I wanted to see if anything was left in you of the person I used to know—though maybe I'm the one who was holding onto an image that no longer exists.",
    },
    {
        "id": 8,
        "category": "manipulation_pronouns",
        "ary": "كان كيعرف مزيان كيفاش يخليك تحس براسك غلطان بلا ما يقولها ليك مباشرة، يعطيك نص معلومة ويخليك تكمل الباقي بوحدك، ومن بعد ملي تواجهو يقول ليك أنا أصلا ما قلت والو.",
        "en": "He knew very well how to make you feel like you were in the wrong without saying it directly—he'd give you half the story and leave you to fill in the rest yourself, and then when you confronted him he'd tell you he never said anything at all.",
    },
    {
        "id": 9,
        "category": "resignation",
        "ary": "ما بقا عندي ما نقول، دير اللي بغيتي، راه حتى إلا شرحت ليك ألف مرة، اللي مقرر يفهمك بالغلط غادي يلقى ألف طريقة باش يديرها، والمضحك أنني أنا اللي كنت كنحاول نحافظ على شي حاجة نتا من زمان تخليتي عليها.",
        "en": "I have nothing left to say—do whatever you want, because even if I explained it to you a thousand times, someone determined to misunderstand you will find a thousand ways to do it, and the ironic part is that I'm the one who was trying to hold onto something you gave up on long ago.",
    },
    {
        "id": 10,
        "category": "multi_actor_long",
        "ary": "نهار وقع المشكل، أنا كنت متافق معاك على حاجة، وهو كان عارف غير النص ديال الاتفاق، ولكن منين وصل الكلام عندهم تبدلات الرواية وولا كل واحد كيهضر بحال إلا كان حاضر فكلشي. نتا قلتي بلي أنا اللي عطيت الموافقة، وهو قال بلي سمعها منك، وأنا أصلا ما وافقت لا عليك لا عليه، غير سكتّ حيث كنت كنتسنى نشوف شكون فيكم غادي يتحمل مسؤولية الكلام ديالو. ودابا من بعد ما بان كلشي، ما بقاش مهم شكون بدا الحكاية، المهم أن حتى واحد فيكم ما قدر يقول بصراحة شنو دار.",
        "en": "The day the problem happened, I had agreed with you on one thing, and he only knew half of the agreement, yet by the time word reached them the story had changed and everyone started talking as if they had been there for all of it. You said I was the one who gave approval, and he said he heard it from you, when I never agreed with either of you in the first place—I only stayed quiet because I was waiting to see which one of you would own up to their words. And now that everything has come out, it no longer matters who started the story; what matters is that neither of you could honestly admit what you did.",
    },
]


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    assert len(DARIJA_100) == 100
    counts = Counter(r["category"] for r in DARIJA_100)
    p100 = BENCH_DIR / "darija_100_gold_benchmark.jsonl"
    with p100.open("w", encoding="utf-8") as f:
        for r in DARIJA_100:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(DARIJA_100)} gold benchmark sentences -> {p100}")
    print("Category breakdown:", dict(counts))

    p10 = BENCH_DIR / "adversarial_10_stress.jsonl"
    with p10.open("w", encoding="utf-8") as f:
        for r in ADVERSARIAL_10:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(ADVERSARIAL_10)} frozen adversarial stress tests -> {p10}")


if __name__ == "__main__":
    main()
