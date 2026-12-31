import json
import os

pairs = [
    {
        "ary": "الرواية لي عود لينا البوليس ماشي هي النيت داكشي اللي وقع بصح فالشارع، حيت كل واحد كيغطي على صاحبو باش ما يوحلوش فالقضية.",
        "en": "The version of events the police told us is not actually what really happened on the street, because each one is covering for his buddy so they don't get stuck in the case."
    },
    {
        "ary": "عمرك ما تقيق فواحد كيشوف فيك بوجوه مختلفة كل مرة، حيت النهار اللي تطيح فمضيق غادي يباعك بلا ما يرمش ليه العين.",
        "en": "You should never trust someone who looks at you with different faces every time, because the day you fall into a jam, they'll sell you out without batting an eye."
    },
    {
        "ary": "داكشي اللي وقع بيناتنا فات ومات، وما خصناش نبقاو نخلطو الأمور القديمة مع الجديدة باش نقدروا نكملو حياتنا مرتاحين.",
        "en": "What happened between us is water under the bridge, and we shouldn't keep mixing up old matters with new ones so we can continue our lives in peace."
    },
    {
        "ary": "كون جيتي على بكري كون لقيتي كلشي مقاد، ولكن ديما كتعطل وكتجيب ليك شي عذر حامض ما كيدخلش للقلب.",
        "en": "If you had arrived early, you would have found everything set up, but you're always late and you bring some sour excuse that doesn't make any sense."
    },
    {
        "ary": "خونا نقي بزاف فخدمتو وكيخدم بضمير كبير، داكشي علاش المدير ديما كيشكر قدام الكول وكيحترمو بزاف.",
        "en": "Our guy is super clean-handed in his work and works with a huge conscience, which is why the manager always praises him in front of everyone and respects him a lot."
    },
    {
        "ary": "ملي شاف راسه واحل فالسكان ديال الديون، قلب القفة وبدل الحرفة كاملة باش يبدا من زيرو فمدينة اخرى.",
        "en": "When he saw himself stuck in housing debts, he turned his life around completely and changed his whole trade to start from scratch in another city."
    },
    {
        "ary": "شحال من واحد كيبان ليك بلي راه ضحية البرد والزمن، وهو راه داهية كيعرف كيفاش يركب الموجة لصالحو.",
        "en": "How many people look to you like they're victims of cold weather and hard times, while they're actually masterminds who know how to ride the wave in their favor."
    },
    {
        "ary": "شفتك شحال من مرة كتحط العصا فالرويضة لخوك الصغير غير حيت بغا ينجح بوحده فالمشروع ديال القهوة.",
        "en": "I've seen you multiple times putting a wrench in your little brother's wheels just because he wanted to succeed on his own in the coffee shop project."
    },
    {
        "ary": "الدراري صحابي ضحكو معايا النهار الاول ولكن فاش احتاجيتهم فلوس لقيت كل واحد فيهم كيشوف جهتو.",
        "en": "My guy friends laughed and joked with me on day one, but when I needed them for money, I found each one of them looking the other way."
    },
    {
        "ary": " واخا تبقا تدير السباب وتبرر راسك حتى عيا، داكشي اللي درتي ما كيمحيش العيب اللي خليتي فقلب دارنا.",
        "en": "Even if you keep making excuses and justifying yourself until you're exhausted, what you did doesn't erase the shame you left in our household's heart."
    },
    {
        "ary": "علاش ديما مربع يديك وكاتفرج فينا حنا كنضربو تمارة بوحدنا بلا ما تحرك حتى صبع فصبعك؟",
        "en": "Why are you always sitting idle and watching us grind our backs alone without even lifting a finger to help?"
    },
    {
        "ary": "منين طاح الفاس فالراس وبداو الناس كيهدرو فالعراضة، عاد فهم بلي راه دار شي حاجة ما كتتصلحش.",
        "en": "Once the damage was done and people started talking about the wedding fiasco, only then did he realize he had done something beyond repair."
    },
    {
        "ary": "ما بقيت فاهم والو فهاد الدنيا، كتشوف بنادم كيضحك في وجهك وفالظهر ديالك كيحفر ليك القبر باش تطيح فيه.",
        "en": "I don't understand anything in this world anymore; you see people smiling in your face while behind your back they're digging a grave for you to fall into."
    },
    {
        "ary": "سكت عليك شحال من مرة حيت كنت كنحترم العيش والملح، ولكن راك فوتّي الحدود بزاف وبديتي كتجيبها ففراسي.",
        "en": "I stayed quiet about you many times because I respected our bread and salt, but you crossed the lines too much and started making a fool of me."
    },
    {
        "ary": "بغيت غير نعرف شكون هاد السيد اللي قاصد يخسر لينا الصفقات التجارية ديال الشركة مع الناس ديال برة.",
        "en": "I just want to know who this guy is who's intentionally trying to ruin our company's business deals with outside folks."
    },
    {
        "ary": "كون غير بقيتي كتشاور معايا قبل ما تخذ هاد القرار الخطير، دابا فاش وقع المشكل وليتي كتقلب على شكون يخرجك.",
        "en": "If only you had consulted with me before taking this dangerous decision, now that the trouble happened you're looking for someone to bail you out."
    },
    {
        "ary": "المراية عمرها ما كتكذب على مولاها، الا شفتي راسك فيها ولقيتي شي عيب، عيق بلي راك نتا اللي خصك تصلح ماشي هي.",
        "en": "The mirror never lies to its owner; if you look at yourself in it and find a flaw, realize that you're the one who needs fixing, not the mirror."
    },
    {
        "ary": "السيد كيبان مقتانع بالهضرة اللي كيقول، ولكن ila شتي في عينيه مزيان غادي تفهم بلي راه غير كيكدب عيني عينك.",
        "en": "The guy looks convinced by what he's saying, but if you look closely into his eyes you'll understand he's just lying right to your face."
    },
    {
        "ary": "عطاني ضمانة باللي التلفزة غتبقى خدامة عامين بلا مشاكل، ولكن هيمات غير سيمانة وحرقت الفوزيبل ديالها.",
        "en": "He gave me a guarantee that the TV would keep working for two years without problems, but it barely lasted a week and blew its fuse."
    },
    {
        "ary": "دوك الأخطاء عابرة اللي درتي البارح راها أثرات بزاف على الثقة اللي كانت بيني وبينك من شحال هادي.",
        "en": "Those passing mistakes you made yesterday heavily impacted the trust that was between me and you for a long time."
    },
    {
        "ary": "كل نهار كنشوف عجب العجاب فهاد الخدمة، ناس كيضربو تمارة ليل ونهار وناس اخرين كياكلو الكريمة بلا تعب.",
        "en": "Every day I see mind-boggling things in this job, people busting their backs night and day and others eating the cream without any effort."
    },
    {
        "ary": "فاش كتشوف شي واحد ناجح فحياته، ماشي ساهل ديما تكون فرحان ليه بصح بلا حسد ولا غيرة فالقلب.",
        "en": "When you see someone succeeding in life, it's not easy to always be genuinely happy for them without envy or jealousy in your heart."
    },
    {
        "ary": "الواحد خصو ديما يبعد على الناس السلبيين اللي كيمصوا ليه الطاقة الإيجابية وكيخليوه ديما خايف من المستقبل.",
        "en": "A person must always distance themselves from negative people who suck out their positive energy and always leave them afraid of the future."
    },
    {
        "ary": "المكتوب هو اللي حكم عليا نتحول لهاد المدينة البعيدة ونخلي صحاب الجفوة والخير ورايا بلا ما نديرها فبالي.",
        "en": "Destiny is what ruled that I move to this distant city and leave friends of warmth and goodness behind me without planning it."
    },
    {
        "ary": "واخا دير ما بغيتي، الوفا ديال هاد العقد غادي يسالي مع آخر الشهر وما كاينش شي تجديد بدون شروط جديدة.",
        "en": "No matter what you do, the expiry of this contract will end by the end of the month and there is no renewal without new conditions."
    },
    {
        "ary": "الرواية اللي نشرات الجريدة البارح على الكازاويين ماشي هي الحقيقة الكاملة، وكاين بزاف ديال التفاصيل تخبت عن قصد.",
        "en": "The story published by the newspaper yesterday about the Casablanca folks isn't the full truth, and there are many details hidden on purpose."
    },
    {
        "ary": "عمرك تيق شي واحد كيوعدك بالجبال والبحور وهو باقي ما قدرش يخلص حتى الكراء ديال الدار اللي كيسكن فيها.",
        "en": "Never trust someone who promises you mountains and seas while he still couldn't even pay the rent of the house he lives in."
    },
    {
        "ary": "داكشي اللي قاصد السرباي بقوله ماشي هو الهضرة اللي سمعناها من فمو، حيت كان كيقصد شي واحد اخر جالس فالتراس.",
        "en": "What the waiter meant by his statement isn't the talk we heard from his mouth, because he was intending someone else sitting on the terrace."
    },
    {
        "ary": "شحال من واحد كيدير راسه نقي وطاهر وهو من التحت لتحت كيدير السحر والعيب باش يخرب ديور الناس.",
        "en": "How many people act innocent and pure while underneath they practice witchcraft and shameful acts to ruin people's homes."
    },
    {
        "ary": "وجعاتني بزاف فخاطري المرة اللخرة فاش جحمتي فيا قدام العائلة بحلايلا كنت أنا هو السبب فالفشل ديالك.",
        "en": "It hurt my feelings deeply the last time you glared at me in front of the family as if I were the reason for your failure."
    },
    {
        "ary": "كيخلطو الما والزيت وكيبغيو يقتنعونا باللي راهم فاهمين كلشي فالاقتصاد والسياسة وهما ما عارفين حتى باختصار.",
        "en": "They mix water and oil and want to convince us that they understand everything in economics and politics while they don't know even the basics."
    },
    {
        "ary": "بعضياتكم كتعرفو مزيان شكون اللي دارها بالصح، ولكن راكم مفضلين تسكتو وتخليو البراني يوكل العصا بوحده.",
        "en": "You all know very well who actually did it, but you prefer to stay quiet and let the outsider take the beating alone."
    },
    {
        "ary": "الضحية الحقيقية فهاد القصة ماشي هو الشاب اللي خسر فلوسه، بل هي الوالدة المسكينة اللي بقات كتتسنا ولدها يرجع لدارهم.",
        "en": "The real victim in this story isn't the young man who lost his money, but rather the poor mother who kept waiting for her son to return home."
    },
    {
        "ary": "مربع يديه وكيشوف فينا كنصلحو الكسيدة اللي دار هو براسه، وبلا ما يقول حتى كلمة اعتراف وحدة.",
        "en": "He's sitting idle and watching us fix the car crash he caused himself, without even uttering a single word of confession."
    },
    {
        "ary": "نهار طاح الفاس فالراس، كلشي هرب وخلاوني بوحدي كنواجه التقرير ديال الشرطة والمسؤولين ديال الإدارة.",
        "en": "The day the damage was done, everyone fled and left me alone facing the police report and the administration officials."
    },
    {
        "ary": "قاليك ضحك معايا ودار ليا خاطري، الساعه لقاها فرصة باش يسرق ليا الفكرة ديال المشروع ويبيعها لناس اخرين.",
        "en": "They said he laughed with me and accommodated me, but instead he found it an opportunity to steal my project idea and sell it to others."
    },
    {
        "ary": "فرحان ليك من قلبي، وكنتمنى تشوف الخير والبركة فكل خطوة كتخطاها فهاد المسار الجديد ديالك فكندا.",
        "en": "I'm genuinely happy for you from the bottom of my heart, and I hope you see goodness and blessings in every step you take in this new path of yours in Canada."
    },
    {
        "ary": "سكت عليك شحال من عام حيت كنت كنعتابرك خونا الكبير، ولكن دابا وصلات العظم وما بقاش عندي الصبر.",
        "en": "I stayed quiet about you for many years because I considered you our big brother, but now it has hit the bone and I no longer have patience."
    },
    {
        "ary": "خصك ضروري يبعد عليك داك السحار اللي كيجيب ليك غير المشاكل والطاقة السلبية فين ما داز معاك فالطريق.",
        "en": "You absolutely need to distance yourself from that troublemaker who brings you only problems and negative energy wherever he walks with you."
    },
    {
        "ary": "المكتوب هو اللي جمعنا فهاد القهوة الصدفة، والا ما كانش هكاك كون راه كل واحد فينا فجهت بلاد.",
        "en": "Destiny is what gathered us in this café by sheer coincidence, otherwise each one of us would be in a different corner of the country."
    },
    {
        "ary": "الوفا ديال البطارية قرب يكمل، خصني ضروري نبرونشيها فالمصطبة قبل ما يطفى التلفون فوسط المهمة المهمة.",
        "en": "The battery's charge completion is almost done, I must definitely plug it into the socket before the phone dies in the middle of the crucial mission."
    },
    {
        "ary": "الرواية الرسمية ديال الحادثة كتقول باللي الطاكسي قطع الطريق فالدروة، ولكن الناس اللي شافو عين المكان كيكذبو هاد الهضرة.",
        "en": "The official account of the accident says the taxi cut off the road at peak time, but people who saw the scene firsthand deny this talk."
    },
    {
        "ary": "عمرك تيق شي واحد كيدخل للدار كيبوس اليدين وهو كيحفر الحفرة تحت من الرجلين ديال سي الدار.",
        "en": "Never trust someone who enters the house kissing hands while digging a hole right under the master of the house's feet."
    },
    {
        "ary": "مقتانع تماماً باللي الخدمة المزيانة كتجيب رزق حلال، واخا المعيشة صاصات والفلوس ولات عزيزة بزاف هاد الايام.",
        "en": "I'm completely convinced that honest work brings halal sustenance, even though living got tight and money became very scarce these days."
    },
    {
        "ary": "عطاني ضمانة مكتوبة باللي الموتور جديد، ولكن مورا سيمانة وحدة طاح ليه الموطور وتفرعع وسط الطريق الوطنية.",
        "en": "He gave me a written guarantee that the motorcycle engine was new, but after just one week its engine broke down and blew up right on the national highway."
    },
    {
        "ary": "داكشي اللي درتي البارح ماشي أخطاء عابرة كما كتقول، بل هو تخطيط مسبق باش تفركع لينا الكروب ديال الخدمة.",
        "en": "What you did yesterday isn't just passing mistakes as you say, but rather pre-planned plotting to blow up our work group."
    },
    {
        "ary": "الهضرة اللي قال ليك البارح ما كيمحيش داك الجرح القديم اللي خليتي ليه فالقلب نهار اللي تخليتي عليه فالمحنة.",
        "en": "The talk he told you yesterday doesn't erase that old wound you left in his heart the day you abandoned him in his hardship."
    },
    {
        "ary": "وجعاتني بزاف فاش شفتك كتعاود اسراري للبراني، وانا اللي كنت معتبرك بحال خويا اللي ما ولداتش الوالدة.",
        "en": "It hurt me a lot when I saw you repeating my secrets to outsiders, while I considered you like the brother my mother didn't give birth to."
    },
    {
        "ary": "كيخلطو الحاكية الحقيقية مع الكدوب باش يبانو مظلومين قدام القاضي، ولكن الحقيقة ديما كتكون واضحة كالشمس.",
        "en": "They mix the real story with lies to look oppressed in front of the judge, but the truth is always clear as the sun."
    },
    {
        "ary": "بعضياتكم كتعرفو مزيان بلي هادشي اللي كديرو حرام، ولكن الفلوس العمية عامية ليكم القلوب والعيون بجوج.",
        "en": "You all know very well that what you're doing is forbidden, but blind money has blinded both your hearts and your eyes."
    },
    {
        "ary": "شكون هاد السيد اللي قاصد يقطع لينا الرزق ديالنا فالسوق المركزي ويضيقها علينا بلا سبة واضحة؟",
        "en": "Who is this guy who is intentionally cutting off our livelihood in the central market and tightening things on us without clear reason?"
    },
    {
        "ary": "نقي راسك من هاد الصاحب السوء قبل ما يوحلك فشي مصيبة كحلة ما غاتخرجش منها حتى يكمل عمرك.",
        "en": "Cleanse yourself from this bad companion before he gets you stuck in a dark mess you won't get out of until the end of your days."
    },
    {
        "ary": "الضحية مسكين مشى فيها بلا ذنب ولا جرم، غير حit كان فالزمن والمكان الغالطين فدك اللحظة الحرجة.",
        "en": "The poor victim got caught up in it without guilt or crime, just because he was in the wrong time and place at that critical moment."
    },
    {
        "ary": "المراية اللي تعلقت فالصالة كتعكس النور بطريقة زوينة بزاف وكتعطي واحد الاتساع وهمي للمكان الضيق.",
        "en": "The mirror hung in the living room reflects light in a very nice way and gives a deceptive spaciousness to the tight place."
    },
    {
        "ary": "بالوجهين كيبان لك ضاحك وناشط، وفاللور كيمشي يدق المسمار الأخير فالتابوت ديال المشروع ديالك.",
        "en": "The two-faced person looks to you smiling and lively, and behind the scenes goes to hammer the final nail in your project's coffin."
    },
    {
        "ary": "بسكاتو الطويل خلى الناس يظنوا بلي راهم على حق، وهو كان كيتسنى الوقت المناسب باش يضرب ضربتو.",
        "en": "His long silence made people think they were in the right, while he was waiting for the right moment to strike his blow."
    },
    {
        "ary": "مربع يديه وكيشوف الوليدات كيتضاربوا فالزنقة بلا ما يحن فيهم ولا يحاول يفك بيناتهم بالحسنى.",
        "en": "Sitting idle and watching the kids fight in the street without pitying them or trying to break them apart nicely."
    },
    {
        "ary": "العصا فالرويضة اللي كيحطها لينا هاد الموظف كل صباح ولات كتأثر على السير العادي ديال الإدارة كاملة.",
        "en": "The wrench in the wheels that this employee puts for us every morning has started affecting the normal workflow of the entire administration."
    },
    {
        "ary": "قلب القفة على مرتو وولادو وفضل يهرب لبلاد اخرى باش ما يخلصش النفقة والديون الكبيرة اللي عليه.",
        "en": "He turned his back on his wife and kids and preferred to flee to another country so he wouldn't pay alimony and his heavy debts."
    },
    {
        "ary": "طاح الفاس فالراس وتهرسات الكاسيا، ودابا ما ينفع لا ندادم ولا نبكيو على اللبن المكبوب فالرملة.",
        "en": "The damage was done and the jar broke, and now neither remorse nor crying over spilled milk in the sand will help."
    },
    {
        "ary": "ضحك معايا شوية فالتلفزة، الساعة فاش سدات الكاميرا بدا كيسب فيا ويقول بلي أنا ما كنسوى والو.",
        "en": "He laughed with me a bit on TV, but the moment the camera turned off he started cursing me and saying I'm worth nothing."
    },
    {
        "ary": "فرحان ليك من أعماق قلبي حيت لقيتي الخدمة اللي كتحلم بيها شحال هادي فالعاصمة الاقتصادية.",
        "en": "I'm happy for you from the depths of my heart because you found the job you've been dreaming of for a long time in the economic capital."
    },
    {
        "ary": "سكت عليك شحال من مرة احتراماً للعشرة القديمة، ولكن راك زديتي فيه بزاف وبديتي كتعدى حدودك.",
        "en": "I stayed quiet about you many times out of respect for our old companionship, but you went too far and started crossing your limits."
    },
    {
        "ary": "خصك يبعد عليك داك الجار اللي ديما كيراقب دارنا ويشوف شكون دخل وشكون خرج بحال الا هو البوليس.",
        "en": "You need that neighbor to distance himself from you who always watches our house and sees who entered and who left like he's the police."
    },
    {
        "ary": "المكتوب هو اللي جابني لهاد المدينة نهار زدت، واليوم أنا هنا وراضي بكل حاجة كتبها عليا الله.",
        "en": "Destiny is what brought me to this city the day I was born, and today I'm here and content with everything God wrote for me."
    },
    {
        "ary": "الوفا ديال المانضا كيكون ديما فالعاشر فالشهر، وهاد النهار كيكون الزحام كبير فالبنوك كاملين.",
        "en": "The payout of the monthly salary is usually on the tenth of the month, and on this day there is huge crowding in all banks."
    },
    {
        "ary": "الرواية اللي عاود ليا باه على زمان زمان ماشي هي نفس الهضرة اللي سمعتها من عند الجد فالعيد الكبير.",
        "en": "The story his dad told me about the old days isn't the same talk I heard from the grandfather during Eid al-Adha."
    },
    {
        "ary": "عمرك تيق شي واحد كيحلف بالله كذب غير باش يبيع ليك سلعة خاسرة ما كتسوى حتى ريال.",
        "en": "Never trust someone who swears by God falsely just to sell you a spoiled commodity that isn't worth a single cent."
    },
    {
        "ary": "مقتانع باللي الا خدمتي بجد ونية صافية، ربي ما غاديش يخيبك وغادي يرزقك من حيث لا تحتسب.",
        "en": "I'm convinced that if you work hard and with pure intention, God won't disappoint you and will provide for you from where you least expect."
    },
    {
        "ary": "عطاني ضمانة شفوية بلي الدار ما فيهاش شي عيب فالمواسير، الساعة لقينا الرطوبة ضاربة الحيوط كاملين.",
        "en": "He gave me a verbal guarantee that the house had no flaw in the pipes, but we found humidity hitting all the walls."
    },
    {
        "ary": "داكشي اللي درتي معايا ماشي أخطاء عابرة، داكشي كان متعمد باش تهرس لينا المشروع فآخر لحظة.",
        "en": "What you did to me wasn't passing mistakes, that was intentional to crash our project at the last moment."
    },
    {
        "ary": "الهضرة الزوينة ما كيمحيش العيب اللي دارت إيدك فحق الناس المساكين اللي وثقوا فيك.",
        "en": "Nice talk doesn't erase the shame your hand committed against poor people who trusted you."
    },
    {
        "ary": "وجعاتني بزاف فخاطري فاش سمعت صحابي كيغيبو فيا فالعرس بلا ما ندافع على راسي.",
        "en": "It hurt my feelings deeply when I heard my friends backbiting me at the wedding without me defending myself."
    },
    {
        "ary": "كيخلطو السم بالعسل باش يوقع بنادم فالفخ ويبغي يشري دوك المنتوجات المزورة اللي كتدمر الصحة.",
        "en": "They mix poison with honey so people fall into the trap and want to buy those fake products that destroy health."
    },
    {
        "ary": "بعضياتكم كتعرفو شكون سرق الصاك، وساكتين بحلايلا ما وقع والو فالمكان العام.",
        "en": "You all know who stole the bag, and you're staying quiet as if nothing happened in the public place."
    },
    {
        "ary": "قاصد الخير ديما كيربح واخا الوقت تعكاس ليه شوية، حيت النية الصافية هي أساس النجاح فالدنيا.",
        "en": "The one intending good always wins even if times turned against them a bit, because pure intention is the basis of success in life."
    },
    {
        "ary": "بقى نقي فقلبك وفي عملك، وما تسوقش لهدوك اللي كيبغي يطيحو ليك المورال بلا سبة صحيحة.",
        "en": "Stay clean-handed in your heart and your work, and don't pay attention to those who want to bring down your morale without valid reason."
    },
    {
        "ary": "الضحية ديال النصب الإلكتروني اليوم كثروا بزاف، والناس خصهم يحترسوا من دوك الميساجات الوهمية.",
        "en": "The victims of electronic scams today have increased a lot, and people must guard against those fake messages."
    },
    {
        "ary": "المراية تهرسات ليا فاش كنت كنجمع الدار، ووالدتي قالت لي باللي هاديك فأل سيء ولكن أنا ما كنئمنش بهادشي.",
        "en": "The mirror broke on me while I was cleaning the house, and my mother told me that's a bad omen but I don't believe in these things."
    },
    {
        "ary": "بالوجهين هو داك الشخص اللي كيبتسم في وجهك فالمكتب وفالمساء كيكتب فيك تقرير أسود عند الإدارة المركزية.",
        "en": "The two-faced person is that individual who smiles in your face at the office and in the evening writes a black report about you to central management."
    },
    {
        "ary": "بسكاتو العجيب قدر يخلي كلشي مخنزر وما عارف ما يقول، بحلايلا كان هو السيد الموقف بامتياز.",
        "en": "With his eerie silence he managed to keep everyone frowning and speechless, as if he were master of the situation par excellence."
    },
    {
        "ary": "مربع يديه وكيتسنا شكون يجي يطيب ليه المكلة ويوجد ليه الطبلة بحلايلا راه كاين ففندق خمس نجوم.",
        "en": "Sitting idle and waiting for someone to come cook his food and set the table for him as if he were in a five-star hotel."
    },
    {
        "ary": "العصا فالرويضة ديما كيجيبوها دوك الناس اللي ما بغاوش يشوفو الشاب العصامي كيوصل لهدف ديالو.",
        "en": "The wrench in the wheels is always brought by those people who didn't want to see the self-made young man reach his goal."
    },
    {
        "ary": "فاش شاف باللي الحكاية حمضت وزادت عن حدها، قلب القفة وخرج من الباب الوصاني بلا ما يودع حتى واحد.",
        "en": "When he saw that the story turned sour and exceeded its limit, he turned his back and left through the back door without saying goodbye to anyone."
    },
    {
        "ary": "طاح الفاس فالراس وراحت الفلوس كاملين فالمشروع الفاشل، ودابا ما بقى لينا غير نصبرو ونديرو نية جديدة.",
        "en": "The damage was done and all money went into the failed project, and now nothing is left for us except to be patient and make a new intention."
    },
    {
        "ary": "ضحك معايا وعنقني بحلايلا ما كاين بيناتنا والو، والساعه كان هو سباب المشكل الكبير اللي طاح عليا.",
        "en": "He laughed with me and hugged me as if there was nothing between us, while he was the cause of the big trouble that befell me."
    },
    {
        "ary": "فرحان ليك بزاف بالنجاح ديال بنتك فالباك، وكنتمنى ليه مسيرة جامعية موفقة ومليئة بالتفوق.",
        "en": "I'm very happy for you with your daughter's success in the Baccalaureate, and I wish her a successful university journey full of excellence."
    },
    {
        "ary": "سكت عليك شحال من مرة حيت كنت كنقول عيب وعار نكشف الستار على الأسرار ديال العائلة.",
        "en": "I stayed quiet about you many times because I kept saying it's a shame and disgrace to lift the veil on family secrets."
    },
    {
        "ary": "خصو يبعد عليك ديك الشلة الفاسدة اللي ما كتعلمك غير الكدوب وقلة الحياء والسهرات الخاوية.",
        "en": "He needs to distance himself from that corrupt gang that teaches you nothing but lies, shamelessness, and empty late nights."
    },
    {
        "ary": "المكتوب هو اللي جابني لهاد الخدمة بالصدفة، ودابا وليت مرتاح فيها وكنعتبرها داري الثانية.",
        "en": "Destiny is what brought me to this job by coincidence, and now I've become comfortable in it and consider it my second home."
    },
    {
        "ary": "الوفا ديال عقد الإيجار قرب يوصل للنهاية، وخصنا نتفقو مع مول الدار واش غادي نزيدو ولا نخرجوا فحالنا.",
        "en": "The lease contract expiry is about to reach the end, and we need to agree with the landlord whether we'll renew or move out."
    },
    {
        "ary": "الرواية اللي عاود ليهم البوليس ماشي هي النيت اللي وقعت فزنقة الستيني، حيت كاينين شهود عيان اخرين كيكذبوها.",
        "en": "The version the police told them isn't actually what happened on Sixty Street, because there are other eyewitnesses denying it."
    },
    {
        "ary": "عمرك تيق فشي واحد كيبيع خوه باش يرضي شي واحد اخر كبر منه فالجاه والفلوس.",
        "en": "Never trust someone who sells out his brother to please someone else higher than him in status and money."
    },
    {
        "ary": "مقتانع باللي الحقيقة ديما كاتبين واخا يطال الزمان وتتعمد الجهات المفسدة تطمس المعالم ديالها.",
        "en": "I'm convinced that the truth always shows up even if time drags on and corrupt parties deliberately cover up its landmarks."
    },
    {
        "ary": "عطاني ضمانة باللي البيجامة مزيانة وما كترخاش فالتصبين، الساعة غير صبنتها المرة الاولى ولات بحال شي شبكة.",
        "en": "He gave me a guarantee that the pajamas were good and wouldn't stretch in washing, but the moment I washed them the first time they became like a net."
    },
    {
        "ary": "داكشي اللي درتي ماشي أخطاء عابرة، هادوك كوارث فادحة دارت خسائر كبيرة للشركة وللناس خدامين معاها.",
        "en": "What you did wasn't passing mistakes, those are massive disasters that caused big losses to the company and the people working with it."
    },
    {
        "ary": "الهضرة الخاوية ما كيمحيش العيب اللي لصق فينا من ورا ديك السهرة الملعونة فالمقاطعة.",
        "en": "Empty talk doesn't erase the shame that stuck to us after that cursed night out in the district."
    },
    {
        "ary": "وجعاتني بزاف فخاطري نهار قلت ليا باللي انا ماشي صاحبك بصح وكندير معاك غير بالوجهين.",
        "en": "It hurt my feelings deeply the day you told me I'm not really your friend and I'm just acting two-faced with you."
    },
    {
        "ary": "كيخلطو الصح باطل باش يدخلو الشك لقلوب الناس ويخليوهم متصادمين بيناتهم ديما.",
        "en": "They mix right with wrong to plant doubt in people's hearts and keep them clashing among themselves always."
    },
    {
        "ary": "بعضياتكم عارفين شكون اللي سرق الفلوس من الصندوق، وعلاش حتى واحد فيكم ما بغى ينطق بالحق?",
        "en": "You all know who stole the money from the cash box, and why none of you wants to speak the truth?"
    },
    {
        "ary": "قاصد الخير ما كضيعش ليه النية، واخا يعطلو ليه طريقو شوية ديال الحاسدين والنمامين فالمحيط.",
        "en": "The one intending good doesn't have his intention wasted, even if a few envious and gossipers in the environment delay his path a bit."
    },
    {
        "ary": "بقى نقي فسريرتك وفي كلامك مع الناس، وما تدورش مع دوك الحداكة اللي كيعلمو غير النميمة.",
        "en": "Stay pure in your inner self and your talk with people, and don't hang out with those gossips who teach nothing but slander."
    }
]

output_path = "/tmp/distill_out/gen_vocab_falsefriends.jsonl"
with open(output_path, "w", encoding="utf-8") as f:
    for item in pairs:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Total generated pairs: {len(pairs)}")
