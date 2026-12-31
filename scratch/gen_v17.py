import json

pairs = [
    {
        "ary": "المالك ديال الشقة فحي حسان طلع الكراء بلا سابق إنذار وقال لينا خاصنا نزيدو ألف درهم ولا نخرجوا فالشهر الجاي، الشي اللي حطنا فموقف صعيب بزاف مع ولادنا قرايتهم قريبة تبدا.",
        "en": "The landlord of Hassan district increased rent without notice, forcing us to pay an extra thousand dirhams or evacuate immediately, which placed our family in an extremely stressful crisis right before school terms began."
    },
    {
        "ary": "مشيت الصباح بكري لسبيطار ابن سينا باش ناخد ديماراج ديال الكارني الطبي ولقيت الصف طويل كيدوخ، وزيد عليه ديك الطباخين اللي كيتعطلوا فالبيروات بلا حيا بلا حشمة وكيخليو المرضى يتسناو بالساعات الطويلة فالعذاب.",
        "en": "Arriving early morning at Ibn Sina hospital for my medical booklet, I encountered a dizzying queue compounded by lazy administrative clerks who dawdle in their offices without shame, leaving sick patients waiting endlessly."
    },
    {
        "ary": "القطار ديال الإتجاه نحو مراكش تعرض لعطل تقني مفاجئ فوسط الخلا بين سطات ومراكش، الشي اللي خلا الركاب كاملين محبوسين وسط السخونية المفرطة بلا ما نلقاو حتى شي حد يجاوبنا ولا يوضح لينا شنو وقع بالضبط.",
        "en": "The train heading towards Marrakech suffered a sudden technical breakdown in the middle of nowhere between Settat and Marrakech, trapping all passengers in extreme heat without anyone answering our urgent inquiries about the delay."
    },
    {
        "ary": "نهار الامتحان الفصلي فكلية الحقوق، تفاجأت بلي الإدارة حطتني فقاوشة بعيدة بزاف وما علنوش على التغيير فالبواب الرئيسية، وهادشي ضيع عليا نص ساعة ثمينة من الوقت اللي كنت محتاجه باش نجاوب على الأسئلة الكبرى.",
        "en": "During midterm examinations at the faculty of law, administration placed me in a distant hall without prior notice at main gates, wasting precious minutes needed to answer major essay questions thoroughly."
    },
    {
        "ary": "السلطات المحلية فمرسى الدار البيضاء رفضات تقبل الملف ديال الرخصة التجارية ديالي بحجة أن واحد الوثيقة صادرانها الجماعة القديمة ما فيهاش الطابع الجديد، مع العلم أنني خسرت عليها شعلة ديال الفلوس ووقت طويل فالسيرورات.",
        "en": "Local authorities at Casablanca port rejected my commercial license application because an older municipal document lacked the updated stamp, despite spending considerable money and time navigating their bureaucratic mazes repeatedly."
    },
    {
        "ary": "مول الدار اللي كنت كاري عنده عامين كمل الماصو ودار تحريفات فالسقف بلا خبرنا، ومنين طاح عليا واحد الطرف ديال الصباغة والقبص وخسر لي الماعز ديال الكوزينة، بدا كيتهرب من المسؤولية وكيقول بلي العيب مني أنا.",
        "en": "My landlord of two years brought in construction workers altering ceilings without notification, and when falling plaster ruined kitchen utensils, he completely evaded responsibility while blaming the accident entirely on my negligence."
    },
    {
        "ary": "قسم الإستعجالات فالسبيطار العسكري كان عامر بالحالات الحرجة لدرجة أن الطبيب المداوم ما لقاش حتى فين يتحرك، وبقيت جالس كنتألم فالكرسي الهزاز كتر من خمسة الساعات بلا ما يلتفت ليا شي واحد من الحراس ولا الإبريين.",
        "en": "The emergency ward at the military hospital was packed with critical cases, leaving me suffering on a rickety chair for over five hours without a single medical staff member paying attention to my pain."
    },
    {
        "ary": "الطاكسي الكبير اللي واخدين معاه كونترات باش يدي الولاد للمدرسة فدرب السلطان تعطل لينا فالطريق بسبب بومبيز، وضطريت نضيع اجتماع مهم فالمخدمة ديالي حيت ما كاينش طرانسپور بديل يعوضه فالزحمة ديال الصباح.",
        "en": "Our contracted grand taxi for school runs broke down due to a flat tire, forcing me to miss a critical professional meeting because alternative transportation was unavailable during dense morning traffic congestion."
    },
    {
        "ary": "الاستاذ المسؤول على الموديل ديال القانون الدولي فجامعة محمد الخامس قرر يبدل التوقيت ديال الامتحان الشفوي فآخر لحظة، وهاد الشي خربق برنامج السفر ديال الطلبة اللي جايين من مدن بعيدة بحال وجدة وطنجة.",
        "en": "The international law professor at Mohammed V University altered oral exam schedules at the last minute, disrupting travel plans for students commuting from distant cities like Oujda and Tangier."
    },
    {
        "ary": "دفعنا البابيولوجي ديال جواز السفر فالمقاطعة العمالة على أساس يخرج فظرف سيمانة، ولكن تفاجأنا بلي الملف تبلوك فبورو مجهول بلا حتى شي سبب معقول، وهاد الشي هدد رحلة العلاج ديالي الخارج اللي كنت موجد ليها شهور.",
        "en": "Submitting passport paperwork at the provincial district office under the promise of weekly issuance, our file mysteriously stalled in an unknown department, threatening medical treatment abroad prepared over several months."
    },
    {
        "ary": "الوكالة المستقلة لتوزيع الماء والكهرباء قطعت علينا الضو بلا سابق إنذار بسب فاتورة قديمة مخلصة فالتطبيقة، وملي مشيت للمقر الرئيسي بقيت واقف فصف طميع حتى طاحت الشامبيا وعاد قالوا لي بلي كاين غلط فالسيرفر.",
        "en": "The utility agency disconnected our electricity without warning over a previously paid bill, keeping me standing in endless queues at headquarters until evening before admitting to a server synchronization glitch."
    },
    {
        "ary": "الصيدلية الوحيدة اللي كانت حال بالليل فالحي الشعبي سالات ليها الدوا ديال الضغط الدموي اللي كتحتاجو الوالدة ضروري، واضطريت ندور على الصداديط كاملين فمدينة سلا فمنتصف الليل وانا مدوخ بالتعب والبرد.",
        "en": "The sole night pharmacy in our neighborhood ran out of my mother's vital blood pressure medication, forcing me to scour pharmacies across Salé at midnight while freezing and exhausted from fatigue."
    },
    {
        "ary": "الكار ديال الناظور تهرس ليه الموطور فوسط الغابة ديال أزرو والشتا كتهطل بغزارة، والركاب بقاو صابرين جوج ساعات فالبرد القارس بلا ما يصيفطو لينا كار إغاثة يعوض داك الخردة اللي ديما كيتخسر فكل سفرة.",
        "en": "The Nador bus suffered an engine failure inside Azrou forest during heavy rain, leaving freezing passengers stranded for two hours without receiving a replacement vehicle for that chronically unreliable transport."
    },
    {
        "ary": "المدير ديال المؤسسة التعليمية الخاصة رفض يسلمنا شهادة المغادرة ديال البنت حيت كاين باقي صولد ديال شهر شتنبر ماخلصناهش، رغم أننا تفقنا معاه مكتوب نخلصوه مع المنحة ديال الدولة اللي تعطلات بسبب الإداريين.",
        "en": "The private school principal refused our daughter's transfer certificate over an unpaid September balance, ignoring our written agreement to clear it once delayed state bureaucratic grants were finally disbursed."
    },
    {
        "ary": "المحكمة الاجتماعية رفضات تتكلف بالملف ديال النفقة ديالي بحجة أنني ما جبتش شهادة الإقامة مصدقة من الكوميسارية، وهادشي زادني تمارة فوق تمارة فبلاد قانونها كيعذب الضعيف وكيخلي المذنب هاني طالي فزنقة.",
        "en": "The social court rejected my alimony petition because my residence certificate lacked police certification, adding unbearable hardship within a legal system punishing vulnerable citizens while shielding wrongdoers."
    },
    {
        "ary": "مول الدار زاد علينا فالسومة الكرائية بسبة المترو خفيف اللي غادي يدوز حدا الدرب، ومنين تناقشنا معاه قال لينا اللي ما عجبو الحال يمشي يقلب على شي قنت آخر، واخا عارفين باللي الكراء فكازا ولا كيدخل لجهنم.",
        "en": "Our landlord raised rent citing the upcoming light metro nearby, dismissing our complaints arrogantly and telling us to relocate elsewhere despite knowing Casablanca housing costs have escalated into absolute nightmares."
    },
    {
        "ary": "سبيطار الطرطوشي كان عامر بزاف بالناس اللي جايين من العروبية، والفرملي طلب مني ندفع رشوة صغيرة باش يدخل الوالد عند الطبيب قبل ما يغمى عليه من كثرة الوجع فالكلاوي، الشي اللي خلاني نشعل فيه العافية بالغضب.",
        "en": "The regional hospital was packed with rural visitors, and a nurse demanded bribes before allowing my father access to doctors, triggering my intense fury at such blatant exploitation during emergencies."
    },
    {
        "ary": "الطاكسي الصغير رفض يوصلني لسيدي مومن حيت قال بلي السير فدك الوقت كيعرف زحمة قاتلة ومغاديش يرجع بكري للسانتر، وبقيت واقف كنتسنى بلا فايدة حتى ضاع عليا الموعد المهم مع البانكة ديالي.",
        "en": "A petit taxi refused my ride to Sidi Moumen citing killer traffic congestion, leaving me stranded on sidewalks until I missed a crucial financial appointment at my downtown banking institution."
    },
    {
        "ary": "الإدارة ديال الكلية أعلنت على اللوائح ديال الاستدراكية معطلة بزاف، وهادشي خلا الطلبة اللي عندهم مواد معقدة بحال الاقتصاد الجزئي ما يلقاوش الوقت الكافي باش يراجعو مزيان ويوجدو راسهم للدوزيام سيسيون.",
        "en": "Faculty administration published remedial exam schedules extremely late, depriving students dealing with complex subjects like microeconomics of sufficient preparation time for upcoming second-session academic evaluations."
    },
    {
        "ary": "الكوميسارية ديال الأمن كانت مقفولة فواحد النهار ميت واخا كان خاصني ضروري نحط دوسي ديال بطاقة الوطنية فآجل قانوني محدد، والشرطي اللي كان واقف فالباب قال لي سير حتى لغدا ورجع بلا ما تضيع وقتك هنا.",
        "en": "The local police station remained closed unexpectedly despite my urgent national ID submission deadlines, with guards dismissing my concerns casually and telling me to return the following day without wasting time."
    },
    {
        "ary": "الشركة ديال العقار اللي شريت منها الشقة على الورق تعطلات في التسليم كتر من عامين، وكل مرة كنعيط للكوميرسيال كيبقاو يكذبوا عليا بوعود كاذبة حتى لقيت راسي مهدد بالتطريد من دار الكراء القديمة.",
        "en": "My off-plan apartment developer delayed delivery exceeding two years, offering empty promises during every inquiry call while threatening my housing security against looming eviction notices from previous rentals."
    },
    {
        "ary": "طبيب الأسنان فحي المعاريف اقتلع لي الدرسة الخاطئة بالخطأ نهار السبت العشية، ومنين رجعت عنده كنشتكي من الألم الحاد والنزيف المستمر، رفض يستقبلني وحولني على كلينيك خاصة غالية بزاف بلا ما يتحمل مسؤوليته.",
        "en": "A Maarif dentist mistakenly extracted the wrong tooth on Saturday afternoon, refusing subsequent emergency care for continuous bleeding and referring me to an expensive private clinic without assuming professional accountability."
    },
    {
        "ary": "الطريق السيار بين فاس ومكناس عرفات حادثة سير خطيرة حبست السير ساعات طويلة، ولقيت راسي محتجز وسط الطوموبيل فالحرارة المفرطة بلا ما نلقى حتى بلاصة نشري منها قرعة ماء باش نسكي ولدي الصغير.",
        "en": "The Fes-Meknes highway suffered a severe traffic accident blocking vehicles for hours, trapping me inside scorching cars without access to drinking water for my crying young child."
    },
    {
        "ary": "الاستاذ ديال المادة العلمية فالثانوية طلب من التلاميذ يشريو كتاب باهظ الثمن مؤلف خصيصا ليه بوحده، واللي ما شراهش كيتعرض للحقرة والتهميش داخل القسم قدام كاع الزملاء ديالو بلا مراعاة لظروف العائلات.",
        "en": "A high school science teacher forced students to purchase his self-authored expensive textbook, marginalizing anyone unable to buy it publicly inside classrooms without considering difficult family financial backgrounds."
    },
    {
        "ary": "المكتب ديال الضريبة طلب مني نخلص واحد الغرامة خيالية على واحد المحل تجاري سديته هادي ثلاث سنين، وملي جبت ليه الورق اللي كيإثبت الإغلاق، قال لي بلي كاين نقصان فالتصميم والملف خاصو يرجع من الأول.",
        "en": "Tax authorities demanded an exorbitant fine for a shop closed three years ago, claiming documentation flaws upon submission of closure papers and forcing restarts through bureaucratic approval cycles."
    },
    {
        "ary": "صاحب العمارة قطع على السكان الكوريطو ديال الضو بسباب الخلاف على مصاريف النظافة، وبقينا طالعين هابطين فالظلام الدامس خايفين لا نطيحو فالدروج المكسورين لي مول الدار رافض يصلحهم من نهار دخلنا.",
        "en": "Our building owner cut hallway illumination over cleaning fee disputes, forcing residents to navigate pitch-black stairwells while fearing accidents on broken steps he consistently refused to repair."
    },
    {
        "ary": "المستشفى الإقليمي فخريبكة ما فيهش حتى أجهزة ديال الرادار للاستعجالات الطبية، والناس مساكن كيموتو بالبطيء غير حيت ما كاينش طرانسپور صحي يدي المرضى للسبيطات الكبار فكازا فالوقت المناسب.",
        "en": "The regional Khouribga hospital lacks essential emergency equipment, causing vulnerable patients to deteriorate slowly due to absent medical transport transferring critical cases to metropolitan hospitals timely."
    },
    {
        "ary": "القطار الرابط بين طنجة ومراكش توقف مفاجئ فمحطة القنيطرة بسبب احتجاجات عمال السكة الحديدية، وهادشي هلك المسافرين اللي عندهم التزامات مهنية ضرورية ومهمة فوقت مبكر صباح اليوم الموالي.",
        "en": "A train connecting Tangier and Marrakech halted unexpectedly at Kenitra station due to railway worker strikes, devastating passengers with critical early morning professional commitments the next day."
    },
    {
        "ary": "الإدارة ديال الكلية التطبيقية فرضات على الطلبة يشريو أجهزة حاسوب بمعايير معينة غالية بزاف، واللي ما قدرش كيحرموه من حصص الأعمال التطبيقية وكيعتبروه غائب رغم أنه حاضر جسديا فالقاعة.",
        "en": "Applied faculty administration mandated expensive laptops meeting strict specifications, barring financially struggling students from practical lab sessions and marking them absent despite physical attendance."
    },
    {
        "ary": "المجلس البلدي رفض يسلمنا رخصة السكن للدار اللي بنيناها بعد عناء طويل، بحجة أن المهندس المعماري ما حطش التصميم النهائي فالأرشيف الإلكتروني، وهاد الشي دخلنا فدوامة من الرشوة والمحسوبية.",
        "en": "The municipal council withheld occupancy permits for our newly built house under pretext of missing digital architect archives, plunging us into exhausting cycles of bribery and favoritism."
    },
    {
        "ary": "السمسار ديال الحومة طمع فينا وطلب عمولة خيالية كتتجاوز شهرين ديال الكراء، ومنين رفضنا ندفع ليه داك المبلغ المبالغ فيه، بدا كيحرض مول الدار باش يضغط علينا ويطردنا فاقرب وقت ممكن.",
        "en": "A local real estate broker demanded exorbitant commissions exceeding two months' rent, inciting our landlord to pressure and evict us quickly after refusing his outrageous monetary demands."
    },
    {
        "ary": "قسم التوليد فالسبيطار العمومي كان فوضوي لدرجة أن الحاملات كيتولدو فالممرات بلا عناية طبية كافية، والفراملة كيعاملونا بجفاء والقساوة لا تمس الإنسانية بصلة وكأننا ماشي بشر.",
        "en": "Public maternity wards suffered chaotic conditions where expectant mothers delivered in corridors without adequate care, treated by callous nurses devoid of basic human compassion."
    },
    {
        "ary": "المركب السكني الجديد عرف انقطاع دائم للماء الصالح للشرب طيلة عطلة نهاية الأسبوع، والشركة المكلفة بالتسيير كتهرب من الاتصالات ديال السكان وكتخلينا بلا شاور ولا غسيل فوسط الحرارة.",
        "en": "Our residential complex experienced continuous drinking water outages throughout the weekend, while management companies ignored resident calls and left families stranded without basic sanitary facilities."
    },
    {
        "ary": "الأساتذة الباحثين فجامعة ابن طفيل دخلو فإضراب شامل تسبب فتبجيل مواعيد الامتحانات، وهاد الشي دار توتر كبير وسط العائلات اللي كيصرفو من جيوبهم باش يكفيو مصاريف ولادهم الكرايّة فمدينة القنيطرة.",
        "en": "Ibn Tofail University research professors launched comprehensive strikes delaying examinations, creating massive financial anxiety among families struggling to fund student accommodation expenses in Kenitra."
    },
    {
        "ary": "الكوميسارية المركزية عرفات ازدحام مهول نهار الاثنين بسبة الناس اللي باغيين يجددوا بطائق التعريف، والمنظمين كيتعاملوا مع المواطنين بطريقة مهينة بلا أدنى احترام لحقوق الإنسان البسيطة.",
        "en": "Central police stations faced overwhelming Monday crowds seeking identity card renewals, with organizers treating citizens disrespectfully and violating basic principles of human dignity."
    },
    {
        "ary": "صاحب السطح اللي ساكنين تحته زاد فالتوصيل ديال الماء والضو بوحدو وقرر يقطع علينا الشرجم الرئيسي، ومنين مشينا نشتكيو عند المقدم قال لينا هذه مشاكل شخصية سيروا حلوها بيناتكم فالمحكمة.",
        "en": "Our rooftop landlord manipulated utility connections independently and blocked our primary window, while local neighborhood authorities dismissed our grievances as personal matters requiring lengthy court battles."
    },
    {
        "ary": "الطبيب الرئيسي فالمستوصف المحلي كان غائب بلا خبر لثلاث أيام متتالية، والمرضى كيتجمعو من الصباح بكري وكيضربو تمارة طويلة على والو حيت حتى شي حد ما كيتجرأ يعوضه ولا يعطينا الدوا.",
        "en": "The head physician at our local clinic remained absent unannounced for three consecutive days, leaving early-morning crowds waiting in vain without replacement medical personnel dispensing necessary treatments."
    },
    {
        "ary": "الكار ديال الرشيدية تعطل بيه الباتري فمنتصف الليلة فالجبال الباردة ديال الأطلس المتوسط، والركاب بقاو مرعوبين فالفراغ بوحدهم بلا تليفون ولا مساعدة من الشركة اللي باعت لينا تيكيات غالية فخردة.",
        "en": "A Rachidia bus suffered dead batteries during midnight journeys across freezing Middle Atlas mountains, stranding terrified passengers without communication devices or company rescue assistance."
    },
    {
        "ary": "إدارة المدرسة الابتدائية فرضات على الآباء أداء واجبات تأمين إضافية غير مبررة، واللي ما خلصش فالتاريخ المحدد كيحرموا الولد من الدخول للقسم ويخليوه واقف فالباب قدام صحابه بكل قساوة.",
        "en": "Elementary school administration imposed unjustified extra insurance fees, harshly barring children from classrooms and leaving them waiting at doors before peers whenever deadlines passed."
    },
    {
        "ary": "المحكمة التجارية حكمت عليا بغرامة مالية قاسية بسباب شيك بدون روصيد صدر بالخطأ من البنكة، ورغم أنني صححت الغلط مع السيستيم، البلاعة باقية محجوزة والكونت ديالي مبلوكي بلا رحمة.",
        "en": "Commercial courts penalized me with harsh fines over bank-error bounced checks, keeping my financial accounts frozen and seized mercilessly despite system-verified corrections."
    },
    {
        "ary": "المسؤول على الشؤون الإدارية فالمقاطعة طلب مني رشوة واضحة باش يوقع لي على شهادة الحياة، ومنين هددتو بتقديم شكاية لوزارة الداخلية، تغير اللون ديال وجهه وبدا كيطلب السماحة ويقول بلي غير مزح.",
        "en": "A district administrative official demanded explicit bribes before signing my life certificate, changing his demeanor immediately upon threatening interior ministry complaints and claiming it was joking."
    },
    {
        "ary": "الشركة ديال اتصالات المغرب قطعت عليا الانترنيت فمنتصف شهر العمل بسباب خطأ فالفوترة، وملي عيطت لخدمة الزبناء بقا الروبوت كيجاوبني بنفس الجملة الباردة بلا ما نلقى شي مستشار بشري يحل لي المشكل.",
        "en": "Telecom operators disconnected my internet mid-month due to billing errors, leaving me trapped interacting with automated customer service bots without reaching human advisors for resolution."
    },
    {
        "ary": "الكلاب الشاردة فحي الرياض كتشكل خطر كبير على الدراري الصغار اللي غاديين للمدرسة فالعتمة ديال الصباح، والسلطات المحلية مدياهاش فالهضرة ديال السكان وكتخلينا عايشين فخوف دائم على ولادنا.",
        "en": "Stray dogs roaming Hay Riad neighborhoods endanger children walking to school during dark mornings, while local authorities ignore citizen warnings and perpetuate constant parental anxieties."
    },
    {
        "ary": "المصحة الخاصة رفضت تستقبل الوالد فالاستعجالات حيت الكارت ديال الموتيل ما كانتش مأكدة مزيان، وبقاو كنتوسلو فيهم شي ساعة ونص حتى طاح السكار ديالو عاد ديك الساعه دخلوا يركبوا ليه السيروم.",
        "en": "A private clinic refused emergency father admission over unverified insurance cards, forcing agonizing ninety-minute pleas until blood sugar crashed before initiating intravenous treatments."
    },
    {
        "ary": "الرحلة الجوية ديال طيران العز من بروكسل لكازا تعرضات لتأخير طويل استغرق سبع ساعات فالمطار، بلا ما يعطيو للركاب حتى كاس قهوة ولا يعتذروا لينا على هاد الاستهتار بكرامتنا والوقت ديالنا.",
        "en": "Our flight from Brussels to Casablanca suffered a seven-hour airport delay without airline staff providing refreshments or apologies for blatant disregard of passenger dignity."
    },
    {
        "ary": "الكراي القديم ديال المحل التجاري رفض يخرج رغم أن العقد سالا هادي ستة أشهر، والمحكمة باقية مجبدة الملف فرفوف الإهمال بلا ما تصدر حكم نهائي يخليني نسترجع ملكي الخاص ونخدم على راحتي.",
        "en": "An expired commercial leaseholder refused eviction despite six-month contract terminations, while judicial courts delayed issuing final verdicts allowing property owners rightful possession."
    },
    {
        "ary": "الطبيب النفسي الوحيد فالسبيطات العموميين ديال المدينة عنده موعد كيوصل حتى لست شهور، وهاد الشي كيجبر الناس المحتاجين للعلاج يمشيو للمصحات الخاصة ويموتو بالفقسة بسباب الأثمنة الخيالية.",
        "en": "Public psychiatric clinics feature extended appointment waitlists reaching up to six months, compelling distressed patients toward expensive private facilities where exorbitant fees trigger insurmountable financial burdens."
    },
    {
        "ary": "السلطات هدمات البناء العشوائي فدرب الكراجات ولكن خلات الرمال والأتربة وسط الزنقة، الشي اللي سد الطريق على الطاكسيات وخلانا عزلين وسط الوحل والغبار بلا ما يجي شي حد ينقي.",
        "en": "Authorities demolished unauthorized shanties in Derb El Karajat but left massive rubble blocking streets, trapping residents in muddy dust without cleanup crews arriving."
    },
    {
        "ary": "الاستاذ ديال الموديل الصعب فالسيمستر الأخير امتنع عن نشر النقط بدعوى أن الإدارة ماخلصاتش ليه التعويضات ديال التصحيح، وهاد الشي خلا الطلبة مخربقين وما عارفينش راسهم واش ناجحين ولا دايزين للاستدراكية.",
        "en": "A demanding university professor withheld semester grades over unpaid grading compensation, leaving students confused about passing statuses or mandatory remedial examination requirements."
    },
    {
        "ary": "الشركة ديال النظافة فالحي الجامعي السويسي قطعت الحاويات شهور طويلة، وهادشي جاب الجرذان والحشرات اللي دخلات حتى لغرف الطلبة وخلات الحياة الدراسية جحيم حقيقي كييهدد صحة الجميع.",
        "en": "University campus sanitation contractors removed waste containers for months, attracting rodents and insects into dorm rooms and transforming academic environments into severe health hazards."
    }
]

assert len(pairs) == 50, f"Expected 50 pairs, got {len(pairs)}"

openings = {}
for i, p in enumerate(pairs):
    en_words = p["en"].split()
    word_count = len(en_words)
    assert 22 <= word_count <= 45, f"Pair {i+1} word count {word_count} out of range [22, 45]: {p['en']}"
    
    first_3 = " ".join(en_words[:3]).lower()
    openings[first_3] = openings.get(first_3, 0) + 1
    assert openings[first_3] <= 2, f"Opening '{first_3}' appears {openings[first_3]} times (max 2 allowed)"

output_path = "/tmp/distill_v17/v17_master_c.jsonl"
with open(output_path, "w", encoding="utf-8") as f:
    for p in pairs:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

print(f"Successfully generated {len(pairs)} pairs at {output_path}")
