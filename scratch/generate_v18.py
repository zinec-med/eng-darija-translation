import json

data = [
    {
        "ary": "منين بغا مول الدار يزيد عليا فكرا بلا سابق إنذار ورفضت، هددني بالإفراغ وقال لي بلي الكونطرا سالات، ولكن القانون كيحمي المكتري فحال هاد الحالة حيت عندي الحق في إنذار قانوني مدته ثلاثة أشهر.",
        "en": "When the landlord suddenly tried to increase the rent without any prior warning and I refused, he threatened me with eviction and claimed the contract had expired, but the law actually protects the tenant in this situation since I am entitled to a legal three-month notice."
    },
    {
        "ary": "صعوبات كثيرة واجهتها باش نلقى برطمة نقية فمدينة كازا بثمن معقول، حيت أغلبية السمسارة كيطلبوا تسبيق كبير بزاف مع ضمانة مبالغ فيها، بلا ما ننساو مصاريف الكونترا اللي كتدخل فيها شروط تعسفية.",
        "en": "I faced numerous difficulties trying to find a clean apartment in Casablanca at a reasonable price, because most brokers demand a huge security deposit along with an exaggerated guarantee, not to mention the contract fees which include arbitrary conditions."
    },
    {
        "ary": "قبل ما نوقع أي التزام مع مول الدار، ضروري ما تفحصت البرطمة مزيان ولقيت بلي السخان مخسر والقادوس عامر بالفوترة، الشي اللي خلاني نشترط عليه يصلح هاد المشاكل كاملو على حسابو قبل ما نسلمو الكوسيون.",
        "en": "Before signing any commitment with the landlord, I thoroughly inspected the apartment and found that the water heater was broken and the drainpipe had leaks, which made me stipulate that he must fix all these issues at his own expense before I hand over the security deposit."
    },
    {
        "ary": "ملي جات الفوترة ديال الما والضو طالعة بزاف هاد الشهر، مشيت لآجنفي استفسرت ولقيت بلي العداد فيه شي خلل تقني، وهادشي اللي خلا مول الدار يتحمل المسؤولية كاملة ويطالب الشركة بتصحيح الوضع في أقرب وقت.",
        "en": "When the water and electricity bill came out extremely high this month, I went to the agency to inquire and found that the meter had a technical malfunction, which caused the landlord to take full responsibility and demand that the company correct the situation as soon as possible."
    },
    {
        "ary": "شراء عقار محفظ فالمحافظة العقارية كيحتاج تركيز كبير ووثائق قانونية دقيقة باش ما يطيحش الواحد فشي نصب، خصوصا ملي كيكون الموثق هو الضمانة الوحيدة باش يتم نقل الملكية بشكل سليم وآمن بدون مفاجآت.",
        "en": "Buying registered property at the land registry requires immense concentration and precise legal documents so one doesn't fall into any fraud, especially when the notary is the sole guarantee for transferring ownership properly and safely without surprises."
    },
    {
        "ary": "شحال من مرة حاولت نتفاهم باحترام مع مول الدار باش يبدل دوك البريزات القدام اللي كيشكلو خطر على ولدي الصغير، ولكنه ديما كيتماطل وكيبغي يبين بلي المسؤولية كتوقع ديما على المكتري بوحدو فكلشي.",
        "en": "How many times I tried to calmly reason with the landlord to replace those old electrical outlets that pose a danger to my young son, but he always procrastinates and wants to make it seem like the responsibility always falls solely on the tenant for everything."
    },
    {
        "ary": "الكونترات ديال الكرا الجداد كفرضوا على المكتري شروط صارمة بزاف بخصوص الالتزام بالدفع في الآواخر ديال كل شهر، وإلا راه مول الدار عنده كامل الحق يطبق غرامات التأخير القانونية بدون أي تساهل.",
        "en": "The new rental contracts impose very strict conditions on the tenant regarding the commitment to pay at the end of each month, otherwise the landlord has every right to apply legal delay penalties without any leniency."
    },
    {
        "ary": "منين قررت نخرج من ديك البرطمة القديمة، طلبت من مول الدار يرجع ليا التسبيق كامل حيت خليتها نقية فحال نهار دخلت ليها، ولكن هو بدا كيختلق أعذار واهية باش يقص جزء كبير من الضمانة بلا وجه حق.",
        "en": "When I decided to move out of that old apartment, I asked the landlord to return my entire security deposit since I left it clean just like the day I moved in, but he started inventing flimsy excuses to deduct a large part of the deposit unjustly."
    },
    {
        "ary": "تحفيظ العقارات فالمغرب كياخد أحيانا وقتا طويلا بزاف وكيطلب مساطر إدارية معقدة فالمحافظة، غير هو كيبقى أحسن وسيلة باش يحمي الواحد حقه من أي نزاعات محتملة بين الورثة أو الجيران فالمستقبل القريب.",
        "en": "Registering properties in Morocco sometimes takes a very long time and requires complex administrative procedures at the land registry, yet it remains the best way for someone to protect their rights from any potential disputes among heirs or neighbors in the near future."
    },
    {
        "ary": "تلف لينا القادوس الرئيسي ديال العمارة ووقع واحد الفويت خطير هبط حتى للطبقة السفلية، الشي اللي خلق أزمة بين الجيران على شكون اللي غادي يخلص مصاريف الإصلاح حيت مول الدار غايب وما كيسولش.",
        "en": "The building's main drainpipe broke and a serious leak dripped down to the ground floor, which created a crisis among the neighbors over who should pay for the repair costs since the landlord is absent and never checks in."
    },
    {
        "ary": "كونطرا الإيجار اللي وقعتها مع مول الدار كتصرح بوضوح بلي أي إصلاحات كبرى مرتبطة بالبنية التحتية ديال البرطمة كتكون على عاتق المالك، في حين أن الإصلاحات البسيطة بحال تبديل المصابيح كتكون على المكتري.",
        "en": "The lease contract I signed with the landlord clearly states that any major repairs related to the apartment's infrastructure are the owner's responsibility, whereas minor repairs like changing lightbulbs fall upon the tenant."
    },
    {
        "ary": "كل شهر كيتعطل مول الدار باش يجيب لينا الوصل ديال الما والضو، وهادشي كيدير لينا مشكيل كبير مع الوكالة المستقلة حيت كتراكم علينا الفوترة بلا ما نكونوا عارفين القدر الحقيقي ديال الاستهلاك.",
        "en": "Every month the landlord delays bringing us the water and electricity receipt, and this creates a huge problem for us with the independent agency since the bills accumulate without us knowing the true amount of consumption."
    },
    {
        "ary": "ملي بغيت نشري ذيك الملكية التجارية، استعنت بخبير عقاري باش يتاكد بلي العقار خالي من أي رهن أو مشاكل قانونية فالمحافظة، باش ما ندمش منبعد ففلوسي اللي جمعتهم بعرق جبيني لسنوات طويلة.",
        "en": "When I wanted to buy that commercial property, I hired a real estate expert to verify that the property was free of any mortgages or legal issues at the registry, so I wouldn't regret later losing the money I saved with my sweat over many years."
    },
    {
        "ary": "الكونترات الموثقة عند الإدارات المختصة كتضمن حقوق الطرفين بجوج، وكتمنع أي تلاعب محتمل يقدم عليه شي طرف من الطرفين بخصوص زيادة الكرا بشكل عشوائي أو المطالبة بالإفراغ خارج الإطار القانوني.",
        "en": "Contracts authenticated at the competent authorities guarantee the rights of both parties, and prevent any potential manipulation by either side regarding random rent increases or demands for eviction outside the legal framework."
    },
    {
        "ary": "البرطمة اللي كنت كراوي كانت مزيانة فالمظهر الخارجي، ولكن مع الوقت اكتشفت بلي فيها فويت مستمر فالجدران بسبب رداءة القادوس، ومول الدار رفض نهائيا يتدخل باش يصلح الضرر وخلاني بوحدي كنواجه المصاريف.",
        "en": "The apartment I was renting looked good on the outside, but over time I discovered it had a continuous wall leak due to poor piping, and the landlord flatly refused to intervene to fix the damage and left me alone facing the expenses."
    },
    {
        "ary": "تأخرت فصرف الكرا ديال هاد الشهور الأخيرة بسبب ظروف صحية طارئة مرت عليا، ولكن مول الدار ما تفقش معايا بتعاطف وعجل بإنذار الإفراغ رغم أني عمرني تخخلفت فالتزاماتي طيلة خمس سنين ديال الكرا.",
        "en": "I delayed paying the rent for these past few months due to unexpected health circumstances I went through, but the landlord didn't sympathize with me and rushed an eviction notice even though I never lagged in my commitments throughout five years of renting."
    },
    {
        "ary": "شراء أرض في أطراف المدينة كيحتم عليك تتاكد واش العقار محفظ ولا مزال في طور التحفيظ، حيت الأراضي غير المحفظة كتدخل فمتاهات طويلة ديال النزاعات والوثائق القديمة اللي ما عندها نهاية.",
        "en": "Buying land on the city outskirts requires you to make sure whether the property is registered or still undergoing registration, because unregistered lands enter long labyrinths of disputes and old documents that have no end."
    },
    {
        "ary": "الكونطرا الجديدة اللي فرضها عليا مول الدار فيها بنود غريبة كتمنعني حتى من استقبال الضيوف لأيام طويلة، وهادشي كيعتبر خرق واضح للحريات الشخصية وحق التصرف فالمكان اللي كنخلص كراه بانتظام.",
        "en": "The new contract the landlord forced upon me contains strange clauses that even prevent me from receiving guests for long days, and this is considered a clear violation of personal freedoms and the right to use the place whose rent I pay regularly."
    },
    {
        "ary": "منين مشيت نخلص الفوترة ديال الضو لقيتها مضاعفة حيت السخان كان كيستهلك الكورنت بزاف بسبب عطب تقني، وهادشي خلاني نعيط لمعلم شاطر باش يصلحه ويقاد البرايز اللي كانوا كيشكلو خطر كبير.",
        "en": "When I went to pay the electricity bill I found it doubled because the heater was consuming too much current due to a technical glitch, and this made me call a skilled technician to fix it and adjust the outlets that posed a major hazard."
    },
    {
        "ary": "السمسار اللي توسط لينا فكراء هاد البرطمة طلب منا عمولة مبالغ فيها بزاف، وزاد عليها شروط تعسفية متعلقة بالتسبيق والضمانة اللي خلات ميزانيتنا تهرس قبل ما نستقروا بشكل نهائي فالمكان.",
        "en": "The broker who mediated for us in renting this apartment asked for an overly exaggerated commission, and added arbitrary conditions regarding the advance and deposit that smashed our budget before we settled definitively in the place."
    },
    {
        "ary": "كل نهار كيبان لينا فويت جديد فالقادوس ديال المطبخ، ومول الدار ديما كيتملص من المسؤولية وكيبغي يلصق التهمة فالمكتري القديم، الشي اللي خلانا نهددوه بلجوء للمحكمة باش يفرضو عليه القانون الإصلاح.",
        "en": "Every day a new leak appears in the kitchen drainpipe, and the landlord always evades responsibility and wants to pin the blame on the previous tenant, which made us threaten him with going to court so the law forces him to repair."
    },
    {
        "ary": "العقارات الفاخرة وسط المدينة كتعرف واحد الإقبال كبير من طرف المستثمرين، وهادشي اللي طلع الأسعار ديال الكرا والبيع لدرجة أن الطبقة المتوسطة ولات كتعاني باش تلقى سكن لائق بثمن معقول.",
        "en": "Luxury real estate downtown experiences high demand from investors, which drove up rent and sales prices to the point where the middle class is suffering to find decent housing at a reasonable price."
    },
    {
        "ary": "الكونطرا اللي ما فيهاش الشروط واضحة ومفصلة بين المالك والمكتري كتكون ديما سباب فمشاكل كبيرة فالمستقبل، خصوصا ملي كيوصل الأمر لتحديد من يتحمل مصاريف الإصلاحات الكبرى والضرائب البلدية.",
        "en": "A contract that lacks clear and detailed terms between the owner and tenant is always the cause of major problems in the future, especially when it comes to determining who bears the costs of major repairs and municipal taxes."
    },
    {
        "ary": "تخلصت من ديك العادة السيئة ديال تسليم فلوس الكرا نقدًا بدون وصل، ووليت كنصر على أن مول الدار يوقع لي إيصال الأداء فالبلاصة باش نبني علاقة واضحة ومحمية قانونياً ضد أي طارئ.",
        "en": "I got rid of that bad habit of handing over rent cash without a receipt, and started insisting that the landlord sign a payment receipt on the spot to build a clear and legally protected relationship against any emergency."
    },
    {
        "ary": "التحفيظ العقاري كيوفر واحد الطمأنينة كبيرة للمشتري حيت كيقضي نهائيا على مشاكل التعرضات والنزاعات العائلية اللي كتكون عادة مخبأة ورای العقارات غير المسجلة رسمياً في السجلات العقارية.",
        "en": "Land registration provides great peace of mind to the buyer because it completely eliminates the problems of oppositions and family disputes usually hidden behind properties not officially registered in land records."
    },
    {
        "ary": "منين تفرقع القادوس ديال الصرف الصحي تحت البرطمة، غرقات الدار كاملة بالوسخ وتضرر الأثاث بشكل كلي، ومول الدار رفض يعوضني أو يساهم فمصاريف التنظيف رغم أن البنية التحتية مهترئة أصلا.",
        "en": "When the sewage pipe burst under the apartment, the entire house flooded with filth and the furniture was totally damaged, and the landlord refused to compensate me or contribute to cleaning expenses even though the infrastructure was already dilapidated."
    },
    {
        "ary": "الفوترة الشهرية ديال استهلاك الماء والكهرباء عرفات ارتفاعاً مهولاً هاد الصيف، ومين جاو التقنيين باش يراقبوا العداد لقاو بلي كاين سرقة واضحة للتيار من طرف شي جهة مجهولة مرتبطة بالخطوط ديالنا.",
        "en": "The monthly billing for water and electricity consumption saw a massive spike this summer, and when technicians came to inspect the meter they found there was clear electricity theft by an unknown party connected to our lines."
    },
    {
        "ary": "الكونترات طويلة الأمد كتعطي استقرار زوين للمكتري وكتمنع مول الدار من الزيادة العشوائية فالثمن كل سنة، غير هي كطلب التزام دقيق وشروط جزائية صارمة في حالة الإخلال بالبنود المتفق عليها.",
        "en": "Long-term contracts give good stability to the tenant and prevent the landlord from random price increases every year, yet they require strict commitment and severe penalty conditions in case of breaching agreed terms."
    },
    {
        "ary": "تأخرت فإخلاء البرطمة في الوقت المحدد بسبب ظروف نقل الأمتعة، وهادشي خلى مول الدار يقتطع جزء مهم من التسبيق كغرامة تأخير، رغم أني نبهته بكير بلي غادي نتعطل نهارين فقط.",
        "en": "I delayed evacuating the apartment at the specified time due to luggage moving circumstances, and this caused the landlord to deduct a significant part of the advance as a delay fine, even though I had alerted him early that I would be late by only two days."
    },
    {
        "ary": "شراء عقار فالمغرب كيتطلب حضور الموثق للتحقق من جميع الوثائق الإدارية والضريبية، باش يتاكد بلي ما كاين حتى حجز قضائي أو ديون تراكمت على المالك القديم تقدر تورط المشتري الجديد.",
        "en": "Buying property in Morocco requires the presence of a notary to verify all administrative and tax documents, to ensure there are no judicial attachments or debts accumulated by the former owner that could entangle the new buyer."
    },
    {
        "ary": "البرطمة اللي كريت جديدة ولكن فيها مشاكل خفية فالتمديدات الكهربائية، بحيث كلما شعلو بزاف ديال الأجهزة فالوقت نفسه كيطيح الديسجونكتير، ومول الدار باقي كيتماطل باش يجيب كهربائي محترف.",
        "en": "The apartment I rented is new but has hidden problems in the electrical wiring, such that whenever many devices are turned on at the same time the circuit breaker trips, and the landlord is still procrastinating on bringing a professional electrician."
    },
    {
        "ary": "الكونطرا المبرمة بيننا وبين مول الدار كتنص صراحة على أن أي نزاع خصو يتحل بالطرق الودية قبل اللجوء للمحكمة، ولكن هو كيتعامل باستعلاء ورفض أي حوار عقلاني بخصوص تخفيض الكرا المؤقت.",
        "en": "The contract concluded between us and the landlord explicitly states that any dispute must be resolved through amicable means before resorting to court, yet he acts with arrogance and rejects any rational dialogue regarding a temporary rent reduction."
    },
    {
        "ary": "تراكمت عليا الفوترة ديال الما والضو لشهور طويلة بسبب إغلاق الوكالة، ومنين مشيت نخلص لقيت راسي مطالب بأداء غرامات التأخير رغم أن المشكل كان تقني محض من طرف الشركة الموزعة.",
        "en": "The water and electricity bills accumulated on me for many months due to the agency's closure, and when I went to pay I found myself required to pay delay fines even though the problem was purely technical by the distributing company."
    },
    {
        "ary": "التحفيظ العقاري كيحمي الملاك من نزاعات الأصول والحدود اللي كتكون شائعة بزاف فالبوادي، وكيخلي القيمة التجاريّة ديال الأرض كتطلع بشكل ملحوظ فالسوق مقارنة بالعقارات العشوائية.",
        "en": "Land registration protects owners from asset and boundary disputes that are very common in rural areas, and makes the commercial value of the land rise noticeably in the market compared to informal properties."
    },
    {
        "ary": "الملكيات المشتركة كتعرف ديما مشاكل بين السكان بخصوص صيانة الأجزاء المشتركة بحال السطح والدرج، وكل واحد كيهرب من المسؤولية وكيرفض يساهم في المصاريف الضرورية لإصلاح الأعطاب.",
        "en": "Condominiums always experience problems among residents regarding the maintenance of shared parts like the roof and stairs, with everyone running away from responsibility and refusing to contribute to necessary repair expenses."
    },
    {
        "ary": "منين بغيت نخرج من الدار، طلب مني مول الدار نصبر عليه حتى يلقى مكتري جديد عاد يرجع ليا الضمانة، ولكن رفضت بتاتاً وطالبته برد فلوسي كاملة فالحين حسب ما كينص عليه القانون الجاري به العمل.",
        "en": "When I wanted to leave the house, the landlord asked me to be patient with him until he finds a new tenant before returning my deposit, but I flatly refused and demanded he return my full money immediately as current applicable law stipulates."
    },
    {
        "ary": "الكونترات المزورة اللي كيديروها بعض السمسارة النصابة ك توقع المكتريين فمتاهات قانونية لا طاقة لهم بها، ولهذا ضروري التأكد من ملكية الشخص للدار عبر وثائق رسمية من المحافظة العقارية.",
        "en": "The forged contracts made by some fraudulent brokers plunge tenants into legal labyrinths they cannot handle, which is why it is essential to verify the person's ownership of the house via official documents from the land registry."
    },
    {
        "ary": "الفويت المستمر فالسخان ديال الحمام تسبب في تضرر الصباغة ديال الحائط بشكل كبير، ومول الدار بغى يحملني المسؤولية ويهبط ليا من التسبيق، رغم أن السخان كان قديم ومهترئ نهار دخلت للبرطمة.",
        "en": "The continuous leak in the bathroom water heater caused significant damage to the wall paint, and the landlord wanted to hold me responsible and deduct from my deposit, even though the heater was old and dilapidated the day I entered the apartment."
    },
    {
        "ary": "الفوترة الخيالية اللي توصلت بها هاد الشهر صدماتني لدرجة أنني شكيـت واش كاين شي تلاعب فعداد الما، ومين درت شكاية لدى المصالح المختصة تبين بلي كاين تسريب مخفي تحت الأرض.",
        "en": "The imaginary billing I received this month shocked me to the point that I doubted whether there was manipulation in the water meter, and when I filed a complaint with the competent authorities it turned out there was a hidden underground leak."
    },
    {
        "ary": "شراء عقار عن طريق القرض البنكي كيتطلب توفير ضمانات مالية قوية وعمل تأمين ضد الوفاة والحوادث، الشي اللي كيزيد تكاليف إضافية على المشتري جانب مصاريف الموثق والرسوم الضريبية.",
        "en": "Buying property via a bank loan requires providing strong financial guarantees and taking out insurance against death and accidents, which adds extra costs to the buyer alongside notary expenses and tax fees."
    },
    {
        "ary": "الكونطرا ديال الإيجار خاصها ديما تتضمن بند صريح كيوضح شكون لي كيخلص الضريبة على خدمات النظافة والرسوم المحلية، باش ما يوقعش شي نزاع مفاجئ بين المالك والمكتري في نهاية السنة.",
        "en": "The lease contract must always include an explicit clause clarifying who pays the cleaning services tax and local fees, so no sudden dispute arises between the owner and tenant at the end of the year."
    },
    {
        "ary": "السمسار استغل جهل صاحبي بالقوانين العقارية وباع ليه أرض مشكوك في وضعيتها القانونية، ودابا راهم حاصلين فمتاهات التحفيظ والمحاكم بدون أي أمل قريب لاسترجاع فلوسهم الضائعة.",
        "en": "The broker exploited my friend's ignorance of real estate laws and sold him land of questionable legal status, and now they are stuck in registration labyrinths and courts without any near hope of recovering their lost money."
    },
    {
        "ary": "تعرضات البرطمة ديالي لفيضان صغير بسبب انسداد القادوس الرئيسي ديال العمارة، ومول الدار تعطل بزاف باش يصاوب المشكل الشي اللي تسبب لينا فخسائر مادية مهمة فالتجهيزات المنزلية.",
        "en": "My apartment suffered a small flood due to the clogging of the building's main drainpipe, and the landlord delayed a lot in fixing the problem which caused us significant material losses in home appliances."
    },
    {
        "ary": "الفوترة المتراكمة ديال الاستهلاك القديم بقت معلقة فذمة المكتري السابق، والوكالة ديال الما والضو بغاو يقطعوا علينا الخدمة إذا ما خلصناهاش، وهادشي دخلنا فصراع مرير مع مول الدار باش يتحمل مسؤوليته.",
        "en": "The accumulated billing of past consumption remained hanging on the former tenant's neck, and the water and electricity agency wanted to cut off our service if we didn't pay it, and this dragged us into a bitter conflict with the landlord to bear his responsibility."
    },
    {
        "ary": "الكونطرا الموثقة كتعطي راحة بال كبيرة للطرفين وكتضمن باللي أي مطالبة بالإفراغ خصها تتم وفق آجال قانونية واضحة، بعيداً عن التهديدات العشوائية اللي كيمارسوها بعض ملاك العقارات بلا ضمير.",
        "en": "The authenticated contract gives great peace of mind to both parties and ensures that any eviction demand must be carried out according to clear legal deadlines, away from the random threats practiced by some unscrupulous property owners."
    },
    {
        "ary": "كل مرة كيطيح المطر بغزارة، كيبانوا فويتات خايبين فالسقف ديال البرطمة وكيهبط الماء مع الجدران، ومول الدار ديما كيعدنا بالإصلاحات الكبرى ولكن بدون أي فعل حقيقي على أرض الواقع.",
        "en": "Every time it rains heavily, nasty leaks appear on the apartment's ceiling and water drips down the walls, and the landlord always promises us major repairs but without any real action on the ground."
    },
    {
        "ary": "التسبيق اللي عطيت لمول الدار نهار دخلت كان هو الشرط الأساسي باش يعطيني مفاتيح البرطمة، ولكن دابا باش نخرج كيطالبني نصبر شهور طويلة باش يرجع لي فلوسي بحجة أنه ما عندوش السيولة.",
        "en": "The deposit I gave the landlord the day I moved in was the primary condition for him to give me the apartment keys, but now for me to leave he demands I wait many months to return my money under the pretext that he has no liquidity."
    },
    {
        "ary": "التحفيظ العقاري كيبقى هو الضمانة الوحيدة باش يكون العقار ديالك نقي ومحمي من أي طعن قانوني فالمستقبل، خصوصا إذا كنت ناوي تستثمر فيه بناء مشاريع كبرى أو تبيعو بثمن مناسب فالسوق.",
        "en": "Land registration remains the only guarantee for your property to be clean and protected from any legal challenge in the future, especially if you intend to invest in building major projects or sell it at a suitable market price."
    },
    {
        "ary": "الكونترات الجدية كتحمي المكتري من أي زيادة تعسفية ففواتير الكرا، وكتحدد بدقة كل الالتزامات المالية والضريبية باش تكون العلاقة التجارية واضحة ومبنية على الاحترام المتبادل بين الجانبين.",
        "en": "Serious contracts protect the tenant from any arbitrary increase in rent invoices, and accurately define all financial and tax obligations so the commercial relationship is clear and built on mutual respect between both sides."
    }
]

file_path = "/tmp/distill_v18/v18_rent_a.jsonl"
with open(file_path, "w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Successfully wrote {len(data)} items to {file_path}")
