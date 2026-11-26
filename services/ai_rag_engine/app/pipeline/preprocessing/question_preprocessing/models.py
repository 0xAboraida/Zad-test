from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

# Enum-like strict values for the Kitab (Fiqh Topics)
KitabType = Literal[
    "كتاب الطهارة", "كتاب الصلاة", "كتاب الزكاة", "كتاب الصيام", "كتاب الحج",
    "كتاب البيوع", "كتاب النكاح", "كتاب الطلاق", "كتاب العدة", "كتاب الرضاع",
    "كتاب الحدود", "كتاب القصاص", "كتاب الجنايات", "كتاب الأيمان", "كتاب النذور",
    "كتاب الأطعمة", "كتاب اللباس", "كتاب الجنائز", "كتاب الوقف", "كتاب الهبة",
    "كتاب القضاء", "كتاب الشهادات", "كتاب الإجارة", "كتاب الوصية", "كتاب الفرائض"
]

# ─────────────────────────────────────────────────────────────────────────────
# Ground Truth Catalog Registry: Structured relational knowledge per domain
# ─────────────────────────────────────────────────────────────────────────────
CATALOG_REGISTRY: Dict[str, List[Dict[str, Any]]] = {
    "فقه": [
        # الحنفي
        {"title": "المبسوط للسرخسي", "author": "السرخسي", "madhhab": "حنفي", "aliases": ["المبسوط", "مبسوط السرخسي"]},
        {"title": "بدائع الصنائع في ترتيب الشرائع", "author": "الكاساني", "madhhab": "حنفي", "aliases": ["بدائع الصنائع", "الكاساني"]},
        {"title": "الهداية في شرح بداية المبتدي", "author": "المرغيناني", "madhhab": "حنفي", "aliases": ["الهداية", "هداية المرغيناني"]},
        {"title": "البحر الرائق شرح كنز الدقائق ومنحة الخالق", "author": "ابن نجيم", "madhhab": "حنفي", "aliases": ["البحر الرائق", "كنز الدقائق"]},
        {"title": "الدر المختار وحاشية ابن عابدين رد المحتار", "author": "ابن عابدين", "madhhab": "حنفي", "aliases": ["رد المحتار", "حاشية ابن عابدين", "الدر المختار"]},
        
        # الحنبلي
        {"title": "المغني لابن قدامة", "author": "ابن قدامة المقدسي", "madhhab": "حنبلي", "aliases": ["المغني", "مغني ابن قدامة"]},
        {"title": "الكافي في فقه الإمام أحمد", "author": "ابن قدامة المقدسي", "madhhab": "حنبلي", "aliases": ["الكافي", "كافي ابن قدامة"]},
        {"title": "عمدة الفقه", "author": "ابن قدامة المقدسي", "madhhab": "حنبلي", "aliases": ["العمدة", "عمدة الفقه لابن قدامة"]},
        {"title": "الروض المربع شرح زاد المستقنع", "author": "البهوتي", "madhhab": "حنبلي", "aliases": ["الروض المربع", "زاد المستقنع", "شرح زاد المستقنع", "الروض"]},
        {"title": "كشاف القناع عن متن الإقناع", "author": "البهوتي", "madhhab": "حنبلي", "aliases": ["كشاف القناع", "الإقناع للبهوتي"]},
        {"title": "الإقناع في فقه الإمام أحمد بن حنبل", "author": "الحجاوي", "madhhab": "حنبلي", "aliases": ["الإقناع", "إقناع الحجاوي"]},
        {"title": "الفروع وتصحيح الفروع", "author": "ابن مفلح", "madhhab": "حنبلي", "aliases": ["الفروع", "فروع ابن مفلح"]},
        {"title": "الإنصاف في معرفة الراجح من الخلاف", "author": "المرداوي", "madhhab": "حنبلي", "aliases": ["الإنصاف", "إنصاف المرداوي"]},
        {"title": "الجامع لعلوم الإمام أحمد الفقه", "author": "أحمد بن حنبل", "madhhab": "حنبلي", "aliases": ["الجامع لعلوم الإمام أحمد", "مسائل أحمد"]},

        # المالكي
        {"title": "المدونة", "author": "مالك بن أنس", "madhhab": "مالكي", "aliases": ["المدونة الكبرى", "مدونة سحنون"]},
        {"title": "مختصر خليل", "author": "خليل بن إسحاق الجندي", "madhhab": "مالكي", "aliases": ["مختصر خليل", "متن خليل"]},
        {"title": "مواهب الجليل في شرح مختصر خليل", "author": "الحطاب الرعيني", "madhhab": "مالكي", "aliases": ["مواهب الجليل", "الحطاب"]},
        {"title": "البيان والتحصيل", "author": "ابن رشد", "madhhab": "مالكي", "aliases": ["البيان والتحصيل لابن رشد"]},
        {"title": "الذخيرة للقرافي", "author": "القرافي", "madhhab": "مالكي", "aliases": ["الذخيرة", "ذخيرة القرافي"]},

        # الشافعي
        {"title": "الأم للشافعي", "author": "الشافعي", "madhhab": "شافعي", "aliases": ["الأم", "كتاب الأم"]},
        {"title": "المجموع شرح المهذب", "author": "النووي", "madhhab": "شافعي", "aliases": ["المجموع", "المجموع للنووي", "شرح المهذب"]},
        {"title": "روضة الطالبين وعمدة المفتين", "author": "النووي", "madhhab": "شافعي", "aliases": ["روضة الطالبين", "الروضة للنووي"]},
        {"title": "تحفة المحتاج في شرح المنهاج وحواشي الشرواني", "author": "ابن حجر الهيتمي", "madhhab": "شافعي", "aliases": ["تحفة المحتاج", "الهيتمي"]},
        {"title": "مغني المحتاج إلى معرفة معاني ألفاظ المنهاج", "author": "الخطيب الشربيني", "madhhab": "شافعي", "aliases": ["مغني المحتاج", "الشربيني"]},
        {"title": "نهاية المطلب في دراية المذهب", "author": "الجويني", "madhhab": "شافعي", "aliases": ["نهاية المطلب", "إمام الحرمين"]},

        # عام وأدلة
        {"title": "بلوغ المرام من أدلة الأحكام", "author": "ابن حجر العسقلاني", "madhhab": "عام", "aliases": ["بلوغ المرام"]},
        {"title": "الفرج بعد الشدة لابن أبي الدنيا", "author": "ابن أبي الدنيا", "madhhab": "عام", "aliases": ["الفرج بعد الشدة"]}
    ],
    "العقيدة": [
        {"title": "العقيدة الواسطية", "author": "ابن تيمية", "aliases": ["الواسطية"]},
        {"title": "الفتوى الحموية الكبرى", "author": "ابن تيمية", "aliases": ["الحموية"]},
        {"title": "متن العقيدة الطحاوية", "author": "أبو جعفر الطحاوي", "aliases": ["الطحاوية", "العقيدة الطحاوية"]},
        {"title": "نظم العقيدة الطحاوية", "author": "أبو جعفر الطحاوي", "aliases": ["نظم الطحاوية"]},
        {"title": "شرح الطحاوية ط دار السلام", "author": "ابن أبي العز الحنفي", "aliases": ["شرح الطحاوية", "شرح ابن أبي العز"]},
        {"title": "شرح العقيدة الطحاوية للبراك", "author": "عبد الرحمن البراك", "aliases": ["الطحاوية للبراك"]},
        {"title": "الشريعة للآجري", "author": "الآجري", "aliases": ["كتاب الشريعة"]},
        {"title": "التوحيد لابن عبد الوهاب", "author": "محمد بن عبد الوهاب", "aliases": ["كتاب التوحيد"]},
        {"title": "فتح المجيد شرح كتاب التوحيد", "author": "عبد الرحمن بن حسن آل الشيخ", "aliases": ["فتح المجيد"]},
        {"title": "شرح كشف الشبهات ويليه شرح الأصول الستة", "author": "محمد بن عبد الوهاب", "aliases": ["كشف الشبهات", "الأصول الستة"]},
        {"title": "معارج القبول بشرح سلم الوصول", "author": "حافظ بن أحمد حكمي", "aliases": ["معارج القبول"]},
        {"title": "أعلام السنة المنشورة لاعتقاد الطائفة الناجية", "author": "حافظ بن أحمد حكمي", "aliases": ["أعلام السنة المنشورة"]},
        {"title": "الجوهرة الفريدة في تحقيق العقيدة", "author": "حافظ بن أحمد حكمي", "aliases": ["الجوهرة الفريدة"]},
        {"title": "عقيدة أهل السنة والجماعة للعثيمين", "author": "محمد بن صالح العثيمين", "aliases": ["عقيدة العثيمين"]},
        {"title": "العقيدة الصحيحة وما يضادها", "author": "ابن باز", "aliases": ["العقيدة الصحيحة"]},
        {"title": "أصول الإيمان في ضوء الكتاب والسنة", "author": "نخبة من العلماء", "aliases": ["أصول الإيمان"]},
        {"title": "منة الرحمن في نصيحة الأخوان", "author": "ياسر برهامي", "aliases": ["منة الرحمن"]},
        {"title": "سلسلة الإيمان والكفر المقدم", "author": "محمد أحمد إسماعيل المقدم", "aliases": ["الإيمان والكفر"]},
        {"title": "عقيدة الولاء والبراء المقدم", "author": "محمد أحمد إسماعيل المقدم", "aliases": ["الولاء والبراء"]},
        {"title": "بدر التمام شرح لامية شيخ الإسلام", "author": "عبد الرحمن بن عبد العزيز العقل", "aliases": ["بدر التمام"]}
    ],
    "السيرة": [
        {"title": "الرحيق المختوم", "author": "صفي الرحمن المباركفوري", "aliases": ["الرحيق المختوم"]},
        {"title": "السيرة النبوية لابن كثير", "author": "ابن كثير", "aliases": ["سيرة ابن كثير"]},
        {"title": "زاد المعاد في هدي خير العباد", "author": "ابن القيم", "aliases": ["زاد المعاد"]},
        {"title": "سيرة ابن هشام ت السقا", "author": "عبد الملك بن هشام", "aliases": ["سيرة ابن هشام"]},
        {"title": "سيرة ابن اسحاق السير والمغازي", "author": "محمد بن إسحاق", "aliases": ["سيرة ابن إسحاق"]},
        {"title": "الشمائل المحمدية والخصائل المصطفوية", "author": "الترمذي", "aliases": ["الشمائل المحمدية", "شمائل الترمذي"]},
        {"title": "مختصر الشمائل", "author": "الترمذي", "aliases": ["مختصر الشمائل للألباني"]},
        {"title": "أخلاق النبي لأبي الشيخ الأصبهاني", "author": "أبو الشيخ الأصبهاني", "aliases": ["أخلاق النبي"]},
        {"title": "الشفا بتعريف حقوق المصطفى وحاشية الشمني", "author": "القاضي عياض", "aliases": ["الشفا", "شفا القاضي عياض"]},
        {"title": "مغازي الواقدي", "author": "الواقدي", "aliases": ["المغازي للواقدي"]},
        {"title": "دلائل النبوة للبيهقي محققا", "author": "البيهقي", "aliases": ["دلائل النبوة للبيهقي"]},
        {"title": "دلائل النبوة لأبي نعيم الأصبهاني", "author": "أبو نعيم الأصبهاني", "aliases": ["دلائل النبوة لأبي نعيم"]},
        {"title": "أعلام النبوة للماوردي", "author": "الماوردي", "aliases": ["أعلام النبوة"]},
        {"title": "الخصائص الكبرى", "author": "جلال الدين السيوطي", "aliases": ["الخصائص الكبرى للسيوطي"]},
        {"title": "غاية السول في خصائص الرسول", "author": "ابن الملقن", "aliases": ["غاية السول"]},
        {"title": "جوامع السيرة ط العلمية", "author": "ابن حزم", "aliases": ["جوامع السيرة لابن حزم"]},
        {"title": "الفصول في السيرة", "author": "ابن كثير", "aliases": ["الفصول في سيرة الرسول"]}
    ],
    "التفسير": [
        {"title": "تفسير الطبري = جامع البيان ط هجر", "author": "الطبري", "aliases": ["تفسير الطبري", "جامع البيان"]},
        {"title": "تفسير ابن كثير ت سلامة", "author": "ابن كثير", "aliases": ["تفسير ابن كثير", "تفسير القرآن العظيم"]},
        {"title": "تفسير القرطبي", "author": "القرطبي", "aliases": ["الجامع لأحكام القرآن", "تفسير القرطبي"]},
        {"title": "تفسير السعدي = تيسير الكريم الرحمن", "author": "عبد الرحمن بن ناصر السعدي", "aliases": ["تفسير السعدي", "تيسير الكريم الرحمن"]},
        {"title": "تفسير عبد الرزاق الصنعاني", "author": "عبد الرزاق الصنعاني", "aliases": ["تفسير عبد الرزاق"]},
        {"title": "تفسير سفيان الثوري", "author": "سفيان الثوري", "aliases": ["تفسير سفيان"]},
        {"title": "معالم التنزيل في تفسير القرآن الكريم للبغوي", "author": "البغوي", "aliases": ["تفسير البغوي", "معالم التنزيل"]},
        {"title": "المحرر الوجيز في تفسير الكتاب العزيز لابن عطية", "author": "ابن عطية", "aliases": ["تفسير ابن عطية", "المحرر الوجيز"]},
        {"title": "زاد المسير في علم التفسير لابن الجوزي", "author": "ابن الجوزي", "aliases": ["تفسير ابن الجوزي", "زاد المسير"]},
        {"title": "البحر المحيط لأبي حيان الأندلسي", "author": "أبو حيان الأندلسي", "aliases": ["البحر المحيط"]},
        {"title": "الدر المنثور في التفسير بالمأثور", "author": "جلال الدين السيوطي", "aliases": ["الدر المنثور"]},
        {"title": "الجلالين للسيوطي", "author": "جلال الدين السيوطي", "aliases": ["تفسير الجلالين"]},
        {"title": "فتح القدير للإمام الشوكاني", "author": "الشوكاني", "aliases": ["تفسير الشوكاني", "فتح القدير"]},
        {"title": "بحر العلوم للسمرقندي", "author": "أبو الليث السمرقندي", "aliases": ["تفسير السمرقندي", "بحر العلوم"]},
        {"title": "المختصر في تفسير القرآن الكريم", "author": "مركز تفسير", "aliases": ["المختصر في التفسير"]},
        {"title": "أيسر التفاسير لكلام العلي الكبير", "author": "أبو بكر جابر الجزائري", "aliases": ["أيسر التفاسير", "تفسير الجزائري"]}
    ],
    "التاريخ": [
        {"title": "تاريخ الطبري", "author": "الطبري", "aliases": ["تاريخ الرسل والملوك", "تاريخ الطبري"]},
        {"title": "الكامل في التاريخ لابن الأثير", "author": "ابن الأثير", "aliases": ["الكامل في التاريخ", "الكامل لابن الأثير"]},
        {"title": "البداية والنهاية ط الفكر", "author": "ابن كثير", "aliases": ["البداية والنهاية", "بداية ابن كثير"]},
        {"title": "تاريخ ابن خلدون", "author": "ابن خلدون", "aliases": ["مقدمة ابن خلدون", "العبر وديوان المبتدأ والخبر"]},
        {"title": "المنتظم في تاريخ الملوك والأمم", "author": "ابن الجوزي", "aliases": ["المنتظم لابن الجوزي", "المنتظم"]},
        {"title": "مرآة الزمان في تواريخ الأعيان", "author": "سبط ابن الجوزي", "aliases": ["مرآة الزمان"]},
        {"title": "تاريخ الإسلام ت تدمري", "author": "شمس الدين الذهبي", "aliases": ["تاريخ الإسلام للذهبي", "تاريخ الإسلام"]},
        {"title": "أسد الغابة في معرفة الصحابة", "author": "ابن الأثير", "aliases": ["أسد الغابة"]},
        {"title": "شذرات الذهب في أخبار من ذهب", "author": "ابن العماد الحنبلي", "aliases": ["شذرات الذهب"]},
        {"title": "تاريخ عجائب الآثار في التراجم والأخبار", "author": "الجبرتي", "aliases": ["عجائب الآثار", "تاريخ الجبرتي"]},
        {"title": "الطبقات الكبري لابن سعد", "author": "ابن سعد", "aliases": ["طبقات ابن سعد", "الطبقات الكبرى"]},
        {"title": "تاريخ بغداد للخطيب البغدادي", "author": "الخطيب البغدادي", "aliases": ["تاريخ بغداد"]},
        {"title": "تاريخ دمشق لابن عساكر", "author": "ابن عساكر", "aliases": ["تاريخ دمشق"]},
        {"title": "المواعظ والاعتبار", "author": "المقريزي", "aliases": ["خطط المقريزي", "المواعظ والاعتبار بذكر الخطط والآثار"]},
        {"title": "السلوك لمعرفة دول الملوك للمقريزي", "author": "المقريزي", "aliases": ["السلوك للمقريزي"]},
        {"title": "أخبار مكة للأزرقي", "author": "الأزرقي", "aliases": ["أخبار مكة"]},
        {"title": "جمهرة أنساب العرب لابن حزم", "author": "ابن حزم", "aliases": ["جمهرة الأنساب", "جمهرة أنساب العرب"]},
        {"title": "الأنساب للسمعاني", "author": "السمعاني", "aliases": ["أنساب السمعاني"]},
        {"title": "اللباب في تهذيب الأنساب لابن الأثير", "author": "ابن الأثير", "aliases": ["اللباب في تهذيب الأنساب"]},
        {"title": "تاريخ الخلفاء للسيوطي", "author": "جلال الدين السيوطي", "aliases": ["تاريخ الخلفاء"]},
        {"title": "الفخري في الآداب السلطانية لابن الطقطقي", "author": "ابن الطقطقي", "aliases": ["تاريخ الفخري", "الفخري في الآداب السلطانية"]},
        {"title": "إنباء الغمر بأبناء العمر", "author": "ابن حجر العسقلاني", "aliases": ["إنباء الغمر"]},
        {"title": "النجوم الزاهرة في ملوك مصر والقاهرة لابن تغري بردي", "author": "ابن تغري بردي", "aliases": ["النجوم الزاهرة"]},
        {"title": "رسالة في الطريق إلى ثقافتنا", "author": "محمود محمد شاكر", "aliases": ["رسالة في الطريق إلى ثقافتنا"]}
    ],
    "علوم اللغة": [
        {"title": "الكتاب لسيبويه", "author": "سيبويه", "aliases": ["كتاب سيبويه"]},
        {"title": "الخصائص", "author": "ابن جني", "aliases": ["خصائص ابن جني"]},
        {"title": "المنصف لابن جني، شرح كتاب التصريف لأبي عثمان المازني", "author": "ابن جني", "aliases": ["المنصف"]},
        {"title": "ألفية ابن مالك", "author": "ابن مالك", "aliases": ["الخلاصة", "متن الألفية"]},
        {"title": "شرح ابن عقيل على ألفية ابن مالك", "author": "ابن عقيل", "aliases": ["شرح ابن عقيل"]},
        {"title": "شرح الأشمونى لألفية ابن مالك", "author": "الأشموني", "aliases": ["شرح الأشموني"]},
        {"title": "أوضح المسالك إلي ألفية ابن مالك", "author": "جمال الدين ابن هشام", "aliases": ["أوضح المسالك"]},
        {"title": "شرح قطر الندى وبل الصدى", "author": "جمال الدين ابن هشام", "aliases": ["قطر الندى", "شرح قطر الندى"]},
        {"title": "شرح شذور الذهب لابن هشام", "author": "جمال الدين ابن هشام", "aliases": ["شذور الذهب", "شرح شذور الذهب"]},
        {"title": "مغني اللبيب عن كتب الأعاريب", "author": "جمال الدين ابن هشام", "aliases": ["مغني اللبيب"]},
        {"title": "الآجرومية", "author": "ابن آجروم", "aliases": ["متن الآجرومية"]},
        {"title": "النحو الواضح في قواعد اللغة العربية", "author": "علي الجارم", "aliases": ["النحو الواضح"]},
        {"title": "النحو الوافي", "author": "عباس حسن", "aliases": ["نحو عباس حسن", "النحو الوافي"]},
        {"title": "جامع الدروس العربية", "author": "مصطفى الغلاييني", "aliases": ["جامع الدروس"]},
        {"title": "الشافية في علم التصريف", "author": "ابن الحاجب", "aliases": ["شافية ابن الحاجب"]},
        {"title": "الكافية في علم النحو", "author": "ابن الحاجب", "aliases": ["كافية ابن الحاجب"]},
        {"title": "الجمل في النحو", "author": "الخليل بن أحمد الفراهيدي", "aliases": ["جمل الزجاجي", "الجمل في النحو"]},
        {"title": "الإنتصار لسيبويه علي المبرد", "author": "ابن ولاد", "aliases": ["الانتصار لسيبويه"]}
    ],
    "الحديث": [
        {"title": "صحيح البخاري", "author": "محمد بن إسماعيل البخاري", "aliases": ["الجامع الصحيح", "صحيح البخاري"]},
        {"title": "صحيح مسلم", "author": "مسلم بن الحجاج", "aliases": ["صحيح مسلم"]},
        {"title": "سنن أبي داود", "author": "أبو داود السجستاني", "aliases": ["سنن أبي داود"]},
        {"title": "سنن الترمذي", "author": "الترمذي", "aliases": ["جامع الترمذي", "سنن الترمذي"]},
        {"title": "سنن النسائي", "author": "النسائي", "aliases": ["المجتبى من السنن", "سنن النسائي"]},
        {"title": "سنن ابن ماجه", "author": "ابن ماجه", "aliases": ["سنن ابن ماجة", "سنن ابن ماجه"]},
        {"title": "موطأ الإمام مالك", "author": "مالك بن أنس", "aliases": ["الموطأ", "موطأ مالك"]},
        {"title": "مسند الإمام أحمد بن حنبل", "author": "أحمد بن حنبل", "aliases": ["المسند", "مسند أحمد"]},
        {"title": "سنن الدارمي", "author": "الدارمي", "aliases": ["مسند الدارمي", "سنن الدارمي"]},
        {"title": "السنن الكبرى للبيهقي", "author": "البيهقي", "aliases": ["سنن البيهقي", "السنن الكبرى"]},
        {"title": "صحيح ابن حبان", "author": "ابن حبان", "aliases": ["التقاسيم والأنواع", "صحيح ابن حبان"]},
        {"title": "صحيح ابن خزيمة", "author": "ابن خزيمة", "aliases": ["صحيح ابن خزيمة"]},
        {"title": "المستدرك على الصحيحين للحاكم", "author": "الحاكم النيسابوري", "aliases": ["المستدرك للحاكم", "المستدرك"]},
        {"title": "مصنف عبد الرزاق", "author": "عبد الرزاق الصنعاني", "aliases": ["مصنف عبد الرزاق"]},
        {"title": "مصنف ابن أبي شيبة", "author": "أبو بكر بن أبي شيبة", "aliases": ["مصنف ابن أبي شيبة"]},
        {"title": "فتح الباري شرح صحيح البخاري", "author": "ابن حجر العسقلاني", "aliases": ["فتح الباري"]},
        {"title": "شرح النووي على صحيح مسلم", "author": "النووي", "aliases": ["شرح صحيح مسلم", "المنهاج شرح صحيح مسلم"]},
        {"title": "رياض الصالحين", "author": "النووي", "aliases": ["رياض الصالحين"]},
        {"title": "بلوغ المرام من أدلة الأحكام", "author": "ابن حجر العسقلاني", "aliases": ["بلوغ المرام"]},
        {"title": "عمدة الأحكام من كلام خير الأنام", "author": "عبد الغني المقدسي", "aliases": ["عمدة الأحكام"]}
    ]
}

# Generate DOMAIN_BOOKS and DOMAIN_AUTHORS strictly from the registry
DOMAIN_BOOKS: Dict[str, List[str]] = {
    domain: [item["title"] for item in items]
    for domain, items in CATALOG_REGISTRY.items()
}

DOMAIN_AUTHORS: Dict[str, List[str]] = {
    domain: list(dict.fromkeys(item["author"] for item in items if item.get("author")))
    for domain, items in CATALOG_REGISTRY.items()
}

# Helper for Aliases Matching (Book & Author normalization)
BOOK_ALIASES_MAP: Dict[str, str] = {}
for domain, items in CATALOG_REGISTRY.items():
    for item in items:
        canonical_title = item["title"]
        BOOK_ALIASES_MAP[canonical_title.strip().lower()] = canonical_title
        for alias in item.get("aliases", []):
            BOOK_ALIASES_MAP[alias.strip().lower()] = canonical_title

def match_canonical_book(name: Optional[str]) -> Optional[str]:
    """Matches colloquial or shortened book titles to their canonical database title."""
    if not name:
        return None
    cleaned = name.strip().lower()
    if cleaned in BOOK_ALIASES_MAP:
        return BOOK_ALIASES_MAP[cleaned]

    # Check active Turath catalog as well
    try:
        from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
        for b in turath_catalog_manager.get_all_books():
            c_title = b.get("title", "")
            if c_title.strip().lower() == cleaned:
                return c_title
            for al in b.get("aliases", []):
                if al.strip().lower() == cleaned:
                    return c_title
    except Exception:
        pass

    # Substring matching
    for alias, canonical in BOOK_ALIASES_MAP.items():
        if len(alias) >= 4 and (alias in cleaned or cleaned in alias):
            return canonical
    return None

import logging
logger = logging.getLogger(__name__)

def get_schema_for_domain(domain: str):
    """
    Dynamically generates the Pydantic schema for the LLM based on the selected domain.
    Injects the allowed books and authors list for 100% strict matching.
    """
    domain_key = domain
    if domain in ["علوم اللغة", "نحو", "صرف", "النحو والصرف"]:
        domain_key = "علوم اللغة"
    elif domain in ["علوم القرآن", "تفسير"]:
        domain_key = "التفسير"
    elif domain not in DOMAIN_BOOKS:
        domain_key = "فقه"
    
    books_list = list(DOMAIN_BOOKS.get(domain_key, []))
    authors_list = list(DOMAIN_AUTHORS.get(domain_key, []))

    # Dynamically inject books and authors from the active Turath Qdrant catalog
    try:
        from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
        t_books = turath_catalog_manager.get_books_by_domain(domain_key)
        t_authors = turath_catalog_manager.get_authors_by_domain(domain_key)
        for tb in t_books:
            if tb and tb not in books_list:
                books_list.append(tb)
        for ta in t_authors:
            if ta and ta not in authors_list:
                authors_list.append(ta)
    except Exception as ce:
        logger.debug(f"[DYNAMIC SCHEMA] Turath catalog merge notice: {ce}")

    logger.info(f"[DYNAMIC SCHEMA] Generating schema for domain '{domain_key}'. Injecting {len(books_list)} allowed books and {len(authors_list)} allowed authors.")
    
    if not books_list:
        BooksEnum = str
    else:
        BooksEnum = Literal[tuple(books_list)]
        
    if not authors_list:
        AuthorsEnum = str
    else:
        AuthorsEnum = Literal[tuple(authors_list)]

    class QuestionMetadata(BaseModel):
        domain: Optional[str] = Field(
            None, 
            description="The Islamic domain of the question (e.g., Fiqh, Aqeedah). null if is_safe is false."
        )
        kitab: Optional[KitabType] = Field(
            None, 
            description="Mandatory ONLY if domain is 'Fiqh' or 'فقه'. Must be one of the precise 25 Kitab names. Otherwise, null."
        )
        author: Optional[List[AuthorsEnum]] = Field(
            None, 
            description=f"A list of author names or scholars EXPLICITLY mentioned in user input. Return null if none mentioned."
        )
        source_book: Optional[List[BooksEnum]] = Field(
            None, 
            description=f"A list of specific Islamic books EXPLICITLY mentioned in user input. Return null if none mentioned."
        )
        madhhab: Optional[str] = Field(
            None, 
            description="The Islamic school of thought mentioned in the query, if any (e.g., حنبلي, شافعي, مالكي, حنفي)."
        )

    class ProcessedQuestion(BaseModel):
        original_question: str = Field(
            ..., 
            description="The exact text of the question as extracted from the user's input."
        )
        search_query: Optional[str] = Field(
            None, 
            description="A standalone, highly optimized version of the question rewritten in MSA for semantic retrieval."
        )
        is_safe: bool = Field(
            ..., 
            description="True if the question is related to Islamic sciences or is a greeting/meta-question. False if out of scope or harmful."
        )
        rejection_message: Optional[str] = Field(
            None,
            description="If is_safe is False, write a polite Arabic response apologizing that you specialize only in Islamic sciences."
        )
        is_meta: bool = Field(
            False,
            description="True ONLY if the user is greeting, asking who you are, asking about your capabilities, or asking what books/authors you have."
        )
        is_ambiguous: bool = Field(
            False, 
            description="True if the question is too vague or lacks context. False if clear."
        )
        clarification_message: Optional[str] = Field(
            None, 
            description="If is_ambiguous is True, this contains a polite Arabic response asking the user to clarify."
        )
        metadata: Optional[QuestionMetadata] = Field(
            None, 
            description="The metadata parameters required to filter the search. Must be null if is_safe is false."
        )

    class QuestionProcessingResult(BaseModel):
        total_questions: int = Field(
            ..., 
            description="The total number of distinct questions extracted from the user input."
        )
        questions: List[ProcessedQuestion] = Field(
            ..., 
            description="The list of processed questions."
        )

    return QuestionProcessingResult
