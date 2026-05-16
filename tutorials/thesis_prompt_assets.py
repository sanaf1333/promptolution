"""Dataset-localized prompt assets for the thesis CAPO/CAPO-jDE track."""

from __future__ import annotations

from typing import Dict


ROMAN_URDU_CROSSOVER_TEMPLATE = """Aap ko is task ke liye do prompts diye gaye hain: <task_desc>
In dono prompts ko mila kar aik naya, wazeh aur zyada moassar prompt banayein. Dono prompts ki aham hidayaat aur label constraints barqarar rakhein.
Prompt 1: <mother>
Prompt 2: <father>

Sirf naya prompt is format mein dein:
<prompt>naya prompt</prompt>"""


ROMAN_URDU_MUTATION_TEMPLATE = """Aap ko is task ke liye aik prompt diya gaya hai: <task_desc>
Is prompt ko dobara likhein lekin matlab, labels, aur output ki pabandi ko barqarar rakhein. Lehja aur alfaaz mein wazeh tabdeeli la sakte hain.
Prompt: <instruction>

Sirf naya prompt is format mein dein:
<prompt>naya prompt</prompt>"""


ROMAN_URDU_JDE_TEMPLATE = """Aap is task ke liye aik prompt behtar bana rahe hain: <task_desc>

Self-adaptive differential evolution ke andaaz mein aik behtar trial prompt banayein.

Target prompt:
<target>

Reference prompt A:
<prompt1>

Reference prompt B:
<prompt2>

Reference prompt C:
<prompt3>

Control parameters:
- F = <f>
- CR = <cr>

Hidayaat:
1. Target prompt ki bunyadi task requirements aur label/output constraints ko barqarar rakhein.
2. Reference prompt A aur B ke darmiyan mufeed farq pehchan kar un se behtareen ideas hasil karein.
3. F ke mutabiq behtari ki shiddat rakhein: F zyada ho to zyada bold tabdeeli, kam ho to ehtiyaat.
4. CR ke mutabiq target prompt ki bunyadi sancha aur alfaaz ka kuch hissa rakhein aur baqi hissa references se behtar banayein.
5. Reference prompt C ko clarity, spelling variation handling, aur label accuracy behtar karne ke liye istemal karein.
6. Sirf aik mukammal aur qabil-e-istemal prompt dein.

Jawab sirf is format mein dein:
<prompt>naya prompt</prompt>"""


URDU_CROSSOVER_TEMPLATE = """آپ کو اس کام کے لیے دو پرامپٹس دیے گئے ہیں: <task_desc>
ان دونوں پرامپٹس کو ملا کر ایک نیا، واضح اور زیادہ مؤثر پرامپٹ بنائیں۔ دونوں پرامپٹس کی اہم ہدایات اور لیبل کی پابندیاں برقرار رکھیں۔
پرامپٹ 1: <mother>
پرامپٹ 2: <father>

صرف نیا پرامپٹ اس فارمیٹ میں دیں:
<prompt>نیا پرامپٹ</prompt>"""


URDU_MUTATION_TEMPLATE = """آپ کو اس کام کے لیے ایک پرامپٹ دیا گیا ہے: <task_desc>
اس پرامپٹ کو دوبارہ لکھیں لیکن مفہوم، لیبلز، اور آؤٹ پٹ کی پابندی برقرار رکھیں۔ انداز اور الفاظ میں واضح تبدیلی لا سکتے ہیں۔
پرامپٹ: <instruction>

صرف نیا پرامپٹ اس فارمیٹ میں دیں:
<prompt>نیا پرامپٹ</prompt>"""


URDU_JDE_TEMPLATE = """آپ اس کام کے لیے ایک پرامپٹ کو بہتر بنا رہے ہیں: <task_desc>

Self-adaptive differential evolution کے انداز میں ایک بہتر trial prompt بنائیں۔

Target prompt:
<target>

Reference prompt A:
<prompt1>

Reference prompt B:
<prompt2>

Reference prompt C:
<prompt3>

Control parameters:
- F = <f>
- CR = <cr>

ہدایات:
1. Target prompt کی بنیادی task requirements اور label/output constraints برقرار رکھیں۔
2. Reference prompt A اور B کے درمیان مفید فرق پہچان کر بہترین ideas حاصل کریں۔
3. F کے مطابق تبدیلی کی شدت رکھیں: F زیادہ ہو تو زیادہ نمایاں تبدیلی، کم ہو تو محتاط بہتری۔
4. CR کے مطابق target prompt کی ساخت اور wording کا کچھ حصہ برقرار رکھیں اور باقی حصہ references سے بہتر بنائیں۔
5. Reference prompt C کو clarity، Urdu input handling، اور label accuracy بہتر کرنے کے لیے استعمال کریں۔
6. صرف ایک مکمل اور قابلِ استعمال prompt دیں۔

جواب صرف اس فارمیٹ میں دیں:
<prompt>نیا پرامپٹ</prompt>"""


PROMPT_ASSETS: Dict[str, dict] = {
    "11000-reviews": {
        "task_description": "Roman Urdu sentiment classification. Diye gaye Roman Urdu matn ko parh kar sentiment label tay karna hai aur sirf neg ya pos mein se aik label dena hai.",
        "extraction_description": "Jawab mein sirf valid label likhein. Pehli valid class label ko final prediction samjha jayega: neg, pos.",
        "baseline": {
            "zero-shot": "Diye gaye Roman Urdu matn ko parh kar in labels mein se sirf aik label likhein: [neg, pos]. Sirf label likhein, koi wazahat nahi.",
            "few-shot-k=4": "In misaalon ki bunyaad par Roman Urdu matn ki classification karein. In labels mein se sirf aik label likhein: [neg, pos]. Sirf label likhein, koi wazahat nahi.",
        },
        "optimization_seed_prompts": [
            "Diye gaye Roman Urdu matn ko parh kar in labels mein se sirf aik label likhein: [neg, pos]. Sirf label likhein, koi wazahat nahi.",
            "Roman Urdu review ko samajh kar neg ya pos mein se sirf aik theek label likhein. Sirf label dein, koi tashreeh nahi.",
            "Matn ka sentiment tay karein aur [neg, pos] mein se sirf aik label dein. Roman Urdu spelling variation ko madde nazar rakhein. Sirf label dein.",
            "Roman Urdu jumlay ya review ko parh kar negative ya positive sentiment ka faisla karein. Jawab mein sirf neg ya pos likhein.",
        ],
        "meta_templates": {
            "crossover": ROMAN_URDU_CROSSOVER_TEMPLATE,
            "mutation": ROMAN_URDU_MUTATION_TEMPLATE,
            "jde": ROMAN_URDU_JDE_TEMPLATE,
        },
    },
    "hs-ru-20": {
        "task_description": "Roman Urdu hostile language detection. Diye gaye Roman Urdu matn ko parh kar tay karna hai ke label h hoga ya n. H hostile/hateful matn ke liye aur n ghair-hostile matn ke liye use hoga.",
        "extraction_description": "Jawab mein sirf valid label likhein. Pehli valid class label ko final prediction samjha jayega: h, n.",
        "baseline": {
            "zero-shot": "Diye gaye Roman Urdu matn ko parh kar in labels mein se sirf aik label likhein: [h, n]. Yahan h ka matlab hostile/hateful aur n ka matlab non-hostile hai. Sirf label likhein, koi wazahat nahi.",
            "few-shot-k=4": "In misaalon ki bunyaad par Roman Urdu matn ki classification karein. In labels mein se sirf aik label likhein: [h, n]. Yahan h ka matlab hostile/hateful aur n ka matlab non-hostile hai. Sirf label likhein, koi wazahat nahi.",
        },
        "optimization_seed_prompts": [
            "Diye gaye Roman Urdu matn ko parh kar in labels mein se sirf aik label likhein: [h, n]. Yahan h ka matlab hostile/hateful aur n ka matlab non-hostile hai. Sirf label likhein, koi wazahat nahi.",
            "Roman Urdu matn ko dekh kar tay karein ke yeh hostile hai ya non-hostile. Jawab mein sirf h ya n likhein. H hostile/hateful ke liye aur n non-hostile ke liye hai.",
            "Matn mein agar dushmani, hate, ghussa, ya hostile lehja ho to h likhein, warna n likhein. Sirf aik label dein.",
            "Roman Urdu input ko samajh kar [h, n] mein se sirf aik label likhein. H hostile/hateful aur n non-hostile ke liye hai. Spelling variation aur informal Roman Urdu ko madde nazar rakhein.",
        ],
        "meta_templates": {
            "crossover": ROMAN_URDU_CROSSOVER_TEMPLATE,
            "mutation": ROMAN_URDU_MUTATION_TEMPLATE,
            "jde": ROMAN_URDU_JDE_TEMPLATE,
        },
    },
    "ru-en-emotion": {
        "task_description": "Roman Urdu emotion detection. Diye gaye Roman Urdu matn ko parh kar tay karna hai ke matn mein emotion hai ya no emotion.",
        "extraction_description": "Jawab mein sirf valid label likhein. Pehli valid class label ko final prediction samjha jayega: emotion, no emotion.",
        "baseline": {
            "zero-shot": "Diye gaye Roman Urdu matn ko parh kar in labels mein se sirf aik label likhein: [emotion, no emotion]. Sirf label likhein, koi wazahat nahi.",
            "few-shot-k=4": "In misaalon ki bunyaad par Roman Urdu matn ki classification karein. In labels mein se sirf aik label likhein: [emotion, no emotion]. Sirf label likhein, koi wazahat nahi.",
        },
        "optimization_seed_prompts": [
            "Diye gaye Roman Urdu matn ko parh kar in labels mein se sirf aik label likhein: [emotion, no emotion]. Sirf label likhein, koi wazahat nahi.",
            "Roman Urdu input ko dekh kar tay karein ke is mein jazbaat ka izhar hai ya nahi. Jawab mein sirf emotion ya no emotion likhein.",
            "Matn ke lehje aur mazmoon ko samajh kar [emotion, no emotion] mein se sirf aik label dein. Sirf label likhein.",
            "Roman Urdu text ko parh kar emotion detection karein. Spelling variation ko madde nazar rakhein aur sirf aik valid label dein.",
        ],
        "meta_templates": {
            "crossover": ROMAN_URDU_CROSSOVER_TEMPLATE,
            "mutation": ROMAN_URDU_MUTATION_TEMPLATE,
            "jde": ROMAN_URDU_JDE_TEMPLATE,
        },
    },
    "urdumai-emotions": {
        "task_description": "اردو جذباتی درجہ بندی۔ دیے گئے اردو متن کو پڑھ کر صرف ایک درست لیبل دینا ہے: 1، 2، 3، 4، 5، یا 6۔ لیبل میپنگ یہ ہے: 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔",
        "extraction_description": "جواب میں صرف درست لیبل لکھیں۔ پہلی درست class label کو final prediction سمجھا جائے گا: 1، 2، 3، 4، 5، 6۔ لیبل میپنگ: 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔",
        "baseline": {
            "zero-shot": "دیے گئے اردو متن کو پڑھ کر ان لیبلز میں سے صرف ایک لیبل لکھیں: [1, 2, 3, 4, 5, 6]۔ 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔ صرف لیبل لکھیں، کوئی وضاحت نہیں۔",
            "few-shot-k=4": "مندرجہ ذیل مثالوں کی بنیاد پر درجہ بندی کریں۔ ان لیبلز میں سے صرف ایک لیبل لکھیں: [1, 2, 3, 4, 5, 6]۔ 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔ صرف لیبل لکھیں، کوئی وضاحت نہیں۔",
        },
        "optimization_seed_prompts": [
            "دیے گئے اردو متن کو پڑھ کر ان لیبلز میں سے صرف ایک لیبل لکھیں: [1, 2, 3, 4, 5, 6]۔ 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔ صرف لیبل لکھیں، کوئی وضاحت نہیں۔",
            "اردو متن کو سمجھ کر درست جذباتی لیبل منتخب کریں اور صرف ایک نمبر دیں: [1, 2, 3, 4, 5, 6]۔ لیبل میپنگ: 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔",
            "متن کے مفہوم اور جذبات کو دیکھتے ہوئے [1, 2, 3, 4, 5, 6] میں سے صرف ایک درست لیبل لکھیں۔ 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔ جواب میں صرف لیبل دیں۔",
            "دیے گئے اردو جملے یا پیراگراف کی درجہ بندی کریں اور صرف ایک درست لیبل دیں: [1, 2, 3, 4, 5, 6]۔ 1=خوشی، 2=غم، 3=محبت، 4=غصہ، 5=خوف، 6=غیر جذباتی/نیوٹرل۔",
        ],
        "meta_templates": {
            "crossover": URDU_CROSSOVER_TEMPLATE,
            "mutation": URDU_MUTATION_TEMPLATE,
            "jde": URDU_JDE_TEMPLATE,
        },
    },
}


def get_prompt_assets(dataset: str) -> dict:
    return PROMPT_ASSETS[dataset]
