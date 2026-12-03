# ابدأ هنا — ESHARA

## تشغيل سريع على Windows

1. فك ضغط `ESHARA-AI-PLUS.zip`.
2. افتح مجلد `ESHARA-AI-PLUS`.
3. شغّل `start.bat`.
4. اترك نافذة الطرفية مفتوحة، وافتح الموقع من المتصفح على `http://127.0.0.1:8000`.
5. تحتاج اتصال إنترنت في أول مرة لتحميل محرك MediaPipe وملف نموذج اليد.

## تثبيت كتطبيق على الهاتف

انشر المشروع على GitHub Pages أولًا، ثم افتح رابط HTTPS من Chrome على Android واختر Install app / Add to Home Screen. على iPhone افتح الرابط في Safari ثم Share → Add to Home Screen. هذه نسخة PWA وليست ملف APK.

## نشر GitHub

ارفع **محتويات** هذا المجلد إلى جذر مستودع GitHub، بما في ذلك `.github` و`.nojekyll`. اختر GitHub Actions مصدرًا للنشر من Settings → Pages. على خطة GitHub Free، اجعل المستودع عامًا حتى تستخدم GitHub Pages مجانًا. سير العمل يشغّل الاختبارات أولًا ثم ينشر الموقع.

## اختبارات الكود

إذا كان Node.js مثبتًا، نفّذ من هذا المجلد:

```bash
npm test
npm run check
```

لا توجد حاجة إلى `npm install`؛ المشروع لا يستخدم اعتماديات npm في الاختبارات.

## قبل عرضه للجنة

اقرأ `docs/PRESENTATION-GUIDE_AR.md` و`README_AR.md`. سجّل عينات حقيقية من إشارات موثقة، واختبرها على أشخاص وبيئات مختلفة بموافقتهم. القوالب اللغوية الفارغة لا تعني أن التطبيق يترجم تلك اللغات.
