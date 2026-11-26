# مراجعة تجهيز COCO train2017 وval2017

## حالة التجهيز الفعلية

لم توجد ملفات ZIP محلية تحت `datasets/raw/coco2017` وقت المراجعة، لذلك لم ينفذ استيراد COCO فعلي. جرى التحقق من الأدوات باستخدام أرشيفات وصور اصطناعية محلية فقط. مجلدات `datasets/processed/images` و`labels` موجودة، لكن لا تظهر بها ملفات صور أو وسوم.

## قرارات الفصل

- يقبل المستورد أرشيفات صور منفصلة لـ `train2017.zip` و`val2017.zip` وأرشيف التعليقات الرسمي `annotations_trainval2017.zip`.
- يقرأ لكل مجموعة ملف التعليقات المطابق (`instances_train2017.json` أو `instances_val2017.json`)، ويختار عينة محدودة ببذرة ثابتة. الافتراضات 1,000 صورة تدريب و300 صورة تحقق.
- يستخرج صور العينة المختارة فقط، والتعليقين المطابقين، إلى `datasets/raw/coco2017/images/{train2017,val2017}` و`annotations/annotations/`.
- يقارن الملفات المختارة بأسماء `file_name` في التعليقات، ويرفض الصور المنتمية لمسار المجموعة الخطأ أو الملفات المتعارضة.
- يحول `prepare_coco.py` المصدر `train2017` إلى `processed/images/train` و`labels/train` حصراً، و`val2017` إلى `val` حصراً. لا تُنسخ صور التحقق إلى التدريب. لا ينشأ تقسيم test من COCO هنا.
- يحتفظ بفئة `person` وحدها، ويحول صندوق COCO `[x,y,w,h]` إلى YOLO بعد القص للحدود. الصناديق غير الصالحة أو صفرية المساحة تستبعد وتُسجل.
- تعرض مرحلتا الاستيراد والتجهيز المساحة المطلوبة والمتاحة في `--dry-run`. لا يُستبدل أي مجلد موجود.
- التحقق يشمل CRC ومسارات traversal والروابط الرمزية وحدود حجم وفك الضغط وعدد أعضاء ZIP والمساحة.

## التقارير والمعاينات

بعد التجهيز الفعلي، تنتج الملفات `reports/dataset_statistics/summary.json` و`summary.csv` و`dataset_report.md`، إضافةً إلى معاينات مرسوم عليها الوسوم تحت `preview/`. تشمل الإحصاءات أعداد الصور الإيجابية والسلبية والصناديق وتوزيع مساحة الصندوق حسب نسبة مساحة الصورة، وتفاصيل الصور والتعليقات غير الصالحة لكل مصدر.

## أوامر PowerShell عند توفر الأرشيفات

ابدأ بفحص عينة صغيرة، ثم راجع المساحة وملفات الخطة. لا تُزل `--dry-run` حتى توافق على الأرقام:

```powershell
python scripts/import_coco_zip.py --train-images C:\data\train2017.zip --val-images C:\data\val2017.zip --annotations C:\data\annotations_trainval2017.zip --train-limit 1000 --val-limit 300 --seed 42 --dry-run
python scripts/import_coco_zip.py --train-images C:\data\train2017.zip --val-images C:\data\val2017.zip --annotations C:\data\annotations_trainval2017.zip --train-limit 1000 --val-limit 300 --seed 42
python scripts/prepare_coco.py --train-limit 1000 --val-limit 300 --seed 42 --dry-run
python scripts/prepare_coco.py --train-limit 1000 --val-limit 300 --seed 42
```

لا تستخدم أرشيفات من مرايا غير رسمية، ولا تعطّل TLS. يمكن تمرير قيم SHA-256 الموثقة عبر الخيارات المقابلة للأرشيفات. لا تشغّل `scripts/run.py train` قبل مراجعة تقارير البيانات والمعاينات.
