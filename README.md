# AI CCTV Person Detection — نظام ذكي لاكتشاف الأشخاص في كاميرات المراقبة

مشروع رؤية حاسوبية متكامل لاكتشاف الأشخاص (**Person Detection**) في صور وفيديوهات كاميرات المراقبة (**CCTV**)، مبني على معمارية **YOLO11n** ومعيار تقييم نظيف خالٍ تماماً من تسرب البيانات (**Zero Data Leakage Benchmark**)، مع واجهات ويب تفاعلية تعمل مباشرة داخل المتصفح عبر **ONNX Runtime Web**.

---

## حالة المشروع الحالية (EXP-001 Baseline — مكتمل)

تم تدريب وتقييم تجربة خط الأساس الأولى **`EXP-001-Clean-Baseline-GPU`** بنجاح على بطاقة **NVIDIA Tesla T4** في Google Colab لمدة **50 حقبة (Epochs)** بدقة إدخال **640×640**:

| مجموعة التقييم | عدد الصور | mAP@50 | mAP@50-95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Validation (Clean Split)** | 3,841 | **89.11%** | **61.25%** | 89.26% | 81.43% |
| **Independent Test (Unseen Scenes)** | 3,942 | **88.23%** | **60.54%** | 91.23% | 79.25% |

- **سرعة الاستدلال (GPU T4):** ~4.1 مللي ثانية للصورة (مناسب تماماً للمعالجة اللحظية Real-Time).
- **بنية البيانات النظيفة:** تم فصل **26,071 صورة** بناءً على معرّف المشهد الأصلي (**3,302 مشهد فريد**) بنسبة تسرب **0.00%** بين التدريب والتحقق والاختبار (انظر [`docs/CLEAN_BENCHMARK_REPORT.md`](docs/CLEAN_BENCHMARK_REPORT.md)).
- **النماذج الخفيفة الجاهزة بدون إعادة تدريب (`weights/`):**
  - **كشف الأشخاص (YOLO11n):** [`weights/EXP001_best_final.pt`](weights/EXP001_best_final.pt) (`25.36 MB`) و[`weights/EXP001_best_final.onnx`](weights/EXP001_best_final.onnx) (`10.17 MB`).
  - **كشف الوجوه (YuNet):** [`weights/face_detection_yunet_2023mar.onnx`](weights/face_detection_yunet_2023mar.onnx) (`0.22 MB` — مسبق التدريب من OpenCV Zoo).
  - **التعرّف على هوية الوجه (SFace):** [`weights/face_recognition_sface_2021dec.onnx`](weights/face_recognition_sface_2021dec.onnx) (`36.90 MB` — مسبق التدريب من OpenCV Zoo).
  - **إعادة التعرّف على مظهر الشخص (OSNet x0.25 MSMT17):** [`weights/osnet_x0_25_msmt17.onnx`](weights/osnet_x0_25_msmt17.onnx) (`0.85 MB` — مسبق التدريب، مفيد عند عدم وضوح الوجه).

---

## المميزات المضافة (بدون إعادة تدريب)

تم تطوير الحزمة البرمجية الخفيفة [`cctv_ai/`](cctv_ai/__init__.py) وأداة الأوامر [`scripts/cctv_cli.py`](scripts/cctv_cli.py) لتوفير المزايا التالية مباشرة باستخدام الاستدلال بـ **ONNX Runtime** دون الحاجة لإعادة التدريب:

1. **اكتشاف هويات الأشخاص (`cctv_ai/identity.py`):**
   - تسجيل هويات الأشخاص عبر صور مرجعية (`enroll`) وحفظ بصماتها محلياً داخل `identities/` (مستبعدة من Git للخصوصية).
   - التعرّف الأساسي عبر **الوجه (YuNet + SFace)** مع دعم **إعادة التعرّف عبر المظهر والملابس (OSNet x0.25)** كخيار ثانوي عند دوران الشخص أو بعده.
2. **تتبع الأشخاص وقفل الهوية (`cctv_ai/tracker.py`):**
   - ربط الكشوفات عبر الإطارات باستخدام **IoU + تشابه OSNet Re-ID** لإعطاء كل شخص `track_id` ثابت، مع الاحتفاظ بالهوية المتعرَّف عليها عبر الإطارات اللاحقة.
3. **مراقبة المناطق المحظورة والازدحام (`cctv_ai/zones.py`):**
   - تعريف مناطق مضلعة (Watch Zones) لإطلاق تنبيهات دخول (`intrusion`) أو تجاوز السعة (`crowd_exceeded`) مع الطوابع الزمنية.
4. **تحسين الرؤية الليلية والأشخاص الصغار (`cctv_ai/detector.py`):**
   - دعم تحسين الإضاءة المنخفضة بـ **CLAHE** وتقطيع المشهد **SAHI** (2×2) وقت الاستدلال دون تغيير أوزان النموذج.
5. **خادم FastAPI موحد وبث RTSP (`cctv_ai/server.py`):**
   - يقدم الواجهة الرسومية مباشرة على `http://localhost:8000` مع نقاط النهاية `/predict`, `/search-video`, `/analyze-video`, `/identities`, و`/identities/enroll`.

---

## التطوير القادم وخارطة الطريق (Upcoming Development & Roadmap)

- **المرحلة الحالية:** تم تفعيل **اكتشاف هويات الأشخاص** (`YuNet + SFace + OSNet x0.25`)، **التتبع**، **مراقبة المناطق**، و**خادم FastAPI** بنماذج خفيفة جاهزة بدون إعادة تدريب.
- **التطويرات القادمة (عند الحاجة):**
  - لوحة مراقبة متعددة الكاميرات (**Multi-Camera RTSP Dashboard**) وتنبيهات Telegram/Webhook.
  - سلسلة تجارب المتانة (`EXP-002` إلى `EXP-007`) الموثقة في [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) في حال الحاجة لتحسين الكشف نفسه على كاميرات ذات ظلام دامس أو تشوش شديد أو أشخاص بعيدين جداً (`P2 Head`).

---

## واجهات الويب التفاعلية (Browser Web Apps)

يحتوي المستودع على واجهتين تعملان مباشرة في المتصفح دون خادم (عبر **ONNX Runtime Web** باستخدام ملف [`weights/EXP001_best_final.onnx`](weights/EXP001_best_final.onnx)):

1. **[`ai_cctv_target_search_yolo11n.html`](ai_cctv_target_search_yolo11n.html)** — **نظام البحث عن شخص مستهدف داخل فيديو مراقبة + اختبار صورة مفردة:**
   - تحميل نموذج `.onnx` محلياً داخل المتصفح.
   - رفع صورة الشخص المستهدف + فيديو المراقبة لاستخراج جميع اللقطات والطوابع الزمنية المطابقة باستخدام `YOLO11n + Multi-Strip Visual Re-ID`.
   - يدعم التبديل لوضع **FastAPI Re-ID**، ووضع العرض التجريبي (Demo)، وتصدير التقارير بصيغ `PNG` و`JSON` و`CSV`.
2. **[`cctv_person_detector.html`](cctv_person_detector.html)** — **مختبر اختبار النموذج على الصور المفردة:**
   - فحص سريع للصور مع التحكم الفوري بعتبتي الثقة (`Confidence`) والتداخل (`IoU`) وتصدير النتائج.

---

## هيكل المشروع (Project Structure)

```text
AI_CCTV_Person_Detection/
├── ai_cctv_target_search_yolo11n.html   # واجهة الويب الرئيسية (البحث في الفيديو + اختبار الصور)
├── cctv_person_detector.html            # واجهة مختبر اختبار الصور المفردة
├── configs/                             # ملفات إعدادات البيانات والتدريب (YAML)
├── datasets/
│   └── clean_splits/manifests/          # قوائم وسجلات التقسيم النظيف (0% تسرب)
├── docs/                                # خطط التجارب وتقارير التحليل والتدقيق
├── experiments/
│   └── EXP-001-Clean-Baseline-GPU/      # نتائج وإعدادات ومنحنيات تجربة EXP-001
├── notebooks/
│   └── EXP001_Google_Colab_Pipeline.ipynb # دفتر التشغيل والتقييم الكامل على Google Colab
├── reports/
│   ├── EXP001_Final_Evaluation_Metrics.json
│   └── test_eval_plots/                 # رسوم ومنحنيات الاختبار المستقل
├── scripts/                             # سكربتات التحضير، التدقيق، التشويه، والتدريب السحابي
├── tests/                               # اختبارات الوحدة ومنع تسرب البيانات
├── cctv_ai/                             # حزمة الكشف والهويات والتتبع والمناطق وخادم FastAPI
├── weights/
│   ├── EXP001_best_final.pt             # أوزان PyTorch النهائية
│   ├── EXP001_best_final.onnx           # أوزان ONNX الجاهزة للمتصفح والإنتاج
│   ├── face_detection_yunet_2023mar.onnx
│   ├── face_recognition_sface_2021dec.onnx
│   └── osnet_x0_25_msmt17.onnx
├── requirements.txt
└── .gitignore
```

---

## البدء السريع (Quick Start)

### 1. تثبيت البيئة والمتطلبات
يتطلب المشروع **Python 3.11+** (مختبر على Python 3.14 و3.13 في Colab):

```bash
git clone https://github.com/AbdulrahmanAlmenajer/AI_CCTV_Person_Detection.git
cd AI_CCTV_Person_Detection
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. تشغيل اختبارات التحقق (Unit Tests)
```bash
python -m unittest discover -s tests -v
```

### 3. تشغيل النظام المتكامل (الواجهة + الهويات + التتبع عبر FastAPI)
```bash
python scripts/cctv_cli.py serve --port 8000
# ثم افتح المتصفح على: http://localhost:8000
```

أو عبر سطر الأوامر مباشرة (دون واجهة):
```bash
# تسجيل هوية شخص
python scripts/cctv_cli.py enroll --name "Ahmed" --image path/to/ahmed.jpg

# كشف الأشخاص والتعرف على الهويات في صورة (مع دعم --low-light و --sahi)
python scripts/cctv_cli.py predict-image --image path/to/frame.jpg --low-light --out out.jpg

# تحليل فيديو أو بث مباشر RTSP مع التتبع والهويات ومراقبة المناطق
python scripts/cctv_cli.py analyze-stream --source rtsp://user:pass@ip:554/stream --save-video tracked.mp4
```

### 4. تجربة الواجهة في المتصفح بدون خادم (ONNX المحلي)
افتح الملف [`ai_cctv_target_search_yolo11n.html`](ai_cctv_target_search_yolo11n.html) في المتصفح، ثم اختر ملف النموذج [`weights/EXP001_best_final.onnx`](weights/EXP001_best_final.onnx) وابدأ باختبار الصور أو البحث داخل الفيديوهات مباشرة.

### 5. إعادة بناء البيانات والتدريب على Google Colab
> **ملاحظة:** ملفات أرشيف الصور المضغوطة (`EXP001_Clean_Train_Val.zip` ~1.24 GB و`EXP001_Clean_Test.zip` ~220 MB) مستثناة عبر `.gitignore` لتجاوزها حد حجم ملفات GitHub.

لإعادة بناء المجموعة النظيفة أو تشغيل التدريب على GPU مجاني:
- افتح الدفتر [`notebooks/EXP001_Google_Colab_Pipeline.ipynb`](notebooks/EXP001_Google_Colab_Pipeline.ipynb) على Google Colab.
- اتبع الإرشادات في [`docs/GOOGLE_DRIVE_CLOUD_PIPELINE.md`](docs/GOOGLE_DRIVE_CLOUD_PIPELINE.md) أو استخدم خيار إعادة البناء التلقائي من Roboflow عبر `scripts/rebuild_roboflow_dataset.py` باستخدام مفتاح API الخاص بك (عبر Colab Secrets أو متغير البيئة `ROBOFLOW_API_KEY`).

---

## الوثائق والتقارير التفصيلية

- [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — خطة التجارب العلمية الكاملة (`EXP-001` إلى `EXP-007`).
- [`docs/CLEAN_BENCHMARK_REPORT.md`](docs/CLEAN_BENCHMARK_REPORT.md) — تقرير اكتشاف ومعالجة تسرب البيانات وبناء المعيار النظيف.
- [`docs/BASELINE_DATASET_ANALYSIS.md`](docs/BASELINE_DATASET_ANALYSIS.md) — التحليل الإحصائي لمجموعة البيانات الأساسية.
- [`docs/GOOGLE_DRIVE_CLOUD_PIPELINE.md`](docs/GOOGLE_DRIVE_CLOUD_PIPELINE.md) — هندسة خط التدريب السحابي على Google Drive وColab.
- [`docs/COLAB_DEPLOYMENT_READINESS_REPORT.md`](docs/COLAB_DEPLOYMENT_READINESS_REPORT.md) — تقرير جاهزية النشر والتشغيل السحابي.

---

## التراخيص وملاحظات الاستخدام

- **أوزان YOLO11 / Ultralytics:** تخضع لترخيص **AGPL-3.0** (مع توفر ترخيص Enterprise تجاري من Ultralytics). راجع [وثائق Ultralytics](https://docs.ultralytics.com/models/yolo11/) قبل الاستخدام التجاري.
- **مجموعة بيانات CCTV Persons (Roboflow):** منشورة بترخيص **CC BY 4.0** (`car-vision/cctv-persons`).
- **الاستخدام المسؤول:** يُستخدم هذا النظام لأغراض البحث والتطوير والمراقبة الأمنية المصرح بها فقط، ومع إضافة ميزة اكتشاف الهويات مستقبلاً يجب الالتزام بقوانين الخصوصية وحماية البيانات المعمول بها.
