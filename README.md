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
- **الأوزان النهائية الجاهزة:**
  - PyTorch: [`weights/EXP001_best_final.pt`](weights/EXP001_best_final.pt) (25.36 MB)
  - ONNX: [`weights/EXP001_best_final.onnx`](weights/EXP001_best_final.onnx) (10.17 MB — opset 12)

### منحنيات التدريب والاختبار

![نتائج تدريب EXP-001](experiments/EXP-001-Clean-Baseline-GPU/results.png)

<details>
<summary>عرض منحنيات التقييم المستقل (Precision-Recall و Confusion Matrix)</summary>

| منحنى Precision-Recall | مصفوفة الالتباس المطبّعة |
| :---: | :---: |
| ![BoxPR Curve](reports/test_eval_plots/BoxPR_curve.png) | ![Confusion Matrix](reports/test_eval_plots/confusion_matrix_normalized.png) |

</details>

---

## التطوير القادم وخارطة الطريق (Upcoming Development & Roadmap)

> [!IMPORTANT]
> **التركيز الأساسي للتطوير القادم:**
> يقتصر الإصدار الحالي على **اكتشاف وجود الأشخاص وتحديد مواقعهم (`person`)** مع مطابقة بصرية أولية في الواجهة المحلية، وسيركّز **التطوير القادم مباشرة على اكتشاف هويات الأشخاص (Person Identification & Re-Identification)** إلى جانب استكمال المزايا المتقدمة وتجارب المتانة المخطط لها.

### 1. اكتشاف هويات الأشخاص (Person Identification & Re-ID) — *الأولوية القادمة*
- **التعرّف على الوجوه (Face Recognition):** دمج نماذج مثل **InsightFace / ArcFace** لاستخراج بصمات الوجوه ومطابقتها مع قاعدة بيانات الأشخاص المصرح لهم أو المطلوب البحث عنهم.
- **إعادة التعرّف على الأشخاص عبر الكاميرات (Person Re-Identification):** دمج نماذج تمثيل المظهر العميقة (**OpenCLIP / OSNet**) لتتبع ومطابقة الشخص نفسه عبر زوايا وإضاءات وكاميرات مختلفة حتى عند عدم وضوح الوجه.
- **خادم FastAPI للإنتاج:** بناء وتفعيل خادم بايثون خلفي (`/predict`, `/search-video`, `/identify`) يربط نموذج الكشف `YOLO11n` بمحرك استخراج الهويات وحفظ السجلات الزمنية.

### 2. باقي المميزات المخطط إضافتها
- **تتبع الأشخاص عبر الإطارات (Multi-Object Tracking):** دمج خوارزميات **ByteTrack / BoT-SORT** لتخصيص معرّف مسار ثابت (`Track ID`) لكل شخص، وحساب أوقات الدخول والخروج والبقاء.
- **دعم البث المباشر RTSP والتنبيهات الفورية:** ربط النظام بكاميرات IP/CCTV الحية عبر بروتوكول **RTSP** مع إطلاق تنبيهات فورية عند رصد أشخاص في مناطق محظورة أو مطابقة هوية محددة.
- **سلسلة تجارب المتانة (`EXP-002` إلى `EXP-007`) الموثقة في [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md):**
  - `EXP-002`: مقاومة تشوش الحركة والتشوش الغاوسي (`Motion & Gaussian Blur`).
  - `EXP-003`: التكيف مع الكاميرات منخفضة الدقة والتدريب متعدد المقاييس (`Multi-Scale Training`).
  - `EXP-004`: التصوير الليلي والإضاءة الضعيفة وكاميرات الأشعة تحت الحمراء (`Low-Light / IR`).
  - `EXP-005`: مقاومة تشوهات ضغط الفيديو والشبكات الضعيفة (`JPEG / H.264 Artifacts`).
  - `EXP-006`: الدمج الشامل لبيئات المراقبة القاسية (`Mixed Adverse CCTV Environment`).
  - `EXP-007`: تحسين كشف الأشخاص الصغار والبعيدين جداً عبر إضافة رأس كشف **P2** وتقنية **SAHI**.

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
├── weights/
│   ├── EXP001_best_final.pt             # أوزان PyTorch النهائية
│   └── EXP001_best_final.onnx           # أوزان ONNX الجاهزة للمتصفح والإنتاج
├── requirements.txt
└── .gitignore
```

---

## البدء السريع (Quick Start)

### 1. تثبيت البيئة والمتطلبات
يتطلب المشروع **Python 3.11+** (مختبر على Python 3.14 و3.13 في Colab):

```bash
git clone <YOUR_GITHUB_REPO_URL>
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

### 3. الاستدلال باستخدام النموذج المدرّب (`EXP001_best_final.pt`)
```bash
python scripts/run.py predict --model weights/EXP001_best_final.pt --source path/to/video_or_image.mp4 --conf 0.25
```

### 4. تجربة الواجهة الرسومية في المتصفح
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
