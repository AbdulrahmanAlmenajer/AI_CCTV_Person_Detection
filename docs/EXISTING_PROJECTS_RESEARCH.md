# تحليل ومراجعة المشاريع والأبحاث المشابهة
## Existing Projects & Literature Research: AI CCTV Person Detection

---

### 1. مقدمة وخلفية علمية

يعد اكتشاف الأشخاص في كاميرات المراقبة (**CCTV Person Detection**) من أكثر المسائل تحدياً في مجال الرؤية الحاسوبية (**Computer Vision**) والتعلم العميق (**Deep Learning**). تختلف تغذية كاميرات المراقبة جذرياً عن مجموعات البيانات القياسية المنسقة مثل MS COCO وPascal VOC للأسباب الآتية:

1. **التقاط بزوايا علوية حادة (High-Angle Perspective):** تسبب تشوهاً هندسياً (Foreshortening) وحجباً ذاتياً (Self-Occlusion).
2. **الأشخاص الصغار والبعيدون (Small & Distant Objects):** تظهر أجساد الأشخاص بأبعاد بكسلية متناهية الصغر (أقل من 32×32 بكسل أو حتى 15×15 بكسل)، مما يؤدي إلى تلاشي المعالم الدلالية (Semantic Features) خلال عمليات الـ Pooling وعمليات التخفيض المكاني (Spatial Downsampling) للشبكات العميقة.
3. **تدهور الصورة وتشويهها (Surveillance Degradations):**
   - **تشوش الحركة (Motion Blur):** ناتج عن سرعة حركة الشخص وانخفاض سرعة الغالق (Shutter Speed) في الإضاءة الضعيفة.
   - **انخفاض الإضاءة والتصوير الليلي (Low-Light & Night Vision):** ضوضاء حسية عالية (Sensor Noise / Poisson-Gaussian Noise) وفقدان تباين الحواف والألوان.
   - **ضغط الفيديو القاسي (JPEG / H.264 / H.265 Compression Artifacts):** تشوهات في كتل التشفير (Macroblocking) تضيع التفاصيل الدقيقة للأجسام البعيدة.
   - **انخفاض الدقة البصرية (Low Optical Resolution):** تدفقات بدقة منخفضة لنقل البث الشبكي RTSP بنطاق ترددي محدود.

---

### 2. الفحص المعمق للمستودعات الثلاثة المحددة

#### المستودع الأول: `alishbanoorworksite/Blurred-person-detection-Yolov8`
- **الرابط:** [https://github.com/alishbanoorworksite/Blurred-person-detection-Yolov8](https://github.com/alishbanoorworksite/Blurred-person-detection-Yolov8)
- **المجال والتخصص:** اكتشاف الأشخاص المشوشين أو تطبيق الخصوصية التلقائية عبر طمس الأشخاص (Privacy Anonymization / Blurring Pipeline).
- **المنهجية الفنية المستخلصة:**
  - يعتمد المشروع على معمارية **YOLOv8** لاكتشاف الأشخاص (فئة `person`، الفئة رقم 0 في COCO)، ثم عزل صندوق الإحاطة (Bounding Box ROI) وتطبيق مرشحات Gaussian Blur أو Pixelation لإخفاء الهوية.
  - على الجانب العكسي (الكشف عن الأشخاص المشوشين): يوضح المشروع أن نماذج YOLOv8 المدربة على صور واضحة تفقد الدقة بنسبة تزيد عن **30%** عندما تكون أهداف الكشف نفسها مموهة أو مشوشة بسبب الحركة؛ حيث تعتمد طبقات الالتفاف (Convolutions) في YOLO على التدرجات الحادة (Sharp Gradients) للرأس والكتفين، والتي تنعدم عند حدوث الـ Blur.
- **الترخيص والمصدر:** كود مفتوح المصدر (MIT / Apache License)، يعتمد على مكتبة Ultralytics الرسمية.
- **الدروس المستفادة لمشروعنا:**
  - لا يمكن الاكتفاء بنموذج قياسي للكشف عن أهداف مشوشة ما لم يتم تضمين **Gaussian Blur وMotion Blur** كجزء لا يتجزأ من أنابيب زيادة البيانات (Data Augmentation).
  - التحقق من حساسية النموذج للأشخاص المموهين بحركة سريعة أمام الكاميرا.

---

#### المستودع الثاني: `HugoOchoaGonzalez/adverse-cctv-person-detection`
- **الرابط:** [https://github.com/HugoOchoaGonzalez/adverse-cctv-person-detection](https://github.com/HugoOchoaGonzalez/adverse-cctv-person-detection)
- **عنوان البحث والتجربة:**
  > *"Six-model comparison: does Stable Diffusion + LoRA synthetic data improve person detection in adverse CCTV conditions — and does it survive a domain shift?"*
- **المنهجية والتصميم التجريبي:**
  - مقارنة بين 6 نماذج كشف (YOLOv8, RT-DETR, Faster R-CNN, etc.) لاختبار مدى فائدة توليد بيانات اصطناعية تحاكي ظروف المراقبة القاسية (Adverse CCTV Conditions) باستخدام **Stable Diffusion مدمجاً مع تقنية LoRA**.
  - محاكاة سيناريوهات: الطقس السيئ، الإضاءة الليلية، الانعكاسات، والتشويش البصري.
  - تقييم أثر **Domain Shift** (الانتقال من بيئة تدريب اصطناعية إلى كاميرات مراقبة حقيقية).
- **النتائج المنشورة والموثقة:**
  - البيانات الاصطناعية التوليدية ترفع قدرة النموذج على اكتشاف الأشخاص في ظروف محددة بنسبة ضئيلة، لكنها تعاني من انخفاض حاد في الدقة (Domain Collapse / False Positives) عند تطبيقها على كاميرات مراقبة حقيقية بزوايا مختلفة تماماً عما رأته شبكة التوليد.
  - **النتيجة العلمية:** التعزيز الرياضي الفيزيائي المدروس للصور الحقيقية (Degradation Augmentation: Noise, Blur, Low-light curves) أفضل بكثير وأكثر استقراراً من توليد صور اصطناعية بالكامل عبر Diffusion Models.
- **الترخيص والاستخدام:** رخصة بحثية (Research / Educational License).

---

#### المستودع الثالث: `michallaufer/Robust-Human-Detection-and-Pose-Estimation-Under-Surveillance-Camera-Degradation`
- **الرابط:** [https://github.com/michallaufer/Robust-Human-Detection-and-Pose-Estimation-Under-Surveillance-Camera-Degradation](https://github.com/michallaufer/Robust-Human-Detection-and-Pose-Estimation-Under-Surveillance-Camera-Degradation)
- **المجال والتخصص:** الكشف المتين عن البشر وتقدير الوضعيات (Robust Human Detection & Pose Estimation) تحت تدهور تغذية كاميرات المراقبة.
- **محاور العمل الفني:**
  - دراسة تفكك النماذج العصبية تحت تأثير:
    1. **التخفيض الشديد في الدقة (Severe Downsampling):** محاكاة كاميرات 360p وCIF (352×288) وQCIF (176×144).
    2. **ضوضاء المستشعر الليلي (Sensor Noise / Poisson Noise):** تشويش الصورة عند رفع حساسية ISO في الكاميرات المظلمة.
    3. **الضغط العالي للفيديو (Video Codec Macroblocking):** فقدان معالم الأطراف بسبب ضغط H.264/JPEG.
- **النتائج العلمية المنشورة:**
  - شبكات الكشف عن الأجسام تفقد ما بين **25% إلى 45%** من مقياس $mAP_{50-95}$ بمجرد هبوط دقة الشخص إلى أقل من 20 بكسل.
  - تقنيات استعادة الصورة الكلاسيكية (Pre-processing Restoration / Denoising / Super-Resolution) تضيف زمناً تأخيرياً كبيراً (Latency Penalty) يمنع التشغيل اللحظي (Real-Time RTSP Stream)، وقد تتسبب أحياناً في هلوسة معالم زائفة (Hallucinated Artifacts).
  - الحل الأفضل عملياً هو **Multi-Scale Training مدمجاً مع تمثيل الميزات الضحلة (Shallow High-Resolution Feature Maps)**.

---

### 3. مسح الأبحاث والمشاريع الرائدة في المنصات العالمية

قمنا بمسح واسع عبر **Papers with Code, ArXiv, GitHub, Kaggle, Roboflow Universe, Hugging Face**:

| المجال / التحدي | أحدث الحلول والتقنيات (State-of-the-Art) | النتائج والتأثير المقارن | المرجع / المصدر |
|---|---|---|---|
| **Small Person Detection** | إضافة طبقة كشف عالية الدقة **P2 Layer** (بخطوة Stride=4) داخل رأس YOLO، إلى جانب **BiFPN** أو **ASF-YOLO**. | زيادة $mAP_{small}$ بنسبة تتراوح بين **+4.8% إلى +8.5%** مقارنة برأس YOLO التقليدي (الذي يبدأ من P3 بخطوة Stride=8). | *MDPI Sensors 2024 / IEEE Access 2023* |
| **Inference on High-Res CCTV** | تقنية **SAHI (Slicing Aided Hyper Inference)** لتقطيع إطارات المراقبة الكبيرة (1080p / 4K) إلى شرائح متداخلة ومعالجتها بالدقة الأصلية ثم دمج النتائج بـ NMS. | رفع استدعاء الأشخاص البعيدين (**Recall**) بنسبة تتجاوز **+15% إلى +22%**، مع كلفة حسابية إضافية (تتطلب تحسين زمن المعالجة). | *Akyon et al., SAHI (IEEE ICIP 2022)* |
| **Motion & Optical Blur** | استخدام **Albumentations MotionBlur** بمصفوفات اتجاهية عشوائية (Random Directional Kernels) تتراوح بين 5 إلى 15 بكسل أثناء التدريب. | النموذج يكتسب مناعة ضد فقدان الحواف ويحافظ على $mAP_{50}$ عند تراجع سرعة الغالق. | *Ultralytics YOLO Augmentation Research* |
| **Low-Light / Night Surveillance** | استخدام **Zero-DCE (Zero-Reference Deep Curve Estimation)** أو خوارزمية **CLAHE** كتعزيز إحصائي، بالإضافة لـ Random Gamma وPoisson Noise. | تحسين التعرف على الأشخاص في الإضاءة الخافتة دون الحاجة لبيانات ليلية مزدوجة (Paired Low-Light Data). | *CVPR 2020 / TPAMI 2021* |
| **Compression & Low Bitrate** | محاكاة ضغط JPEG بجودة متغيرة تتراوح بين 20 إلى 60 في خط أنابيب التدريب. | منع النموذج من الخلط بين تشوهات الضغط المربعي (Blockiness) وخلفيات المشهد. | *Robust Vision Challenge Benchmarks* |

---

### 4. تحليل المقارنات المعمارية لأنظمة الكشف في CCTV

```
+-----------------------------------------------------------------------------------+
|                        مقارنة المعماريات لتطبيقات المراقبة اللحظية                |
+-------------------+---------------+------------------+----------------+-----------+
| المعمارية         | دقة الأجسام   | استهلاك الذاكرة  | معدل الإطارات  | الملاءمة  |
| (Architecture)    | الصغيرة mAP_s | (GPU VRAM)       | (FPS على RTSP) | للـ CCTV  |
+-------------------+---------------+------------------+----------------+-----------+
| YOLO11n / YOLO26n | متوسطة        | منخفض جداً (~2GB)| فائق (>90 FPS) | ممتاز جداً|
| YOLO11s / YOLO26s | جيدة جداً     | منخفض (~4GB)     | عالي (>60 FPS) | الخيار الأفضل|
| YOLO11 + P2 Head  | ممتازة للأجسام| متوسط (~5GB)     | جيد (~45 FPS)  | مثالي للكاميرات|
| (High-Res 160x160)| البعيدة       |                  |                | المرتفعة  |
| RT-DETR-L         | عالية جداً    | عالي (~8GB)      | متوسط (~30 FPS)| غير مناسب |
| (Transformer)     |               |                  |                | للأجهزة الطرفية|
| Faster R-CNN      | جيدة          | عالي (~6GB)      | بطيء (<15 FPS) | غير ملائم |
| (Two-Stage)       |               |                  |                | للبث المباشر|
+-------------------+---------------+------------------+----------------+-----------+
```

---

### 5. الخلاصة والرؤية الهندسية المستفادة

1. **لا تعتمد على بيانات نظيفة لتقييم CCTV:** النماذج التي تحقق 90% mAP على COCO تتهاوى إلى أقل من 50% على كاميرات المراقبة الحقيقية بسبب اختلاف زاوية التصوير ودرجة التشويش وحجم الأشخاص.
2. **الجمع بين Multi-Scale Training ومعمارية P2:** الحل الأكثر كفاءة لاكتشاف الأشخاص الصغار دون التضحية بالسرعة اللحظية للكاميرات المباشرة.
3. **تطبيق المحاكاة الفيزيائية للتدهور (Degradation-Aware Training):** تدريب النموذج على مزيج من صور منخفضة الدقة، مضغوطة بـ JPEG، ومعالجة بتشوش الحركة والإضاءة الليلية يجعله معمماً وقوياً (Domain-Generalizable).
