# 🌿 Bitki Yaprağı Hastalığı Tespiti ve Açıklanabilir Karar Destek Sistemi

> **Derin Öğrenme Dönem Projesi**  
> PlantVillage veri seti üzerinde üç farklı CNN mimarisiyle bitki yaprağı sınıflandırma ve Grad-CAM ile görsel açıklama.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-orange?logo=gradio)](https://www.gradio.app/)

## 📌 Proje Hakkında

Bu projenin amacı, bitki yaprağı görüntülerinden bitki türünü ve olası hastalık durumunu otomatik olarak tahmin eden, aynı zamanda modelin tahmin sırasında görüntünün hangi bölgelerine odaklandığını **Grad-CAM** ısı haritalarıyla gösteren bir karar destek prototipi geliştirmektir.

Çalışmada PlantVillage veri setinin biber, patates ve domates yapraklarını içeren 15 sınıflı alt kümesi kullanılmıştır. Sıfırdan eğitilen **CustomCNN** modeli, ImageNet üzerinde önceden eğitilmiş **MobileNetV2** ve **ResNet50** mimarileriyle aynı veri ayrımı üzerinde karşılaştırılmıştır. Kullanıcının görüntü yükleyebildiği, modeller arasında geçiş yapabildiği ve tahmin sonuçlarını Grad-CAM görselleştirmesiyle inceleyebildiği bir **Gradio** arayüzü de geliştirilmiştir.

> **Önemli not:** Bu uygulama bir ön değerlendirme ve karar destek prototipidir; uzman bitki patolojisi incelemesinin veya laboratuvar testlerinin yerine geçmez. Kontrollü veri setinde elde edilen yüksek sonuçlar, gerçek tarla koşullarında aynı başarının sağlanacağını garanti etmez.

## ✨ Temel Özellikler

- 3 bitki türü ve toplam 15 sınıf için görüntü sınıflandırma.
- Üç model arasında karşılaştırma ve canlı model seçimi: CustomCNN, MobileNetV2 ve ResNet50.
- Görüntü başına en yüksek olasılığa sahip **Top-3 tahminin** gösterilmesi.
- Hastalık/sınıf adlarının Türkçe ve İngilizce sunulması.
- Tahmin süresinin milisaniye cinsinden gösterilmesi.
- Grad-CAM ısı haritasıyla modelin sınıf tahminine katkıda bulunan görüntü bölgelerinin görselleştirilmesi.
- En yüksek tahmin olasılığı **%60'ın altında** olduğunda düşük güven uyarısı.
- Sınıf dengesizliğini dikkate alan eğitim ve Macro-F1 odaklı model seçimi.

## 🗂️ Veri Seti

Projede PlantVillage veri setinin aşağıdaki özelliklere sahip bir alt kümesi kullanılmıştır:

| Özellik | Değer |
|---|---:|
| Toplam görüntü | **20.638** |
| Bitki türü | **3** |
| Sınıf sayısı | **15** |
| Girdi biçimi | RGB |
| Model girdi boyutu | 224 × 224 piksel |
| Eğitim / doğrulama / test | %80 / %10 / %10 |
| Rastgelelik tohumu | `42` |

### Sınıflar

| Bitki | Sınıflar |
|---|---|
| **Biber** | Bakteriyel leke, Sağlıklı |
| **Patates** | Erken yanıklık, Geç yanıklık, Sağlıklı |
| **Domates** | Bakteriyel leke, Erken yanıklık, Geç yanıklık, Yaprak küfü, Septoria yaprak lekesi, İki noktalı kırmızıörümcek, Hedef leke, Sarı yaprak kıvırcıklığı virüsü, Domates mozaik virüsü, Sağlıklı |

Veri setinde sınıflar arasında yaklaşık **21,1 kat** örnek sayısı farkı bulunmaktadır. En küçük sınıf sağlıklı patates (152 görüntü), en büyük sınıf ise domates sarı yaprak kıvırcıklığı virüsüdür (3.208 görüntü).

### Veri bölünmesi

Veriler, sınıf oranlarını korumak amacıyla `seed=42` kullanılarak katmanlı (stratified) biçimde ayrılmıştır. Aynı görselin birden fazla alt kümeye düşmesini önlemek için küme kesişim kontrolleri uygulanmıştır.

| Küme | Görüntü sayısı | Oran |
|---|---:|---:|
| Eğitim | 16.510 | %80 |
| Doğrulama | 2.064 | %10 |
| Test | 2.064 | %10 |

## 🧪 Ön İşleme ve Eğitim Yaklaşımı

- Görüntüler RGB biçiminde okunup **224 × 224** boyutuna yeniden ölçeklendirilmiştir.
- ImageNet kanal ortalaması `(0.485, 0.456, 0.406)` ve standart sapması `(0.229, 0.224, 0.225)` ile normalizasyon yapılmıştır.
- Veri artırma yalnızca eğitim kümesine uygulanmıştır: yatay/dikey çevirme, ±15° döndürme ve parlaklık, kontrast, doygunluk değişimleri.
- Sınıf dengesizliği için eğitim kümesinin sınıf frekanslarından türetilen, ters karekök frekansıyla orantılı ve ortalaması 1 olacak biçimde normalize edilmiş sınıf ağırlıkları kullanılmıştır.
- Kayıp fonksiyonu: ağırlıklı Cross-Entropy ve `label_smoothing=0.05`.
- Optimizasyon: AdamW, `weight_decay=1e-4`, `batch_size=64`.
- Öğrenme oranı planlayıcısı: `CosineAnnealingLR`, `eta_min=1e-6`.
- En iyi model ağırlıkları doğrulama kümesindeki **Macro-F1** değerine göre seçilmiştir.
- Eğitim sırasında NVIDIA Tesla T4 üzerinde otomatik karma hassasiyet (AMP) kullanılmıştır.

## 🧠 Kullanılan Modeller

| Model | Yaklaşım | Parametre sayısı | Ağırlık dosyası boyutu |
|---|---|---:|---:|
| **CustomCNN** | Sıfırdan eğitilen özel CNN | 1,21 M | 4,63 MB |
| **MobileNetV2** | ImageNet-1K ön-eğitimli, hafif mimari | 2,24 M | 8,79 MB |
| **ResNet50** | ImageNet-1K ön-eğitimli, artık bağlantılı derin ağ | 23,54 M | 90,10 MB |

**CustomCNN:** Dört evrişim bloğundan oluşur. Bloklardaki kanal sayıları sırasıyla 32, 64, 128 ve 256'dır. Evrişim katmanlarını Batch Normalization, ReLU ve Max Pooling izler. Sınıflandırıcı bölümünde Adaptive Average Pooling ve Dropout katmanları bulunur.

**MobileNetV2:** Ters artık bloklar ve derinlik-ayrılabilir evrişimler kullanarak daha düşük parametre ve bellek maliyetiyle sınıflandırma yapmayı hedefler.

**ResNet50:** Artık (skip) bağlantılar kullanan 50 katmanlı mimaridir. Daha yüksek parametre kapasitesiyle derin özellik temsilleri öğrenir.

## 📊 Deneysel Sonuçlar

Aşağıdaki metrikler, raporda belirtilen **2.064 görüntülük test kümesi** üzerinde elde edilmiştir.

| Model | Test doğruluğu | Test Macro-F1 | Test Weighted-F1 | Parametre | Çıkarım süresi |
|---|---:|---:|---:|---:|---:|
| **MobileNetV2** | **%99,81** | **0,9973** | 0,9981 | 2,24 M | **1,74 ms/görsel** |
| ResNet50 | %99,66 | 0,9970 | 0,9966 | 23,54 M | 1,97 ms/görsel |
| CustomCNN | %98,98 | 0,9892 | 0,9898 | 1,21 M | 16,77 ms/görsel |

Bu deney koşullarında en yüksek test doğruluğu ve Macro-F1 değeri MobileNetV2 ile elde edilmiştir. MobileNetV2, ResNet50'ye yakın sınıflandırma başarımını daha düşük parametre ve model boyutuyla sunmuştur. Sonuçlar yalnızca kullanılan veri bölünmesi ve eğitim koşulları için geçerlidir; farklı veri kümeleri veya saha koşulları için doğrudan genellenmemelidir.

### Hata analizi

MobileNetV2 test kümesindeki 2.064 görüntünün 2.060'ını doğru sınıflandırmış, 4 görüntüde hata yapmıştır. Rapordaki incelemeye göre bu hatalar domates hastalıkları arasındaki görsel benzerliklerle, özellikle erken yanıklık, geç yanıklık ve hedef leke sınıflarındaki sınır örneklerle ilişkilidir.

## 🔍 Grad-CAM ile Açıklanabilirlik

Grad-CAM (Gradient-weighted Class Activation Mapping), modelin belirli bir sınıfa yönelik tahmininde görüntünün hangi bölgelerinin daha etkili olduğunu ısı haritası biçiminde gösterir. Projede her modelin son evrişim katmanından alınan özellik haritaları üzerinden Grad-CAM çıktıları üretilmiştir.

- Sıcak renkli bölgeler, ilgili sınıf skoruna daha fazla katkı sağlayan alanları temsil eder.
- Isı haritası, modelin görüntüde nereye odaklandığı hakkında yorum yapmaya yardımcı olur.
- Grad-CAM kesin lezyon sınırı veya piksel seviyesinde segmentasyon üretmez.
- Isı haritası tek başına model tahmininin doğru olduğunu kanıtlamaz.

## 🖥️ Gradio Demo

Gradio arayüzünde kullanıcı bir yaprak görüntüsü yükleyebilir, kullanılacak modeli seçebilir ve aşağıdaki çıktıları inceleyebilir:

1. En yüksek olasılığa sahip üç sınıf (Top-3).
2. Tahmin edilen sınıfın Türkçe ve İngilizce adı.
3. Sınıf olasılıkları ve çıkarım süresi.
4. İlgili tahmine ait Grad-CAM ısı haritası.
5. En yüksek tahmin olasılığı %60'ın altındaysa düşük güven uyarısı.

### Uygulamayı çalıştırma

Depoyu klonlayın ve proje dizinine geçin:

```bash
git clone https://github.com/ahmeteyibil/deep-learning-project.git
cd deep-learning-project
```

Sanal ortam oluşturup etkinleştirin:

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Gradio demosunun temel bağımlılıklarını kurun:

```bash
python -m pip install --upgrade pip
pip install torch torchvision gradio numpy pillow
```

> **Not:** Depo kök dizininde `requirements.txt` dosyası görünmediğinden sabitlenmiş paket sürümleri bulunmamaktadır. Eğitim ve analiz notebook'ları ek kütüphanelere ihtiyaç duyabilir. CUDA kullanacaksanız PyTorch kurulumunu sisteminizin CUDA sürümüne uygun seçin.

Demo, proje sunumunda belirtilen giriş dosyası üzerinden başlatılır:

```bash
python demo/app.py
```

Uygulama varsayılan olarak `demo/checkpoints/` klasöründeki `.pt` model dosyalarını arar. Üç modelin de arayüzde kullanılabilmesi için eğitimden elde edilen checkpoint dosyalarını aşağıdaki yapıya yerleştirin:

```text
demo/
├── app.py
├── checkpoints/
│   ├── ResNet50_best.pt
│   ├── MobileNetV2_best.pt
│   └── CustomCNN_best.pt
└── examples/        # İsteğe bağlı örnek yaprak görselleri
```

Farklı bir checkpoint klasörü kullanmak veya portu değiştirmek için:

```bash
python demo/app.py --ckpt-dir /path/to/checkpoints --port 7860
```

Uygulama varsayılan olarak yerel makinede `127.0.0.1:7860` adresinde açılır.

## 📁 Depo Yapısı

GitHub deposunun kök dizininde görünen yapı:

```text
deep-learning-project/
├── demo/       # Gradio demo uygulaması
├── outputs/    # Proje çıktıları ve sonuç dosyaları
├── rapor/      # Teknik rapor
├── sunum/      # Proje sunumu
└── README.md   # Proje dokümantasyonu
```

Teknik raporda deneylerin; veri keşfi ve bölünme, model eğitimi/hata analizi, sonuç tabloları ve görselleştirmeler olarak düzenlendiği belirtilmektedir. Depodaki klasör ve dosya adları güncellendikçe bu bölüm de güncellenmelidir.

## ⚠️ Sınırlılıklar ve Gelecek Çalışmalar

- **Alan kayması (domain shift):** PlantVillage görüntüleri kontrollü çekim koşullarından gelir. Gerçek tarla ortamındaki arka plan, gölge, ışık değişimleri ve birden fazla yaprak içeren fotoğraflarda performans düşebilir.
- **Benzer hastalık belirtileri:** Özellikle domates erken yanıklık ve geç yanıklık gibi görsel olarak benzer sınıflar karışabilir.
- **Güven skoru:** Yüksek olasılık, tahminin kesinlikle doğru olduğu anlamına gelmez. %60 eşiği yalnızca kullanıcıya yönelik bir uyarı mekanizmasıdır; güvenilirlik kalibrasyonu yerine geçmez.
- **Dış doğrulama:** Gerçek saha koşullarında kullanılmadan önce PlantDoc gibi saha veri kümeleriyle ek test ve doğrulama yapılmalıdır.
- **Mobil dağıtım:** MobileNetV2 modelinin ONNX veya TensorFlow Lite biçimine dönüştürülerek çevrimdışı mobil uygulamaya entegre edilmesi gelecekteki geliştirme hedefleri arasındadır.

## 👥 Proje Ekibi

| İsim | Öğrenci numarası |
|---|---|
| İhsan Enes Çelebi | 24120205007 |
| Ebubekir Kartal | 24120205055 |
| Ahmet EYİBİL | 24120205057 |

## 📚 Kaynakça

- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science. [Makale](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full)
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR. [Makale](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR. [Makale](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html)
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV. [Makale](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf)
- Ferentinos, K. P. (2018). *Deep learning models for plant disease detection and diagnosis.* Computers and Electronics in Agriculture, 145, 311–318.

---

<p align="center">
  <i>Derin Öğrenme Dönem Projesi · Bitki Yaprağı Hastalığı Tespiti · Grad-CAM Destekli Açıklanabilir Yapay Zekâ</i>
</p>
