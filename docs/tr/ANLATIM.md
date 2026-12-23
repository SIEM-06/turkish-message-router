# Türkçe Mesaj Yönlendirici: Anlatım Notları

Arda, bu dosya projeyi bir mülakatta kendi cümlelerinle anlatabilmen için. Sayıların hepsi
`reports/` klasöründen geliyor. Ezberlemeden önce arayüzü bir kez aç ve
`reports/error_analysis.md` dosyasını oku; hatalar toplam on tane, beş dakika sürer.

---

## 1. Anlatım metinleri

### 30 saniye

> "Ortak bir gelen kutusuna düşen kısa Türkçe mesajları doğru birime gönderen bir servis
> yaptım. Örnek olarak öğrenci işlerini aldım. Asıl önemsediğim şey, sistemin emin olmadığında
> ya da mesaj hiçbir birime ait olmadığında susup insana bırakması. Kör testte isteklerin yüzde
> 86'sını kendisi yanıtladı, bunların yüzde 99'u doğruydu. Birimlere ait olmayan mesajların
> yüzde 90'ını da insana bıraktı."

### 2 dakika

> "Bir öğrenci işleri masasına gün boyu 'transkript lazım', 'şifremi unuttum' gibi mesajlar
> geliyor. Yanlış birime giden mesaj günlerce bekleyebilir. O yüzden modelin iki işi var: birim
> seçmek ve ne zaman seçmemesi gerektiğini bilmek.
>
> İlk sürümü çapraz doğrulamada 0,96 gösteriyordu, ama farklı üslupla yazılmış mesajlarda
> 0,78'e düştü. Hataları tek tek okudum. Model, 'öğrenci belgesi istiyorum' diyeni anlıyor, 'ev
> sahibi okuduğumu kanıtlayan bir kağıt istiyor' diyeni anlamıyordu. Bir de konu dışı
> mesajları tanımıyordu, çünkü hiç görmemişti.
>
> Daha büyük bir model denemek yerine veriyi düzelttim: durum anlatan 700 mesaj ve 'hiçbiri'
> diye ayrı bir sınıf ekledim. Sonra modeli hiç görmemiş ayrı bir yazara 360 mesajlık kör bir
> test yazdırdım ve kararlar bittikten sonra ölçtüm. Eski sürüm 0,857, yeni sürüm 0,964 makro-F1
> aldı. Otomatik yanıtlardaki yanlış oranı yüzde 20'den 4,4'e indi; hedefim yüzde 5'ti.
>
> Bu veriler sentetik. O yüzden yöntemi insanların yazdığı bir veri setinde de denedim: MASSIVE
> Türkçe, 60 niyet. Yüzde 84,2 doğruluk aldım. Yayımlanan XLM-R modeli 86,3. Yani işlemcide
> dakikalar içinde eğitilen doğrusal bir model, büyük modellerin iki üç puan gerisinde."

### 5 dakika için sıra

1. Problem ve "susmayı bilmek" (30 sn).
2. Türkçe neden zor: I/ı, ekler, kayıt → kaydımı, Türkçe karaktersiz yazım (45 sn).
3. İlk sürümün düştüğü yer ve hataları okuyunca ne gördüğün (60 sn).
4. Veriyi düzeltmek ve kör test (60 sn).
5. Eşik: yüzde 5 hata bütçesi, geliştirme verisinde seçildi, kör testte tuttu (45 sn).
6. Gerçek veri: MASSIVE (30 sn).
7. Arayüzde canlı gösterim ve zayıf yanlar (60 sn).

---

## 2. Projenin parçaları

| Parça | Ne yapıyor | Neden böyle |
|---|---|---|
| `scripts/build_dataset.py` | Ham mesajları CSV'ye çevirir, birbirine çok benzeyenleri atar | Test mesajının benzeri eğitimde olursa sonuç şişer |
| `text.py` | Türkçe küçük harf, sadeleştirme, kök bulma | Türkçeye özgü sorunlar tek yerde çözülsün |
| `model.py` | Özellikler, sınıflandırıcı, güven, açıklama | Eğitim ve servis aynı kodu kullansın |
| `abstention.py` | Eşik seçimi, risk ve kapsama | "Ne zaman insana bırakmalı" sorusunun hesabı |
| `experiments.py` | Karşılaştırma, eğitim, değerlendirme | Bütün sayılar tek komutla yeniden üretilsin |
| `api.py`, `static/` | HTTP servisi ve gelen kutusu arayüzü | Model bir ürün gibi denenebilsin |
| `/feedback` | Arayüzdeki düzeltmeleri dosyaya yazar | Model kullanıldıkça düzelsin; mesaj metni tuttuğu için varsayılan kapalı |
| `scripts/benchmark_massive.py` | Gerçek veri ölçümü | Sentetik veriye güvenmek yetmez |

---

## 3. Kavram sözlüğü

- **Niyet (intent):** Mesajın hangi iş için yazıldığı. Bu projede 7 niyet var.
- **Kapsam dışı (out-of-scope):** 7 niyetten hiçbirine girmeyen mesaj; örnek: "Yemekhanede
  bugün ne var?"
- **TF-IDF:** Bir kelimenin o mesajda ne kadar geçtiğini ve genelde ne kadar nadir olduğunu
  birleştiren ağırlık. Nadir ama o mesajda geçen kelime yüksek ağırlık alır.
- **N-gram:** Art arda gelen n parça. Kelime 2-gramı: "öğrenci belgesi". Karakter 3-gramı:
  "bel".
- **char_wb:** Karakter n-gramlarını kelime sınırlarının içinde üreten scikit-learn ayarı.
- **Kök bulma (stemming):** Ekleri atıp kelimeyi köküne yaklaştırma. "sınavına" → "sınav".
- **Snowball:** Birçok dil için kök bulma kuralları içeren açık kaynak kütüphane; Türkçe
  desteği var.
- **Ünsüz yumuşaması / ses değişimi:** "kayıt" → "kaydı", "kitap" → "kitabı" gibi kökün
  son sesinin değişmesi.
- **Diakritik sadeleştirme (folding):** ç, ğ, ı, ö, ş, ü harflerini c, g, i, o, s, u yapmak.
- **Doğrusal SVM:** Sınıfları özellik uzayında düz bir sınırla ayıran sınıflandırıcı. Hızlı
  ve küçük veride güçlü.
- **Lojistik regresyon:** Doğrudan olasılık üreten doğrusal sınıflandırıcı. Karşılaştırmada
  SVM'e çok yakın çıktı.
- **Kalibrasyon:** Modelin "yüzde 80 eminim" dediği durumların gerçekten yüzde 80'inde doğru
  olması. SVM olasılık vermediği için sigmoid kalibrasyon ekledim.
- **ECE (beklenen kalibrasyon hatası):** Güven ile gerçek doğruluk arasındaki ortalama fark.
  Kör testte 0,137; model olduğundan daha az emin görünüyor.
- **Çapraz doğrulama (cross-validation):** Veriyi 5 parçaya bölüp her seferinde 4'ünde
  eğitip 1'inde ölçmek. Tek bir bölünmeye bağlı kalmamak için.
- **Katman dışı tahmin (out-of-fold):** Her mesaj için, o mesajı görmemiş modelin tahmini.
  Geliştirme mesajlarını böyle puanlayıp eşiği onların üzerinde seçtim.
- **Tabakalı bölme (stratified):** Her parçada sınıf oranlarının aynı kalması.
- **Makro-F1:** Her sınıfın F1 skorunun eşit ağırlıklı ortalaması. Bir sınıfın kötü olması
  ortalamada saklanamaz.
- **Kesinlik / duyarlılık (precision / recall):** Kesinlik: "X dediklerimin kaçı X?"
  Duyarlılık: "Gerçek X'lerin kaçını yakaladım?"
- **Karışıklık matrisi:** Hangi sınıfın hangi sınıfla karıştırıldığını gösteren tablo.
- **Bootstrap güven aralığı:** Test setinden yerine koyarak 2000 kez örnek çekip metriği
  yeniden hesaplamak; sonuçların yüzde 95'inin düştüğü aralık.
- **Çekimser kalma (abstention):** Modelin güveni düşükken karar vermeyip insana bırakması.
- **Kapsama (coverage):** Modelin kendi yanıtladığı mesajların oranı.
- **Risk:** Modelin kendi yanıtladıkları içinde yanlış olanların oranı.
- **Risk-kapsama eğrisi:** Eşik değiştikçe kapsama ile riskin nasıl değiştiğini gösteren
  grafik.
- **Ablasyon:** Bir parçayı değiştirip ya da çıkarıp etkisini ölçmek.
- **Dağılım kayması (distribution shift):** Eğitim verisi ile gerçek kullanımın birbirine
  benzememesi. v0.1'in sorunu buydu: hizmetin adını söyleyen mesajlarla eğitilmiş, durumu
  anlatan mesajlarla karşılaşmıştı.
- **Veri sızıntısı (leakage):** Test bilgisinin eğitime ya da karar sürecine karışması.
- **FastAPI:** Python'da HTTP servisi yazmak için kütüphane.
- **CI:** Her kod gönderiminde lint ve testlerin otomatik çalışması.
- **Kör test:** Yazan kişinin modeli, modeli kuranın da mesajları görmediği test. Kararlar
  bittikten sonra bir kez ölçülür.
- **Geliştirme kümesi (dev):** Seçimlerin yapıldığı veri. Buradaki sonuç "başarı" diye
  sunulmaz, çünkü seçimler ona bakılarak yapıldı.
- **AUROC:** İki grubu ayırma gücü. 0,5 yazı tura, 1,0 kusursuz. Burada "bu mesaj bize ait mi"
  sorusu için kullandım.
- **MASSIVE:** Amazon'un yayımladığı, çevirmenlerin yazdığı 51 dilli komut veri seti. Türkçe
  kısmında 60 niyet var.

---

## 4. Olası sorular

**Bunu yapay zekâya mı yaptırdın?**
"Kodu, kendi beceri kütüphanem üzerinden yönettiğim Claude Code ajanlarına yazdırdım, README'de
de yazıyor. Mesajları da öyle ürettirdim. Problemi, neyin nasıl ölçüleceğini ve hangi sonucun
kabul edileceğini ben belirledim. İstediğiniz dosyayı açıp üzerinden geçebiliriz."

**0,78 nasıl 0,96 oldu, test setine mi baktın?**
"İki sayı aynı test değil, o yüzden doğrudan kıyaslamıyorum. Eski test setinin hatalarını
okuduğum için onu geliştirme kümesine çevirdim ve yeni bir kör test yazdırdım. Aynı kör testte
eski sürüm 0,857, yeni sürüm 0,964. Doğru karşılaştırma bu."

**En zayıf yanı ne?**
"Verinin sentetik olması. Eğitim ve test mesajlarını aynı model ailesi yazdı, benzer
alışkanlıkları olabilir. İkincisi, bir mesajda iki konu geçerse doğruluk yüzde 86'ya düşüyor."

**Neden BERT kullanmadın?**
"Önce basit modelin nereye kadar gittiğini görmek istedim. MASSIVE'de büyük modellerin iki üç
puan gerisinde kaldı ama işlemcide çalışıyor ve kararını açıklayabiliyor. Bu veride sorun model
değil, eğitim mesajlarıydı. BERT için not defteri hazır, GPU'da çalıştırılması gerekiyor."

**Neden hem 'hiçbiri' sınıfı hem eşik var?**
"Farklı şeyleri yakalıyorlar. Sınıf, yemekhane sorusu gibi başka dünyadan mesajları tanıyor.
Eşik ise iki birim arasında kalan mesajları yakalıyor."

**Eşiği nasıl seçtin?**
"Geliştirme mesajlarını, onları görmemiş modellere puanlattım. Sonra otomatik yanıtların en
fazla yüzde 5'i yanlış olacak en düşük eşiği aldım: 0,644. Kör testte yanlış oranı 4,4 çıktı."

**Güven aralığı neden var?**
"280 mesajla ölçülen 0,964, aslında 0,939 ile 0,984 arası demek. Aralığı vermezsem bir puanlık
farkı gelişme sanabilirim."

**Neden makro-F1?**
"Her birime eşit ağırlık verdiği için. Az mesaj alan bir birimin kötü sonucu ortalamada
kaybolmuyor."

**Snowball kök bulucu yetmedi mi?**
"'sınavlardan' için 'sınav' veriyor ama 'kaydımı' için 'kaydı' veriyor, yani 'kayıt' ile
eşleşmiyor. Harf parçaları bu boşluğu kapatıyor."

**Model kararını nasıl açıklıyor?**
"Doğrusal olduğu için her kelime parçasının katkısı, ağırlığı ile katsayısının çarpımı.
Arayüzde en büyüklerini gösteriyorum. Bu, kalibrasyondan önceki skoru açıklar."

**Yayına alsan ilk gün neyi izlersin?**
"İnsana giden mesaj oranını, düzeltme oranını ve birimlerin dağılımını. Önce de eşiği birkaç yüz
gerçek mesajla yeniden seçerdim. Kişisel veri işleneceği için KVKK, saklama süresi ve erişim
yetkisi baştan tasarlanmalı; bunlar bu projede yok."

---

## 5. Canlı demo

```bash
pip install -e .
message-router train --from-ablation reports/ablation.json
message-router serve          # http://127.0.0.1:8000
```

Docker varsa: `docker build -t message-router . && docker run --rm -p 8000:8000 message-router`

| Adım | Ne yap | Ne söyle |
|---|---|---|
| 1 | "Load sample inbox" düğmesine bas | "On dört mesaj, yedi birim. Kırmızı mavi çerçeveli kutu insana kalanlar." |
| 2 | "dersi biraktim o dersin parasini…" mesajına tıkla | "Hem ders hem para geçiyor. Yüzde 75 finans, 22 ders kaydı. Eski sürüm bunu yanlış gönderiyordu." |
| 3 | "Sınıflar çok soğuk…" mesajını göster | "Hiçbir birimin işi değil, model bunu biliyor." |
| 4 | "wifi surekli kopuyor kutuphanede" mesajını göster | "Doğru birimi tahmin etti ama yüzde 56, eşiğin altında. İnsana bırakıyor." |
| 5 | Kutuya "VPN kurulumu için destek alabilir miyim?" yaz | "Bu bir hata: 'destek' kelimesi yüzünden finansa gidiyor. Raporda yazıyor." |
| 6 | `/docs` sayfasını aç | "Aynı şey bir HTTP servisi olarak da var." |

5\. adımı atlama. Zayıf yanı kendin göstermen iyi izlenim bırakır.

---

## 6. Neyi söyleyebilirsin, neyi söyleyemezsin

- Söyle: "Sentetik kör testte yüzde 86 kapsama, yüzde 98,8 doğruluk." Söyleme: "Gerçek hayatta
  yüzde 99 doğru."
- Söyle: "MASSIVE Türkçe'de yüzde 84,2; yayımlanan XLM-R sonucu 86,3." Söyleme: "BERT kadar
  iyi."
- Türkçe BERT not defteri henüz GPU'da çalıştırılmadı. Sonucu gelene kadar o konuda sayı verme.
- Gerçek bir kurumun mesajlarıyla hiçbir ölçüm yok.
