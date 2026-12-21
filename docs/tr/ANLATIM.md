# Türkçe Mesaj Yönlendirici: Anlatım Notları

Bu dosya senin için, Arda. Projeyi bir mülakatta ya da sunumda kendi cümlelerinle
anlatabilmen için yazıldı. Buradaki her sayı `reports/` klasöründeki dosyalardan geliyor;
ezberlemeden önce bir kez `reports/classification_report.md` dosyasını aç ve sayıları kendi
gözünle gör.

---

## 1. Anlatım metinleri

### 30 saniyelik anlatım

> "Bir kuruma gelen kısa Türkçe mesajları doğru birime yönlendiren bir servis yaptım. Örnek
> olarak öğrenci işlerini aldım: belge, ders kaydı, sınav, harç ve burs, staj, bilgi işlem,
> mezuniyet. İşin ilginç tarafı şu: sistem emin olmadığında tahmin yürütmüyor, mesajı insana
> bırakıyor. Eğitim verisi üzerinde yüzde 96 görünen başarı, farklı üslupla yazılmış test
> mesajlarında yüzde 78'e düşüyor. Bu farkı saklamadım, projenin ana bulgusu olarak raporladım."

### 2 dakikalık anlatım

> "Projenin çıkış noktası basit: ortak bir gelen kutusuna düşen mesajların her biri başka bir
> birimi ilgilendiriyor. Elle dağıtmak yavaş, yanlış birime otomatik göndermek ise daha kötü.
> O yüzden modelin iki işi var: birim seçmek ve ne zaman seçmemesi gerektiğini bilmek.
>
> Türkçe bu işi zorlaştırıyor. Python'ın `lower()` fonksiyonu büyük I'yı yanlış küçültüyor.
> Kelimeler ek alarak uzuyor. 'Kayıt' kelimesi 'kaydımı' olunca kök bile değişiyor. İnsanlar
> da 'ogrenci belgesi' diye Türkçe karaktersiz yazıyor. Ben bu dört sorun için ayrı çözümler
> denedim ve yirmi farklı kombinasyonu çapraz doğrulamayla karşılaştırdım. Kazanan: Snowball
> kök bulucu ile karakter n-gramlarının birleşimi, Türkçe karakterler sadeleştirilmiş halde,
> üstüne doğrusal SVM.
>
> Veriyi sıfırdan yazdırdım: 778 eğitim mesajı, 294 test mesajı, 150 kapsam dışı mesaj. Test
> mesajları bilerek farklı üslupla yazıldı; üçte biri iki konuyu birden içeriyor. Sonuç:
> çapraz doğrulamada makro-F1 0,956, test setinde 0,776.
>
> Model her tahminle birlikte bir güven skoru veriyor. Eşiğin altındaki mesajlar insana
> gidiyor. Test setinde mesajların yüzde 76'sını kendisi yanıtladı ve bunların yüzde 84'ü
> doğruydu. Kapsam dışı mesajların yüzde 71'ini insana gönderdi. Bunlar parlak sayılar değil,
> ama gerçek sayılar ve neden böyle olduklarını hata analiziyle açıklayabiliyorum.
>
> Üstüne komut satırı aracı, FastAPI servisi, küçük bir web arayüzü, testler ve CI ekledim."

### 5 dakikalık anlatım

1. **Problem (30 sn).** "Bir öğrenci işleri masası düşünün. Gün boyu 'transkript lazım',
   'şifremi unuttum', 'bütünleme ne zaman' gibi kısa mesajlar geliyor. Her biri başka birimin
   işi. Yanlış birime giden mesaj günlerce bekleyebilir. O yüzden hedefim sadece doğru
   sınıflandırmak değil, emin olmadığımda 'bunu bir insan okusun' diyebilmekti."

2. **Türkçe neden zor (45 sn).** "Dört somut sorun var. Bir: `'ISPARTA'.lower()` Python'da
   'isparta' verir, Türkçede doğrusu 'ısparta'. İki: 'sınav, sınavım, sınavına, sınavlardan'
   aynı kelime ama bilgisayar için dört ayrı kelime. Üç: 'kayıt' ek alınca 'kaydı' oluyor,
   yani kökün kendisi değişiyor; ilk beş harfi alma hilesi burada bozuluyor, Snowball kök
   bulucu da burada tutarsız. Dört: insanlar 'ogrenci belgesi' diye yazıyor. Test
   mesajlarımın yüzde 21'inde hiç Türkçe karakter yok."

3. **Veri (45 sn).** "Gerçek mesaj verisine erişimim yoktu, kişisel veri de kullanmak
   istemedim. O yüzden veri sentetik: 7 sınıfta 778 eğitim mesajı. Test setini ayrı bir
   turda, farklı kurallarla yazdırdım: hizmetin adını söylemek yerine durumu anlatan
   mesajlar. Örneğin 'öğrenci belgesi istiyorum' yerine 'ev sahibi okuduğumu kanıtlayan bir
   kağıt istiyor'. Ayrıca 150 kapsam dışı mesaj var: yemekhane, sohbet, ödev sorusu, spam.
   Bunları modele hiç göstermedim, sadece reddetme başarısını ölçmek için kullandım. Benzer
   mesaj kontrolü de yaptım: 85 ve üzeri benzerlikte hiç çift çıkmadı."

4. **Yaklaşımlar (45 sn).** "Okul projesindeki ilk sürümde kelimenin ilk beş harfini
   alıyordum. Burada dört yöntemi karşılaştırdım: tam kelime 0,87, ilk beş harf 0,94,
   Snowball kök bulucu 0,94, karakter n-gramları 0,95, ikisinin birleşimi 0,956. Türkçe
   karakterleri sadeleştirmek on çiftin onunda da fayda sağladı. Dürüst olmak gerekirse ilk
   beş sıradaki yöntemlerin farkı bir standart sapmanın içinde, yani aralarındaki sıralama
   istatistiksel olarak anlamlı değil."

5. **Sonuçlar (45 sn).** "Çapraz doğrulama 0,956 diyor. Farklı üslupla yazılmış test seti
   0,776 diyor, yüzde 95 güven aralığı 0,73 ile 0,82 arası. Düz mesajlarda doğruluk 0,82,
   iki konuyu birden içeren mesajlarda 0,69. Yalnızca çapraz doğrulama skorunu raporlasaydım
   bu fark görünmezdi."

6. **Emin olmadığında susmak (45 sn).** "Eşiği sadece doğrulama verisinde seçtim: otomatik
   yanıtların en fazla yüzde 5'i yanlış olsun diye. Eşik 0,545 çıktı. Doğrulamada işe
   yaradı, ama test setinde otomatik yanıtlanan mesajların yüzde 16'sı yanlıştı. Yani eşik
   de eğitim verisinin üslubuna göre iyimser kalmış. Buradan çıkardığım ders: eşik, hangi
   veride ayarlandıysa o kadar güvenilir. Gerçek kullanımda eşiği gerçek mesajlarda yeniden
   seçmek gerekir."

7. **Hata analizi ve sonraki adımlar (45 sn).** (Bunu söylemeden önce
   `reports/error_analysis.md` dosyasını gerçekten baştan sona oku.) "65 hatalı mesajın
   hepsini okudum. Üç kalıp
   var: iki konulu mesajlarda model en baskın kelimeye gidiyor; anahtar kelime geçmeyen
   anlatımları kaçırıyor; 'hata, sistem, giremiyorum' gibi genel arıza kelimeleri her şeyi
   bilgi işleme çekiyor. Sıradaki adımlar: gerçek mesaj toplamak, kapsam dışı mesajları ayrı
   bir sınıf olarak eğitmek, Türkçe BERT ile karşılaştırmak."

---

## 2. Projenin parçaları: ne yapıyor, neden öyle

| Parça | Ne yapıyor | Neden böyle |
|---|---|---|
| `data/raw/` | Elle düzenlenen ham mesaj dosyaları, her satır bir mesaj | Veri küçük ve metin; depoda durması incelemeyi kolaylaştırıyor |
| `scripts/build_dataset.py` | Ham dosyaları CSV'ye çevirir, benzer mesaj kontrolü yapar | Veri kalitesi iddiası bir komutla tekrar doğrulanabilsin diye |
| `text.py` | Türkçe küçük harfe çevirme, karakter sadeleştirme, kök bulma | Türkçeye özgü hataların hepsi tek yerde çözülsün diye |
| `model.py` | Özellik çıkarma, sınıflandırıcı, güven skoru, açıklama, kaydetme | Eğitim ve servis aynı kodu kullansın diye |
| `abstention.py` | Risk-kapsama eğrisi, eşik seçimi | "Ne zaman insana bırakmalı" sorusunun matematiği |
| `metrics.py` | Makro-F1, kalibrasyon hatası, bootstrap güven aralığı | Tek sayı yerine belirsizliğiyle birlikte sonuç vermek için |
| `experiments.py` | Karşılaştırma, eğitim, değerlendirme, rapor yazımı | Bütün sayılar tek komutla yeniden üretilebilsin diye |
| `api.py` + `static/index.html` | `/health`, `/route` ve web arayüzü | Model bir ürün gibi denenebilsin diye |
| `cli.py` | `message-router train / predict / evaluate / ablation / serve` | Not defteri yerine tekrar çalıştırılabilir komutlar |
| `tests/` | 62 test | Kod değişince bozulanı hemen görmek için |

Küçük örnekler:

- **Türkçe küçük harf:** `tr_lower("ISPARTA")` sonucu `"ısparta"`. Python'ın kendi `lower()`
  fonksiyonu `"isparta"` verir.
- **Sadeleştirme (folding):** "Öğrenci Belgesi", "ogrenci belgesi" ve "OGRENCI BELGESI"
  hepsi `"ogrenci belgesi"` olur.
- **Karakter n-gramı:** "kaydımı" kelimesinden " ka", "kay", "ayd", "ydı" gibi parçalar
  çıkar. "kayıt" ile ortak parçaları olduğu için kök değişse de benzerlik korunur.
- **Eşik:** Model "yüzde 37 sınav" derse ve eşik yüzde 54 ise mesaj insana gider.
- **Açıklama:** Model "document_request" dediğinde en çok katkı yapan özellikleri de verir,
  örneğin `transkript +0,23`.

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
  Testte 0,105.
- **Çapraz doğrulama (cross-validation):** Veriyi 5 parçaya bölüp her seferinde 4'ünde
  eğitip 1'inde ölçmek. Tek bir bölünmeye bağlı kalmamak için.
- **Katman dışı tahmin (out-of-fold):** Her mesaj için, o mesajı görmemiş modelin tahmini.
  Eşiği bunlar üzerinde seçtim.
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
  benzememesi. Bu projede eğitim ve test üslubu arasındaki fark.
- **Veri sızıntısı (leakage):** Test bilgisinin eğitime ya da karar sürecine karışması.
- **FastAPI:** Python'da HTTP servisi yazmak için kütüphane.
- **CI:** Her kod gönderiminde lint ve testlerin otomatik çalışması.

---

## 4. Olası mülakat soruları ve cevapları

**1. Bunu yapay zekâya mı yaptırdın?**
"Evet, kodun uygulamasını Claude Code ile, kendi yazdığım beceri kütüphanesi üzerinden
yönettiğim yapay zekâ ajanlarına yaptırdım; README'de de açıkça yazıyor. Veri setini de aynı
şekilde ürettirdim. Benim yaptığım iş: problemi tanımlamak, hangi yöntemlerin
karşılaştırılacağına ve nasıl ölçüleceğine karar vermek, sonuçları okuyup doğrulamak. Kodun
her parçasının ne yaptığını ve neden öyle olduğunu anlatabilirim; isterseniz bir dosyayı
açıp üzerinden geçelim."

**2. En zayıf yanı ne?**
"Verinin sentetik olması. Bütün sayılar yapay mesajlar üzerinde. İkincisi kapsam dışı
mesajları yakalama: test setinde yüzde 29'u otomatik yanıtlandı. Model bu tür mesajları
eğitimde hiç görmedi ve en yüksek olasılık tek başına iyi bir 'bu bana yabancı' sinyali
değil."

**3. Gerçek ortamda neyi değiştirirdin?**
"Önce birkaç yüz gerçek, anonimleştirilmiş mesaj toplar, eşiği onların üzerinde yeniden
seçerdim. Kapsam dışı mesajları ayrı bir sınıf olarak eğitirdim. Her birime 'bu bize ait
değil' düğmesi koyar, o geri bildirimi yeni eğitim verisi olarak kullanırdım. Kişisel veri
işleneceği için saklama süresi, erişim yetkisi ve KVKK tarafını da baştan tasarlardım."

**4. Çapraz doğrulama 0,96 iken test neden 0,78?**
"Çünkü çapraz doğrulamadaki mesajlar eğitim verisiyle aynı üslupta. Test mesajları ayrı
yazıldı, anahtar kelimeyi çoğu zaman kullanmıyor ve üçte biri iki konulu. Model kelime
parçalarına bakıyor; görmediği ifadeyi tanıyamıyor. Bu fark, gerçek hayatta
karşılaşacağım farkın küçük bir provası."

**5. Neden BERT gibi büyük bir model kullanmadın?**
"İki sebep. Birincisi yöntem: önce basit ve açıklanabilir bir temel çizgi kurup onu ölçmek
gerekiyor, yoksa büyük modelin ne kazandırdığını bilemem. İkincisi pratik: geliştirme
ortamında Hugging Face erişimi kapalıydı. Türkçe BERT için aynı veri bölünmesini kullanan
bir Colab not defteri hazır ama henüz çalıştırmadım; o yüzden README'de sonucu 'beklemede'
diye yazıyor, sayı uydurmadım."

**6. Eşiği nasıl seçtin, test setine baktın mı?**
"Hayır. Eşik, eğitim havuzunun katman dışı tahminleri ile kapsam dışı setin doğrulama yarısı
üzerinde seçildi; kural 'otomatik yanıtların en fazla yüzde 5'i yanlış olsun'. Test setinde
bu hedef tutmadı. Raporda 0,8 eşiğinin testte daha iyi sonuç vereceğini de gösterdim ama
eşiği değiştirmedim, çünkü test setine bakarak ayar yaparsam raporladığım sayının anlamı
kalmaz."

**7. Neden doğruluk yerine makro-F1?**
"Sınıflar burada dengeli, o yüzden ikisi yakın çıkıyor. Ama gerçek gelen kutusunda dengeli
olmayacak. Makro-F1 her sınıfa eşit ağırlık verdiği için az mesaj alan bir birimin kötü
sonucu ortalamada kaybolmuyor."

**8. İlk beş harf hilesi neden yetersiz?**
"'Kayıt' ve 'kaydımı' ilk beş harfte 'kayıt' ve 'kaydı' oluyor, yani aynı kelime iki farklı
özelliğe dönüşüyor. Ayrıca kısa köklerde ek de kökün içine karışıyor. Yine de dürüst olayım:
çapraz doğrulamada 0,94 ile Snowball'a çok yakın çıktı. Kaba ama işe yarayan bir yöntem;
karakter n-gramları ise aynı fikri daha sistemli yapıyor."

**9. Snowball kök bulucu her zaman doğru mu?**
"Hayır. 'sınavına' için 'sınav' veriyor, güzel. Ama 'kaydı' için 'ka' veriyor, 'belgesi'
için 'belges' veriyor. Türkçe karaktersiz yazılmış kelimelerde de kuralları tam çalışmıyor.
O yüzden tek başına kullanmadım, karakter n-gramlarıyla birleştirdim."

**10. Güven aralığını nasıl hesapladın, neden gerekli?**
"Bootstrap ile: 294 test mesajından yerine koyarak 2000 kez örnek çekip metriği yeniden
hesapladım, yüzde 2,5 ve 97,5'lik dilimleri aldım. 294 mesajla 0,78 demek aslında 0,73 ile
0,83 arası demek. İki yöntem arasındaki 1 puanlık farkın anlamlı olmadığını bu sayede
söyleyebiliyorum."

**11. Model neden o kararı verdiğini nasıl açıklıyor?**
"Model doğrusal olduğu için her özelliğin katkısı, TF-IDF değeri ile o sınıfa ait katsayının
çarpımı. En büyük katkıları sıralayıp API yanıtına ve arayüze koyuyorum. Bu açıklama
kalibrasyon öncesi skoru anlatıyor, son olasılığı birebir değil; bunu da belgede yazdım."

**12. Veriyi yapay zekâ yazdıysa sonuçlara nasıl güveniyorsun?**
"Gerçek dünyadaki doğruluk için güvenmiyorum ve öyle bir iddiam yok. Güvendiğim şey
karşılaştırma: aynı veri üzerinde hangi ön işleme daha iyi, çekimser kalma hatanın ne
kadarını yakalıyor. Test setini ayrı üslupla yazdırmam ve benzer mesaj kontrolü yapmam da
sonucun ezbere dayanmasını engellemek içindi."

**13. İki konulu mesajlarda neden zorlanıyor?**
"'Dersi bıraktım, parasını geri alabilir miyim' mesajında 'dersi bıraktım' ders kaydına ait
güçlü bir işaret. Model kelimeleri topluyor, 'hangisi asıl istek' diye düşünmüyor. Çözüm
olarak bir mesaja iki etiket verebilmek ya da cümle yapısını anlayan bir model denemek
gerekir."

**14. Bu sistemi bir kurumda yayına alsan ilk gün neyi izlerdin?**
"İnsana giden mesaj oranını, birimlerin 'bu bize ait değil' diye geri gönderdiği mesaj
oranını ve sınıf dağılımını. Geri gönderme oranı artıyorsa ya dil değişmiştir ya da yeni
bir konu çıkmıştır."

**15. Testlerin neyi kapsıyor?**
"62 test var. Türkçe küçük harf ve sadeleştirme, kök bulma, eşik seçimi ve risk-kapsama
hesapları, modelin eğitilip kaydedilip geri yüklenmesi, API'nin geçerli ve geçersiz
girdilere verdiği yanıtlar, komut satırı. Testler küçük bir örnek veriyle çalışıyor, ağa
ihtiyaç duymuyor."

---

## 5. Canlı demo adımları

Hazırlık (demodan önce, bir kez):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
message-router train --from-ablation reports/ablation.json
```

| Adım | Komut ya da hareket | Ne göstereceksin | Ne söyleyeceksin |
|---|---|---|---|
| 1 | `message-router predict "ogrenci belgesi lazim acil"` | Belge masasına gidiyor, güven 0,97 | "Türkçe karaktersiz yazdım, yine de buldu. Altta hangi kelime parçalarının etkili olduğu yazıyor." |
| 2 | `message-router predict "Yarın hava nasıl olacak?"` | HUMAN REVIEW, güven 0,37 | "Konu dışı bir mesaj. Model tahmin yürütmek yerine insana bırakıyor." |
| 3 | `message-router serve` ve tarayıcıda `http://127.0.0.1:8000` | Web arayüzü | "Aynı model bir HTTP servisi olarak çalışıyor." |
| 4 | Arayüzde "Şifremi unuttum, sisteme giremiyorum" örneğine tıkla | Yeşil rozet, güven çubuğu, eşik çizgisi | "Çubuktaki çizgi eşik. Sağında kalan mesajlar otomatik gidiyor." |
| 5 | Arayüze "dersi biraktim o dersin parasini geri alabilir miyim" yaz | Ders kaydına yüksek güvenle gidiyor | "Bu bir hata örneği. Asıl konu ücret iadesi ama model 'dersi bıraktım'a takılıyor. Hata analizinde bunu raporladım." |
| 6 | Arayüze "Sınıflar çok soğuk, kalorifer yanmıyor" yaz | Bilgi işleme gidiyor | "Bu da kapsam dışı mesajlardaki zayıflık. Saklamıyorum, sıradaki işim bu." |
| 7 | `http://127.0.0.1:8000/docs` | Otomatik API belgesi | "FastAPI şemayı kendisi üretiyor; `/route` ve `/health` uçları burada." |
| 8 | `reports/figures/risk_coverage.png` dosyasını aç | Risk-kapsama eğrisi | "Eşiği yükselttikçe daha az mesaj yanıtlıyor ama daha az hata yapıyor. Hangi noktada duracağımız bir iş kararı." |

5. ve 6. adımları atlama. Zayıf yanı kendin göstermen, bulunmasını beklemekten çok daha iyi
bir izlenim bırakır.

---

## 6. Dürüstlük notu

**Gerçek çalıştırmadan gelen sayılar** (hepsi `make all` ile üretildi, temiz bir kopyada
tekrar çalıştırıldığında birebir aynı çıktı):

- Veri: 778 eğitim, 294 test (98'i iki konulu), 150 kapsam dışı mesaj.
- Çapraz doğrulama makro-F1: 0,956 ± 0,011.
- Test doğruluğu 0,779 (yüzde 95 GA 0,731 - 0,827), makro-F1 0,776 (0,726 - 0,822).
- Düz mesajlarda 0,821, iki konulu mesajlarda 0,694.
- Eşik 0,545. Testte kapsama yüzde 75,5, yanıtlananlarda doğruluk yüzde 84,2, kapsam dışı
  mesajların yüzde 70,7'si insana gitti.
- 65 hatanın 30'unu eşik yakaladı, 35'i otomatik gitti, 42 doğru yanıt gereksiz yere insana
  gitti.
- 62 test geçiyor, ruff temiz.

**Henüz doğrulanmayanlar:**

- **Türkçe BERT karşılaştırması yapılmadı.** `notebooks/colab_transformer_baseline.ipynb`
  yalnızca sözdizimi açısından kontrol edildi, hiç çalıştırılmadı. Colab'de çalıştırıp çıkan
  `transformer_baseline.json` dosyasını `reports/` altına koyman gerekiyor. O zamana kadar
  "BERT'ten iyi" ya da "BERT'e yakın" gibi bir cümle kurma.
- **Docker imajı derlenmedi.** Geliştirme ortamında Docker servisi yoktu. İlk derlemede
  düzeltme gerekebilir.
- **GitHub Actions hiç çalışmadı.** Depoyu gönderdikten sonra ilk çalıştırmayı kontrol et.
- **Gerçek mesajlarla hiçbir ölçüm yok.** "Gerçek hayatta yüzde 78 doğru" deme; "sentetik
  ve farklı üslupla yazılmış test setinde yüzde 78" de.
- Sadece Linux ve Python 3.13 üzerinde denendi.
- Etiketleri tek kişi (tek yazar) verdi; iki konulu mesajlarda etiketin kendisi tartışmaya
  açık.
