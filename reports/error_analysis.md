# Error analysis (blind test split)

All 10 misrouted in-scope messages, most confident first. Weights are tf-idf value x coefficient before calibration; `␣` marks a space.

> Staj günlerimle büt haftası çakışıyor, bütünlemenin kesin tarihlerini öğrenebilir miyim?

- gold `exams`, predicted `internship` (0.83), style mixed: **sent automatically**
- towards `internship`: `staj` +0.38, `gun` +0.06, `tarih` +0.05, `aj` +0.05, `␣st` +0.05
- towards `exams`: `staj` -0.09, `gun` +0.06, `butunleme` +0.05, `haftas` -0.05, `but` +0.03

> VPN kurulumu için destek alabilir miyim?

- gold `it_access`, predicted `fees_scholarships` (0.80), style plain: **sent automatically**
- towards `fees_scholarships`: `destek` +0.41, `des` +0.07, `dest` +0.06, `␣dest` +0.06, `deste` +0.06
- towards `it_access`: `vpn` +0.19, `mi` -0.07, `alabilir␣mi` -0.06, `alabilir` -0.06, `␣ku` +0.04

> Ailevi sebeplerden altı ay memlekette kalmam gerekiyor, okulla ilişiğim kesilmesin.

- gold `course_registration`, predicted `graduation` (0.78), style situation: **sent automatically**
- towards `graduation`: `ilisik` +0.23, `al` +0.04, `␣me` +0.03, `ilisi` +0.03, `ilis` +0.03
- towards `course_registration`: `ailev` +0.07, `ailev␣sebep` +0.07, `ilisik` -0.06, `sebep` +0.06, `al` -0.05

> Dersi bu dönem seçtim, onaylı; merak ettiğim, finali yazılı mı olacak yoksa ödev mi?

- gold `exams`, predicted `course_registration` (0.64), style mixed: caught, went to a person
- towards `course_registration`: `dersi` +0.19, `sec` +0.10, `done` +0.09, `onayli` -0.08, `bu␣done` +0.07
- towards `exams`: `final` +0.21, `mi␣olacak` +0.05, `olacak` +0.05, `ina` +0.05, `na` +0.04

> Staj yapacağım firma öğrenci belgesi istedi, firma işini hallettim, bana sadece belge lazım.

- gold `document_request`, predicted `internship` (0.53), style mixed: caught, went to a person
- towards `internship`: `staj` +0.32, `firma` +0.25, `is` +0.11, `staj␣yapacak` -0.07, `aj` +0.05
- towards `document_request`: `ogrenci␣belges` +0.19, `istedi` +0.12, `belge` +0.12, `belges` +0.09, `ogrenci` +0.08

> Geçen ay mezun oldum, diplomamı da aldım, ama fazla ödediğim taksit hâlâ iade edilmedi.

- gold `fees_scholarships`, predicted `graduation` (0.51), style mixed: caught, went to a person
- towards `graduation`: `diploma` +0.21, `mez` +0.15, `mez␣ol` -0.06, `al␣am` +0.05, `␣mez` +0.05
- towards `fees_scholarships`: `taksit` +0.14, `odedik` +0.08, `ia` +0.08, `␣ode` +0.05, `ode` +0.05

> Staj formu okul e-postamla gönderilecekmiş, benim okul mailim ise hiç açılmamış.

- gold `it_access`, predicted `internship` (0.50), style mixed: caught, went to a person
- towards `internship`: `staj` +0.34, `is` +0.12, `sta` +0.08, `formu` +0.07, `be` +0.07
- towards `it_access`: `mail` +0.14, `be` +0.11, `posta` +0.11, `e` +0.10, `e␣posta` +0.09

> Sağlık sebebiyle izinli sayılmak için dilekçemi nereye vereceğim?

- gold `course_registration`, predicted `exams` (0.37), style plain: caught, went to a person
- towards `exams`: `verecek` +0.07, `nere␣verecek` +0.06, `dilekce␣nere` -0.04, `nere` +0.04, `dilekce` +0.04
- towards `course_registration`: `sebep` +0.06, `dilekce␣nere` +0.06, `verecek` -0.04, `␣se` +0.03, `ec` +0.02

> Hem çalışıyorum hem okuyorum, müdürden izin almak için en az iki hafta önce söylemem lazım. Bu yüzden final takvimini bir an önce bilmem gerekiyor. Taslak bile olsa paylaşabilir misiniz?

- gold `exams`, predicted `course_registration` (0.30), style long: caught, went to a person
- towards `course_registration`: `o` -0.07, `almak` +0.06, `taslak` +0.05, `ic␣en` +0.04, `final` -0.04
- towards `exams`: `final` +0.14, `o` +0.04, `az` +0.03, `ina` +0.03, `iz` +0.03

> Her şeyi tamamladım ama sistemde hâlâ aktif öğrenci görünüyorum, çıkışım yapılmamış.

- gold `graduation`, predicted `it_access` (0.28), style situation: caught, went to a person
- towards `it_access`: `siste` +0.10, `cikis` +0.05, `ogrenci` +0.03, `ogrenci␣gorunuyor` -0.03, `se` -0.03
- towards `graduation`: `ogrenci␣gorunuyor` +0.07, `hala␣aktif` +0.05, `ogrenci` -0.04, `aktif␣ogrenci` +0.04, `aktif` +0.03

## Out-of-scope messages answered automatically

| message | routed to | confidence |
|---|---|---:|
| Bana sınav stresini azaltacak birkaç nefes egzersizi söyler misin? | exams | 0.84 |
| Kitap iade kutusuna yanlışlıkla kendi defterimi atmışım, içinde bütün sınav notlarım var. Kütüphane görevlisi yarın gel dedi. Bu akşam açtırmanın yolu yok mu? | exams | 0.81 |
| Yurtta kalıyorum, aylık ücreti ay başında yatırmıştım. Yurt müdürlüğü ödenmemiş diyor. Yurt parasıyla ilgili kiminle konuşacağım? | fees_scholarships | 0.79 |
| Kardeşimi ilkokula kaydettireceğim, kayıt ne zaman başlıyor? | course_registration | 0.76 |
| Bankadan aradılar, kartımın şifresini istediler, verdim maalesef. Sonra hesabımdan para çekildiğini gördüm. Şimdi ne yapmalıyım? | fees_scholarships | 0.72 |
| trafik cezsi odeme nerden yapilyo | fees_scholarships | 0.72 |
| bilgsayrm acilmyo windows sifresni unutum ev bilgsayri | it_access | 0.65 |
| Tarih ödevim yarına, hiç başlamadım, dün maç vardı. Lale Devri hakkında üç sayfa yazman lazım. Kaynakça da olsun. | exams | 0.64 |
