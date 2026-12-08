# Sunum rehberi (5 dakika)

Slaytlar: https://claude.ai/artifact/LUzwKGt2G5BfRhMhk5s27g (yalnızca sana açık). Aynı metin slaytların konuşmacı notlarında da var. PowerPoint veya PDF için: Share › Export.

## Konuşma metni

### 1. Kapak (0:00–0:15)
Merhaba, ben Harun Emirhan Bostancı. Projemde şu soruyu sordum: tablo biçimindeki bir veride küçük bir sinir ağı, karar ağaçlarıyla ve XGBoost ile yarışabiliyor mu?

### 2. Problem ve veri (0:15–0:45)
Veri seti UCI Adult. Nüfus sayımı bilgilerinden bir kişinin yıllık gelirinin 50 bin doları aşıp aşmadığını tahmin ediyoruz. Kişilerin yalnızca yüzde 24'ü bu sınırın üstünde. Yani herkese "düşük gelirli" diyen bir model bile yaklaşık yüzde 76 doğruluk alır. Bu yüzden accuracy yerine F1 ve PR-AUC değerlerine bakıyorum.

### 3. Devralınan, yeni olan, deney düzeni (0:45–1:25)
Önce neyin yeni olduğunu söyleyeyim. Sıfırdan yazdığım karar ağacı, yargucu, Yapay Öğrenme dersi projemdi; onu burada karşılaştırma modeli olarak kullanıyorum. Bu derste eklediğim kısım sinir ağları ve değerlendirme düzeni. Eğitim verisinden ayrı bir doğrulama kümesi ayırdım. Hiperparametre, erken durdurma ve eşik seçimi yalnızca bu kümede yapıldı. Ağaçlara da ayar hakkı verdim; yoksa karşılaştırma sinir ağının lehine olurdu.

### 4. İki MLP (1:25–2:15)
İki model kurdum. İlkinde kategorik değişkenler one-hot sütunlar olarak giriyor: 96 girdi, 128 ve 64 nöronlu iki gizli katman, tek çıktı. İkincisinde her kategorik değişken için ağın kendisinin öğrendiği küçük bir vektör, yani embedding kullandım. İki model aynı bilgiyi görüyor, yalnızca temsil farklı. Dengesizlik için kayıp fonksiyonunda pozitif sınıfa yaklaşık 3,2 kat ağırlık verdim; bu, ağaçlardaki balanced class weight ile aynı oran. Sonuçlar tek koşuya değil, beş farklı seed'in ortalamasına dayanıyor.

### 5. Test sonuçları (2:15–3:15)
Ana sonuç tablosu bu. Sıfırdan yazdığım ağaç, sklearn ile neredeyse aynı sonucu veriyor; bu, implementasyonun doğru çalıştığını destekliyor. Sinir ağları F1'de tek ağacın biraz üstünde, ama PR-AUC'de neredeyse eşitler. Embedding modeli one-hot modelle aynı düzeyde; farkları seed'ler arası oynama kadar. Kazancı, bunu yarıya yakın parametreyle yapması. XGBoost ise hepsinin açıkça önünde. Bu şaşırtıcı değil: tablo verisinde ağaç toplulukları genellikle güçlüdür. Derin bir ağ kullanmak tek başına daha iyi sonuç getirmedi.

### 6. Ablation (3:15–4:00)
Ablation'da her seferinde tek bir şeyi değiştirdim. En ilginç sonuç class weight: recall yüzde 64'ten 87'ye çıkıyor ama PR-AUC değişmiyor. Yani ağırlıklandırma modeli daha iyi ayırt eder hâle getirmiyor, esas olarak karar eşiğini kaydırıyor. İkinci sonuç beklediğimin tersiydi: çarpık dağılımlı sermaye kazancı için logaritma dönüşümü uyguladığımda sonuç kötüleşti. Ağı büyütmek veya küçültmek ise pek fark yaratmadı.

### 7. Özellik önemi (4:00–4:35)
Modellerin neye baktığını anlamak için her değişkeni tek tek karıştırıp başarının ne kadar düştüğünü ölçtüm. Hepsinde en önemli değişken sermaye kazancı. Ağaçlar medeni hâle çok yaslanıyor; yargucu'nun kök kuralı da zaten bu. Sinir ağları ise bu bilgiyi, benzer anlam taşıyan hanedeki rol değişkeniyle paylaşmış görünüyor.

### 8. Sonuç (4:35–5:00)
Özetle: bu veride küçük bir sinir ağı tek bir karar ağacıyla yarışıyor ama XGBoost'u geçemiyor. Embedding daha küçük bir modelle aynı sonucu verdi. Bu sonuçlar tek veri seti ve tek veri ayrımı için geçerli, genelleme yapmıyorum. Dinlediğiniz için teşekkürler.

## Önce bunları anla

| Terim | Kısa anlatım |
|---|---|
| MLP | Katmanları tam bağlı sinir ağı: her katman ağırlıklı toplam alır, ReLU uygular |
| ReLU | Negatifi sıfırlar, pozitifi aynen geçirir; ağın doğrusal olmayan ilişki öğrenmesini sağlar |
| Dropout | Eğitimde nöronların bir kısmını rastgele kapatır; ezberi azaltır |
| BCE kaybı | İkili sınıflandırmada tahmin olasılığı ile gerçek etiket arasındaki fark |
| Adam | Her ağırlık için adım boyunu uyarlayan gradyan inişi |
| Erken durdurma | Doğrulama kaybı 10 epoch iyileşmezse durup en iyi ağırlıklara dönmek |
| Embedding | Her kategoriye, eğitimle öğrenilen kısa bir sayı vektörü vermek |
| PR-AUC | Tüm eşiklerde precision ve recall dengesinin özeti; rastgele modelde yaklaşık pozitif oranı (0,24) |
| Ablation | Tek bir parçayı değiştirip etkisini ölçmek |

## Gelebilecek sorular

**Neden daha derin bir ağ kullanmadın?** Denedim: 256-128-64 (66 bin parametre) doğrulamada fark yaratmadı.

**XGBoost neden önde?** Kesin nedenini ayrıca test etmedim. Bilinen açıklama: ağaçlar tablo verisindeki keskin eşikleri doğrudan yakalar, boosting de yüzlerce ağacın hatalarını sırayla düzeltir.

**log1p neden kötüleştirdi?** Bunu ayrıca test etmedim. Bir tahmin: logaritma büyük sermaye kazancı değerlerini birbirine yaklaştırıyor ve ağın o bölgedeki eşiği öğrenmesi zorlaşıyor. Bunun "tahmin" olduğunu söyle.

**Test setini seçim için kullandın mı?** Hayır. Ayar, erken durdurma ve eşik doğrulama kümesinde seçildi.

**Yargucu'nun skoru neden önceki raporla aynı değil?** Burada tüm modeller 26.048 örnekle eğitildi. Tüm eğitim verisiyle eğitince F1 yine 0,6542 çıkıyor.

**Ayarlanmış ağaç ile ders ayarı farkı ne?** Derinlik 5 yerine 12 ve yaprakta en az 50 örnek. PR-AUC 0,698'den 0,774'e çıkıyor.

**MLP'ler ile ağaç arasındaki fark anlamlı mı?** F1'de küçük bir fark var, PR-AUC'de yok. Ağaçlar tek kez ölçüldüğü için istatistiksel bir iddiada bulunmuyorum.

**Neden PyTorch, ağı da sıfırdan yazmadın?** Bu çalışmanın sorusu modellerin karşılaştırılması; sıfırdan implementasyon önceki dersin konusuydu.

## Teslim öncesi

- [ ] Derin Öğrenme hocasına, projenin Yapay Öğrenme dersindeki ağacı karşılaştırma modeli olarak kullandığını bildir
- [ ] Ödev yönergesinde dosya biçimi, süre ve yükleme yeri şartı var mı kontrol et
- [ ] Sunumu en az iki kez süre tutarak prova et
- [ ] Videoyu kaydet, baştan sona bir kez izle
- [ ] 18 Aralık'a kadar yükle (son gün 20 Aralık)
