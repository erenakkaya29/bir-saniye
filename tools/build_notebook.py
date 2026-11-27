"""Rebuild the standalone Colab from the versioned benchmark module."""
import json
import re
from pathlib import Path

research = Path(__file__).resolve().parents[1] / "research"
source = (research / "benchmark.py").read_text(encoding="utf-8")
cells = []


def cell(kind, text):
    value = {"cell_type": kind, "metadata": {}, "id": f"bir-saniye-{len(cells):02d}",
             "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    cells.append(value)


def md(text):
    cell("markdown", text)


def code(text):
    cell("code", text)


md("""# Bir Saniye
**Türkçe bir sesli asistan ne zaman tekrar dinlemeli?** Aynı kaydı dinleyen Small ve Medium'u eşleştir. Small'ın düşük puan verdiği kayıtları ikinci kez okumak, aynı sayıda rastgele kaydı okumaktan daha iyi mi?

Colab'da **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seç. Hücreleri sırayla çalıştır. Kör etiketleme ve eşik seçimi senin kararını bekler. Kurulumdan sonra fonksiyon hücrelerini bir kez çalıştırman yeterli.

[FLEURS, CC BY 4.0](https://huggingface.co/datasets/google/fleurs) · [Whisper](https://github.com/openai/whisper)""")
code("""%pip install -q "openai-whisper==20250625" "huggingface-hub>=0.25,<2" "soundfile>=0.13,<0.14" "pyarrow>=15" "ipywidgets>=8,<9" """)
code("""import torch
if not torch.cuda.is_available():
    raise RuntimeError("Önce Çalışma zamanı türünü değiştir menüsünden T4 GPU seç.")
print("GPU", torch.cuda.get_device_name(0), "| PyTorch", torch.__version__)""")

sections = [
    ("def select(", "### Kayıt seçimi ve süre ölçümü\nSabit veri sürümünden yalnız Türkçe validation parçalarını indiriyoruz. Aynı cümle kimliğini veya aynı normalize metni taşıyan ikinci bir kaydı seçim dışında bırakıyoruz. Orijinal Whisper aynı GPU üzerinde, aynı ayarlarla çalışıyor."),
    ("def load_labels(", "### Referans ve kritik alanlar\nEtiketleme aracı sadece ses ve referansı gösterir. Sayıları değer ve sıra ile, özel isimleri metindeki biçimleriyle kaydeder. Bir cümlenin kontrol edilip edilmediği ayrıca tutulur."),
    ("def demo_examples(", "### Dinlenebilir örnekler\nÜç örneği eldeki sonuçlara göre seçiyoruz. Etiketlenmiş bir cümlede iki model aynı yanlış sayıyı verdiyse bu örneğe öncelik veriyoruz."),
    ("def routed(", "### İkinci okuma kuralı ve maliyet\nSmall'ın segment log olasılıklarını eşit ağırlıkla ortalıyoruz. Daha düşük puan ikinci okumayı tetikler. Boş segment çıktısı her zaman yeniden okunur. Model süresi sıcak modelde, GPU senkronizasyonuyla ölçülür. İndirme ve model yükleme bu süreye dahil edilmez.")
]
md("### Metin ve sayılar\nBirincil WER/CER için Türkçeye uygun küçük harf dönüşümü uygular, kesme işaretini kaldırır, diğer noktalama işaretlerini boşluğa çeviririz. CER sözcük aralarındaki boşluğu içerir. Sayı değerleri ayrı ölçülür.")
remaining = source
for marker, explanation in sections:
    before, remaining = remaining.split(marker, 1)
    code(before)
    md(explanation)
    remaining = marker + remaining
code(remaining)

md("""## 1 · Örneklemi sabitle
Varsayılan 80 kaydı, cümle başına bir kayıt olacak şekilde yarı yarıya ayırıyoruz. Süre kısıtlıysa **sesleri incelemeden** önce 40'ı seç. İki seçenek için de eğitim veya resmî test verisi kullanılmaz. Dosyalar oturumun çalışma alanına yazılır. Oturum silinirse dosyalar da kaybolur. Kalıcı kayıt için `RUN_ROOT` değerini bağladığın Drive klasörüne değiştirebilirsin.""")
code("""N = 80  # 80 → 40 geliştirme + 40 son karşılaştırma; kısa sürüm 40 → 20 + 20
RUN_ROOT = Path("/content")
run = RUN_ROOT / f"bir-saniye-{N}"
rows = prepare(run, n=N)
dev = [r for r in rows if r["split"] == "dev"]
heldout = [r for r in rows if r["split"] == "holdout"]
assert len(dev) == len(heldout) == N // 2
assert set(r["group"] for r in dev).isdisjoint(r["group"] for r in heldout)
print(f"{len(dev)} geliştirme · {len(heldout)} son karşılaştırma")""")
md("""## 2 · İlk dinleme ve kör etiketler
İlk kaydı uçtan uca takip et. Kayıt seçicisinde sesi dinle ve referansı oku. Sayı ve isimleri `|` ile ayırıp kaydet. Örneğin referans “Ayşe on yedi dedi” ise sayı alanına **17**, isim alanına **Ayşe** yaz. İkisi de yoksa boş alanlarla kaydet. Bir tarih, sıra sayısı ya da ekli sayı tanınmıyorsa dinleme notuna geçir; otomatik sayı çıkarımı Türkçe sayı dilbilgisinin yalnız temel biçimlerini kapsar. Tüm kayıtları incelemek en güvenilir seçenektir. Az sayıda kaydı işaretlersen rapor sadece gözden geçirilen örneklerin adetlerini verir.""")
code("""from google.colab import output
output.enable_custom_widget_manager()
annotate(run, rows)""")
md("""## 3 · Bir kayıt üzerinde Whisper'ı incele
Kör etiketleme bitince bu hücreyi çalıştır. Model çıktıları üretildikten sonra o koşunun kör etiketleri kilitlenir. Bir sonraki hücrede yalnız geliştirme kayıtlarını çözeceğiz. Hangi sesi neden tekrar dinletmek isterdin?""")
code("""if not (run / "predictions").exists():
    reviewed = len(load_labels(run))
    print(f"{reviewed}/{len(rows)} kayıt için kör etiket kaydedildi.")
    if input("Etiketlemeyi bitirdiysen BITTI yaz: ").strip().upper() != "BITTI":
        raise RuntimeError("Etiketleme hücresinde devam edebilirsin.")
from IPython.display import display, Audio
first = dev[0]
first_read = measure(run, [first], "small")[first["id"]]
display(Audio(filename=str(run / "audio" / (first["id"] + ".wav"))))
print("Referans", first["reference"])
print("Small", first_read["text"])
print("Segment puanları", first_read["segments"], "→ Ortalama", first_read["confidence"])
print("Ölçülen süre (s)", round(first_read["seconds"], 3))""")
md("""## 4 · Geliştirme kayıtlarında eşik seç
Puan doğruluk yüzdesi değildir. Aday eşiklerin kaç kayıt gönderdiğine ve geliştirme WER'ine bak. Aynı puanı alan kayıtları birlikte yönlendiriyoruz. Önceden belirlediğimiz bütçe yaklaşık beş kayıtta bir Medium çağrısıdır.""")
code("""small_dev = measure(run, dev, "small")
medium_dev = measure(run, dev, "medium")
suggested = threshold_for(dev, small_dev, .20)
for budget in (.10, .20, .30):
    cutoff = threshold_for(dev, small_dev, budget)
    rule = report(dev, small_dev, medium_dev, cutoff)[2]
    print(f"Hedef %{budget*100:.0f} · eşik {cutoff:.6f} · {rule['routed']}/{len(dev)} ikinci okuma · WER %{rule['wer']*100:.2f} · {rule['seconds']:.1f} s")
print("Yaklaşık %20 bütçenin tam duyarlıklı eşiği", repr(suggested))""")
code("""if (run / "decision.json").exists():
    decision = json.loads(read(run / "decision.json"))
else:
    answer = input("Seçtiğin eşik (önerilen eşik için Enter): ").strip()
    cutoff = float(answer.replace(",", ".")) if answer else suggested
    print("Geliştirmede ikinci okuma", sum(routed(v["confidence"], cutoff) for v in small_dev.values()), "/", len(dev))
    rationale = input("Bu eşiği neden seçtin? Bir cümle yaz: ")
    decision = freeze(run, cutoff, dev, small_dev, rationale)
print(decision)""")
md("""## 5 · Son karşılaştırmayı bir kez aç
Kararı sabitledikten sonra iki modelin kalan kayıtlarını çöz. Rastgele yöntem eşik kuralıyla aynı sayıda Medium çağrısı yapar. Rastgele seçim için tohum 42'dir. WER/CER tüm referans sözcükleri/karakterleri üzerinden hesaplanır. Toplamlar model çağrılarının ölçülmüş süreleridir. Örnek sayısı düşük olduğu için küçük farkları dinleyerek yorumla.""")
code("""if not (run / "decision.json").exists():
    raise RuntimeError("Önce geliştirme eşiğini ve gerekçeni kaydet.")
small = {**small_dev, **measure(run, heldout, "small")}
medium = {**medium_dev, **measure(run, heldout, "medium")}
site = run / "dist"
result = export(run, rows, small, medium, site)
import pandas as pd
display(pd.DataFrame(result["metrics"]).assign(
    wer=lambda df: (100*df.wer).round(2), cer=lambda df: (100*df.cer).round(2)
).rename(columns={"wer":"WER (%)","cer":"CER (%)","seconds":"toplam (s)","routed":"ikinci okuma","mediumCalls":"Medium çağrısı"}))
critical = result["critical"]
print(f"Kör inceleme kapsamı: {critical['reviewed']}/{critical['holdout']}")
display(pd.DataFrame(critical["policies"]).T)
for ex in result["examples"]:
    print(ex["id"], "·", ex["title"])
    display(Audio(filename=str(site / ex["audio"])))
    print("Referans", ex["reference"], "\\nSmall", ex["small"]["text"], "\\nMedium", ex["medium"]["text"])""")
md("""### Özel isimleri kulakla sınıflandır
Tablo, işaretlediğin isim için modele göre tam eşleşme sayısını gösterir. Aynı kişinin farklı yazımı ile başka bir kişinin adının duyulmasını ayırmak için kaydı tekrar dinle. Gözlemini yaz ve `kaydet` düğmesine bas. Bu yorumlar nicel tam eşleşme puanından ayrı saklanır.""")
code("""review_names(run, heldout, small, medium)""")
md("""## 6 · Demoyu güncelle
ZIP içindeki `dist/data.js` ve `dist/audio/` dosyalarını projenin aynı adlı klasörüne kopyala. `dist/index.html` yeni kayıtları gösterir. Çıktıda eşik kararı, iki modelin süreleri ve ham tahminler de bulunur. Kritik hataların nadir olduğu bir örneklemde yalnızca ölçtüğün adetleri paylaş.""")
code("""from zipfile import ZipFile, ZIP_DEFLATED
from google.colab import files
archive = run.parent / (run.name + "-sonuclar.zip")
with ZipFile(archive, "w", ZIP_DEFLATED) as z:
    for path in sorted(run.rglob("*")):
        if path.is_file() and path.relative_to(run).parts[0] != "audio":
            z.write(path, path.relative_to(run))
print("Sonuç dosyası", archive)
files.download(str(archive))""")
md("""### README için kendi bulgun
Üç İngilizce cümle yaz. Hangi kayıtta ikinci okuma anlamlı bir hatayı düzeltti? Hangi kayıtta süre harcadı ama kritik alanı düzeltemedi? Telefon hattında önce hangi varsayımı test ederdin?""")
notebook = {"cells": cells, "metadata": {"accelerator":"GPU","colab":{"name":"Bir_Saniye.ipynb"},
            "kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},
            "nbformat":4,"nbformat_minor":5}
(research/"Bir_Saniye.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
