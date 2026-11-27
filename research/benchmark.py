"""Bir Saniye: corpus selection, paired routing experiment and browser export."""
import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import tempfile
import time
import unicodedata
from collections import Counter
from importlib.metadata import version
from pathlib import Path

SEED = 42
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
SHARD = "parquet-data/tr_tr/validation-00000-of-00001.parquet"
SOURCE = f"https://huggingface.co/datasets/google/fleurs/tree/{REVISION}/parquet-data/tr_tr"
ATTRIBUTION = "Google FLEURS, Turkish (tr_tr), validation · CC BY 4.0"
DECODE = dict(language="tr", task="transcribe", beam_size=5, temperature=0.0,
              fp16=True, condition_on_previous_text=False, verbose=None)


def save(path, value):
    """Atomic writes preserve the last completed recording across retries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        name = f.name
    os.replace(name, path)


def read(path):
    return Path(path).read_text(encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def lower_tr(s):
    return unicodedata.normalize("NFC", s).translate(str.maketrans("Iİ", "ıi")).lower()


def norm(s):
    text = lower_tr(s).replace("’", "").replace("'", "")
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def distance(a, b):
    last = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(last[j] + 1, curr[-1] + 1, last[j-1] + (x != y)))
        last = curr
    return last[-1]


ONES = dict(zip("bir iki üç dört beş altı yedi sekiz dokuz".split(), range(1, 10)))
TENS = dict(zip("on yirmi otuz kırk elli altmış yetmiş seksen doksan".split(), range(10, 100, 10)))
SCALES = {"bin": 1000, "milyon": 10**6, "milyar": 10**9}


def small_number(words):
    if not words:
        return None
    if len(words) == 1 and words[0].isdigit():
        return int(words[0])
    total = 0
    if len(words) > 1 and words[0] in ONES and words[1] == "yüz":
        total, words = ONES[words[0]] * 100, words[2:]
    elif words[0] == "yüz":
        total, words = 100, words[1:]
    if words and words[0] in TENS:
        total += TENS[words[0]]
        words = words[1:]
    if words and words[0] in ONES:
        total += ONES[words[0]]
        words = words[1:]
    return None if words else total


def cardinal(words):
    if words == ["sıfır"]:
        return 0
    total, previous, start = 0, float("inf"), 0
    for j, word in enumerate(words):
        if word in SCALES:
            scale = SCALES[word]
            head = small_number(words[start:j])
            if head is None and j == start == 0 and word == "bin":
                head = 1
            if head is None or scale >= previous:
                return None
            total += head * scale
            start, previous = j + 1, scale
    if total and start == len(words):
        return total
    tail = small_number(words[start:])
    return None if tail is None else total + tail


def numbers(text):
    """Ordered surface-value signature. Limited to cardinals and written numerals.

    Dates/times keep their separators; decimals keep their values. 'bir' can
    also be an article. This heuristic requires checking against blind labels.
    """
    tokens = re.findall(r"-?\d+(?:[.,:/]\d+)*|[^\W\d_]+|[^\w\s]", lower_tr(text))
    numeric = set(ONES) | set(TENS) | set(SCALES) | {"yüz", "sıfır"}
    result, i = [], 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and (tokens[j] in numeric or tokens[j].isdigit()):
            j += 1
        while j > i and cardinal(tokens[i:j]) is None:
            j -= 1
        if j > i:
            value = str(cardinal(tokens[i:j]))
            if i and tokens[i-1] == "eksi":
                value = "-" + value
            result.append(value)
            i = j
        else:
            token = tokens[i]
            if re.fullmatch(r"-?\d+(?:[.,:/]\d+)*", token):
                if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?", token):
                    token = token.replace(".", "")
                result.append(token.replace(",", "."))
            i += 1
    return result


def select(records, n=80, seed=SEED):
    if n not in (40, 80):
        raise ValueError("Choose 80, or the predeclared 40-record short run.")
    rows = sorted(records, key=lambda x: (x["group"], x["file"]))
    random.Random(seed).shuffle(rows)
    seen_groups, seen_texts, selected = set(), set(), []
    for r in rows:
        sentence = norm(r["reference"])
        if (not sentence or not (0 < r["samples"] <= 480000) or
                r["group"] in seen_groups or sentence in seen_texts):
            continue
        selected.append({**r, "split": "dev" if len(selected) < n//2 else "holdout"})
        seen_groups.add(r["group"])
        seen_texts.add(sentence)
        if len(selected) == n:
            return selected
    raise ValueError(f"Only {len(selected)} distinct eligible sentences for n={n}")


def prepare(run, n=80):
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    run = Path(run)
    audio_dir = run / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    shard = hf_hub_download("google/fleurs", SHARD, repo_type="dataset", revision=REVISION)
    parquet = pq.ParquetFile(shard)
    meta = parquet.read(columns=["id", "path", "num_samples", "raw_transcription"]).to_pylist()
    candidates = [
        dict(id=f"tr-{idx:03}", index=idx, file=Path(r["path"]).name, group=r["id"],
             samples=r["num_samples"], reference=r["raw_transcription"].strip())
        for idx, r in enumerate(meta)
    ]
    rows = select(candidates, n)
    manifest = {"dataset":"google/fleurs","revision":REVISION,"config":"tr_tr",
                "source_split":"validation","seed":SEED,"n":n,"rows":rows}
    old = run / "manifest.json"
    if old.exists() and json.loads(read(old)) != manifest:
        raise ValueError("Different selection. Use a new run directory.")
    if old.exists() and all((audio_dir/(r["id"]+".wav")).is_file() for r in rows):
        return rows
    wanted = {r["index"]:r for r in rows}
    offset = 0
    for batch in parquet.iter_batches(columns=["audio"], batch_size=8, use_threads=False):
        for k, item in enumerate(batch.column(0)):
            r = wanted.get(offset + k)
            if r is None:
                continue
            wave, rate = sf.read(io.BytesIO(item.as_py()["bytes"]), dtype="float32")
            if rate != 16000 or wave.ndim != 1 or len(wave) != r["samples"]:
                raise ValueError(f"Unexpected audio for {r['id']}")
            sf.write(audio_dir / (r["id"]+".wav"), wave, rate, subtype="FLOAT")
        offset += batch.num_rows
    save(old, manifest)
    return rows


def measure(run, rows, model_name):
    import importlib.metadata as md
    import soundfile as sf
    import torch
    import whisper
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Colab GPU for the paired benchmark.")
    run = Path(run)
    gpu = torch.cuda.get_device_properties(0)
    env = {"torch":torch.__version__, "cuda":torch.version.cuda, "gpu":gpu.name,
           "gpu_uuid":str(getattr(gpu,"uuid","unavailable")), "python":platform.python_version(),
           "whisper":md.version("openai-whisper"), "decode":DECODE, "revision":REVISION,
           "manifest":digest(json.loads(read(run/"manifest.json")))}
    env_path = run / "environment.json"
    if env_path.exists() and json.loads(read(env_path)) != env:
        raise RuntimeError("Run pairing changed (hardware/software/settings). Start a new run.")
    save(env_path,env)
    cache = run / "predictions" / model_name
    cache.mkdir(parents=True, exist_ok=True)
    missing = [row for row in rows if not (cache/(row["id"]+".json")).exists()]
    if missing:
        model = whisper.load_model(model_name, device="cuda").eval()
        try:
            with torch.inference_mode():
                warmup, _ = sf.read(run/"audio"/(rows[0]["id"]+".wav"), dtype="float32")
                model.transcribe(warmup, **DECODE)
                for row in missing:
                    wave, _ = sf.read(run/"audio"/(row["id"]+".wav"),dtype="float32")
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    prediction = model.transcribe(wave, **DECODE)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    logs = [float(seg["avg_logprob"]) for seg in prediction["segments"]]
                    # Empty decode is always reconsidered. Store null rather than infinity.
                    confidence = statistics.mean(logs) if logs and all(map(math.isfinite,logs)) else None
                    save(cache/(row["id"]+".json"), {"id":row["id"], "text":prediction["text"].strip(),
                         "segments":logs if confidence is not None else [], "confidence":confidence,
                         "seconds":elapsed, "model":model_name, "env":digest(env)})
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    result = {}
    for row in rows:
        entry = json.loads(read(cache/(row["id"]+".json")))
        if entry["env"] != digest(env) or entry["model"] != model_name or entry["id"] != row["id"]:
            raise RuntimeError("Cached prediction provenance mismatch.")
        result[row["id"]] = entry
    return result


def load_labels(run):
    p = Path(run)/"blind_labels.json"
    return json.loads(read(p)) if p.is_file() else {}


def annotate(run, rows):
    """Only audio and reference; blank lists with reviewed=True mean checked/absent."""
    import ipywidgets as w
    from IPython.display import display, Audio
    from html import escape
    run = Path(run)
    if (run/"predictions").exists():
        print("Tahminler bu klasörde zaten üretilmiş. Kör etiketler salt okunur.")
        return
    labels = load_labels(run)
    select_box = w.Dropdown(options=[(r["id"],k) for k,r in enumerate(rows)],description="Kayıt")
    ref = w.HTML()
    player = w.Output()
    nums = w.Text(description="Sayılar", placeholder="17 | 25 (sırayla, sayısal kanonik değer)")
    names = w.Text(description="Özel isim",placeholder="Meşhed | Goethe (metindeki biçimiyle)")
    status = w.HTML()
    btn = w.Button(description="Kontrol ettim; kaydet")
    def show(*_):
        row = rows[select_box.value]
        ref.value = "<p>"+escape(row["reference"])+"</p>"
        sample_labels = labels.get(row["id"],{})
        nums.value = " | ".join(sample_labels.get("numbers",[]))
        names.value = " | ".join(sample_labels.get("names",[]))
        with player:
            player.clear_output(wait=True)
            display(Audio(filename=str(run/"audio"/(row["id"]+".wav"))))
        status.value = f"{len(labels)}/{len(rows)} kayıt doğrulandı."
    def save_current(_):
        if (run/"predictions").exists():
            status.value = "Tahminler üretildi. Kör etiketler kapalı."
            return
        ident = rows[select_box.value]["id"]
        keys = [v.strip() for v in nums.value.split("|") if v.strip()]
        if any(len(numbers(v)) != 1 or numbers(v)[0] != v for v in keys):
            status.value = "Her sayı için tek kanonik değer gir. Örnek: 17 | 18"
            return
        labels[ident] = {"numbers":keys,"names":[v.strip() for v in names.value.split("|") if v.strip()]}
        save(run/"blind_labels.json", labels)
        if select_box.value < len(rows)-1:
            select_box.value += 1
        else:
            show()
    select_box.observe(show, names="value")
    btn.on_click(save_current)
    show()
    display(w.VBox([select_box,ref,player,nums,names,btn,status]))


def review_names(run, rows, small, medium):
    """Save a listener's post-decode judgments separately from blind references."""
    import ipywidgets as w
    from IPython.display import Audio, display, clear_output
    run = Path(run)
    labels = load_labels(run)
    cases = {r["id"]: r for r in rows if labels.get(r["id"], {}).get("names")}
    if not cases:
        print("Bu bölümde kör etiketlenmiş özel isim yok.")
        return
    path = run / "name_review.json"
    notes = json.loads(read(path)) if path.exists() else {}
    choice = w.Dropdown(options=list(cases), description="Kayıt")
    panel = w.Output()
    note = w.Textarea(description="Gözlem", placeholder="Hangi isim düzeldi, bozuldu veya yalnız yazımı değişti?")
    button = w.Button(description="Gözlemi kaydet")
    status = w.Label()

    def show(*_):
        i = choice.value
        with panel:
            clear_output(wait=True)
            display(Audio(filename=str(run / "audio" / (i + ".wav"))))
            print("İsimler:", ", ".join(labels[i]["names"]), "\nReferans:", cases[i]["reference"])
            print("Small:", small[i]["text"], "\nMedium:", medium[i]["text"])
        note.value = notes.get(i, "")
        status.value = ""

    def record(_):
        if not note.value.strip():
            status.value = "Önce sesle ilgili gözlemini yaz."
            return
        notes[choice.value] = note.value.strip()
        save(path, notes)
        status.value = "Kaydedildi."

    choice.observe(show, names="value")
    button.on_click(record)
    show()
    display(w.VBox([choice, panel, note, button, status]))


def name_hits(text, names):
    """Counts verbatim normalized spans; consume each occurrence at most once."""
    tokens = norm(text).split()
    used = set()
    hits = 0
    for name in sorted(names,key=lambda n:len(norm(n).split()),reverse=True):
        phrase = norm(name).split()
        if not phrase:
            continue
        for start in range(len(tokens)-len(phrase)+1):
            positions = set(range(start,start+len(phrase)))
            if not (positions & used) and tokens[start:start+len(phrase)] == phrase:
                used.update(positions)
                hits += 1
                break
    return hits


def critical_report(rows, small, medium, threshold, labels):
    reviewed = [r for r in rows if r["id"] in labels]
    summary = {"reviewed":len(reviewed),"holdout":len(rows),"policies":{}}
    for method in ("Small","Medium","Eşik"):
        counts = dict(numericUtterances=0,numericListsCorrect=0,nameMentions=0,nameHits=0)
        for row in reviewed:
            i = row["id"]
            ref = labels[i]
            use_m = method=="Medium" or (method=="Eşik" and routed(small[i]["confidence"],threshold))
            prediction = (medium if use_m else small)[i]["text"]
            if ref["numbers"]:
                counts["numericUtterances"] += 1
                counts["numericListsCorrect"] += numbers(prediction)==ref["numbers"]
            counts["nameMentions"] += len(ref["names"])
            counts["nameHits"] += name_hits(prediction,ref["names"])
        summary["policies"][method]=counts
    return summary


def demo_examples(rows, small, medium, threshold, labels):
    pool = []
    for row in rows:
        i = row["id"]
        a,b = small[i],medium[i]
        a_num,b_num = numbers(a["text"]),numbers(b["text"])
        retry = routed(a["confidence"],threshold)
        gold = labels.get(i)
        same_wrong = (a_num == b_num and a_num != gold["numbers"]
                      and bool(a_num or gold["numbers"])) if gold is not None else None
        gain = costs(row["reference"],a["text"])[0] - costs(row["reference"],b["text"])[0]
        confidence = a["confidence"]
        reason = ("Small metin puanı üretmedi." if confidence is None else
                  f"Small puanı {confidence:.3f}; kayıtlı eşik {threshold:.3f}.")
        ex = dict(id=i,title="",audio=f"audio/{i}.wav",reference=row["reference"],
                  small={k:a[k] for k in ("text","seconds","confidence")},
                  medium={k:b[k] for k in ("text","seconds","confidence")},
                  routed=retry,numberConflict=retry and a_num != b_num,sameWrongNumber=same_wrong,
                  smallNumbers=a_num, mediumNumbers=b_num, reason=reason,
                  attribution=ATTRIBUTION, source=SOURCE, group=row["group"], file=row["file"],
                  nameReview=gold["names"] if gold else [], caption="")
        pool.append((ex,gain))
    chosen = []
    def pick(title, items):
        for ex,_ in items:
            if ex not in chosen:
                ex["title"] = title
                chosen.append(ex)
                break
    pick("Aynı sayısal hata", (p for p in pool if p[0]["sameWrongNumber"]))
    pick("Sayı teyidi", (p for p in pool if p[0]["numberConflict"]))
    pick("İkinci okuma düzeltti", sorted((p for p in pool if p[0]["routed"] and p[1]>0),
                                          key=lambda p:-p[1]))
    if len(chosen)<3:
        pick("İkinci okuma hatayı artırdı", sorted((p for p in pool if p[0]["routed"] and p[1]<0),
                                                   key=lambda p:p[1]))
    if len(chosen)<3:
        pick("Tek okuma yeterli görüldü", (p for p in pool if not p[0]["routed"]))
    while len(chosen)<min(3,len(pool)):
        pick("Eşleştirilmiş kayıt",pool)
    return chosen[:3]


def export(run, rows, small, medium, site):
    """Only held-out rows enter the summary. Write data.js and audio, not the page."""
    import soundfile as sf
    run, site = Path(run), Path(site)
    decision = json.loads(read(run/"decision.json"))
    dev_entries = [small[r["id"]] for r in rows if r["split"]=="dev"]
    if digest(dev_entries) != decision["dev_predictions"]:
        raise ValueError("Frozen decision does not belong to these development predictions.")
    heldout = [r for r in rows if r["split"]=="holdout"]
    labels = load_labels(run)
    t = decision["threshold"]
    examples = demo_examples(heldout, small, medium, t, labels)
    result = {"mode":"benchmark","source":SOURCE,"threshold":t,"examples":examples,
              "metrics":report(heldout,small,medium,t),"critical":critical_report(heldout,small,medium,t,labels),
              "gpu":json.loads(read(run/"environment.json"))["gpu"], "nDev":len(dev_entries),
              "nHoldout":len(heldout),"attribution":ATTRIBUTION,"seed":SEED}
    (site/"audio").mkdir(parents=True,exist_ok=True)
    for ex in examples:
        wave,sr = sf.read(run/ex["audio"])
        sf.write(site/ex["audio"], wave, sr, subtype="PCM_16")
    (site/"data.js").write_text("window.BIR_SANIYE = "+json.dumps(result,ensure_ascii=False,allow_nan=False)+";\n",
                                encoding="utf-8")
    save(run/"results.json",result)
    with (run/"paired_predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["id","group","split","reference","small","medium","small_logprob","routed",
                         "small_s","medium_s","small_numbers","medium_numbers","reference_names_reviewed"])
        for r in rows:
            i=r["id"]
            writer.writerow([i,r["group"],r["split"],r["reference"],small[i]["text"],medium[i]["text"],
                             small[i]["confidence"],routed(small[i]["confidence"],t),small[i]["seconds"],
                             medium[i]["seconds"],numbers(small[i]["text"]),numbers(medium[i]["text"]),
                             labels.get(i,{}).get("names")])
    return result


def routed(conf, threshold):
    return conf is None or conf <= threshold


def threshold_for(dev, small, budget=.20):
    scores = sorted({small[r["id"]]["confidence"] for r in dev} - {None})
    if not scores:
        raise ValueError("No finite development scores. Inspect the recordings and model outputs.")
    # An exact tie remains a tie. Prefer fewer calls when equally close to budget.
    candidates = [math.nextafter(scores[0], -math.inf), *scores]
    return min(candidates, key=lambda t: (
        abs(sum(routed(small[r["id"]]["confidence"], t) for r in dev) - len(dev)*budget),
        sum(routed(small[r["id"]]["confidence"], t) for r in dev)))


def freeze(run, threshold, rows, small, rationale):
    if not math.isfinite(threshold) or not rationale.strip():
        raise ValueError("Choose a finite threshold and record a reason.")
    choice = dict(threshold=threshold, rationale=rationale.strip(), default_budget=.20,
                  dev_predictions=digest([small[r["id"]] for r in rows if r["split"]=="dev"]))
    path = Path(run)/"decision.json"
    if path.exists() and json.loads(read(path)) != choice:
        raise RuntimeError("Decision already frozen. A new experiment needs a new development decision and holdout.")
    save(path,choice)
    return choice


def costs(reference, hypothesis):
    ref, hyp = norm(reference), norm(hypothesis)
    return distance(ref.split(), hyp.split()), len(ref.split()), distance(ref, hyp), len(ref)


def report(rows, small, medium, threshold, seed=SEED):
    ids = [r["id"] for r in rows]
    chosen = {i for i in ids if routed(small[i]["confidence"],threshold)}
    sampled = set(random.Random(seed).sample(ids,len(chosen)))
    result = []
    for policy, second in [("Small",set()),("Medium",set(ids)),("Eşik",chosen),("Rastgele",sampled)]:
        totals = [0]*4
        seconds = 0.
        for row in rows:
            i = row["id"]
            out = medium[i] if i in second else small[i]
            totals = [a+b for a,b in zip(totals,costs(row["reference"],out["text"]))]
            seconds += (0 if policy=="Medium" else small[i]["seconds"]) + (medium[i]["seconds"] if i in second else 0)
        result.append(dict(policy=policy, wer=totals[0]/totals[1],cer=totals[2]/totals[3],
                           seconds=seconds,routed=len(second) if policy in ("Eşik","Rastgele") else 0,
                           mediumCalls=len(second),n=len(rows)))
    return result
