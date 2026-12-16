# SigScope — Hilbert-փուլի թիրախի վիճակագրության գործիք

Ինտերակտիվ desktop հավելված՝ երկալիք (ամպլիտուդ + ֆազ) կոմպլեքս
ազդանշանից թիրախը աղմուկից/clutter-ից տարբերելու համար՝ **առանց**
reference-ի հետ կոնվոլյուցիայի և **առանց** Doppler FFT-ի։

Ներքին կոնվենցիա. բեռնումից հետո տվյալը պահվում է որպես `z[range, time]`
(axis 0 = range bins, axis 1 = time / impulses)։

- **Row analysis (along TIME)** → վիճակագրություն ամեն range bin-ի համար →
  Doppler / pulse-pair աշխարհ։
- **Column analysis (along RANGE)** → վիճակագրություն ամեն impulse-ի համար →
  chirp / reference-signature աշխարհ։

---

## Տեղադրում

```bash
pip install -r requirements.txt
```

(PyQt5, pyqtgraph, numpy, scipy — բոլորը մաքուր pip-ից)

## Գործարկում

```bash
# 1) ստեղծիր demo-տվյալ (փոքր, ակնթարթ բեռնվող)
python sigscope/generate_demo_data.py --out .
#    կամ իրական չափի stress-test՝
#    python sigscope/generate_demo_data.py --big --out .

# 2) բացիր հավելվածը
python run.py
```

Հավելվածում. **Load amplitude** → `amplitude.npy`, **Load phase** → `phase.npy`
(եթե axis 0-ը time է, ոչ range, հանիր "axis 0 is range" նշիչը)։

---

## Ի՞նչ կա ինտերֆեյսում

| Պանել | Ինչ է անում |
|-------|-------------|
| **Controls** (ձախ) | տվյալի բեռնում, նորմավորում, վիճակագրության ընտրություն, պարամետրեր |
| **Data image** (վերև-կենտրոն) | հիմնական 2D պատկեր (amp dB / amp / phase) + ROI տուփ; **կլիկ** → ընտրում է տող/սյուն համեմատության համար |
| **Feature map** (ներքև-կենտրոն) | windowed վիճակագրության 2D քարտեզ բոլոր տողերի վրայով — այստեղ թիրախն ի հայտ է գալիս |
| **Stat across range/time** (վերև-աջ) | global վիճակագրությունը՝ գծված ըստ line index-ի (range կամ time) |
| **Line comparison** (ներքև-աջ) | ընտրված տողերի windowed պրոֆիլները՝ վրադրված, + global-ների աղյուսակ |

Ամեն վիճակագրություն ունի **երկու ռեժիմ**.
- **Compute GLOBAL** → մեկ արժեք ամբողջ տողի/սյան համար (→ across range/time գծապատկեր)։
- **Compute WINDOWED** → սահող-պատուհան պրոֆիլ (→ feature map + համեմատություն)։
  `window` և `step`-ը կարգավորելի են (short-time վերլուծություն)։

---

## Ներդրված վիճակագրություններ

1. **Amplitude moments** — mean/std/skew/**kurtosis** (Rayleigh vs Rician vs clutter)։
2. **Circular phase (diff)** — R, circular variance, κ, Rayleigh-test՝ ֆազի
   **տարբերությունների** վրա → **Doppler-aware**, թիրախ-ուղղված։
3. **Circular phase (raw)** — նույնը հում ֆազի վրա → zero-Doppler / clutter։
4. **Pulse-pair** — `|R1|` coherence + `angle(R1)` Doppler ← **գլխավոր գործիք**,
   մեկ Doppler FFT bin-ի էժան O(N) փոխարինումը։
5. **Lag-k coherence decay** — կոհերենտության երկարությունը lag-երի վրայով։
6. **Span factor** — `|Σz|/Σ|z|` (zero-Doppler coherence)։
7. **Phase-ramp linearity** — մնացորդային coherence + slope (Doppler)։
8. **Chirp constancy** — ֆազի 2-րդ տարբերության հաստատունությունը (LFM signature,
   **օգտագործիր Column analysis-ով**)։
9. **Spectral (FFT)** — REFERENCE only, ground-truth-ի հետ համեմատության համար։
10. **Structure tensor** — 2D orientation & coherence ամպլիտուդի վրա (streak-ի
    երկրաչափություն)։

## Նորմավորում (range-based) — կարգավորելի պարամետրերով

- **Range-profile** (divide / dB) — հանում է range-ից կախված աղմուկի հատակը
  (հենց այն, ինչ երևում է քո 1-ին պատկերում)։ `range pct`-ը կարգավորելի է։
- **CA-CFAR** — cell / local training միջին; `guard`, `train`, `scale` կարգավորելի։
- **Local rank** — բաշխումից անկախ տեղային percentile; `rank window` կարգավորելի։

Բոլոր data-կախյալ պարամետրերը (window, step, lag, guard/train, sigma-ներ, pct)
կենդանի կարգավորվում են UI-ից՝ առանց վերագործարկելու։

---

## Խորհուրդ՝ ինչից սկսել

Թիրախը շարժվող է (ոչ-զրո Doppler), ուստի ամենաարագ արդյունքի համար.

1. **Row analysis → Pulse-pair → `pp_coherence` → Compute WINDOWED**։
   Feature map-ում թիրախի streak-ը վառ կդառնա։
2. Անցիր `pp_doppler` output-ին՝ clutter ridge-ը (Doppler≈0) թիրախից
   (Doppler≠0) տարբերելու համար։
3. Range-profile նորմավորումը միացրու, որ range-gradient-ը չխանգարի։
4. Կլիկ արա թիրախ-տողի և աղմուկ-տողի վրա → Line comparison-ում կտեսնես
   կոնտրաստը dwell-ի ընթացքում։

## Ֆայլերի կառուցվածք

```
run.py                     — մեկնարկ
requirements.txt
sigscope/
  core.py                  — բոլոր վիճակագրությունները (մաքուր numpy, թեստավորելի)
  normalize.py             — CFAR / range-profile / rank նորմավորում
  app.py                   — PyQt5 + pyqtgraph GUI
  generate_demo_data.py    — սինթետիկ տվյալ (շարժվող թիրախ + clutter + floor)
```

`core.py`-ի ֆունկցիաներն ամբողջովին անկախ են UI-ից — կարող ես դրանք
ուղղակի ներմուծել ML pipeline-ի feature-extraction փուլում։
