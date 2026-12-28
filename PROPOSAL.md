# Proposta di esperimento — Traccia E (instruction tuning)

> **Bozza, aggiornata al 03/12/2026** con i risultati dell'esperimento principale, l'analisi degli errori e l'esperimento successivo (più esempi con vincoli), pre-registrato e poi eseguito. Le parti **[DA COMPLETARE]** richiedono informazioni che ancora non abbiamo (nomi, budget del docente). Le scelte segnate con *(proposta)* sono ancora da confermare.

- **Team / autori:** Triple M (Massimiliano Conti, Mattia Gomboli, Martina Pinfildi)

- **Traccia principale:** E — instruction tuning del modello base da 50B token.

- **Domanda di ricerca (una frase):** A parità di dati, ordine, iperparametri e numero di aggiornamenti, calcolare la loss solo sulle risposte dell'assistente (invece che su tutti i token della conversazione) migliora la capacità del modello MiniPLE 50B di seguire istruzioni verificabili?

- **Ipotesi e meccanismo:**
  Con la loss su tutti i token, parte dell'apprendimento va a imitare il testo dell'utente: domande, testi da riassumere, messaggi di sistema che si ripetono uguali in molti esempi. Con la loss solo sulle risposte, tutto il segnale va al comportamento che vogliamo: rispondere e fermarsi con `<|assistant_end|>`.
  - **Previsione principale:** il modello addestrato solo sulle risposte ottiene un'accuratezza IFEval (prompt-level, strict) più alta.
  - **Previsione secondaria:** il modello addestrato su tutti i token dimentica meno le capacità di base (CE sul testo inglese L2 e i 4 benchmark), perché il suo obiettivo è più simile a quello del pretraining.
  - **Perché la domanda è aperta:** in letteratura il risultato non è scontato. Alcuni lavori riportano che includere la loss sulle istruzioni può aiutare, soprattutto con risposte brevi o pochi dati (Shi et al., 2024, *Instruction Tuning With Loss Over Instructions*, da verificare).

- **Metrica principale e criterio di successo:**
  - **Metrica:** accuratezza IFEval *prompt-level strict* sui 541 prompt completi, con decodifica greedy, un template chat fisso e un massimo di [DA COMPLETARE, *(proposta)* 512] token generati.
  - **Successo:** il braccio "solo risposte" supera il braccio "tutti i token" con un intervallo di confidenza al 95% (bootstrap appaiato sui prompt) che non contiene lo zero.
  - **Ipotesi rifiutata:** l'intervallo contiene lo zero (differenza non distinguibile dal rumore), oppure il braccio "tutti i token" è migliore. Un risultato nullo verrà riportato come tale.
  - **Metriche secondarie:**
    - IFEval instruction-level (strict e loose), riportate separatamente dal prompt-level;
    - CE sui token delle risposte del test interno, misurata sugli stessi token per entrambi i bracci;
    - mantenimento delle capacità: CE L2 congelata (base 50B: 2,799718) e i 4 benchmark (base 50B: HellaSwag acc_norm 39,23; PIQA acc 67,95; ARC-Easy acc 58,38; ARC-Challenge acc_norm 27,65; valori forniti, da rimisurare);
    - un set fisso di **38 prompt pre-registrati** con griglia di valutazione (`eval/fixed_prompts.jsonl`, `eval/RUBRIC.md`), salvato su Git il 04/12/2026 prima di generare le risposte (vedi sotto).

- **Controllo e trattamento:**

  | Braccio | Descrizione |
  |---|---|
  | **Base** | Il modello 50B senza SFT, valutato con lo stesso template e la stessa decodifica: misura quanto la SFT migliora rispetto al punto di partenza |
  | **SFT-risposte** (trattamento) | Loss solo sui token delle risposte e su `<|assistant_end|>` |
  | **SFT-tutto** (ablation) | Loss su tutti i token tranne il primo `<|bos|>` |

  - **Cosa resta fisso:** conversazioni, ordine (seed 1337), template, tokenizer, ottimizzatore, schedule, numero di aggiornamenti, sequenze per aggiornamento.
  - **Cosa cambia:** solo la maschera della loss.
  - **Nota:** il braccio "tutto" ha circa il 23% di token-target in più per aggiornamento (dal pilota: 81% dei token sono risposte). In entrambi la loss è la media sui token-target del batch. Il calcolo per aggiornamento (forward/backward sulle stesse sequenze) è identico.

- **Parametri** (totali / allenabili / attivi / ausiliari) **e VRAM attesa:**
  - Fine-tuning completo, nessun adapter: 146.496.016 totali, 146.496.016 allenabili, 146.496.016 attivi per token, 0 ausiliari.
  - VRAM misurata: picco di **15,9 GiB** su 24 GiB (micro-batch 16 × 2048 token, bf16, decoder compilato, Liger). Velocità circa **66.000 token reali/s** sulla RTX 3090.

- **Checkpoint di partenza e budget ereditato:**
  - `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
  - Pretraining ereditato: 49.999.872.000 token, riportati separatamente dai token e dalle ore GPU della SFT.
  - Si caricano solo i **pesi del modello**: ottimizzatore e schedule sono nuovi.
  - Seed: 1337.

- **Dati, tokenizer, split, mix, esposizioni ripetute:**
  - **Fonte:** `HuggingFaceTB/smol-smoltalk`, revisione `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc` (anche in `revisione_dataset.txt`), licenza Apache-2.0.
  - **Tokenizer:** quello congelato del progetto (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`), con i token speciali chat già presenti (`<|user_start|>` … `<|assistant_end|>`, id 32760–32763). Il base model non li ha mai visti durante il pretraining: li impara nella SFT.
  - **Template:**
    ```
    <|bos|> + per ogni turno: <|user_start|>testo<|user_end|> / <|assistant_start|>testo<|assistant_end|>
    ```
    I messaggi di sistema vengono uniti al primo messaggio utente, separati da una riga vuota.
  - **Split** (per conversazione, prima di qualsiasi packing):
    - train = split train del dataset;
    - dev e test = split test del dataset, diviso 50/50 con un hash stabile;
    - dal train si rimuovono le conversazioni o i primi prompt identici a dev/test (dopo normalizzazione di maiuscole e punteggiatura).
  - **Esclusioni:** conversazioni non alternate, senza risposta finale, con testo di token speciali, oppure più lunghe di 2048 token (circa 1,4% nel pilota, scartate e non troncate). Vengono escluse anche le conversazioni che condividono 13 parole consecutive con un prompt IFEval.
  - **Pilota dei dati** (5.000 righe per split di origine):
    - train 4.799 conversazioni, 3,78M token, 3,08M token-target;
    - dev 2.471 conversazioni;
    - test 2.403 conversazioni;
    - 130 conversazioni di train (2,6%) rimosse perché il loro prompt compariva anche nella parte test del dataset originale.
  - **Mix:** proporzioni naturali delle fonti del dataset, riportate per numero di token.
  - **Esposizioni ripetute:** nessuna, 1 epoca (esperimento principale). Nell'esperimento successivo il solo sottoinsieme `smol-contraints` viene visto 4 volte, a parità di calcolo (vedi sotto).

- **Budget di token, griglia di valutazione, learning rate:**
  - **Token:** tutto il train pulito, 1 epoca: **423.699 conversazioni, 339.188.628 token, di cui 276.560.899 di risposta** (token-target del braccio principale). Impacchettate in 178.872 righe da 2049 token (efficienza 92,5%), cioè **5.589 aggiornamenti** da 32 righe; warmup 168 aggiornamenti.
  - **Dati preparati** (`data/sft_smoltalk`, ~6 minuti su Vast). Rimozioni dal train su 460.341 righe:
    - 16.355 (3,6%) con 13 parole consecutive in comune con un prompt IFEval;
    - 14.427 (3,1%) con prompt presente anche in dev/test;
    - 5.540 (1,2%) più lunghe di 2048 token;
    - 258 senza risposta finale;
    - 62 doppioni.

    Dev: 11.246 conversazioni; test: 11.492 conversazioni.
  - **Valutazione durante il training:** CE delle risposte sul dev ogni 10% dell'allenamento, più alla fine.
  - **Ottimizzatore e LR:** MuonAdamW come nel pretraining (Muon per le matrici nascoste, AdamW per embedding e norme). I picchi di LR sono quelli del pretraining (AdamW 6e-4, Muon 8e-4) moltiplicati per un fattore scelto nel pilota tra 0,03, 0,1 e 0,3. Warmup sul 3% degli aggiornamenti, poi decadimento lineare. Stessa griglia per entrambi i bracci; ciascun braccio usa il suo migliore sul dev, così il budget di tuning è uguale.
  - **Batch:** 32 righe da 2048 token per aggiornamento (micro-batch 16 × accumulo 2 = 65.536 posizioni). Conversazioni intere impacchettate nelle righe (mai spezzate), ognuna con il proprio `<|bos|>` come nel pretraining; efficienza di riempimento attesa circa 97%. La loss è la media su tutti i token-target dell'aggiornamento.

- **GPU, ore stimate per run e totali:**
  - 1 × RTX 3090 24 GB su Vast.ai, on-demand.
  - Stima *(da confermare nel pilota)*:

    | Attività | Ore GPU stimate |
    |---|---|
    | Preparazione dati completa | circa 1 ora (soprattutto CPU) |
    | Valutazione del modello base | circa 1 ora |
    | Pilota del LR (3 valori × 2 bracci su un sottoinsieme) | circa 1–2 ore |
    | Due run principali | circa 1,5 ore ciascuno |
    | Valutazioni finali | circa 1 ora per modello |
    | **Totale** | **circa 10–12 ore** |

    Misure reali: preparazione dati 6 minuti; prova tecnica 2,3 minuti; ogni run del pilota circa 6,8 minuti; run completo stimato circa 1,5 ore.

  - Budget assegnato dal docente: [DA COMPLETARE].
  - Spesa reale su Vast.ai: **14,22 $ in totale** (vedi "Costo totale" sotto il registro).

- **Pilota, controllo di correttezza, ablation:**
  - **Correttezza:**
    1. test automatici del formato e della maschera (11 test, superati);
    2. ispezione manuale di token e maschera con il tokenizer reale (fatta: `[LOSS]` solo su risposta e `<|assistant_end|>`);
    3. test dello shift tra input e target;
    4. *overfit* di un mini-batch di 8 conversazioni: la loss deve scendere quasi a zero;
    5. stessa loss media con il backend GPU e con quello CPU sulla stessa maschera (il backend CPU di `model.py` divide per tutti i token e non solo per quelli mascherati: va corretto);
    6. una prova di generazione in chat che si fermi su `<|assistant_end|>`.
  - **Pilota (fatto):** prime 20.000 conversazioni del train (263 aggiornamenti), stessi iperparametri del run completo, valori di LR 0,03 / 0,1 / 0,3 / 1,0 per entrambi i bracci. Selezione sulla loss delle risposte del **dev** (1.000 conversazioni), mai sul test.
    - **Regola fissata prima di vedere i risultati di 1,0:** se 1,0 migliora la loss dev di meno di 0,01 rispetto a 0,3, si sceglie 0,3.
    - **Risultati:**

      | lr-scale | dev "solo risposte" | dev "tutto" | L2 "solo risposte" | L2 "tutto" |
      |---|---:|---:|---:|---:|
      | 0,03 | 1,5714 | 1,5846 | 2,8537 | 2,8445 |
      | 0,1 | 1,4802 | 1,4879 | 2,9120 | 2,9073 |
      | **0,3** | **1,4177** | **1,4211** | 3,0260 | 3,0182 |
      | 1,0 | 1,4260 | 1,4207 | 3,3770 | 3,3091 |

    - **Scelta: lr-scale 0,3 per entrambi i bracci.** Per "solo risposte" è il minimo interno alla griglia (1,0 peggiora). Per "tutto", 1,0 migliora di 0,0004 (sotto soglia) con molta più dimenticanza (L2 3,31 contro 3,02).
    - **Limite:** il LR è scelto su un run 21 volte più corto di quello completo.
  - **Ablation:** il braccio SFT-tutto.

- **Condizioni di arresto e salvataggio dei checkpoint:**
  - Durata fissa (1 epoca), senza arresto anticipato basato sul test.
  - Il run si interrompe in caso di loss NaN o divergenza.
  - Si salvano il checkpoint finale e quelli ai punti di valutazione sul dev, con SHA256.
  - Il checkpoint finale riportato è l'ultimo, non il migliore sul test.

- **Valutazione finale e test intatto:**
  - Le decisioni (LR, batch, eventuali correzioni) si prendono **solo** sul dev.
  - Lo split di test interno e IFEval si usano **solo alla fine**, una volta per modello, con template, decodifica e numero massimo di token fissati in anticipo.
  - I 4 benchmark e la CE L2 vengono misurati per il modello base e per entrambi i bracci.
  - Se si usa un modello giudice esterno, va dichiarato e calibrato su esempi valutati da noi [DA COMPLETARE: chiedere al docente se è permesso].

- **Riferimenti principali e revisioni del codice:**
  - Codice: `spindro/miniple-challenge` v1.1.0 (commit `9d61d15`), nostro ramo `mio-esperimento`.
  - Dataset: HuggingFaceTB/smol-smoltalk; SmolLM2 (Allal et al., 2025, arXiv 2502.02737).
  - Zhou et al., 2023, *Instruction-Following Evaluation for Large Language Models* (IFEval, arXiv 2311.07911) e codice ufficiale google-research `instruction_following_eval`.
  - Documentazione TRL SFTTrainer (serializzazione chat, maschere), come riferimento concettuale.
  - Shi et al., 2024, *Instruction Tuning With Loss Over Instructions* (da verificare).

- **Rischi e incertezze noti:**
  1. **Effetto pavimento:** un modello da 146M parametri potrebbe ottenere punteggi IFEval bassi in entrambi i bracci, rendendo la differenza difficile da misurare. Con 541 prompt l'errore standard è di circa 1,5–2 punti percentuali.
  2. **Un solo seed:** il risultato sarà preliminare. Se il budget lo permette, si ripete con i seed 1338 e 1339.
  3. **Valutazione da costruire:** il codice del progetto non supporta generazione né IFEval; va scritto e verificato.
  4. **Maschera e media della loss:** il backend CPU della loss divide per tutti i token; senza correzione le loss non sono confrontabili tra CPU e GPU.
  5. **Duplicati non esatti:** prompt quasi identici tra train e test non vengono rilevati (rimozione solo esatta dopo normalizzazione). È un limite da dichiarare.
  6. **Scelte di formato:** unire i messaggi di sistema alla domanda e scartare le conversazioni lunghe influenzano cosa impara il modello.
  7. **Lingua:** solo inglese.

## Risultati dell'esperimento principale (03/12/2026)

Valutazione eseguita una sola volta alla fine, con decodifica greedy (massimo 512 token), i 541 prompt IFEval e tutto il test interno (11.492 conversazioni).

| | Base 50B | SFT-risposte | SFT-tutto |
|---|---:|---:|---:|
| IFEval prompt strict | 0,207 | 0,131 | 0,120 |
| IFEval prompt loose | 0,220 | 0,153 | 0,144 |
| IFEval instruction strict | 0,319 | 0,246 | 0,228 |
| IFEval prompt strict, se copiare la domanda conta come errore (diagnostica nostra) | 0,037 | 0,107 | 0,094 |
| Risposte che finiscono con `<\|assistant_end\|>` (IFEval / prompt di test) | 0% / 0% | 61,9% / 92,0% | 58,8% / 87,0% |
| Loss delle risposte sul test | 1,888 | 1,134 | 1,139 |
| Loss L2 congelata | 2,800 | 3,330 | 3,232 |
| ARC-Easy acc | 58,4 | 51,8 | 52,0 |
| ARC-Challenge acc_norm | 27,9 | 24,9 | 25,2 |
| HellaSwag acc_norm | 39,1 | 36,5 | 37,5 |
| PIQA acc | 67,5 | 63,6 | 63,3 |
| Ore GPU della SFT | — | 1,30 | 1,31 |

- **Domanda di ricerca:** SFT-risposte − SFT-tutto = **+1,1 punti** su IFEval prompt strict (IC 95% bootstrap appaiato da −1,5 a +3,7; 28 prompt risolti solo da SFT-risposte, 22 solo da SFT-tutto). L'intervallo contiene lo zero: **l'ipotesi principale non è confermata** (risultato nullo). La previsione secondaria è confermata: SFT-tutto dimentica meno (L2 3,23 contro 3,33), con benchmark simili.
- **Il base sembra migliore su IFEval, ma è un artefatto.** Il modello base non risponde: continua il testo della domanda fino al limite di token. 418 risposte su 541 contengono almeno 8 parole consecutive della domanda (SFT: 108 e 92). Così supera "per caso" i controlli che cercano parole o formati già scritti nella domanda: "includi la parola X" 0,82 (SFT 0,18–0,26), post scriptum 0,77, titolo 0,86. Dove serve fare davvero qualcosa vince la SFT: elenchi puntati 0,06 → 0,26–0,29, parole vietate 0,08 → 0,43, numero di parole 0,35 → 0,48. Se una risposta che copia la domanda conta come errore, il base scende a 0,037 contro 0,107 e 0,094. Questa regola (8 parole in comune, esclusi i prompt che chiedono di ripetere la domanda) è una nostra diagnostica fatta dopo aver visto i risultati, non una metrica ufficiale. Script: `ifeval_analysis.py`.
- **Difetto principale della SFT:** il 38% delle risposte IFEval arriva a 512 token senza fermarsi, e l'87% di queste è un ciclo (la stessa frase ripetuta). Sui prompt di test, più simili ai dati di training, succede solo nell'8–13% dei casi.
- **Dimenticanza:** rispetto al base la SFT perde da 1 a 7 punti sui benchmark (soprattutto ARC-Easy e PIQA).

## Esperimento successivo (pre-registrato prima di vederne i risultati): più esempi con vincoli

- **Osservazione:** gli errori della SFT si concentrano sulle istruzioni di formato: tutto minuscolo 0,00, JSON 0,00, testo tra virgolette 0,05, frase finale prestabilita 0,12, numero di paragrafi 0,07. In Smol-SmolTalk il sottoinsieme con vincoli simili a IFEval (`smol-contraints`, nome come nel dataset) è circa il 7,5% delle conversazioni ma solo il **2,1% dei token**, perché le risposte sono corte (219 token in media contro 1.079 di `smol-magpie-ultra-short`; stime dal pilota dei dati). Con la loss mediata sui token-target, riceve circa il 2% del segnale di training.
- **Ipotesi:** IFEval è limitato da quanto poco segnale sui vincoli riceve il modello, non solo dalla sua dimensione. Vedere quelle conversazioni 4 volte (circa l'8% dei token) **a parità di calcolo** migliora IFEval.
- **Perché 4 volte:** in pretraining ripetere gli stessi dati fino a circa 4 volte vale quasi quanto avere dati nuovi (Muennighoff et al., 2023, *Scaling Data-Constrained Language Models*); un fattore più alto rischia la memorizzazione. In SFT è da verificare.
- **Controllo:** SFT-risposte, già allenato e valutato.
- **Trattamento:** identico al controllo (loss solo sulle risposte, lr-scale 0,3, seed 1337, **5.589 aggiornamenti** da 32 righe, stesse valutazioni). Cambia solo il mix: `--upsample smol-contraints=4 --total-updates 5589`.
  - Per tenere uguale il calcolo si scarta a caso circa il 2% delle righe impacchettate, quindi le altre fonti si vedono circa il 98% delle volte.
  - Le conversazioni con vincoli sono corte e riempiono meglio le righe: nel pilota l'efficienza di riempimento sale dal 93% al 97%. Quindi, a parità di posizioni, ci sono circa il 4% di token reali in più per aggiornamento. Lo dichiariamo come differenza residua.
- **Previsione principale:** IFEval prompt strict sopra 0,131, con IC 95% del bootstrap appaiato che non contiene lo zero.
- **Previsioni secondarie:**
  1. il guadagno si concentra nelle categorie di formato (maiuscole/minuscole, formato, inizio/fine, punteggiatura);
  2. sale anche il punteggio in cui copiare la domanda conta come errore, quindi il guadagno non passa dalla copia;
  3. la loss di test scende su `smol-contraints` e sale al massimo di 0,02 sulle altre fonti;
  4. L2 e benchmark restano entro circa 1 punto dal controllo;
  5. più risposte IFEval si fermano da sole.
- **Ipotesi rifiutata:** l'intervallo contiene lo zero, oppure il trattamento è peggiore. Un risultato nullo verrà riportato come tale.
- **Limiti:**
  - `smol-contraints` è costruito per assomigliare a IFEval, quindi un guadagno misura in parte il trasferimento verso una distribuzione simile. Restano escluse le conversazioni con 13 parole consecutive in comune con un prompt IFEval.
  - Un solo seed: il bootstrap misura la variabilità dei prompt, non quella del training. Come riferimento, i due bracci principali differiscono di 1,1 punti. Se il budget lo permette, si ripete con il seed 1338.
- **Costo stimato:** circa 1,3 ore di training e 0,5 ore di valutazione (`run_improve.sh`).

### Risultati dell'esperimento successivo (03/12/2026)

**Correzione sulla dose.** Le stime del 7,5% delle conversazioni e del 2,1% dei token venivano dal pilota dei dati, che leggeva al massimo 5.000 righe per fonte e quindi sovrastimava le fonti piccole. Nei dati completi `smol-contraints` è il 4,2% delle conversazioni del controllo (17.593) e circa l'1% dei token. Con il fattore 4 il trattamento lo ha visto 70.137 volte, cioè il **3,9% dei token**, non circa l'8% come previsto. A parità di aggiornamenti (5.589) sono state scartate a caso 589 righe su 179.437 (0,3%).

| | SFT-risposte (controllo) | SFT-vincoli×4 |
|---|---:|---:|
| IFEval prompt strict | 0,131 | 0,135 |
| IFEval prompt loose | 0,153 | 0,165 |
| IFEval instruction strict | 0,246 | 0,259 |
| IFEval instruction loose | 0,275 | 0,305 |
| IFEval prompt strict, se copiare la domanda conta come errore | 0,107 | 0,116 |
| Risposte che si fermano da sole (IFEval / prompt di test) | 61,9% / 92,0% | 60,6% / 89,0% |
| Loss delle risposte sul test (tutte le fonti) | 1,134 | 1,135 |
| Loss sul test di `smol-contraints` | 1,218 | **1,092** |
| Loss L2 congelata | 3,330 | 3,330 |
| ARC-Easy acc / ARC-Challenge acc_norm | 51,8 / 24,9 | 52,1 / 25,7 |
| HellaSwag acc_norm / PIQA acc | 36,5 / 63,6 | 36,6 / 65,0 |
| Ore GPU (training) | 1,30 | 1,52 |

- **Previsione principale non confermata.** Prompt strict +0,4 punti, IC 95% da −2,4 a +3,3 (32 prompt risolti solo dal trattamento, 30 solo dal controllo). Risultato nullo.
- **Previsione 1, confermata solo in parte.** Su 4 gruppi di categorie indicati in anticipo, migliora solo quello del **formato** (`detectable_format`): da 0,344 a **0,471**, cioè +12,7 punti, con IC 95% da +5,1 a +20,5 (bootstrap appaiato sui prompt, 157 istruzioni). Crescono elenchi puntati (0,26 → 0,39), sezioni multiple (0,36 → 0,57), sezioni evidenziate (0,35 → 0,48) e JSON (0 → 0,06). Maiuscole/minuscole, inizio/fine e punteggiatura restano invariate entro il rumore. Su tutte le istruzioni la differenza strict è +1,3 punti (IC da −1,4 a +4,1). Script: `ifeval_analysis.py --compare`.
- **Previsione 2, nella direzione attesa ma non testata.** Il punteggio in cui copiare la domanda conta come errore sale da 0,107 a 0,116.
- **Previsione 3, confermata.** La loss di test scende di 0,126 su `smol-contraints`; sulle altre fonti cambia al massimo di ±0,02 (`everyday-conversations` −0,022, tutte le altre entro ±0,003).
- **Previsione 4, confermata.** L2 è identica (3,3296 contro 3,3302) e i benchmark sono uguali o un po' migliori (PIQA +1,4 punti).
- **Previsione 5, non confermata.** La percentuale di risposte che si fermano da sole non sale (60,6% contro 61,9%), e i cicli restano il difetto principale (166 risposte su 213 arrivate al limite).
- **Interpretazione:** più esempi con vincoli insegnano davvero il formato richiesto (elenchi, sezioni) senza costi su resto e dimenticanza. Questo però non basta a far passare più prompt interi, perché un prompt IFEval contiene spesso più istruzioni e il modello continua a fallire quelle di altro tipo (minuscole, virgolette, frase finale) e a non fermarsi. La dose effettiva (3,9% dei token) è stata circa la metà di quella pianificata. Un fattore più alto è una continuazione naturale, ma va pre-registrato come nuovo esperimento.
- **Limiti:** un solo seed: il bootstrap misura la variabilità dei prompt, non quella del training. Il gruppo "formato" era tra quelli indicati in anticipo, ma è uno di 4 confronti. Con la correzione di Bonferroni (IC al 98,75%) l'intervallo va da +3,2 a +22,6 punti: resta sopra zero.

## Set di prompt pre-registrato (04/12/2026)

- **File:**
  - `eval/fixed_prompts.jsonl`, SHA256 `d6db302507824d53d8c437b154360f86a8425ef0b17e0f344f07c6ede91c56c1`;
  - `eval/RUBRIC.md`, SHA256 `e2bb877414e1cbc458a33d752e71da8328c05cb3a95354e2b3fd1b03ccdeee7a`;
  - script `fixed_prompts.py` (controlli automatici, foglio di valutazione alla cieca, punteggi e bootstrap).
- **Contenuto:** 38 prompt in 5 gruppi.
  - 12 con vincoli che l'esperimento "vincoli sintetici" insegnerà;
  - 5 con vincoli che non insegnerà (controllo);
  - 5 con vincoli già presenti nei dati;
  - 4 con due vincoli insieme;
  - 12 richieste aperte.

  Nessun prompt condivide 6 parole consecutive con IFEval.
- **Valutazione:**
  - controlli automatici strict sui 26 prompt con vincoli;
  - griglia umana alla cieca su tutti i 38 prompt: tre criteri (istruzioni, contenuto, forma), da 0 a 2 ciascuno.
- **Perché serve:**
  - la traccia E lo richiede esplicitamente;
  - l'esperimento "vincoli ×4" è stato deciso dopo aver visto le risposte IFEval, quindi per gli esperimenti successivi IFEval ha fatto anche da set di sviluppo. Lo dichiariamo. Questo set, scritto prima di vedere qualsiasi sua risposta, è la verifica intatta.
- **Prima dell'uso:** nessuna risposta è ancora stata generata. Si generano le risposte di tutti i modelli con lo stesso comando, nella prossima sessione GPU.

## Terzo esperimento (pre-registrato il 04/12/2026, prima di eseguirlo): vincoli sintetici verificati

- **Osservazione** (analisi delle risposte IFEval di SFT-vincoli×4):
  - circa un quarto delle istruzioni IFEval riguarda tipi che nei dati SFT non compaiono quasi mai. Su 372 conversazioni con vincoli del pilota: nessuna con "tutto tra virgolette" o "ripeti la richiesta", 1 con "niente virgole", 2 con JSON;
  - su questi tipi il modello è vicino a zero;
  - "vincoli ×4" ha migliorato solo i tipi già presenti nei dati;
  - i prompt con 2 o più istruzioni passano solo nel 3–5% dei casi, contro il 21% di quelli con un'istruzione.
- **Ipotesi:** il modello sbaglia questi vincoli perché non li ha mai visti, non perché è troppo piccolo per eseguirli. Aggiungere esempi corretti di questi tipi li fa imparare, senza peggiorare il resto.
- **Dati sintetici** (`sft_synth.py`, nessun modello esterno):
  - **10.000 conversazioni** costruite da conversazioni reali a un solo turno di `smol-magpie-ultra-short` e `openhermes-50k`, ognuna usata una volta sola. Filtri:
    - risposte da 30 a 600 token, senza codice;
    - domande fino a 200 token che non iniziano con un messaggio di sistema ("You are…");
    - per "ripeti la richiesta", solo domande di un paragrafo e al massimo 80 parole.

    *Modifica prima dell'esecuzione (04/12/2026)*: nella prova sui dati del pilota il limite iniziale di 400 token lasciava troppe poche conversazioni `magpie` (meno dell'1%) e alcune domande contenevano messaggi di sistema. Abbiamo cambiato solo i filtri, senza aver visto alcun risultato del modello. Con i filtri nuovi il pilota dava 155 conversazioni adatte su circa 3.400, cioè circa 14.000 sui dati completi: per questo il numero è sceso da 24.000 a 10.000, ognuna vista 2 volte nel training (`--upsample synth-constraints=2`). Il totale è circa 20.000 esposizioni, vicino alle 24.000 pianificate;
  - a ciascuna si aggiunge un'istruzione con parole nostre (5–6 formulazioni per tipo) e la risposta si trasforma con una regola: tutto minuscolo, virgole tolte, tutto tra virgolette, domanda copiata all'inizio, risposta dentro un oggetto JSON, frase finale esatta;
  - il 75% ha un vincolo (6 tipi in parti uguali) e il 25% due vincoli compatibili (5 coppie in parti uguali);
  - ogni esempio è verificato con gli stessi controlli strict del set pre-registrato; quelli che non passano vengono scartati;
  - si scartano anche formulazioni ed esempi che condividono 6 parole consecutive con un prompt IFEval o con `eval/fixed_prompts.jsonl`;
  - dev e test vengono copiati identici.
- **Controllo:** SFT-vincoli×4 (già allenato e valutato).
- **Trattamento:** identico (loss solo sulle risposte, lr-scale 0,3, seed 1337, `--upsample smol-contraints=4`, **5.589 aggiornamenti**), con i dati di `data/sft_synth`, cioè l'originale più i sintetici, e `--upsample synth-constraints=2`. A parità di calcolo, le righe in eccesso vengono scartate a caso.
- **Gruppi pre-registrati di istruzioni IFEval** (`ifeval_analysis.py`):
  - *allenati* (230 istruzioni): `english_lowercase`, `no_comma`, `quotation`, `repeat_prompt`, `json_format`, `end_checker`. Livello del controllo: **0,065**;
  - *di controllo* (119 istruzioni, non toccati dai sintetici): `english_capital`, `two_responses`, `response_language`, `number_paragraphs`, `nth_paragraph_first_word`. Livello del controllo: **0,050**.
- **Previsione principale:** IFEval prompt strict sopra quello del controllo (0,135), con IC 95% del bootstrap appaiato che non contiene lo zero.
- **Previsione sul meccanismo:**
  - le istruzioni del gruppo *allenati* migliorano, con IC che non contiene lo zero;
  - il gruppo *di controllo* cambia molto meno, con IC che contiene lo zero;
  - lo stesso schema compare nei gruppi `treated` e `control` del set pre-registrato.
- **Previsioni secondarie:**
  - la loss di test sulle fonti originali non peggiora di più di 0,02;
  - L2 e benchmark restano entro circa 1 punto;
  - il punteggio umano sui prompt aperti non scende di più di 0,5 su 6.
- **Ipotesi rifiutata:** il gruppo *allenati* non migliora (IC con lo zero). Oppure migliorano allo stesso modo anche i tipi di controllo: in quel caso il guadagno non viene dalla copertura dei dati e lo diremo.
- **Limiti dichiarati in anticipo:**
  - prendiamo di mira di proposito tipi di istruzione noti di IFEval, quindi su IFEval il guadagno misura soprattutto la copertura;
  - la generalizzazione a formulazioni nuove si giudica sul set pre-registrato;
  - un solo seed.
- **Costo stimato:** circa 0,2 ore per i dati, 1,5 ore di training, 0,7 ore per valutazione e risposte ai 38 prompt di tutti i modelli (`run_synth.sh`).

### Risultati del terzo esperimento (04/12/2026)

Dati effettivi: 10.000 conversazioni sintetiche, viste 19.869 volte nel training (9.999 uniche: una è finita tra le righe scartate a caso per tenere uguale il calcolo), pari all'1,7% dei token. `smol-contraints` è stato visto 69.915 volte, come nel controllo.

| | SFT-vincoli×4 (controllo) | SFT-sintetici |
|---|---:|---:|
| **IFEval prompt strict** | 0,135 | **0,170** |
| IFEval prompt loose | 0,165 | 0,201 |
| IFEval instruction strict / loose | 0,259 / 0,305 | 0,294 / 0,324 |
| IFEval prompt strict, se copiare la domanda conta come errore | 0,116 | 0,139 |
| Risposte che si fermano da sole (IFEval / prompt di test) | 60,6% / 89,0% | 59,1% / 90,5% |
| Loss delle risposte sul test | 1,135 | 1,136 |
| Loss L2 congelata | 3,330 | 3,328 |
| ARC-Easy acc / ARC-Challenge acc_norm | 52,1 / 25,7 | 52,4 / 26,1 |
| HellaSwag acc_norm / PIQA acc | 36,6 / 65,0 | 36,9 / 64,7 |

- **Previsione principale confermata.** Prompt strict **+3,5 punti**, IC 95% **da +0,6 a +6,5** (43 prompt risolti solo dal nuovo modello, 24 solo dal controllo). È il primo miglioramento del progetto con intervallo tutto sopra zero. Anche il prompt loose sale: +3,7, IC da +0,4 a +6,8.
- **Previsione sul meccanismo confermata.**
  - Istruzioni del gruppo *allenati*: da 0,065 a **0,130**, cioè +6,5 punti, IC da +1,3 a +11,6.
  - Gruppo *di controllo*: da 0,050 a 0,042, cioè −0,8 punti, IC da −5,1 a +3,4: invariato.

  Il guadagno è dove abbiamo aggiunto dati e non altrove, quindi è coerente con l'ipotesi della copertura.
- **Dentro il gruppo *allenati*** il guadagno non è uniforme:
  - tutto minuscolo: 0,00 → **0,15**;
  - tutto tra virgolette: 0,07 → **0,22**;
  - niente virgole: 0,12 → 0,15;
  - ripeti la richiesta: 0,00 → 0,02;
  - JSON: 0,06 → 0,06;
  - frase finale: 0,12 → 0,12.

  Le regole "globali e semplici" (maiuscole/minuscole, virgolette) si imparano. Ripetere la richiesta, JSON e frase finale quasi no: richiedono di copiare o strutturare testo esattamente, e i cicli impediscono spesso di arrivare alla fine della risposta.
- **Previsioni secondarie:**
  - L2 e benchmark confermate: identici o leggermente migliori;
  - loss di test confermata per le fonti grandi (entro ±0,011). Superano la soglia di 0,02 due fonti piccole: `explore-instruct-rewrite` +0,039 e `everyday-conversations` +0,020. Lo riportiamo come deviazione dalla previsione;
  - punteggio umano sui prompt aperti: da fare, con la valutazione alla cieca.
- **Set pre-registrato (controlli automatici):** strict 0,192 contro 0,077 del controllo.
  - Gruppo `treated`: 2/12 (T07 ripeti la domanda, T10 JSON) contro 0/12 di tutti gli altri SFT.
  - Gruppo `control`: 1/5 come tutti.
  - Gruppo `mixed`: 0/4 come tutti.

  Il base fa 4/12 su `treated` copiando la domanda: passa così i prompt "ripeti la domanda", senza rispondere. Con 12 prompt per gruppo la differenza è nella direzione prevista ma non è conclusiva. La conferma su formulazioni nuove resta limitata, e la griglia umana è ancora da fare.
- **Limiti:**
  - un solo seed;
  - i tipi allenati sono stati scelti guardando IFEval, quindi su IFEval il guadagno misura soprattutto la copertura dei dati;
  - i cicli restano il difetto principale: 174 risposte su 221 arrivate al limite di 512 token.

## Risultati della valutazione umana alla cieca (07/12/2026)

- **Come:** 190 risposte (38 prompt × 5 modelli), mescolate e anonime (`fixed_prompts.py sheet`, seed 0). La chiave è stata aperta solo a valutazione finita. Tre criteri da 0 a 2 (istruzioni, contenuto, forma), totale da 0 a 6.
- **Valutatori:**
  - Valutatore 1: F01–F05, K01–K05, M01;
  - Valutatore 2: M02–T08;
  - Valutatore 3: T03–T12.

  T03–T08 (30 risposte) sono stati votati da due persone, e il voto finale è la media, come previsto da `eval/RUBRIC.md`. File: `runs/eval/grading_finale.xlsx`, `grading_finale.json`, `grading_results.json` e i file originali di ogni valutatore.
- **Deviazione dalla griglia, corretta e dichiarata:** il Valutatore 3 ha dato "istruzioni = 2" anche quando il vincolo richiesto non era rispettato (32 casi su 44 con vincolo violato, contro 1/50 del Valutatore 2 e 6/50 del Valutatore 1). Dove il controllo automatico strict del prompt fallisce, quel voto è stato portato a 0 (36 voti), mentre contenuto e forma sono rimasti i suoi. Accordo sulle 30 risposte votate due volte: 61% di voti identici e 90% entro 1 punto, dopo la correzione (37% prima).
- **Note mancanti:** 6 zeri senza commento hanno una nota automatica ("ciclo", "ricopia la domanda"), segnata come tale.

| Modello | Totale (0–6) | Istruzioni | Contenuto | Forma | treated | control | trained | mixed | open |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base 50B | 0,22 | 0,13 | 0,09 | 0,00 | 0,38 | 0,20 | 0,40 | 0,25 | 0,00 |
| SFT-risposte | 3,09 | 0,61 | 1,26 | 1,22 | 2,88 | 3,20 | 4,20 | 1,50 | 3,33 |
| SFT-tutto | 3,07 | 0,55 | 1,26 | 1,25 | 2,62 | 2,20 | 5,40 | 2,25 | 3,17 |
| SFT-vincoli×4 | 3,21 | 0,58 | 1,29 | 1,34 | 2,92 | 2,60 | 3,80 | 2,50 | 3,75 |
| SFT-sintetici | 3,17 | **0,82** | 1,18 | 1,17 | 2,54 | 2,00 | 4,60 | 3,00 | 3,75 |

Confronti pre-registrati (bootstrap appaiato sui 38 prompt, 10.000 campioni, seed 0):
- **(a) Miglior SFT contro base.** Come miglior SFT si usa SFT-sintetici, scelto per IFEval prima di vedere questi voti: **+2,95 punti su 6** (IC 95% da +2,39 a +3,50). La SFT trasforma il modello: il base ha forma 0 su tutte le 38 risposte (cicli o copia della domanda).
- **(b) SFT-sintetici contro SFT-vincoli×4.**
  - Punteggio umano totale: **−0,04** (IC da −0,51 a +0,45), nessuna differenza.
  - Gruppo `treated` nei controlli automatici: 2/12 contro 0/12.
  - Prompt aperti: **+0,00** (IC da −0,83 a +0,83). La previsione "non peggiora di più di 0,5" è rispettata in media, ma l'intervallo è troppo largo per escluderlo.
- **Analisi esplorativa, non pre-registrata:**
  - il criterio "istruzioni" migliora con i dati sintetici, **+0,24** (IC da +0,03 a +0,47), in linea con IFEval;
  - contenuto (−0,11) e forma (−0,17) scendono leggermente. Sui prompt `treated` la forma scende di −0,38 (IC da −0,79 a +0,04): rispettare vincoli come "tutto minuscolo" o "niente virgole" sembra costare un po' di scorrevolezza.

  Il totale resta quindi invariato: il modello segue meglio i vincoli, ma le risposte non sono giudicate migliori nel complesso.
- **Esperimento 1, ancora pari:** SFT-risposte contro SFT-tutto **+0,03** (IC da −0,47 a +0,50).
- **Limiti:**
  - 38 prompt, quindi intervalli larghi;
  - un solo valutatore per la maggior parte delle risposte;
  - correzione dei voti di un valutatore;
  - i valutatori sono membri del team. Erano ciechi rispetto al modello, ma conoscevano lo scopo degli esperimenti.

## Replica con un secondo seed (pre-registrata il 07/12/2026, prima di eseguirla)

- **Perché:** tutti i risultati vengono da un solo training per ricetta (seed 1337). Il bootstrap misura la variabilità dovuta alla scelta dei prompt, non quella del training. Ripetere il training con un altro seed dice quanto del +3,5 punti di SFT-sintetici su SFT-vincoli×4 può essere caso.
- **Cosa cambia:** solo `--seed 1338` di `sft_train.py`, cioè l'ordine delle conversazioni e delle righe impacchettate.
- **Cosa resta identico:**
  - dati, split, dev e test, esempi sintetici (stesso `sft_synth.py` con seed 1337). Lo script lo verifica con i conteggi esatti di conversazioni e token: 423.699 / 339.188.628 e 433.699 / 342.255.088;
  - iperparametri, 5.589 aggiornamenti e tutte le valutazioni;
  - le valutazioni coinvolte: IFEval, test, L2, benchmark e controlli automatici dei 38 prompt. Niente nuova valutazione umana.
- **Run:** `sft_constraints4_s1338` (controllo) e `sft_synth_s1338` (trattamento), con `run_seed.sh`.
- **Confronto principale:** SFT-sintetici contro SFT-vincoli×4 su IFEval prompt strict, **mediando i due seed**: per ogni prompt la media dei due training, poi bootstrap appaiato sui prompt, 10.000 campioni, seed 0 (`ifeval_analysis.py --seeds`).
- **Previsioni:**
  1. differenza media sopra zero, con IC 95% che non contiene lo zero;
  2. anche al solo seed 1338 la differenza è positiva;
  3. gruppo *allenati* in aumento con IC sopra zero, gruppo *di controllo* invariato (IC con lo zero);
  4. la differenza tra due seed della stessa ricetta (rumore del training) è minore dell'effetto dei sintetici.
- **Ipotesi indebolita o rifiutata:** se al seed 1338 la differenza è ≤ 0, o se l'IC della media contiene lo zero, il risultato del terzo esperimento va riportato come "non replicato" o "incerto", non come effetto stabile.
- **Costo stimato:** circa 3 ore di training più 1 ora di valutazione (circa 1,10 $).

### Risultati della replica (07/12/2026)

| IFEval prompt strict | seed 1337 | seed 1338 | media |
|---|---:|---:|---:|
| SFT-vincoli×4 (controllo) | 0,135 | 0,153 | 0,144 |
| SFT-sintetici | 0,170 | 0,168 | 0,169 |
| Differenza | +3,5 | +1,5 (IC da −1,5 a +4,4) | **+2,5 (IC da +0,4 a +4,6)** |

- **Previsione 1, confermata.** La differenza media sui due seed è **+2,5 punti**, con IC 95% da +0,4 a +4,6, quindi sopra zero.
- **Previsione 2, confermata nella direzione.** Al solo seed 1338 la differenza è positiva (+1,5), ma da sola non è significativa (IC da −1,5 a +4,4).
- **Previsione 3, confermata.**
  - Istruzioni *allenate*: media dei seed da 0,061 a **0,120**, cioè +5,9 punti, IC da +2,2 a +9,7. Al solo seed 1338: +5,2, IC da +0,9 a +10,0.
  - Gruppo *di controllo*: −1,3 punti, IC da −4,1 a +1,7, quindi invariato.

  Il meccanismo si ripete con un seed diverso.
- **Previsione 4, confermata ma di poco.** Il rumore del training, cioè la stessa ricetta con un altro seed, vale +1,8 punti per SFT-vincoli×4 (0,135 → 0,153) e −0,2 per SFT-sintetici (0,170 → 0,168). L'effetto medio (+2,5) è più grande, ma dello stesso ordine.
- **Lettura onesta:** il +3,5 del primo seed era in parte fortunato, perché il controllo del seed 1337 era il più basso dei due. La stima più affidabile dell'effetto dei dati sintetici è **+2,5 punti** su IFEval prompt strict, e **+5,9** sulle istruzioni che insegnano. SFT-sintetici è molto stabile tra i seed (0,170 e 0,168), mentre il controllo varia di quasi 2 punti.
- **Altre misure, uguali tra i seed:**
  - loss di test da 1,135 a 1,136;
  - L2 da 3,328 a 3,330;
  - benchmark entro circa 1 punto (SFT-sintetici seed 1338: ARC-Challenge 26,8, PIQA 65,5).
- **Set pre-registrato (controlli automatici):** al seed 1338, SFT-sintetici strict 0,154 contro 0,038, con gruppo `treated` 2/12 contro 0/12: stesso schema del seed 1337.
- **Limiti:** due seed sono il minimo per stimare il rumore; un terzo seed restringerebbe l'intervallo.

## Controllo dei quasi-duplicati tra train e test interno (08/12/2026)

- **Perché:** `sft_data.py` toglie dal train solo i duplicati **esatti** di dev e test (dopo aver uniformato maiuscole e punteggiatura). La traccia E chiede di togliere anche i **quasi-duplicati**.
- **Come** (`near_duplicates.py`, nessuna GPU):
  - i dati sono stati ricreati sul Mac con la stessa revisione e le stesse esclusioni: 423.699 conversazioni e 339.188.628 token, identici al training;
  - per ogni conversazione si usano la prima domanda e la prima risposta, divise in sequenze di 13 parole (dopo la normalizzazione). Il train viene decodificato dai token con il tokenizer congelato.
- **Misura semplice, poco informativa:** il 60,6% delle 11.492 conversazioni di test condivide almeno una sequenza di 13 parole con il train. Quasi sempre si tratta di **cornici ripetute**, non di copie:
  - l'istruzione fissa di `smol-summarize` ("Provide a concise, objective summary of the input text...", 100% della fonte);
  - i messaggi di sistema di `openhermes` ("You are an AI assistant...");
  - le formule dei vincoli di `smol-constraints`;
  - pezzi di codice comuni.
- **Misura principale:**
  - si ignorano le 7.913 sequenze che compaiono in almeno 20 conversazioni di train (le cornici);
  - poi, per ogni conversazione di test, si calcola la quota delle sue sequenze rimanenti contenuta in **una stessa** conversazione di train;
  - copertura ≥ 20%: 230 conversazioni (2,0%); ≥ 50%: **44 (0,38%)**; ≥ 80%: 11 (0,10%).
- **Esempi trovati** (coperture da 0,57 a 1,0): lo stesso testo di comprensione con una domanda diversa (soprattutto `openhermes-50k`, 28 casi), lo stesso problema di matematica riformulato, la stessa domanda con vincoli diversi (`smol-constraints`, 11 casi).
- **Conclusione:** i quasi-duplicati veri sono lo **0,38% del test**, troppo pochi per cambiare la loss di test in modo apprezzabile. Inoltre tutti i modelli sono valutati sullo stesso test, quindi i **confronti** tra ricette non sono influenzati. L'elenco delle 11.448 conversazioni pulite è salvato in `data/sft_smoltalk/test_clean_indices.json`, se si volesse ricalcolare la loss su di esse.
- **Gli altri test sono protetti da controlli separati:**
  - IFEval: esclusione delle conversazioni di train con 13 parole consecutive in comune;
  - i 38 prompt: nessuna sequenza di 6 parole in comune con i dati sintetici o con IFEval;
  - L2 e benchmark: dati del corso, non usati nel training.
- **Limite:** si guardano solo il primo turno dell'utente e la prima risposta, e la soglia del 50% è una scelta nostra. Le coperture del 20% e dell'80% sono riportate per mostrare la sensibilità a questa scelta.

## Studi finali (pre-registrati il 12/12/2026, prima di eseguirli)

Tre studi da eseguire nella stessa sessione con `run_final.sh`. Tutto quello che segue è scritto **prima** di vedere qualsiasi risultato. Le valutazioni greedy restano i risultati principali; nessuna nuova valutazione umana.

### A. Terzo seed (1339) per il terzo esperimento

- **Perché:** la media dei due seed dà +2,5 punti (IC 95% da +0,4 a +4,6), con il limite inferiore vicino allo zero; il seed 1338 da solo non era significativo. `docs/PROTOCOL.md` suggerisce di ripetere il confronto finale con due seed in più (1338 e 1339).
- **Cosa cambia:** solo `--seed 1339`. Dati, esempi sintetici, 5.589 aggiornamenti, lr-scale 0,3 e valutazioni identici ai seed 1337 e 1338 (lo script verifica i conteggi esatti dei dati).
- **Run:** `sft_constraints4_s1339` (controllo) e `sft_synth_s1339` (trattamento).
- **Confronto principale:** SFT-sintetici contro SFT-vincoli×4, IFEval prompt-level strict, **media dei tre seed** per ogni prompt, poi bootstrap appaiato sui prompt (10.000 campioni, seed 0; `ifeval_analysis.py --seeds`). Secondari: gruppi *allenati* e *di controllo* (stessi della pre-registrazione del 04/12), confronto al solo seed 1339, rumore tra seed della stessa ricetta.
- **Previsioni:** differenza media sopra zero con IC che non contiene lo zero; gruppo *allenati* sopra zero; gruppo *di controllo* invariato.
- **Regola di decisione:** la media dei tre seed diventa il risultato principale del terzo esperimento, qualunque sia; nessun seed viene escluso. Se l'IC contiene lo zero, la conclusione diventa "effetto mirato sulle istruzioni allenate, ma piccolo e non robusto sul punteggio totale".

### B. Curva della quantità di dati

- **Domanda:** quanto dipendono loss e instruction following dalla quantità di conversazioni SFT? (`docs/TRACKS.md`: *data quality versus quantity*.)
- **Bracci:** 25% del train (105.925 conversazioni), 50% (211.850) e 100% (SFT-risposte, già allenato e valutato). Ricetta di SFT-risposte: loss solo sulle risposte, lr-scale 0,3, seed 1337, **una epoca del sottoinsieme**, warmup 3% e decadimento lineare sugli aggiornamenti del sottoinsieme.
- **Sottoinsiemi:** le prime N conversazioni del train, che `sft_data.py` ha salvato in ordine casuale con seed 1337 (`--max-train-conversations`). Quindi sono casuali e annidati: 25% ⊂ 50% ⊂ 100%. Dev, test e valutazioni identici.
- **Confondente dichiarato:** a una epoca, meno dati vuol dire anche meno aggiornamenti e meno calcolo (circa 1/4 e 1/2). Lo studio misura "dati e calcolo insieme", non i dati a calcolo fisso. Il learning rate non viene ritarato per i sottoinsiemi.
- **Metriche:** loss di test e di dev, IFEval prompt strict (bootstrap appaiato 25% e 50% contro 100%), risposte che si fermano, L2, i quattro benchmark, controlli automatici dei 38 prompt.
- **Previsioni:** la loss scende con la quantità (25% > 50% > 100%); IFEval cambia poco (differenze entro circa 2 punti, IC con lo zero); L2 sale meno con meno dati (meno dimenticanza).

### C. Regola anti-ripetizione in decodifica (analisi separata)

- **Perché:** circa il 40% delle risposte IFEval dei modelli SFT non si ferma entro 512 token, quasi sempre per un ciclo. Il controllo dei dati del 12/12 (`sft_data_check.py`) mostra che le risposte di training sono corte (mediana 239 token, 2,4% oltre 512) e quasi mai ripetitive (5,2% con più del 10% di sequenze ripetute): i cicli non vengono dai dati, ma dalla generazione.
- **Regola:** decodifica greedy in cui è vietato il token che completerebbe una sequenza di **6 token** già scritta nella stessa risposta (`sft_eval.py --no-repeat-ngram 6`). Si guarda solo la risposta, non il prompt; i token di stop non sono mai vietati. Il valore 6 è fissato ora e non viene tarato su IFEval.
- **Modelli:** stessa regola per tutti i checkpoint presenti sulla macchina: base 50B, vincoli×4 e sintetici seed 1339, 25% e 50%, più gli altri checkpoint SFT se caricati dal Mac.
- **Metriche:** quota di risposte che si fermano da sole; risposte che arrivano a 512 token e quante di queste sono cicli (`ifeval_analysis.py`); IFEval strict con bootstrap appaiato contro la decodifica greedy **dello stesso modello**; controlli automatici dei 38 prompt.
- **Previsioni:** i cicli calano molto e più risposte si fermano da sole; IFEval cambia poco; possibili cali dove la risposta deve ripetere testo (per esempio ricopiare la domanda e poi riusarne le parole); la classifica tra modelli resta la stessa.
- **Uso dei risultati:** solo come analisi dei fallimenti. I risultati principali restano quelli in greedy.

- **Costo stimato complessivo:** circa 4,5 ore di training, 3 ore di valutazione e 1 ora di decodifica anti-ripetizione (circa 2–2,5 $ alle tariffe pagate finora).

### Risultati degli studi finali (13/12/2026)

Eseguiti con `run_final.sh` su una RTX 3090 (12–13/12). I quattro checkpoint nuovi sono stati scaricati e verificati con SHA256 (coincidono con quelli registrati in `summary.json`): `sft_constraints4_s1339` `465e73bd…`, `sft_synth_s1339` `9a5679b7…`, `sft_frac25` `a7a85307…`, `sft_frac50` `a9833492…`. Un errore di lettura nel controllo dei 38 prompt (risposte che contengono il carattere U+2028, che `splitlines()` tratta come a capo) è stato corretto (`fixed_prompts.py`, test aggiunto) e lo script è stato ripreso senza rifare training o valutazioni.

**A. Terzo seed.** Tutte le previsioni pre-registrate sono confermate.

| Seed | SFT-vincoli×4 | SFT-sintetici | Differenza (IC 95%) |
|---|---:|---:|---|
| 1337 | 0,135 | 0,170 | +3,5 (+0,6 .. +6,5) |
| 1338 | 0,153 | 0,168 | +1,5 (−1,5 .. +4,4) |
| 1339 | 0,146 | 0,183 | +3,7 (+0,7 .. +6,7) |
| **Media dei tre seed** | **0,145** | **0,174** | **+2,9 (+1,2 .. +4,6)** |

- Gruppo *allenati*: 0,070 → 0,129, **+5,9 punti (IC da +2,8 a +9,2)**. Gruppo *di controllo*: 0,056 → 0,045, −1,1 (IC da −3,8 a +1,7). Tutte le istruzioni: +3,0 (IC da +1,4 a +4,7).
- Rumore tra seed della stessa ricetta: +1,1 (vincoli×4, 1339 contro 1337) e +1,3 (sintetici), entrambi con IC che contiene lo zero; minore dell'effetto.
- Seed 1339: loss di test 1,1350 e 1,1356; L2 3,332 per entrambi; benchmark entro le oscillazioni già viste.
- **Conclusione:** l'effetto dei dati sintetici è replicato su tre seed ed è concentrato sulle istruzioni che allenano.

**B. Curva della quantità.** Previsioni confermate.

| Dati | Conversazioni | Aggiornamenti | Ore | Dev | Test | L2 | IFEval strict | Si ferma |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 105.925 | 1.398 | 0,40 | 1,2592 | 1,2545 | 3,148 | 0,111 | 66,5% |
| 50% | 211.850 | 2.794 | 0,75 | 1,1972 | 1,1925 | 3,228 | 0,111 | 63,2% |
| 100% (SFT-risposte) | 423.699 | 5.589 | 1,30 | 1,1393 | 1,1341 | 3,330 | 0,131 | 61,9% |

- La loss scende in modo regolare con i dati; la dimenticanza (L2) cresce con i dati, e i benchmark sono leggermente migliori con meno dati (per esempio HellaSwag acc_norm 0,379 al 25% contro 0,365 al 100%).
- IFEval: 25% e 50% contro 100% −2,0 punti ciascuno (IC da −4,8 a +0,7 e da −4,6 a +0,6): nessuna differenza dimostrabile.
- **Conclusione:** più conversazioni dello stesso tipo migliorano l'imitazione delle risposte, non l'instruction following; è quindi improbabile che una seconda epoca sugli stessi dati migliori IFEval. Limiti: dati e calcolo cambiano insieme; learning rate non ritarato; un solo seed per punto.

**C. Regola anti-ripetizione (analisi separata, 6-grammi).** Previsioni confermate; i risultati principali restano in greedy.

| Modello | Si ferma (greedy → regola) | Risposte a 512 token (cicli) | Lunghezza media | IFEval strict, regola − greedy |
|---|---|---|---|---|
| Base 50B | 0% → 0% | 471 → 245 (380 → 4) | 462 → 339 | −1,7 (−3,9 .. +0,6) |
| SFT-risposte | 61,9% → 83,2% | 206 → 91 (179 → 2) | 324 → 266 | −0,6 (−2,4 .. +1,3) |
| SFT-sintetici (1337) | 59,1% → 80,8% | 221 → 104 (174 → 0) | 334 → 277 | +0,2 (−2,0 .. +2,4) |
| SFT-vincoli×4 (1339) | 61,4% → 83,9% | 209 → 87 (164 → 0) | 323 → 267 | −0,9 (−3,3 .. +1,5) |
| SFT-sintetici (1339) | 59,3% → 82,1% | 220 → 97 (171 → 0) | 344 → 279 | +1,3 (−0,9 .. +3,5) |
| 25% | 66,5% → 90,2% | 181 → 53 (154 → 0) | 320 → 252 | −2,8 (−4,8 .. −0,9) |
| 50% | 63,2% → 86,5% | 199 → 73 (169 → 1) | 315 → 259 | −0,6 (−2,0 .. +0,9) |

- I cicli dei modelli SFT spariscono e le risposte che si fermano da sole passano da circa il 60% a oltre l'80% (95–100% sui 38 prompt). IFEval non cambia in modo dimostrabile, tranne una piccola perdita per il modello al 25%; nelle categorie, la punteggiatura (*no_comma*) cala di circa 6–9 punti. La classifica tra modelli resta la stessa.
- Il modello base perde i cicli ma **non si ferma comunque mai**: la capacità di chiudere la risposta viene dalla SFT, la regola elimina solo le ripetizioni. Le risposte SFT che arrivano ancora a 512 token sono quasi tutte lunghe ma non cicliche.

- **Ore GPU di training di questa sessione:** 1,48 + 1,46 + 0,40 + 0,75 = **4,1 ore**; in più valutazioni, decodifica anti-ripetizione e preparazione dei dati. **Costo della sessione: circa 4,70 $** (12/12 circa 2,45 $, 13/12 circa 2,25 $), comprese le ore in cui la macchina è rimasta accesa ferma sul passo 12 in attesa della correzione.

## Secondo seed per l'esperimento principale (pre-registrato il 14/12/2026, prima di eseguirlo)

- **Perché:** la domanda principale (loss solo sulle risposte contro loss su tutti i token) ha un solo training per braccio: +1,1 punti, IC 95% da −1,5 a +3,7. Le repliche dell'esperimento 3 mostrano che lo stesso training con un altro seed sposta IFEval fino a 1,8 punti, quindi un solo seed non basta né per confermare né per escludere un effetto. `docs/PROTOCOL.md` suggerisce di ripetere il confronto finale con altri seed.
- **Cosa cambia:** solo `--seed 1338`. Dati (verificati con i conteggi esatti: 423.699 conversazioni, 339.188.628 token), lr-scale 0,3, una epoca (5.589 aggiornamenti), valutazioni: tutto identico ai run del 02/12.
- **Run:** `sft_assistant_s1338` (loss solo sulle risposte) e `sft_all_s1338` (loss su tutti i token), con `run_seed_exp1.sh`.
- **Confronto principale:** SFT-risposte contro SFT-tutto, IFEval prompt-level strict, **media dei due seed** per ogni prompt, bootstrap appaiato sui prompt (10.000 campioni, seed 0; `ifeval_analysis.py --seeds`).
- **Previsione** (quella originale della proposta): differenza sopra zero con IC 95% che non contiene lo zero.
- **Previsioni secondarie:** SFT-tutto dimentica meno anche al seed 1338 (L2 più bassa di circa 0,1); loss di test entro 0,01 tra i due bracci; differenza tra seed della stessa ricetta entro circa 2 punti.
- **Regola di decisione:** la media dei due seed diventa il risultato principale dell'esperimento 1, qualunque sia; nessun seed viene escluso. Se l'IC contiene lo zero, l'ipotesi principale resta non confermata, ora su due seed.
- **Costo stimato:** circa 2,7 ore di training e 1,2 ore di valutazione (circa 0,90 $). Il credito residuo è circa 1,78 €: lo script fa prima i training e le valutazioni, poi i confronti.

### Risultati del secondo seed per l'esperimento principale (14/12/2026)

Eseguito con `run_seed_exp1.sh` su una RTX 3090. Checkpoint scaricati e verificati con SHA256: `sft_assistant_s1338` `54dc6fd8…`, `sft_all_s1338` `8dd5f119…`. Training: 1,49 ore ciascuno.

| | SFT-risposte | SFT-tutto | Differenza (IC 95%) |
|---|---:|---:|---|
| Seed 1337 | 0,131 | 0,120 | +1,1 (−1,5 .. +3,7) |
| Seed 1338 | 0,118 | 0,131 | −1,3 (−3,7 .. +1,1) |
| **Media dei due seed** | **0,125** | **0,126** | **−0,1 (−2,0 .. +1,8)** |

- **Previsione principale non confermata, ora su due seed:** al seed 1338 la differenza cambia segno e la media è praticamente zero, con un intervallo più stretto (circa ±2 punti). Tutte le istruzioni: +1,0 (IC da −0,9 a +2,9). Il +1,1 del seed 1337 era nella variabilità del training.
- **Previsioni secondarie confermate:**
  - SFT-tutto dimentica meno anche al seed 1338: L2 3,233 contro 3,331 (seed 1337: 3,232 contro 3,330);
  - loss di test quasi uguale: 1,1341 contro 1,1385;
  - rumore tra seed della stessa ricetta: −1,3 (SFT-risposte) e +1,1 (SFT-tutto), entrambi con IC che contiene lo zero.
- Seed 1338: si ferma da solo 58,0% e 55,6%; cicli 191 e 202 risposte su 541; benchmark entro le oscillazioni già viste (HellaSwag acc_norm 0,365 e 0,377).
- **Conclusione:** il tipo di loss (solo risposte o tutti i token) non cambia l'instruction following; cambia solo la dimenticanza, a favore della loss su tutti i token.

## Domande per il docente

1. Quante ore GPU abbiamo e qual è la scadenza?
2. Possiamo usare dataset esterni (Smol-SmolTalk) e IFEval?
3. È permesso un modello giudice esterno per il set di prompt qualitativi?
4. Sono richiesti più seed?

## Registro degli esperimenti

| Run | Modifica / ipotesi | Seed | Token | Ore GPU | Risultato / stato | Prossima decisione |
|---|---|---:|---:|---:|---|---|
| dati-pilota | Preparazione su 5.000 righe per split, verifica della maschera | 1337 | 3,78M (train) | 0 (Mac) | ✅ Maschera corretta; 2,6% di overlap train/test rimosso | Preparazione completa su Vast |
| base | Modello 50B senza SFT: loss L2 e risposta di prova | — | 0 | circa 0,5 | ✅ L2 = 2,799485 (docente 2,799718). Risposta: ripete la richiesta e non si ferma | IFEval e benchmark del base nella fase di valutazione |
| dati-completi | Revisione fissata, esclusione IFEval (13-gram) | 1337 | 339M (train) | circa 0,1 | ✅ 423.699 / 11.246 / 11.492 conversazioni (train/dev/test) | Prova tecnica |
| smoke | 30 aggiornamenti, solo verifica tecnica (non è un risultato) | 1337 | 2,0M slot | circa 0,04 | ✅ 15,9 GiB, circa 66k token/s; loss dev 1,891 → 1,797 | Pilota del LR |
| pilota-LR | 4 LR × 2 bracci su 20.000 conversazioni | 1337 | 17,2M slot per run | circa 0,9 in totale | ✅ Migliore: 0,3 per entrambi (vedi tabella sopra) | Run completi a lr-scale 0,3 |
| SFT-risposte | Loss solo sulle risposte, lr-scale 0,3, 1 epoca | 1337 | 366M slot (5.589 × 65.536) | 1,30 | ✅ dev 1,891 → 1,139; L2 2,799 → 3,330 | Valutazione finale |
| SFT-tutto (ablation) | Loss su tutti i token, lr-scale 0,3, 1 epoca | 1337 | 366M slot | 1,31 | ✅ dev 1,891 → 1,143; L2 2,799 → 3,232 | Valutazione finale |
| valutazione | Base e 2 bracci: test, IFEval, benchmark, bootstrap appaiato | — | — | circa 1 | ✅ IFEval 0,131 contro 0,120: +1,1 punti, IC da −1,5 a +3,7, risultato nullo | Analisi degli errori |
| analisi-errori | Copia della domanda, categorie IFEval, cicli (`ifeval_analysis.py`) | — | — | 0 (Mac) | ✅ Il base copia la domanda in 418/541 risposte; la SFT non si ferma nel 38% dei casi (87% cicli) | Esperimento vincoli×4 |
| SFT-vincoli×4 | `smol-contraints` visto 4 volte, stesso calcolo del controllo (5.589 aggiornamenti) | 1337 | 366M slot | 1,52 | ✅ IFEval 0,135 contro 0,131 (IC da −2,4 a +3,3): nullo. Formato +12,7 punti (IC da +5,1 a +20,5); loss sui vincoli 1,218 → 1,092; nessuna dimenticanza in più | Set di prompt pre-registrato, poi vincoli sintetici |
| prompt-set | 38 prompt e griglia pre-registrati (`eval/`), nessuna risposta generata | — | — | 0 (Mac) | ✅ salvato su Git prima dell'uso | Generare le risposte di tutti i modelli |
| SFT-sintetici | Vincoli×4 + 10.000 esempi sintetici verificati (visti 2 volte), stesso calcolo (5.589 aggiornamenti) | 1337 | 366M slot | circa 1,5 | ✅ IFEval 0,135 → 0,170 (IC da +0,6 a +6,5); allenati +6,5 punti (IC da +1,3 a +11,6), controllo invariato; L2 e benchmark invariati | Valutazione umana alla cieca; report |
| valutazione-umana | 190 risposte alla cieca, 3 valutatori, T03–T08 votati due volte | — | — | 0 | ✅ SFT contro base +2,95/6; sintetici contro vincoli×4 −0,04 (nullo), istruzioni +0,24 | Report |
| quasi-duplicati | Copertura con sequenze di 13 parole tra test e train, cornici escluse | — | — | 0 (Mac) | ✅ 44 conversazioni su 11.492 (0,38%) coperte al 50% o più | Report |
| seed-1338 | Vincoli×4 e sintetici ripetuti con `--seed 1338`, tutto il resto identico | 1338 | 2 × 366M slot | circa 4 | ✅ Media dei seed: sintetici +2,5 punti (IC da +0,4 a +4,6), allenati +5,9 (IC da +2,2 a +9,7), controllo invariato; rumore tra seed 1,8 punti | Report |
| seed-1339 | Vincoli×4 e sintetici con `--seed 1339`, tutto il resto identico | 1339 | 2 × 366M slot | 2,94 | ✅ Seed 1339: +3,7 (IC da +0,7 a +6,7). Media dei tre seed: +2,9 (IC da +1,2 a +4,6); allenati +5,9, controllo invariato | Report |
| quantità-25/50 | SFT-risposte su 25% e 50% del train (sottoinsiemi casuali annidati), una epoca ciascuno | 1337 | 92M e 183M slot | 0,40 + 0,75 | ✅ Test 1,2545 / 1,1925 / 1,1341 (25/50/100%); L2 3,148 / 3,228 / 3,330; IFEval 0,111 / 0,111 / 0,131 (differenze non dimostrabili) | Report |
| anti-ripetizione | Greedy con divieto di ripetere 6-grammi nella risposta (`--no-repeat-ngram 6`), analisi separata | — | — | circa 1 | ✅ Cicli SFT da circa 170 a 0–2 su 541; si ferma da circa 60% a oltre 80%; IFEval invariato (−2,8 solo al 25%); il base non si ferma comunque | Report |
| seed-1338-esp1 | SFT-risposte e SFT-tutto con `--seed 1338`, tutto il resto identico | 1338 | 2 × 366M slot | 2,98 | ✅ Seed 1338: −1,3 (IC da −3,7 a +1,1). Media dei due seed: −0,1 (IC da −2,0 a +1,8): nullo; SFT-tutto dimentica meno (L2 3,233 contro 3,331) | Report |

### Costo totale (dalla pagina Billing di Vast.ai, letta il 14/12/2026 a fine giornata)

- **Spesa totale: 14,22 $**, tutta per istanze GPU (RTX 3090, una alla volta): 8,50 $ fino al 07/12, 4,70 $ per gli studi finali del 12–13/12 e 1,02 $ per il secondo seed dell'esperimento principale del 14/12. Serverless e volumi: 0,00 $. Il totale comprende anche le macchine perse o distrutte (la prima macchina in Taiwan con la rete non funzionante, le sessioni interrotte) e tutti i piloti.
- Spesa per giorno, letta dal grafico (valori approssimati al decimo di dollaro):

  | Giorno | Spesa | Attività principale |
  |---|---:|---|
  | 29/11 | circa 1,1 $ | preparazione: dati, base, prove tecniche |
  | 30/11 | circa 0,4 $ | preparazione e prove |
  | 02/12 | circa 2,7 $ | pilota del LR, SFT-risposte, SFT-tutto, valutazioni (`run_all.sh`, `run_eval.sh`) |
  | 03/12 | circa 2,4 $ | SFT-vincoli×4 e valutazione (`run_improve.sh`) |
  | 04/12 | circa 0,8 $ | SFT-sintetici e risposte ai 38 prompt (`run_synth.sh`) |
  | 07/12 | circa 1,2 $ | replica con il seed 1338 (`run_seed.sh`) |
  | 12/12 | circa 2,45 $ | studi finali: seed 1339, curva della quantità, anti-ripetizione (`run_final.sh`) |
  | 13/12 | circa 2,25 $ | fine di `run_final.sh` dopo la correzione del passo 12, compresa l'attesa notturna |
  | 14/12 | 1,02 $ | secondo seed dell'esperimento principale (`run_seed_exp1.sh`) |

- Ore di training misurate dai log (`metrics.jsonl`, evento `complete`): 1,30 + 1,31 + 1,52 + 1,47 + 1,80 + 1,78 = circa 9,2 ore per i 6 run completi fino al 07/12, più 1,48 + 1,46 + 0,40 + 0,75 = 4,1 ore per gli studi finali, più 1,49 + 1,49 = 3,0 ore per il secondo seed dell'esperimento principale (14/12): **circa 16,3 ore in tutto**.
- Spesa della sessione del 14/12 (secondo seed dell'esperimento principale): **1,02 $**. Piloti, valutazioni, preparazione dei dati e tempi morti sono in più e sono compresi nella spesa.
- Il pretraining ereditato (50B token) è un budget separato del docente e non è incluso.
- Lavoro su CPU senza costo (Mac): analisi degli errori, set di prompt, valutazione umana, quasi-duplicati, controllo dei dati, figure.

