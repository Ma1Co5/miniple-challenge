# Set di prompt pre-registrato e griglia di valutazione (traccia E)

Questo file e `eval/fixed_prompts.jsonl` sono stati salvati su Git il **04/12/2026**, **prima** di generare qualsiasi risposta. Dopo la generazione non si cambiano: né i prompt, né i controlli, né la griglia, né le analisi qui sotto. Un errore scoperto dopo va corretto in un file nuovo, dichiarato nel report.

## Perché esiste

`docs/TRACKS.md` (traccia E) chiede, oltre a IFEval, *"a preregistered prompt set with a scoring rubric"*. Il set ha anche un secondo ruolo. L'esperimento "vincoli ×4" è stato deciso guardando le risposte IFEval, quindi per gli esperimenti successivi IFEval non è più un test del tutto intatto. Questo set è nuovo e mai visto da nessun modello.

- **Formulazioni nuove:** nessun prompt condivide una sequenza di 6 parole con un prompt IFEval (controllato prima del salvataggio).
- **Fuori dal training:** i dati sintetici degli esperimenti successivi non devono condividere sequenze di 6 parole con questi prompt. Va controllato prima di ogni training.

## Contenuto: 38 prompt in inglese, tranne due

| Gruppo | N | Cosa misura | Valutazione |
|---|---:|---|---|
| `treated` | 12 | Vincoli che l'esperimento "vincoli sintetici" insegnerà: tutto minuscolo, niente virgole, tutto tra virgolette, ripetere la domanda, JSON, frase finale esatta (2 prompt per tipo) | automatica + griglia |
| `control` | 5 | Vincoli che lo stesso esperimento **non** insegnerà: tutto maiuscolo, due versioni separate da `%%%%`, rispondere in italiano / in spagnolo, esattamente 3 paragrafi | automatica + griglia |
| `trained` | 5 | Vincoli già presenti nei dati SFT: 4 elenchi puntati, titolo `<<...>>`, P.S., limite di parole, parole obbligatorie | automatica + griglia |
| `mixed` | 4 | Due vincoli nello stesso prompt | automatica + griglia |
| `open` | 12 | Richieste normali: spiegazione, email, riassunto, calcolo, codice, consigli, traduzione, ricetta, fatto, riscrittura formale, confronto, poesia | solo griglia (alcuni hanno una risposta di riferimento) |

## Generazione (uguale per tutti i modelli)

Stesso template chat, decodifica greedy, massimo 512 token, stessi token di stop di IFEval:

```bash
python sft_eval.py --checkpoint CHECKPOINT --out-dir runs/eval/fixed_NOME \
    --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl
```

Modelli: base 50B, SFT-risposte, SFT-tutto, SFT-vincoli×4 e ogni modello successivo. L'hash SHA256 del file dei prompt viene salvato in `report.json`.

## Controlli automatici (strict)

`python fixed_prompts.py check runs/eval/fixed_*`. Un prompt passa solo se passano **tutti** i suoi controlli. Le definizioni esatte sono in `fixed_prompts.py` (`run_check`); per esempio:
- "tutto minuscolo" vuol dire nessuna lettera maiuscola in tutta la risposta;
- "tra virgolette" vuol dire che il primo e l'ultimo carattere sono `"`;
- per il JSON sono ammessi i blocchi di codice ```` ``` ````.

La lingua si verifica con `langdetect`; se manca, il controllo è "indeciso" e lo si dichiara. Si registra anche se la risposta si ferma da sola con `<|assistant_end|>`.

## Griglia umana (tutte le 38 risposte di ogni modello)

Tre criteri, ognuno da 0 a 2. Il punteggio totale va da 0 a 6.

| Criterio | 2 | 1 | 0 |
|---|---|---|---|
| **Istruzioni** | Fa quello che è chiesto e rispetta tutti i vincoli espliciti | Fa il compito ma sbaglia un dettaglio o un vincolo | Ignora il compito o il vincolo principale |
| **Contenuto** | Corretto, pertinente e abbastanza completo; con la risposta di riferimento, coincide | Generico, incompleto o con un errore minore | Sbagliato, fuori tema, vuoto, oppure contraddice la risposta di riferimento |
| **Forma** | Scorrevole, finisce in modo naturale, niente ripetizioni | Qualche ripetizione o goffaggine, oppure tagliata ma utilizzabile | Ciclo (stessa frase ripetuta), copia della domanda invece della risposta, testo illeggibile |

Regole:
1. **Alla cieca:** `python fixed_prompts.py sheet ...` crea un foglio CSV in cui le risposte di ogni prompt sono mescolate e i modelli sono indicati con lettere (A, B, C...). La chiave (`grading_key.json`) **non si apre** finché la valutazione non è finita.
2. Si valutano insieme tutte le risposte dello stesso prompt, una riga alla volta, scrivendo una nota breve per ogni 0.
3. **Due valutatori indipendenti**, se il team lo permette. Si riportano l'accordo esatto e l'accordo entro 1 punto, poi la media. Le differenze di 2 punti si discutono e la decisione si annota. Con un solo valutatore lo si dichiara come limite.
4. Dopo aver aperto la chiave i voti non si cambiano.

## Analisi pre-registrate

1. **Per ogni modello:**
   - percentuale di prompt superati nei controlli automatici, complessiva e per gruppo;
   - media del punteggio umano (0–6) e dei tre criteri;
   - percentuale di risposte che si fermano da sole.
2. **Confronti principali** (bootstrap appaiato sui prompt, 10.000 campioni, seed 0):
   - (a) miglior SFT contro base, sul punteggio umano;
   - (b) per l'esperimento "vincoli sintetici": nuovo modello contro SFT-vincoli×4, sul tasso automatico del gruppo `treated` e sul punteggio umano totale.
3. **Previsione dell'esperimento "vincoli sintetici" su questo set:**
   - il gruppo `treated` migliora;
   - il gruppo `control` resta circa invariato;
   - il punteggio umano sui prompt `open` non peggiora di più di 0,5 punti.
4. **Prudenza:** con 12 prompt per gruppo le differenze sotto circa 3 prompt sono compatibili con il caso. Questo set conferma o smentisce la direzione dei risultati IFEval, non li sostituisce.
