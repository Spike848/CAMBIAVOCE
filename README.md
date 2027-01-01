<h1 align="center">CAMBIAVOCE</h1>

<p align="center">
  <a href="https://github.com/Spike848/CAMBIAVOCE/releases/latest"><img src="https://img.shields.io/github/v/release/Spike848/CAMBIAVOCE?style=flat-square&color=d4122e&label=versione" alt="versione"></a>
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-d4122e?style=flat-square" alt="Windows 10 / 11">
  <img src="https://img.shields.io/badge/voci-RVC%20%7C%20Beatrice-d4122e?style=flat-square" alt="voci RVC e Beatrice">
  <img src="https://img.shields.io/badge/scritto%20in-Rust-d4122e?style=flat-square" alt="scritto in Rust">
</p>

<h3 align="center">Parli tu. Esce un altro.</h3>

<p align="center">
  Scegli una voce, premi un tasto, e su <b>Discord</b> o nel gioco sei il narratore, il robot o il mostro.<br>
  In diretta, sul tuo PC: niente cloud, niente account, niente abbonamento.
</p>

<p align="center">
  <a href="https://github.com/Spike848/CAMBIAVOCE/releases/latest/download/Cambiavoce.zip">
    <img src="assets/download.svg" alt="Scarica Cambiavoce per Windows" width="420">
  </a>
</p>

<p align="center">
  <img src="assets/gif/dal-vivo.gif" alt="Si accende il cambiavoce e si passa da una voce all'altra: tonalità, somiglianza e volume cambiano da soli" width="100%">
  <br>
  <sub><b>Ogni voce ricorda le sue regolazioni.</b> Cambi personaggio e tonalità, volume ed equalizzatore lo seguono.</sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/gif/tonalita.gif" alt="Si sceglie Uomo → donna e si trascinano tonalità e somiglianza"><br>
      <b>Su misura, mentre parli</b><br>Da uomo a donna con un clic, poi rifinisci trascinando. Lo senti subito in cuffia.
    </td>
    <td width="50%" valign="top">
      <img src="assets/gif/addestra.gif" alt="L'addestramento avanza epoca per epoca fino a «La voce è pronta»"><br>
      <b>Crea la tua voce</b><br>Bastano 10-30 minuti di registrazioni. Fa tutto l'app: taglia, addestra e tiene l'epoca migliore.
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/gif/ritardo.gif" alt="Si passa tra Veloce, Equilibrato, Nitido e Pulito e il ritardo mostrato cambia" width="100%">
  <br>
  <sub><b>Più veloce o più pulito? Decidi tu.</b> Quattro modalità, e il ritardo sempre sotto gli occhi.</sub>
</p>

Dalla 0.10.0 è nera e sangue: il cuore batte con il tuo microfono. Sta fermo quando l'app non è in primo piano, o se hai spento le animazioni di Windows.

## Perché ti piacerà

- **Le voci che hai già**: apre i modelli RVC v1 e v2 (`.pth`) e trova da solo il loro `.index`.
- **Giochi e parli**: le voci Beatrice girano sul processore e lasciano libera la scheda video.
- **Un tasto e basta**: **Ctrl+Alt+V** accende e spegne anche dentro i giochi. Da spento, silenzio totale.
- **Suona naturale**: può seguire il volume della tua voce, con equalizzatore a 5 bande e limitatore contro i picchi.

## Inizia

1. [Scarica lo zip](https://github.com/Spike848/CAMBIAVOCE/releases/latest/download/Cambiavoce.zip) (circa 700 MB, modelli di base compresi), estrailo e apri `Cambiavoce.exe`.
2. **Aggiungi voce…** e scegli un modello RVC, oppure creane uno in **Addestra una voce**. Nello zip non ci sono voci.
3. Installa [VB-CABLE](https://vb-audio.com/Cable/), gratuito. In Cambiavoce manda la voce su **CABLE Input**, in Discord scegli **CABLE Output** come microfono.
4. **Accendi il cambiavoce** e parla.

Per le voci RVC serve una scheda video compatibile DirectX 12 (provato su NVIDIA). Per addestrare serve una NVIDIA, e la prima volta l'app scarica 3-4 GB.

> [!NOTE]
> L'app non è firmata, quindi Windows può avvisare: **Ulteriori informazioni → Esegui comunque**.

> [!IMPORTANT]
> Usa solo voci tue o di chi ti ha dato il permesso, e non spacciarti per altri.

<details>
<summary><b>Compilare dai sorgenti</b></summary>

Servono Rust 1.97 e gli strumenti C++ di Visual Studio 2022.

```
cargo build --release
```

La ricerca dei vicini per l'index e il sangue della finestra sono scritti in [Blood](https://blood-lang.org) e stanno già compilati in `crates/blood-vicini`: il suo compilatore serve solo per cambiarli (`ricostruisci.ps1`). Senza AVX2 si usano le versioni in Rust.

L'eseguibile è in `target/release/`. Accanto gli servono le cartelle `runtime` e `modelli-base` dello zip.

</details>

## Licenza

Il codice di Cambiavoce è di pubblico dominio ([Unlicense](LICENSE)). Le parti di altri, tra cui [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [Beatrice](https://huggingface.co/fierce-cats/beatrice-trainer), RMVPE e ONNX Runtime, tengono la loro: vedi [LICENZE-TERZI.md](LICENZE-TERZI.md).

<sub>Le GIF mostrano la finestra vera, disegnata dall'app con voci e livelli di prova; i ritardi sono stimati con i tempi di calcolo misurati su una RTX 4080 SUPER. Cambiavoce non è affiliato a Discord, RVC, Project Beatrice o VB-Audio.</sub>
