# RomCloud Emu

[![Release](https://img.shields.io/github/v/release/biliboobrian/romCloud-emu?label=Release)](https://github.com/biliboobrian/romCloud-emu/releases/latest)
[![RomCloud Emu](https://github.com/biliboobrian/romCloud-emu/actions/workflows/release.yml/badge.svg)](https://github.com/biliboobrian/romCloud-emu/actions/workflows/release.yml)

**RomCloud Emu** joue aux jeux des consoles anciennes en **recompilant leur code** pour le processeur de
l'appareil, au lieu de l'interpréter instruction par instruction. Deux applications, un seul moteur :

- **Android** (`com.romcloud.emu`, dossier `app/`) : code traduit en ARM64 ;
- **PC Windows** (dossier `pc/`) : code traduit en x86-64.

Comment se passe la traduction :

- à l'import (premier lancement sur PC), le code que l'on peut atteindre depuis le point d'entrée est
  traduit d'avance ;
- en jouant, le code découvert (sauts calculés, autres banques, code copié en mémoire vive) est traduit
  **à la volée** (Cranelift) ;
- tout le code traduit est **gardé** dans le dossier du jeu et relu aux lancements suivants.

Chaque processeur passe par un recompilateur. Les interpréteurs du moteur ne servent qu'aux essais :
`emu-cli --verify` compare chaque bloc recompilé à l'interpréteur.

> **Un seul dépôt.** L'appli PC était d'abord le dépôt séparé `romcloud-emu-pc`. Elle est maintenant dans
> `pc/`, avec son historique, pour qu'une modification du moteur (interface `Machine`, boutons d'une
> console, nouveau système) arrive dans les deux applications par le même commit, et que le CI compile
> les deux à chaque push. Le dépôt `romcloud-emu-pc` n'est plus utilisé.

## Systèmes

| Système | Extensions | Processeurs recompilés |
|---|---|---|
| Game Boy | `.gb` `.dmg` `.sgb` | SM83 |
| Game Boy Color | `.gbc` `.cgb` | SM83 |
| Super Nintendo | `.sfc` `.smc` `.fig` `.swc` | 65816, SPC700 |
| Mega Drive | `.md` `.gen` `.smd` `.bin` | 68000, Z80 |
| Nintendo 64 | `.z64` `.n64` `.v64` | VR4300, RSP (RDP : processeur ou processeur graphique) |

Le système d'un jeu est reconnu d'après l'extension de son fichier (aussi dans une archive `.zip`).
Sinon, il est demandé (Android) ou choisi dans Jeu ▸ Ouvrir comme système (PC).

## Android

- **Ajouter un jeu** : bouton en bas de la bibliothèque, puis le fichier. La traduction d'avance se fait
  aussitôt.
- **Jouer** : un appui sur le jeu. La **manette virtuelle** est propre à chaque système ; elle s'efface
  quand une **manette physique** est utilisée.
- **Menu** (bouton Retour, ou bouton central de la manette) : reprendre, manette virtuelle, **configurer
  la manette** (réglage gardé par système), lissage, informations sur la traduction, quitter.
- Sauvegardes des cartouches gardées dans le dossier du jeu (`cartouche.sav`).

## PC (Windows)

`romcloud-emu.exe` : un seul fichier, sans installation. Voir [`pc/README.md`](pc/README.md).

- **Ouvrir un jeu** : Fichier ▸ Ouvrir (Ctrl+O), glisser le fichier dans la fenêtre, ou
  `romcloud-emu.exe <jeu>`.
- **Clavier et manettes XInput** : touches par défaut d'après leur position (mêmes en AZERTY et en
  QWERTY) ; Manette ▸ Configurer les touches.
- **Raccourcis** : Échap pause, F11 plein écran, Tab maintenu accéléré, F5 redémarrer, F2 informations.
- Réglages, code traduit et sauvegardes dans `%APPDATA%\RomCloud Emu\`.

## Architecture

```
core/                     moteur (Rust), commun aux deux applications
  src/system.rs           interface Machine que fournit chaque système, et la liste des systèmes
  src/jit/                commun : mémoire exécutable, compilateur Cranelift, cache du code par jeu
  src/gb/                 Game Boy / Color (SM83)
  src/snes/               Super Nintendo (65816, SPC700, PPU, DSP, lissage par plans)
  src/md/                 Mega Drive (68000, Z80, VDP, YM2612, PSG)
  src/n64/                Nintendo 64 (VR4300, RSP, RDP logiciel et sur processeur graphique)
  src/filter.rs, xbrz.rs  agrandissement des images
  src/jni.rs              interface avec l'application Android
  src/bin/cli.rs          essais sur PC (images PNG, vérification des recompilateurs)
app/                      application Android (Kotlin)
  EmuSystem.kt            description des systèmes : extensions, boutons, manette virtuelle, touches
  GameLibrary.kt          bibliothèque, import, reconnaissance du système, archives .zip
  VirtualPad.kt           manette virtuelle
  Controllers.kt          manettes physiques et claviers, touches réglables
  PlayActivity.kt         écran de jeu : image, son, entrées, menu
pc/                       application Windows (Rust, Win32)
  src/main.rs             fenêtre, menus, boucle (cadence réglée sur le son)
  src/systems.rs          description des systèmes (mêmes bits qu'EmuSystem.kt), touches par défaut
  src/input.rs, audio.rs  clavier et XInput ; son waveOut
```

### Ajouter une console

1. `core/src/<système>/` : processeur (recompilateur, et interpréteur de référence pour les essais),
   matériel, et une structure qui implémente `Machine` (`run_frame`, `frame`, `take_audio`,
   `precompile`, `flush`…).
2. `core/src/system.rs` : une ligne dans `open`, son identifiant dans `SYSTEMS`.
3. `app/.../EmuSystem.kt` : une entrée dans `Systems.all` (extensions, boutons et leurs bits, manette
   virtuelle, touches par défaut).
4. `pc/src/systems.rs` : une entrée dans `ALL` (mêmes bits, touches du clavier et de la manette).

## Développement

```bash
cd core
cargo test --release
cargo run --release --bin emu-cli -- jeu.gb --frames 600 --png image.png          # recompilé
cargo run --release --bin emu-cli -- jeu.gbc --verify --input 600:8,610:0         # chaque bloc vérifié
cd ..
./gradlew :app:assembleDebug     # appli Android ; compile aussi le moteur (aarch64-linux-android, NDK)
cd pc
cargo build --release            # appli PC : pc/target/release/romcloud-emu.exe
```

`--verify` refait chaque bloc recompilé avec l'interpréteur, depuis le même état, et compare
registres, cycles et mémoire.

**Publication** : le workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) compile
les deux applications à chaque push (job Android sur Linux avec les essais du moteur, job PC sur
Windows). Sur un tag `v*`, la Release du tag reçoit `RomCloud-Emu-<version>.apk` et
`RomCloud-Emu-PC-<version>-windows-x64.zip`. Secrets (signature de l'APK) : `ROMCLOUD_KEYSTORE_BASE64`,
`ROMCLOUD_KEYSTORE_PASSWORD`, `ROMCLOUD_KEY_ALIAS`, `ROMCLOUD_KEY_PASSWORD`.

Les jeux ne sont pas fournis.
