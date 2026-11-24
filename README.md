# RomCloud Emu

[![Release](https://img.shields.io/github/v/release/biliboobrian/romcloud-emu?label=APK&logo=android)](https://github.com/biliboobrian/romcloud-emu/releases/latest)
[![RomCloud Emu](https://github.com/biliboobrian/romcloud-emu/actions/workflows/release.yml/badge.svg)](https://github.com/biliboobrian/romcloud-emu/actions/workflows/release.yml)

**RomCloud Emu** (`com.romcloud.emu`) joue aux jeux des consoles anciennes en **recompilant leur code**
pour le processeur du téléphone (ARM64), au lieu de l'interpréter instruction par instruction :

- à l'**import**, le code que l'on peut atteindre depuis le point d'entrée du jeu est traduit d'avance ;
- en jouant, le code découvert (sauts calculés, autres banques de la cartouche) est traduit **à la volée** ;
- tout le code traduit est **gardé** dans le dossier du jeu et relu aux lancements suivants.

Le code placé en mémoire vive par le jeu passe par un interpréteur, qui sert aussi de référence pour
vérifier le recompilateur.

## Systèmes

| Système | Extensions | État |
|---|---|---|
| Game Boy | `.gb` `.dmg` `.sgb` | recompilé |
| Game Boy Color | `.gbc` `.cgb` | recompilé |

Le système d'un jeu est reconnu d'après l'extension de son fichier (aussi dans une archive `.zip`).
Extension inconnue ou commune à plusieurs systèmes : il est demandé. Il peut aussi être changé ensuite
(appui long sur le jeu).

## Utilisation

- **Ajouter un jeu** : bouton en bas de la bibliothèque, puis le fichier (`.gb`, `.gbc`, `.zip`…). La
  traduction d'avance se fait aussitôt.
- **Jouer** : un appui sur le jeu. La **manette virtuelle** est propre à chaque système (croix, boutons
  d'action, Select / Start, gâchettes s'il en a) ; elle s'efface quand une **manette physique** est utilisée.
- **Menu** (bouton Retour, ou bouton central de la manette) : reprendre, afficher ou masquer la manette
  virtuelle, **configurer la manette** (chaque bouton du système : appuyez sur la touche à lui associer ;
  réglage gardé par système), informations sur la traduction, quitter.
- Sauvegardes des cartouches à pile gardées dans le dossier du jeu (`cartouche.sav`).

## Architecture

```
core/                     moteur (Rust)
  src/system.rs           interface Machine que fournit chaque système, et la liste des systèmes
  src/jit/                commun : mémoire exécutable, compilateur Cranelift, cache du code par jeu
  src/gb/                 Game Boy / Color
    cpu.rs                processeur SM83 : état, interpréteur de référence
    recomp.rs             recompilateur SM83 → code machine (blocs de la cartouche)
    bus.rs                mémoire, contrôleurs de cartouche (MBC1, 2, 3, 5), minuterie, DMA, HDMA
    ppu.rs, apu.rs        vidéo (DMG et couleur) et son (4 voies, 48 kHz)
  src/jni.rs              interface avec l'application
  src/bin/cli.rs          essais sur PC (image PNG, vérification du recompilateur)
app/                      application Android (Kotlin)
  EmuSystem.kt            description des systèmes : extensions, boutons, manette virtuelle, touches
  GameLibrary.kt          bibliothèque, import, reconnaissance du système, archives .zip
  VirtualPad.kt           manette virtuelle construite d'après la disposition du système
  Controllers.kt          manettes physiques et claviers, touches réglables
  PlayActivity.kt         écran de jeu : image, son, entrées, menu
```

### Ajouter une console

1. `core/src/<système>/` : processeur (interpréteur et recompilateur), matériel, et une structure qui
   implémente `Machine` (`run_frame`, `frame`, `take_audio`, `precompile`, `flush`…).
2. `core/src/system.rs` : une ligne dans `open`, son identifiant dans `SYSTEMS`.
3. `app/.../EmuSystem.kt` : une entrée dans `Systems.all` — extensions, boutons et leurs bits (ceux du
   masque reçu par `run_frame`), disposition de la manette virtuelle, touches par défaut.

Le moteur commun (`jit`) fournit la mémoire exécutable, la compilation et le cache par jeu ; chaque
système range ses blocs sous ses propres clés.

## Développement

```bash
cd core
cargo test --release
cargo run --release --bin emu-cli -- jeu.gb --frames 600 --png image.png          # recompilé
cargo run --release --bin emu-cli -- jeu.gb --interp                               # interpréteur seul
cargo run --release --bin emu-cli -- jeu.gbc --verify --input 600:8,610:0         # chaque bloc vérifié
cd ..
./gradlew :app:assembleDebug     # compile aussi le moteur (Rust, cible aarch64-linux-android, NDK)
```

`--verify` refait chaque bloc recompilé avec l'interpréteur, depuis le même état, et compare
registres, cycles et mémoire.

**Publication** : le workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) lance les
essais du moteur et compile à chaque push ; sur un tag `v*`, il joint `RomCloud-Emu-<version>.apk` à la
Release. Secrets : ceux de la clé de signature de RomCloud (`ROMCLOUD_KEYSTORE_BASE64`,
`ROMCLOUD_KEYSTORE_PASSWORD`, `ROMCLOUD_KEY_ALIAS`, `ROMCLOUD_KEY_PASSWORD`).

Les jeux ne sont pas fournis.
