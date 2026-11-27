# RomCloud Emu PC

**RomCloud Emu PC** joue sous Windows aux jeux des consoles anciennes en **recompilant leur code** pour le
processeur de l'ordinateur (x86-64), comme [RomCloud Emu](https://github.com/biliboobrian/romcloud-emu)
le fait pour le téléphone (ARM64). Le moteur est le même : ce dépôt n'en est que la fenêtre.

- au premier lancement d'un jeu, le code que l'on peut atteindre depuis son point d'entrée est traduit d'avance ;
- en jouant, le code découvert est traduit **à la volée** (Cranelift) ;
- tout le code traduit est **gardé** dans le dossier du jeu et relu aux lancements suivants.

Aucun processeur n'est interprété : tous passent par un recompilateur (les interpréteurs du moteur ne
servent qu'aux essais, `emu-cli --verify`).

## Systèmes

| Système | Extensions | Processeurs recompilés |
|---|---|---|
| Game Boy | `.gb` `.dmg` `.sgb` | SM83 |
| Game Boy Color | `.gbc` `.cgb` | SM83 |
| Super Nintendo | `.sfc` `.smc` `.fig` `.swc` | 65816, SPC700 |
| Mega Drive | `.md` `.gen` `.smd` `.bin` | 68000, Z80 |
| Nintendo 64 | `.z64` `.n64` `.v64` | VR4300, RSP |

Le système est reconnu d'après l'extension, aussi dans une archive `.zip`. Sinon (ou pour en changer) :
**Jeu ▸ Ouvrir comme système**.

## Utilisation

- **Ouvrir un jeu** : Fichier ▸ Ouvrir (Ctrl+O), glisser le fichier dans la fenêtre, ou
  `romcloud-emu.exe <jeu>` ; les 10 derniers sont dans Fichier ▸ Jeux récents.
- **Manettes** : clavier et manettes XInput (Xbox et compatibles, jusqu'à quatre). Touches par défaut
  d'après leur **position** (mêmes touches physiques en AZERTY et en QWERTY) ; Aide ▸ Touches les montre.
  **Manette ▸ Configurer les touches** : chaque bouton de la console à son tour, appuyez sur la touche du
  clavier ou le bouton de la manette (Échap : garder, Retour arrière : effacer). Réglage gardé par système.
- **Raccourcis** : Échap pause (et sortie du plein écran), Back + Start de la manette pause, F11 ou
  Alt+Entrée plein écran, Tab maintenu accéléré, F5 redémarrer, F2 informations sur la traduction.
- **Affichage ▸ Lissage des pixels** : Scale2x à Scale4x, xBRZ ×2 à ×6, et pour la Super Nintendo xBRZ
  par plans (sprites et décors séparés) ; gardé par système.

Réglages et jeux : `%APPDATA%\RomCloud Emu\` (`réglages.txt` ; `jeux\<jeu>-<système>-<empreinte>\` avec
le code traduit `blocks-x86_64.bin` et la sauvegarde `cartouche.sav`).

## Architecture

```
src/main.rs       fenêtre Win32 (GDI), menus, boucle : messages, manettes, une image à l'heure prévue
src/systems.rs    systèmes : extensions, boutons (bits du moteur), touches par défaut, filtres
src/input.rs      clavier (codes de position) et XInput
src/audio.rs      son waveOut ; la cadence se règle doucement (±0,5 %) sur le son d'avance
src/archive.rs    archives .zip (stocké, deflate)
src/settings.rs   réglages
```

Le moteur est le crate `romcloud-emu-core` du dépôt romcloud-emu (`core/`), pris par chemin :
`../romcloud-emu/core`. Ajouter une console se fait dans romcloud-emu (voir son README), puis ici une
entrée dans `systems::ALL` (mêmes bits que `app/.../EmuSystem.kt`).

## Compilation

Les deux dépôts côte à côte :

```
romcloud-emu/       moteur
romcloud-emu-pc/    ce dépôt
```

```bash
cd romcloud-emu-pc
cargo build --release      # target/release/romcloud-emu.exe, autonome (exécution liée statiquement)
```

Cibles `x86_64-pc-windows-gnullvm` (llvm-mingw dans le PATH) ou `x86_64-pc-windows-msvc`.

**Publication** : le workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) clone
romcloud-emu à côté et compile à chaque push ; sur un tag `v*`, il joint
`RomCloud-Emu-PC-<version>-windows-x64.zip` à la Release.

Les jeux ne sont pas fournis.
