package com.romcloud.emu

import java.nio.ByteBuffer

/** Moteur (core/, Rust) : une machine par jeu lancé, désignée par un entier. */
object Native {
    init {
        System.loadLibrary("romcloud_emu")
    }

    /** Dossier des fichiers BIOS de l'utilisateur, à donner avant [open]. */
    @JvmStatic external fun setBiosDir(dir: String)

    /** Machine du système [system] pour le jeu [rom] ; [dir] : dossier du jeu. 0 en cas d'erreur ([lastError]). */
    @JvmStatic external fun open(system: String, rom: String, dir: String, recompile: Boolean): Long
    @JvmStatic external fun lastError(): String
    /** Largeur << 16 | hauteur de l'image. */
    @JvmStatic external fun size(handle: Long): Int
    /** Archive .zip : null si ce n'est pas un jeu d'arcade reconnu, sinon son titre (vide s'il est inconnu). */
    @JvmStatic external fun arcadeTitle(path: String): String?
    /** Système d'un disque d'après son contenu, ou null. */
    @JvmStatic external fun detect(path: String): String?
    /** Jeu en plusieurs disques : leur nombre (1 sinon), et changement de disque. */
    @JvmStatic external fun discCount(handle: Long): Int
    @JvmStatic external fun setDisc(handle: Long, disc: Int)
    @JvmStatic external fun sampleRate(handle: Long): Int
    /** Agrandissement de l'image : 0 aucun, 1 Scale2x, 2 Scale3x, 3 Scale4x ([size] en tient compte). */
    @JvmStatic external fun setFilter(handle: Long, filter: Int)
    /** Résolution interne (images en 3D) : 1 (console), 2, 4, 6 ou 8. */
    @JvmStatic external fun setInternalScale(handle: Long, k: Int)
    /** Relief des textures (Nintendo 64) : normales de Sobel tirées des textures, lumières du jeu. */
    @JvmStatic external fun setTextureRelief(handle: Long, on: Boolean)
    /** Lissage des images 2D (Nintendo 64 : textes, interface, fonds) en résolution interne : 0 aucun, 1 bilinéaire, 2 xBRZ. */
    @JvmStatic external fun setSmooth2d(handle: Long, mode: Int)
    /** Images par seconde × 1000 (Game Boy 59 727, Super Nintendo PAL 50 007, NTSC 60 099). */
    @JvmStatic external fun fpsMilli(handle: Long): Int
    /** Traduction d'avance du code atteignable ; rend le nombre de blocs. */
    @JvmStatic external fun precompile(handle: Long): Int
    /** Une image, copiée dans [frame] (ByteBuffer direct, RGBA). */
    @JvmStatic external fun runFrame(handle: Long, buttons: Int, frame: ByteBuffer?): Boolean
    /** Dernière image de [runFrame] copiée droit dans [bitmap] (ARGB_8888 à la taille de l'image). */
    @JvmStatic external fun blit(handle: Long, bitmap: android.graphics.Bitmap): Boolean
    /** Son accumulé copié dans [out] (ByteBuffer direct d'entiers 16 bits) ; rend le nombre d'échantillons. */
    @JvmStatic external fun audio(handle: Long, out: ByteBuffer): Int
    /** Code traduit et sauvegarde de la cartouche écrits dans le dossier du jeu. */
    @JvmStatic external fun flush(handle: Long)
    @JvmStatic external fun stats(handle: Long): String
    @JvmStatic external fun close(handle: Long)

    // Affichage sur le processeur graphique (Nintendo 64) : les images y restent ; désigné par son entier.
    /** Affichage de la machine, ou 0 (le système ne le permet pas). runFrame n'écrit plus d'image. */
    @JvmStatic external fun gpuView(handle: Long): Long
    /** Images montrées dans [surface] ; faux en cas d'erreur ([lastError]). */
    @JvmStatic external fun viewAttach(view: Long, surface: android.view.Surface, w: Int, h: Int): Boolean
    @JvmStatic external fun viewResize(view: Long, w: Int, h: Int)
    @JvmStatic external fun viewDetach(view: Long)
    /** Dernière image rangée dans l'emplacement [slot] (après runFrame). */
    @JvmStatic external fun viewCapture(view: Long, slot: Int)
    /** Emplacement [slot] montré dans le rectangle ; [filter] : 0 plus proche voisin, 1 bilinéaire, k ≥ 2 plus proche voisin ×k + bilinéaire. */
    @JvmStatic external fun viewShow(view: Long, slot: Int, filter: Int, x: Float, y: Float, w: Float, h: Float): Boolean
    @JvmStatic external fun viewRelease(view: Long)
}
