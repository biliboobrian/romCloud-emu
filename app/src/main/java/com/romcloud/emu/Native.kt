package com.romcloud.emu

import java.nio.ByteBuffer

/** Moteur (core/, Rust) : une machine par jeu lancé, désignée par un entier. */
object Native {
    init {
        System.loadLibrary("romcloud_emu")
    }

    /** Machine du système [system] pour le jeu [rom] ; [dir] : dossier du jeu. 0 en cas d'erreur ([lastError]). */
    @JvmStatic external fun open(system: String, rom: String, dir: String, recompile: Boolean): Long
    @JvmStatic external fun lastError(): String
    /** Largeur << 16 | hauteur de l'image. */
    @JvmStatic external fun size(handle: Long): Int
    @JvmStatic external fun sampleRate(handle: Long): Int
    /** Agrandissement de l'image : 0 aucun, 1 Scale2x, 2 Scale3x, 3 Scale4x ([size] en tient compte). */
    @JvmStatic external fun setFilter(handle: Long, filter: Int)
    /** Dessin sur le processeur graphique : nom de celui-ci, ou « ! » et la raison de l'échec. */
    @JvmStatic external fun setGpu(handle: Long, on: Boolean): String
    /** Résolution interne (images en 3D) : 1 (console), 2, 4, 6 ou 8. */
    @JvmStatic external fun setInternalScale(handle: Long, k: Int)
    /** Images par seconde × 1000 (Game Boy 59 727, Super Nintendo PAL 50 007, NTSC 60 099). */
    @JvmStatic external fun fpsMilli(handle: Long): Int
    /** Traduction d'avance du code atteignable ; rend le nombre de blocs. */
    @JvmStatic external fun precompile(handle: Long): Int
    /** Une image, copiée dans [frame] (ByteBuffer direct, RGBA). */
    @JvmStatic external fun runFrame(handle: Long, buttons: Int, frame: ByteBuffer): Boolean
    /** Son accumulé copié dans [out] (ByteBuffer direct d'entiers 16 bits) ; rend le nombre d'échantillons. */
    @JvmStatic external fun audio(handle: Long, out: ByteBuffer): Int
    /** Code traduit et sauvegarde de la cartouche écrits dans le dossier du jeu. */
    @JvmStatic external fun flush(handle: Long)
    @JvmStatic external fun stats(handle: Long): String
    @JvmStatic external fun close(handle: Long)
}
